# [AI:BEGIN]
# PA_MCP - Data Layer: pipeline runner
#
# 把数据更新管线放到**独立进程**里跑。
#
# 为什么必须这样（2026-11-04 事故）：`run_daily_update` 过去是直接在 MCP
# 请求处理函数里 `await scheduler.run()`。openclaw 的工具调用有超时
# （常见 60~300s），客户端超时/mcp 会话结束时，请求任务会被取消 ——
# CancelledError 一路穿透到管线，日线阶段（第 3 阶段）跑到一半就死掉：
# 10-28 只写了 229 只、10-29 只写了 20 只，之后 4 个交易日一只都没写进去，
# 而 cron 状态一直是 ok（因为"已发起，服务端后台执行中"）。真实情况是
# 后台并没有继续跑。
#
# 现在的行为：工具调用只负责**拉起子进程**并立刻返回，子进程脱离调用方
# 会话（Windows: DETACHED_PROCESS；POSIX: start_new_session），把逐阶段
# 进度写进状态文件，调用方用 data_update_status() 轮询。
# [AI:END]

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import structlog

logger = structlog.get_logger(__name__)

# 状态文件与 db 同目录：<db>.update_status.json / <db>.update.lock
_STATUS_SUFFIX = ".update_status.json"
_LOCK_SUFFIX = ".update.lock"
_LOG_SUFFIX = ".update.log"


def _db_path() -> Path:
    from pa_mcp.config import get_settings
    return Path(get_settings().database.path)


def status_path(db_path: Optional[str] = None) -> Path:
    p = Path(db_path) if db_path else _db_path()
    return p.with_name(p.name.split(".")[0] + _STATUS_SUFFIX)


def lock_path(db_path: Optional[str] = None) -> Path:
    p = Path(db_path) if db_path else _db_path()
    return p.with_name(p.name.split(".")[0] + _LOCK_SUFFIX)


def log_path(db_path: Optional[str] = None) -> Path:
    p = Path(db_path) if db_path else _db_path()
    return p.with_name(p.name.split(".")[0] + _LOG_SUFFIX)


def _project_root() -> Path:
    # src/pa_mcp/data/pipeline_runner.py -> repo root
    return Path(__file__).resolve().parents[3]


# ---- 状态文件读写（原子替换，避免读到半个 JSON）----

def write_status(payload: dict[str, Any], path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, default=str)
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001 - 状态写不进去不能影响管线
        logger.debug("write_status failed", path=str(path), error=str(e)[:120])


def read_status(db_path: Optional[str] = None) -> dict[str, Any]:
    p = status_path(db_path)
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as e:  # noqa: BLE001
        logger.debug("read_status failed", path=str(p), error=str(e)[:120])
        return {}


# ---- 进程存活判断 ----

def pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        # 不能用 os.kill(pid, 0)：Windows 上它会被解释成 TerminateProcess
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(
                handle, ctypes.byref(code))
            STILL_ACTIVE = 259
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def is_running(status: Optional[dict[str, Any]] = None) -> bool:
    st = status if status is not None else read_status()
    return bool(st) and st.get("status") == "running" and pid_alive(
        int(st.get("pid") or 0))


# ---- 启动 ----

def _detached_flags() -> dict[str, Any]:
    if os.name == "nt":
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_NO_WINDOW = 0x08000000
        return {"creationflags":
                DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW}
    return {"start_new_session": True}


def start_update(
    force_full: bool = False,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """拉起独立进程跑管线，立刻返回。

    返回 dict：
      started       本次是否真的拉起了新进程
      already_running 已有进程在跑（不会重复拉起）
      pid / log_path / status_path / hint
    """
    st_path = status_path(db_path)
    lk_path = lock_path(db_path)
    lg_path = log_path(db_path)

    current = read_status(db_path)
    if is_running(current):
        return {
            "started": False,
            "already_running": True,
            "pid": current.get("pid"),
            "current_phase": current.get("current_phase"),
            "started_at": current.get("started_at"),
            "status_path": str(st_path),
            "log_path": str(lg_path),
            "hint": "已有数据更新进程在跑，本次不重复发起；用 data_update_status() 查看进度。",
        }

    # 单飞：拿一个 O_EXCL 锁文件，避免两个会话在同一瞬间各拉起一个进程
    try:
        lk_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lk_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        holder = 0
        try:
            holder = int(lk_path.read_text(encoding="utf-8").strip() or 0)
        except Exception:  # noqa: BLE001
            holder = 0
        if holder and pid_alive(holder):
            return {
                "started": False,
                "already_running": True,
                "pid": holder,
                "status_path": str(st_path),
                "log_path": str(lg_path),
                "hint": "另一个会话正在拉起数据更新，请稍后用 data_update_status() 查看。",
            }
        # 陈旧锁（上一个进程崩了）→ 清掉重来
        try:
            os.remove(str(lk_path))
        except Exception:  # noqa: BLE001
            pass
        return start_update(force_full=force_full, db_path=db_path)

    root = _project_root()
    env = dict(os.environ)
    src = str(root / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"]
                               if env.get("PYTHONPATH") else "")

    argv = [sys.executable, "-m", "pa_mcp.data.scheduler",
            "--status-file", str(st_path),
            "--lock-file", str(lk_path)]
    if force_full:
        argv.append("--full")

    lg_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(lg_path, "ab")
    try:
        proc = subprocess.Popen(
            argv, cwd=str(root), env=env,
            stdin=subprocess.DEVNULL, stdout=logf,
            stderr=subprocess.STDOUT, close_fds=True,
            **_detached_flags(),
        )
    except Exception as e:  # noqa: BLE001
        logf.close()
        try:
            os.remove(str(lk_path))
        except Exception:  # noqa: BLE001
            pass
        logger.error("start_update failed to spawn", error=str(e)[:200])
        raise
    finally:
        try:
            logf.close()
        except Exception:  # noqa: BLE001
            pass

    # 先写一个"已拉起"的临时状态，避免轮询方在子进程写状态前读到旧内容
    write_status({
        "status": "running",
        "pid": proc.pid,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": 0,
        "force_full": bool(force_full),
        "current_phase": "starting",
        "phases": {},
        "blocking_failures": [],
        "log_path": str(lg_path),
        "note": "子进程已拉起，正在初始化（读取标的池/抢写锁）",
    }, st_path)

    logger.info("Pipeline spawned in detached process",
                pid=proc.pid, force_full=force_full, log=str(lg_path))
    return {
        "started": True,
        "already_running": False,
        "pid": proc.pid,
        "status_path": str(st_path),
        "log_path": str(lg_path),
        "hint": ("数据更新已在独立进程运行（不受本次调用超时影响）。"
                 "用 data_update_status() 轮询进度，全部阶段跑完约 10~20 分钟。"),
    }
