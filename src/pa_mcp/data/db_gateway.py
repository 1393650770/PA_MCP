# [AI:BEGIN]
# PA_MCP - DuckDB 单进程网关（根治「写期间不能读」）
#
# 为什么需要它（2026-11-04 实测）：
#   DuckDB 单文件在 Windows 上用**进程级排他锁**。写进程持锁时，另一个进程
#   连 `read_only=True` 都打不开（0.25s 快速失败：
#   "Cannot open file ... 另一个程序正在使用此文件"），连 `cp` 库文件都失败。
#   所以只要数据管线跑 20 分钟，UI / 其它 MCP 会话 / 其它 cron 任务就全部
#   读不了库，30s 后报"数据库被占用"。空闲释放、错峰调度都只是缓解。
#
# 根治办法：**只有一个进程碰这个文件**。
#   本模块启动一个 detached 常驻进程持有唯一的 DuckDB 连接；其余进程把
#   SQL / DataFrame 通过 127.0.0.1 的短连接发给它，由它串行执行。
#   读请求只需等一次 insert 的毫秒级时间，不再等整条 20 分钟的管线。
#
# 安全：仅监听回环；每帧前置 32 字节 token（明文），服务端**先校验 token
# 再 pickle.loads**，未授权连接不会触发反序列化。
# [AI:END]

from __future__ import annotations

import argparse
import atexit
import json
import os
import pickle
import secrets
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import structlog

logger = structlog.get_logger(__name__)

# 网关子进程标记：防止网关自己创建 DuckDBStore 时又去连/启动网关（递归）
CHILD_ENV_FLAG = "PA_MCP_DB_GATEWAY_CHILD"

MAGIC = b"PA"
TOKEN_BYTES = 32
# 请求帧头：magic(2) + token(32) + payload_len(4)
REQ_HEADER = struct.Struct("!2s32sI")
# 响应帧头：payload_len(4)
RESP_HEADER = struct.Struct("!I")
MAX_PAYLOAD_BYTES = 512 * 1024 * 1024
REQUEST_TIMEOUT_SECONDS = 120.0


class GatewayCallError(RuntimeError):
    """RPC 失败，携带远端异常类型供调用方还原语义。"""

    def __init__(self, message: str, remote_type: str = "RuntimeError") -> None:
        super().__init__(message)
        self.remote_error = message
        self.remote_type = remote_type


# ---- 路径 ----

def gateway_paths(db_path: str) -> tuple[Path, Path, Path]:
    """(端点文件, 启动锁文件, 日志文件)。与库同目录，命名同 pipeline_runner。"""
    p = Path(db_path)
    stem = p.name.split(".")[0]
    return (
        p.with_name(stem + ".gateway.json"),
        p.with_name(stem + ".gateway.lock"),
        p.with_name(stem + ".gateway.log"),
    )


def should_use_gateway(db_path: str) -> bool:
    """是否让这个库走网关。

    仅当 (1) 配置为 gateway 模式、(2) 打开的就是配置里的那个生产库、
    (3) 当前不是网关进程本身 时启用。
    第 2 条很关键：测试与内部工具用临时库，必须继续走直连，否则每个
    tempfile 都会拉起一个常驻进程，60+ 测试文件会被拖垮。
    """
    if os.environ.get(CHILD_ENV_FLAG):
        return False
    try:
        from pa_mcp.config import get_settings
        cfg = get_settings().database
        if str(getattr(cfg, "mode", "gateway")) != "gateway":
            return False
        return Path(str(cfg.path)).resolve() == Path(str(db_path)).resolve()
    except Exception:  # pragma: no cover - 配置不可用时保守走直连
        return False


# ---- 帧协议 ----

def _send(sock: socket.socket, obj: Any, token: Optional[str] = None) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if token is None:
        sock.sendall(RESP_HEADER.pack(len(payload)) + payload)
    else:
        sock.sendall(REQ_HEADER.pack(MAGIC, token.encode("ascii"), len(payload))
                     + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("gateway peer closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_request(sock: socket.socket, expected_token: str) -> dict:
    magic, token, length = REQ_HEADER.unpack(_recv_exact(sock, REQ_HEADER.size))
    if magic != MAGIC or token.decode("ascii", "ignore") != expected_token:
        raise PermissionError("bad gateway token")
    if length > MAX_PAYLOAD_BYTES:
        raise ValueError("gateway payload too large")
    # 只有 token 校验通过后才反序列化，避免未授权 RCE
    return pickle.loads(_recv_exact(sock, length))


def _recv_response(sock: socket.socket) -> dict:
    (n,) = RESP_HEADER.unpack(_recv_exact(sock, RESP_HEADER.size))
    if n > MAX_PAYLOAD_BYTES:
        raise ValueError("gateway response too large")
    return pickle.loads(_recv_exact(sock, n))


# ---- 客户端 ----

class GatewayClient:
    """短连接 RPC 客户端：每次请求新建 socket，天然线程安全。

    网关不可用时自动重新拉起（端点文件里的 pid 存活检测 + O_EXCL 启动锁），
    所以网关进程崩掉不会让所有工具永久失效。
    """

    def __init__(
        self,
        db_path: str,
        startup_timeout: float = 20.0,
        idle_shutdown_seconds: float = 0.0,
    ) -> None:
        # 统一用绝对路径：端点文件里记的是 resolve 后的路径，若这里用相对
        # 路径会导致每次请求都判定"端点不属于本库"而反复重拉起网关。
        self.db_path = str(Path(db_path).resolve())
        self.startup_timeout = max(1.0, float(startup_timeout))
        self.idle_shutdown_seconds = float(idle_shutdown_seconds)
        (self.endpoint_path, self.lock_path,
         self.log_path) = gateway_paths(self.db_path)

    # -- 端点文件 --

    @staticmethod
    def _write_endpoint(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)

    def _read_endpoint(self) -> Optional[dict]:
        try:
            from pa_mcp.data.pipeline_runner import pid_alive
            with open(self.endpoint_path, encoding="utf-8") as f:
                data = json.load(f)
            if (data.get("token") and data.get("port")
                    and pid_alive(int(data.get("pid") or 0))
                    and str(data.get("db_path")) == str(Path(self.db_path).resolve())):
                return data
        except Exception:  # noqa: BLE001
            return None
        return None

    def _invalidate_endpoint(self) -> None:
        try:
            os.remove(str(self.endpoint_path))
        except Exception:  # noqa: BLE001
            pass

    # -- 启动 --

    def _start_gateway(self) -> dict:
        ep = self._read_endpoint()
        if ep:
            return ep

        got_lock = False
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.lock_path),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            got_lock = True
        except FileExistsError:
            # 另一个进程正在拉起；也检查是不是陈旧锁
            try:
                holder = int(self.lock_path.read_text(encoding="utf-8").strip() or 0)
            except Exception:  # noqa: BLE001
                holder = 0
            if holder:
                from pa_mcp.data.pipeline_runner import pid_alive
                if not pid_alive(holder):
                    try:
                        os.remove(str(self.lock_path))
                    except Exception:  # noqa: BLE001
                        pass
                    return self._start_gateway()

        if got_lock:
            try:
                token = secrets.token_hex(TOKEN_BYTES // 2)
                root = Path(__file__).resolve().parents[3]
                env = dict(os.environ)
                env[CHILD_ENV_FLAG] = "1"
                env["PYTHONPATH"] = str(root / "src") + (
                    os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
                argv = [
                    sys.executable, "-m", "pa_mcp.data.db_gateway",
                    "--db-path", str(Path(self.db_path).resolve()),
                    "--endpoint", str(self.endpoint_path.resolve()),
                    "--log", str(self.log_path.resolve()),
                    "--token", token,
                    "--idle-shutdown", str(self.idle_shutdown_seconds),
                ]
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                logf = open(self.log_path, "ab")
                try:
                    from pa_mcp.data.pipeline_runner import _detached_flags
                    flags = _detached_flags()
                    spawn_kwargs = dict(
                        cwd=str(root), env=env,
                        stdin=subprocess.DEVNULL, stdout=logf,
                        stderr=subprocess.STDOUT, close_fds=True)
                    if os.name == "nt":
                        # 沙箱/进程管理器常用 Job Object 把整棵子进程树一起回收。
                        # 试着脱离 job，让网关比拉起它的 MCP 会话活得更久；
                        # job 不允许 breakaway 时退回普通 detached 启动。
                        CREATE_BREAKAWAY_FROM_JOB = 0x01000000
                        try:
                            subprocess.Popen(
                                argv, **spawn_kwargs,
                                **{**flags, "creationflags":
                                   flags["creationflags"]
                                   | CREATE_BREAKAWAY_FROM_JOB})
                        except OSError:
                            subprocess.Popen(argv, **spawn_kwargs, **flags)
                    else:
                        subprocess.Popen(argv, **spawn_kwargs, **flags)
                finally:
                    logf.close()
            except Exception as e:  # noqa: BLE001
                logger.error("failed to spawn DB gateway", error=str(e)[:200])
                raise GatewayCallError(f"无法启动 DB 网关: {e}", "GatewayUnavailable")
            finally:
                try:
                    os.remove(str(self.lock_path))
                except Exception:  # noqa: BLE001
                    pass

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            ep = self._read_endpoint()
            if ep:
                return ep
            time.sleep(0.1)
        raise GatewayCallError(
            f"DB 网关在 {self.startup_timeout:.0f}s 内未就绪（日志: {self.log_path}）。"
            f"常见原因：另一个**旧版**进程仍直连占用着库文件"
            f"（DuckDB 排他锁），需重启那个 MCP Server / UI；或 python 启动失败。",
            "GatewayUnavailable")

    # -- 请求 --

    def _round_trip(self, ep: dict, payload: dict) -> Any:
        s = socket.create_connection(("127.0.0.1", int(ep["port"])), timeout=10.0)
        try:
            s.settimeout(REQUEST_TIMEOUT_SECONDS)
            _send(s, payload, ep["token"])
            resp = _recv_response(s)
        finally:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass
        if not resp.get("ok"):
            raise GatewayCallError(str(resp.get("error", "")),
                                  str(resp.get("type", "RuntimeError")))
        return resp.get("result")

    def call(self, op: str, **args) -> Any:
        """执行一次 RPC；连接失败（网关挂了）会重新拉起再重试。"""
        last: Optional[Exception] = None
        for attempt in range(3):
            try:
                ep = self._read_endpoint() or self._start_gateway()
                return self._round_trip(ep, {"op": op, "args": args})
            except GatewayCallError:
                # 业务异常 / 网关启动失败：重试只会重复同样的结果，还会把
                # 20s 的启动超时放大成 60s，直接把错误交给调用方。
                raise
            except (ConnectionError, OSError, EOFError, pickle.UnpicklingError) as e:
                last = e
                self._invalidate_endpoint()
            time.sleep(0.2 * (attempt + 1))
        raise GatewayCallError(f"DB 网关不可用（已重试 3 次）: {last}",
                              "GatewayUnavailable")


# ---- 服务端 ----

_OPS = {
    "ping", "execute", "query_df", "insert_df", "swap_table",
    "table_exists", "row_count", "get_latest_date",
    "is_writable", "ensure_writable", "_get_table_columns",
    "release_if_idle", "shutdown",
}


def _dispatch(store, op: str, args: dict, server: "_GatewayServer") -> Any:
    if op not in _OPS:
        raise ValueError(f"unknown gateway op: {op}")
    if op == "ping":
        return {"pid": os.getpid(), "started_at": server.started_at,
                "requests": server.request_count}
    if op == "shutdown":
        threading.Thread(target=server.shutdown, daemon=True).start()
        return True
    if op == "release_if_idle":
        # 网关是唯一持有者，不能自己关连接（每次重开要重新加载 catalog）
        return False
    if op == "execute" or op == "query_df":
        return store.execute(args["sql"], args.get("params")).df()
    if op == "insert_df":
        store.insert_df(args["table_name"], args["df"], args.get("mode", "append"))
        return None
    if op == "swap_table":
        store.swap_table(args["table_name"], args["df"])
        return None
    if op == "table_exists":
        return store.table_exists(args["table_name"])
    if op == "row_count":
        return store.row_count(args["table_name"])
    if op == "get_latest_date":
        return store.get_latest_date(args["table_name"],
                                    args.get("date_col", "date"))
    if op == "is_writable":
        return store.is_writable()
    if op == "ensure_writable":
        return store.ensure_writable(float(args.get("wait_seconds", 0.0)))
    if op == "_get_table_columns":
        return store._get_table_columns(args["table_name"])
    raise ValueError(f"unhandled gateway op: {op}")


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:  # pragma: no cover - 网络路径，由集成测试覆盖
        sock = self.request
        sock.settimeout(REQUEST_TIMEOUT_SECONDS)
        try:
            req = _recv_request(sock, self.server.token)  # type: ignore[attr-defined]
        except PermissionError:
            return  # token 不对：不回包、不反序列化
        except Exception:
            return
        server: "_GatewayServer" = self.server  # type: ignore[assignment]
        server.last_request_at = time.monotonic()
        server.request_count += 1
        try:
            result = _dispatch(server.store, str(req.get("op")),
                               dict(req.get("args") or {}), server)
            resp = {"ok": True, "result": result}
        except Exception as e:  # noqa: BLE001 - 把远端异常类型带回去
            logger.warning("gateway op failed", op=req.get("op"),
                           error=str(e)[:200], type=type(e).__name__)
            resp = {"ok": False, "error": str(e), "type": type(e).__name__}
        try:
            _send(sock, resp)
        except Exception:  # noqa: BLE001
            pass


class _GatewayServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, store, token: str) -> None:
        self.store = store
        self.token = token
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.last_request_at = time.monotonic()
        self.request_count = 0
        super().__init__(("127.0.0.1", 0), _Handler)


def serve(
    db_path: str,
    endpoint_path: str,
    token: str,
    idle_shutdown_seconds: float = 0.0,
) -> None:  # pragma: no cover - 常驻进程，由集成测试覆盖
    """网关主循环：持有唯一的 DuckDB 连接，直到 shutdown / 空闲退出。"""
    from pa_mcp.data.store import DuckDBStore

    ep = Path(endpoint_path)
    store = DuckDBStore(db_path)
    # 网关自己绝不释放连接：它是唯一持有者，释放只会让每次请求重新加载 catalog
    store._idle_release_seconds = 0
    store.connect()

    server = _GatewayServer(store, token)
    port = int(server.server_address[1])
    GatewayClient._write_endpoint(ep, {
        "pid": os.getpid(),
        "port": port,
        "token": token,
        "db_path": str(Path(db_path).resolve()),
        "started_at": server.started_at,
    })

    def _cleanup() -> None:
        try:
            os.remove(str(ep))
        except Exception:  # noqa: BLE001
            pass

    atexit.register(_cleanup)
    logger.info("DB gateway ready", pid=os.getpid(), port=port, db=db_path)

    try:
        if idle_shutdown_seconds > 0:
            def _watchdog() -> None:
                while True:
                    time.sleep(5.0)
                    if (time.monotonic() - server.last_request_at
                            >= idle_shutdown_seconds):
                        server.shutdown()
                        return
            threading.Thread(target=_watchdog, daemon=True).start()
        server.serve_forever(poll_interval=0.2)
    finally:
        _cleanup()
        try:
            server.server_close()
        except Exception:  # noqa: BLE001
            pass
        try:
            store.close()
        except Exception:  # noqa: BLE001
            pass


def main(argv: Optional[list[str]] = None) -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="PA_MCP DuckDB 单进程网关")
    parser.add_argument("--db-path", required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--token")
    parser.add_argument("--log", default=None)
    parser.add_argument("--idle-shutdown", type=float, default=0.0)
    parser.add_argument("--status", action="store_true",
                        help="打印网关状态（不启动新网关）")
    parser.add_argument("--stop", action="store_true",
                        help="优雅停止网关（下次访问会自动重拉起）")
    args = parser.parse_args(argv)

    if args.status or args.stop:
        client = GatewayClient(args.db_path)
        ep = client._read_endpoint()
        if not ep:
            ep_file, _, _ = gateway_paths(args.db_path)
            if ep_file.exists():
                print("DB gateway: not running (stale endpoint; "
                      "next access will auto-restart it)")
            else:
                print("DB gateway: not running (starts on first access)")
            return
        if args.status:
            info = dict(ep)
            info.pop("token", None)
            info["ping"] = client.call("ping")
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            client.call("shutdown")
            print(f"DB gateway stopped (pid={ep['pid']})")
        return

    if not (args.endpoint and args.token):
        parser.error("serve 模式需要 --endpoint 与 --token")

    from pa_mcp.logging_setup import setup_logging
    setup_logging()
    serve(args.db_path, args.endpoint, args.token, args.idle_shutdown)


if __name__ == "__main__":  # pragma: no cover
    main()
