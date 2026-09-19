"""PNG 落盘与 OpenClaw 兼容输出。

输出目录优先级（满足 OpenClaw qqbot-media 安全策略）：
  1. 环境变量 PA_MCP_CHART_DIR 显式覆盖
  2. ~/.openclaw/media/qqbot/pamcp/charts/  ← OpenClaw 上传白名单根
  3. <PA_MCP_repo>/data/charts/                 ← 兜底（脱离 OpenClaw 也能用）

图片上限：单图 30MB（QQBot 限制）。文件名带时间戳 + 标题哈希，
避免 OpenClaw 重复推送时缓存命中旧图。
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import plotly.graph_objects as go
import structlog

logger = structlog.get_logger(__name__)

MAX_BYTES = 30 * 1024 * 1024     # 30MB，QQBot 图片上限
DEFAULT_RETENTION = 30           # 保留最近 N 张
WIDTH, HEIGHT, SCALE = 1280, 720, 2  # 默认 ~1600x900 高清

# 单张出图的墙钟预算（秒）。常驻 chromium 正常时：冷启动首图 ~17s、后续 ~1.2s。
# 一旦常驻服务没起来，plotly 会退化成"每张图启停一次 chromium"（实测 60~380s/张），
# 两张图就能拖 10 分钟以上 —— 这正是"图表生成失败、等十分钟不恢复"的成因。
# 60s 足够覆盖冷启动，又能及时掐住退化路径。
EXPORT_TIMEOUT_SECONDS = 60.0

# 进程内常驻的 chrome 导出服务。plotly 6 + kaleido 1.x 的默认导出路径
# 每次 to_image 都会重新起停一个 chromium —— 实测单图 60~380s（并发抢
# 资源时更糟），足以拖垮定时任务。kaleido.start_sync_server() 起的是
# 单例服务，启动一次后后续出图回落到 0.1s 量级。
_ENGINE_LOCK = threading.Lock()
_ENGINE_READY = False


def _ensure_engine() -> None:
    """惰性启动 kaleido 常驻导出服务（幂等、线程安全）。"""
    global _ENGINE_READY
    if _ENGINE_READY:
        return
    with _ENGINE_LOCK:
        if _ENGINE_READY:
            return
        try:
            import kaleido
            kaleido.start_sync_server(silence_warnings=True)
            _ENGINE_READY = True
        except Exception as e:  # noqa: BLE001 - 起不来就退回默认逐次导出
            logger.warning("kaleido 常驻服务启动失败，回退默认导出",
                           error=str(e)[:200])
            _ENGINE_READY = True


def _reset_engine() -> None:
    """把常驻服务标记为未就绪，下次调用会重启 chromium。

    为什么必须能复位：旧实现在 start_sync_server 抛异常时也把 _ENGINE_READY
    置成 True，于是**永不重试** —— 一旦首次启动失败、或 chromium 子进程中途
    死掉，之后每一张图都会走"逐次启停 chromium"的退化路径（60~380s/张），
    表现就是图表功能整轮报废、重试也没用。
    """
    global _ENGINE_READY
    _ENGINE_READY = False


def _candidate_dirs() -> list[Path]:
    candidates: list[Path] = []
    env = os.environ.get("PA_MCP_CHART_DIR")
    if env:
        candidates.append(Path(env))
    home = Path.home() / ".openclaw" / "media" / "qqbot" / "pamcp" / "charts"
    candidates.append(home)
    candidates.append(Path(__file__).resolve().parents[3] / "data" / "charts")
    return candidates


def _ensure_output_dir() -> Path:
    """第一个可创建/可写的目录。"""
    last_err: Optional[Exception] = None
    for d in _candidate_dirs():
        try:
            d.mkdir(parents=True, exist_ok=True)
            test = d / ".write_test"
            test.write_text("ok", encoding="utf-8")
            test.unlink(missing_ok=True)
            return d
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
    raise RuntimeError(f"无可用输出目录：{_candidate_dirs()} ({last_err})")


def _filename(prefix: str, title: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    h = hashlib.md5(title.encode("utf-8")).hexdigest()[:6]
    return f"{prefix}_{stamp}_{h}.png"


def _cleanup(dir_: Path, retain: int = DEFAULT_RETENTION) -> int:
    """保留最新 retain 张，超出删除。返回删除数量。"""
    try:
        files = sorted(dir_.glob("*.png"), key=lambda p: p.stat().st_mtime,
                       reverse=True)
        removed = 0
        for f in files[retain:]:
            try:
                f.unlink()
                removed += 1
            except OSError:
                pass
        return removed
    except Exception:
        return 0


def _export_png(fig: go.Figure, target: Path,
                width: int = WIDTH, height: int = HEIGHT,
                scale: int = SCALE) -> int:
    """调 kaleido 导出 PNG，返回字节数（复用常驻 chrome）。"""
    _ensure_engine()
    png = fig.to_image(format="png", width=width, height=height, scale=scale)
    if len(png) > MAX_BYTES:
        raise ValueError(
            f"PNG {len(png)/1024/1024:.1f}MB 超过 QQBot 单图 30MB 上限，"
            "可缩小 width/height/scale 或减少数据点")
    target.write_bytes(png)
    return len(png)


def render(fig: go.Figure, prefix: str, title: str,
           width: int = WIDTH, height: int = HEIGHT,
           scale: int = SCALE) -> dict:
    """**同步**导出（会阻塞当前线程）。异步上下文请用 `render_async()`。

    Returns:
        {
          "format": "png",
          "path": 绝对路径（OpenClaw qqbot-media 白名单内）,
          "qqmedia": "<qqmedia>path</qqmedia>" 标签,
          "bytes": int, "width": int, "height": int,
          "dir": 落盘根目录（首个可写候选）,
          "cleanup": 旧文件清理数,
        }
    """
    out_dir = _ensure_output_dir()
    fname = _filename(prefix, title)
    target = out_dir / fname

    t0 = time.monotonic()
    try:
        bytes_written = _export_png(fig, target, width=width, height=height,
                                    scale=scale)
    except Exception:
        # 导出失败多半意味着 chromium 已经废了 —— 复位，下次重新起
        _reset_engine()
        raise
    cleanup = _cleanup(out_dir)
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    return {
        "format": "png",
        "path": str(target),
        "qqmedia": f"<qqmedia>{target}</qqmedia>",
        "bytes": bytes_written,
        "width": width * scale,
        "height": height * scale,
        "dir": str(out_dir),
        "cleanup": cleanup,
        "elapsed_ms": elapsed_ms,
    }


async def render_async(fig: go.Figure, prefix: str, title: str,
                       width: int = WIDTH, height: int = HEIGHT,
                       scale: int = SCALE,
                       timeout: float = EXPORT_TIMEOUT_SECONDS) -> dict:
    """异步导出：出图放到线程里跑 + 墙钟预算。

    **为什么不能直接在事件循环里调 `render()`**：
    `plotly.to_image()` 是同步阻塞的，还要跟一个外部 chromium 子进程通信
    （冷启动首图 ~17s，常驻后 ~1.2s；常驻服务废掉时退化到 60~380s/张）。
    直接在 async handler 里调用会把整个 MCP Server 的事件循环卡死 —— 期间
    心跳、其他工具调用全部无响应，客户端侧就是"pa-mcp 服务断开 /
    mcp transport closed"，等十几分钟也不恢复。

    这里做两件事：
      1. `run_in_executor` 把阻塞挪出事件循环，服务期间始终可响应；
      2. `wait_for` 加预算，掐住退化路径，并复位引擎让下次能重启 chromium。

    Raises:
        RuntimeError: 超过预算未完成（已复位引擎，重试一次通常即可恢复）。
    """
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(
                None,
                functools.partial(render, fig, prefix, title,
                                  width, height, scale),
            ),
            timeout=timeout,
        )
    except (asyncio.TimeoutError, TimeoutError):
        _reset_engine()
        raise RuntimeError(
            f"出图超过 {timeout:.0f}s 未完成（kaleido/chromium 常驻服务可能已失效），"
            f"已放弃本次渲染并标记引擎待重启。请重试一次。"
        )