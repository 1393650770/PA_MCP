# [AI:BEGIN]
# PA_MCP - 出图必须异步化 + 引擎可复位
#
# 事故：`plotly.to_image()` 是同步阻塞的，还要跟一个外部 chromium 子进程通信
# （冷启动首图 ~17s，常驻后 ~1.2s）。它直接跑在 MCP Server 的 async handler 里
# → 整个事件循环卡死 → 心跳和其他工具调用全部无响应 → 客户端侧就是
# "pa-mcp 服务断开 / mcp transport closed，等十分钟也不恢复"。
#
# 更糟的是 `_ensure_engine()` 在启动失败时也把 `_ENGINE_READY` 置成 True，
# **永不重试** —— 一旦常驻 chromium 废掉，之后每张图都退化成"逐次启停
# chromium"（实测 60~380s/张），两张图就能拖 10 分钟以上。
# [AI:END]

from __future__ import annotations

import asyncio
import time

import pytest

from pa_mcp.charts import render as R


def _patch_paths(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(R, "_ensure_output_dir", lambda: tmp_path)
    monkeypatch.setattr(R, "_cleanup", lambda *a, **k: 0)


def _fast_export(monkeypatch, payload: bytes = b"PNG") -> None:
    def _export(fig, target, width, height, scale):
        target.write_bytes(payload)
        return len(payload)

    monkeypatch.setattr(R, "_export_png", _export)


@pytest.mark.asyncio
async def test_render_async_returns_same_payload_as_sync(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, tmp_path)
    _fast_export(monkeypatch)
    out = await R.render_async(object(), "p", "标题", width=10, height=20, scale=1)
    assert out["bytes"] == 3
    assert out["width"] == 10 and out["height"] == 20
    assert out["qqmedia"].startswith("<qqmedia>")
    assert out["qqmedia"].endswith("</qqmedia>")


@pytest.mark.asyncio
async def test_render_async_does_not_block_event_loop(monkeypatch, tmp_path):
    """出图阻塞期间事件循环必须仍能跑其他协程 —— 否则 MCP Server 假死。"""
    _patch_paths(monkeypatch, tmp_path)

    def _slow(fig, target, width, height, scale):
        time.sleep(1.2)
        target.write_bytes(b"PNG")
        return 3

    monkeypatch.setattr(R, "_export_png", _slow)

    ticks = 0

    async def _ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    task = asyncio.create_task(_ticker())
    try:
        out = await R.render_async(object(), "p", "t", timeout=30)
    finally:
        task.cancel()

    assert out["bytes"] == 3
    # 1.2s / 0.05s ≈ 24 次；被阻塞的话会是 0~1 次
    assert ticks >= 10, f"事件循环被出图阻塞了（1.2s 内只 tick 了 {ticks} 次）"


@pytest.mark.asyncio
async def test_render_async_timeout_resets_engine(monkeypatch, tmp_path):
    """超时必须复位引擎 —— 否则之后每张图都走 60~380s 的退化路径。"""
    _patch_paths(monkeypatch, tmp_path)

    def _hang(fig, target, width, height, scale):
        time.sleep(10)
        return 1

    monkeypatch.setattr(R, "_export_png", _hang)
    R._ENGINE_READY = True

    with pytest.raises(RuntimeError) as ei:
        await R.render_async(object(), "p", "t", timeout=0.5)

    assert "出图超过" in str(ei.value)
    assert R._ENGINE_READY is False, "超时后必须标记引擎待重启，否则永不恢复"


def test_render_resets_engine_when_export_fails(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, tmp_path)

    def _boom(fig, target, width, height, scale):
        raise RuntimeError("chromium dead")

    monkeypatch.setattr(R, "_export_png", _boom)
    R._ENGINE_READY = True

    with pytest.raises(RuntimeError):
        R.render(object(), "p", "t")

    assert R._ENGINE_READY is False


def test_reset_engine_is_idempotent():
    R._ENGINE_READY = True
    R._reset_engine()
    R._reset_engine()
    assert R._ENGINE_READY is False


def test_export_timeout_budget_is_sane():
    """预算要能覆盖冷启动首图（~17s），又必须远小于退化路径（60~380s）。"""
    assert 20 <= R.EXPORT_TIMEOUT_SECONDS <= 120
