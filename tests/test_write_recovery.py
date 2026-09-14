# [AI:BEGIN]
# PA_MCP - 写路径锁恢复测试
#
# 背景（真实事故）：用户早上登记持仓，恰逢 UI/调度器占用 DuckDB，
# MCP Server 被降级只读 → 写入被拒，用户只能收盘后补录。
# 本文件验证：只读降级后，写操作能**自动恢复**（锁一释放就写成功），
# 恢复不了时给出可行动的错误（LOCK_CONTENTION），而不是让用户盲等。
# [AI:END]

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import pa_mcp.server as srv
from pa_mcp.data import DuckDBStore

PORTFOLIO_DDL = """
CREATE TABLE portfolio (
    symbol VARCHAR(10), cost DOUBLE, shares INTEGER,
    added_date DATE, created_at TIMESTAMP,
    stop_loss DOUBLE, take_profit DOUBLE, plan_reason VARCHAR(200)
)
"""


def _record() -> pd.DataFrame:
    return pd.DataFrame([{
        "symbol": "600000", "cost": 10.0, "shares": 100,
        "added_date": "2026-09-14", "created_at": "2026-09-14 12:00:00",
        "stop_loss": None, "take_profit": None, "plan_reason": None,
    }])


# DuckDB 同进程内 connect() 共享实例 → 不构成锁冲突，
# 必须用独立子进程持有写锁（与 test_store_lock.py 同一套路）。
_HOLDER_SRC = textwrap.dedent("""
    import duckdb, sys, time
    con = duckdb.connect(sys.argv[1])
    print("LOCKED", flush=True)
    time.sleep(float(sys.argv[2]))
    con.close()
""")


def _spawn_holder(db_path: str, hold_seconds: float):
    """子进程持有写锁 hold_seconds 秒；返回 (proc, 等到锁定成功的信号)。"""
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLDER_SRC, db_path, str(hold_seconds)],
        stdout=subprocess.PIPE, text=True, env=dict(os.environ),
    )
    line = proc.stdout.readline().strip()
    assert line == "LOCKED", f"子进程未能持锁: {line!r}"
    return proc


def _make_db(tmp_path) -> str:
    db_path = str(Path(tmp_path) / "t.duckdb")
    con = duckdb.connect(db_path)
    con.execute(PORTFOLIO_DDL)
    con.close()
    return db_path


def test_insert_df_auto_recovers_from_degraded_read_only(tmp_path):
    """只读降级（粘性标志）+ 文件空闲 → insert_df 应自动恢复写模式并成功。

    真实事故：MCP Server 一旦降级只读，read_only 标志是粘性的——
    锁早就释放了，写操作却一直被拒，用户只能等收盘后补录。
    本测试模拟"降级后锁已释放"的状态，验证写路径能自动恢复。
    """
    db_path = _make_db(tmp_path)
    store = DuckDBStore(db_path)
    store._connect_timeout = 1.0
    store.connect()
    store.read_only = True  # 模拟降级粘性（真实事故中置位后不会自己恢复）

    store.insert_df("portfolio", _record(), mode="insert")  # 应自动恢复

    assert store.read_only is False, "恢复后不应再是只读"
    rows = store.query_df("SELECT symbol, shares FROM portfolio", [])
    assert list(rows["symbol"]) == ["600000"]
    store.close()


def test_insert_df_when_lock_held_from_start_gives_actionable_error(tmp_path):
    """锁从头被占（Windows 下只读也打不开）→ 必须抛可行动的错误，不崩溃不静默。"""
    db_path = _make_db(tmp_path)
    proc = _spawn_holder(db_path, hold_seconds=30.0)
    try:
        store = DuckDBStore(db_path)
        store._connect_timeout = 0.5
        with pytest.raises(RuntimeError) as ei:
            store.insert_df("portfolio", _record(), mode="insert")
        msg = str(ei.value)
        # 无论错误来自 connect 排队耗尽还是写前置检查，都必须可行动
        assert ("占用" in msg or "只读降级" in msg) and \
               ("关闭占用进程" in msg or "稍等重试" in msg or "重试" in msg)
    finally:
        proc.kill()
        proc.wait(timeout=30)


def test_ensure_writable_returns_true_when_unlocked(tmp_path):
    """无竞争：写前置检查零成本通过。"""
    store = DuckDBStore(str(Path(tmp_path) / "free.duckdb"))
    store._connect_timeout = 1.0
    store.connect()
    assert store.ensure_writable(1.0) is True
    store.close()


# ---- server 层：交互式写工具的 LOCK_CONTENTION 返回 ----

class _ContendedStore:
    """模拟"恢复失败"的 store：ensure_writable 永远抢不到锁。"""

    def ensure_writable(self, wait_seconds: float = 0.0) -> bool:
        return False


class _OkStore:
    def ensure_writable(self, wait_seconds: float = 0.0) -> bool:
        return True


@pytest.mark.asyncio
async def test_portfolio_add_lock_contention_response(monkeypatch):
    """占锁超时 → 返回 LOCK_CONTENTION + 可行动文案，而不是抛异常。"""
    old = srv._store
    srv._store = _ContendedStore()
    try:
        r = await srv.portfolio_add("000001", cost=10.0, shares=100)
    finally:
        srv._store = old
    assert r["success"] is False
    assert r["error_type"] == "LOCK_CONTENTION"
    assert "写锁" in r["error"] and "重试" in r["error"]


@pytest.mark.asyncio
async def test_portfolio_remove_lock_contention_response(monkeypatch):
    old = srv._store
    srv._store = _ContendedStore()
    try:
        r = await srv.portfolio_remove("000001")
    finally:
        srv._store = old
    assert r["success"] is False
    assert r["error_type"] == "LOCK_CONTENTION"


@pytest.mark.asyncio
async def test_watchlist_add_lock_contention_response(monkeypatch):
    old = srv._store
    srv._store = _ContendedStore()
    try:
        r = await srv.watchlist_add("000001")
    finally:
        srv._store = old
    assert r["success"] is False
    assert r["error_type"] == "LOCK_CONTENTION"


@pytest.mark.asyncio
async def test_helper_returns_none_when_writable(monkeypatch):
    old = srv._store
    srv._store = _OkStore()
    try:
        assert await srv._ensure_store_writable(timeout=1.0) is None
    finally:
        srv._store = old


@pytest.mark.asyncio
async def test_helper_handles_missing_store(monkeypatch):
    old = srv._store
    srv._store = None
    try:
        err = await srv._ensure_store_writable(timeout=1.0)
        assert err and "未初始化" in err
    finally:
        srv._store = old
