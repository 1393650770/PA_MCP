# [AI:BEGIN]
# PA_MCP - DuckDBStore 并发/线程安全回归测试
#
# 背景（2026-11-04 事故）：
#   A. `execute()` 把 duckdb 连接对象直接返回，调用方在**锁外**才 `.df()` /
#      `.fetchone()`。DuckDB 连接非线程安全且结果集复用 —— 并发时会读到
#      另一个线程的结果（查 A 返回 B）。
#   B. `table_exists/row_count/get_latest_date` 同样在锁外使用连接。
#   C. MCP Server 进程长期握着连接 → DuckDB 单文件排他锁被占死，调度器
#      （另一个进程）拿不到写锁 → "K 线时常更新不了"。
# [AI:END]

from __future__ import annotations

import os
import tempfile
import threading
import time

import pandas as pd
import pytest

from pa_mcp.data.store import DuckDBStore, QueryResult, WriteUnavailable


@pytest.fixture
def store():
    tmp = tempfile.mkdtemp(prefix="storecc_")
    st = DuckDBStore(os.path.join(tmp, "t.duckdb"), read_only=False)
    st.connect()
    yield st
    st.close()


class TestQueryResultMaterialized:
    """结果必须在持锁期间物化，锁外只能读副本。"""

    def test_execute_returns_materialized_snapshot(self, store):
        first = store.execute("SELECT 1 AS v")
        assert isinstance(first, QueryResult)
        # 在同一连接上再跑一条完全不同的语句
        store.execute("SELECT 999 AS v")
        # 旧结果仍然是自己的（不复用连接上的结果集）
        assert first.fetchone() == (1,)

    def test_fetchall_and_df_agree(self, store):
        r = store.execute("SELECT * FROM (VALUES (1,'a'),(2,'b')) t(i,s)")
        assert r.fetchall() == [(1, "a"), (2, "b")]
        assert r.df()["i"].tolist() == [1, 2]
        assert r.columns == ["i", "s"]

    def test_ddl_returns_empty_result(self, store):
        r = store.execute("CREATE TABLE IF NOT EXISTS probe_ddl (a INTEGER)")
        assert len(r) == 0
        assert store.table_exists("probe_ddl")

    def test_insert_returns_rowcount(self, store):
        r = store.execute(
            "INSERT INTO kline_daily (symbol, date, close) "
            "VALUES ('000001', DATE '2026-11-04', 10.0)")
        assert r.fetchone() == (1,)


class TestConcurrentAccess:
    """并发取数不得串台（锁外取数会把结果弄乱）。"""

    def test_no_cross_talk_between_threads(self, store):
        errors: list[tuple[int, object]] = []

        def worker(i: int) -> None:
            for _ in range(30):
                got = store.query_df(f"SELECT {i} AS v").iloc[0, 0]
                if int(got) != i:
                    errors.append((i, got))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        assert not errors, f"并发查询串台: {errors[:5]}"

    def test_concurrent_insert_and_query(self, store):
        """边写边读不得抛异常（同一实例的写读必须串行化）。"""
        stop = threading.Event()
        errs: list[str] = []

        def reader() -> None:
            while not stop.is_set():
                try:
                    store.row_count("kline_daily")
                except Exception as e:  # noqa: BLE001
                    errs.append(f"read: {e}")
                    return

        def writer() -> None:
            try:
                for i in range(20):
                    df = pd.DataFrame([{
                        "symbol": f"9{i:05d}", "date": pd.Timestamp("2026-11-04"),
                        "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                        "volume": 1.0, "amount": 1.0,
                    }])
                    store.insert_df("kline_daily", df, mode="append")
            except Exception as e:  # noqa: BLE001
                errs.append(f"write: {e}")
            finally:
                stop.set()

        r = threading.Thread(target=reader)
        w = threading.Thread(target=writer)
        r.start(); w.start()
        r.join(timeout=120); w.join(timeout=120)
        assert not errs, errs


class TestIdleRelease:
    """空闲释放：让出 DuckDB 排他锁给其他进程。"""

    def test_release_if_idle_closes_connection(self, store):
        store._idle_release_seconds = 0.05
        time.sleep(0.1)
        assert store.release_if_idle() is True
        assert store._conn is None
        # 下一次操作自动重开
        assert store.row_count("kline_daily") == 0

    def test_not_released_when_used_recently(self, store):
        store._idle_release_seconds = 60.0
        store.query_df("SELECT 1")
        assert store.release_if_idle() is False
        assert store._conn is not None

    def test_zero_disables_release(self, store):
        store._idle_release_seconds = 0
        store.query_df("SELECT 1")
        assert store.release_if_idle() is False
        assert store._conn is not None


class TestWriteUnavailable:
    def test_is_runtime_error_subclass(self):
        """兼容既有 except RuntimeError 的调用方。"""
        assert issubclass(WriteUnavailable, RuntimeError)

    def test_read_only_store_raises_write_unavailable(self):
        tmp = tempfile.mkdtemp(prefix="storewo_")
        path = os.path.join(tmp, "ro.duckdb")
        seed = DuckDBStore(path)
        seed.connect()
        seed.query_df("SELECT 1")
        seed.close()

        ro = DuckDBStore(path, read_only=True)
        ro.connect()
        df = pd.DataFrame([{"symbol": "000001", "date": "2026-11-04"}])
        with pytest.raises(WriteUnavailable):
            ro.insert_df("kline_daily", df)
        ro.close()
