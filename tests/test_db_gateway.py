# [AI:BEGIN]
# PA_MCP - DuckDB 单进程网关回归测试
#
# 核心命题（2026-11-04 实测）：direct 模式下，写进程持锁时另一个进程连
# read_only 都打不开（0.25s 快速失败）。网关模式把文件锁收敛到唯一进程，
# 读写请求在网关内部按毫秒级排队 —— 两个独立进程同时读写必须 0 失败。
# [AI:END]

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pandas as pd
import pytest

from pa_mcp.data import db_gateway as gw

SRC = str(Path(__file__).resolve().parent.parent / "src")


def _write_cfg(tmp: Path, db: str, mode: str = "gateway") -> Path:
    cfg = tmp / "cfg.yaml"
    cfg.write_text(
        "database:\n"
        f"  path: '{db}'\n"
        "  read_only: false\n"
        f"  mode: {mode}\n"
        "  connect_timeout_seconds: 0.5\n"
        "  idle_release_seconds: 0.5\n"
        "  gateway_startup_timeout_seconds: 20.0\n"
        "  gateway_idle_shutdown_seconds: 30.0\n",
        encoding="utf-8")
    return cfg


@pytest.fixture
def gateway_env(tmp_path, monkeypatch):
    """让 get_settings() 指向临时库 + gateway 模式（主进程与子进程都生效）。"""
    db = str(tmp_path / "t.duckdb")
    cfg = _write_cfg(tmp_path, db)
    monkeypatch.setenv("PA_MCP_CONFIG", str(cfg))
    from pa_mcp import config as config_mod
    monkeypatch.setattr(config_mod, "_settings", None)
    yield db
    # 测试结束关掉网关，避免留下常驻进程
    try:
        client = gw.GatewayClient(db)
        ep = client._read_endpoint()
        if ep:
            try:
                client.call("shutdown")
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass


class TestGatewayActivation:
    def test_only_configured_db_uses_gateway(self, gateway_env):
        assert gw.should_use_gateway(gateway_env) is True
        assert gw.should_use_gateway(str(Path(tempfile.gettempdir()) /
                                         "definitely_other.duckdb")) is False

    def test_direct_mode_disables_gateway(self, tmp_path, monkeypatch):
        db = str(tmp_path / "t.duckdb")
        cfg = _write_cfg(tmp_path, db, mode="direct")
        monkeypatch.setenv("PA_MCP_CONFIG", str(cfg))
        from pa_mcp import config as config_mod
        monkeypatch.setattr(config_mod, "_settings", None)
        assert gw.should_use_gateway(db) is False

    def test_gateway_child_never_uses_gateway(self, gateway_env, monkeypatch):
        """网关进程自己创建 store 时必须直连，否则递归启动。"""
        monkeypatch.setenv(gw.CHILD_ENV_FLAG, "1")
        assert gw.should_use_gateway(gateway_env) is False


class TestFacadeTransparency:
    def test_facade_keeps_public_api(self, gateway_env):
        from pa_mcp.data.store import DuckDBStore, QueryResult

        st = DuckDBStore(gateway_env)
        assert st._gateway is not None
        assert st.connect() is st, "connect() 应可用且不需要返回 duckdb 连接"

        df = pd.DataFrame([{
            "symbol": "000001", "date": pd.Timestamp("2026-11-04"),
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
            "volume": 1.0, "amount": 1.0,
        }])
        st.insert_df("kline_daily", df)
        assert st.table_exists("kline_daily") is True
        assert st.row_count("kline_daily") == 1
        assert str(st.get_latest_date("kline_daily")) == "2026-11-04"
        assert st.is_writable() is True
        assert st.ensure_writable(1.0) is True
        assert "symbol" in st._get_table_columns("kline_daily")

        r = st.execute("SELECT symbol, close FROM kline_daily")
        assert isinstance(r, QueryResult)
        assert r.fetchone()[0] == "000001"
        assert st.query_df("SELECT close FROM kline_daily")["close"].tolist() == [1.0]

        # 客户端 close() 绝不能关掉共享网关
        st.close()
        assert st.row_count("kline_daily") == 1
        # 另一个 store 实例（模拟另一个进程里的会话）读同一个库
        assert DuckDBStore(gateway_env).row_count("kline_daily") == 1

    def test_dataframe_types_survive_round_trip(self, gateway_env):
        """pickle 传输必须保真：日期、浮点、NaN 不能退化成字符串。"""
        from pa_mcp.data.store import DuckDBStore

        st = DuckDBStore(gateway_env)
        df = pd.DataFrame({
            "d": pd.to_datetime(["2026-11-04", "2026-11-05"]),
            "v": [1.5, float("nan")],
            "s": ["甲", None],
        })
        st.execute("CREATE TABLE IF NOT EXISTS type_probe (d DATE, v DOUBLE, s VARCHAR)")
        out = st.query_df("SELECT d, v, s FROM type_probe")
        assert list(out.columns) == ["d", "v", "s"]
        got = st.execute("SELECT CAST(DATE '2026-11-04' AS DATE) AS d, "
                         "CAST(NULL AS DOUBLE) AS v").df()
        assert str(got["d"].dtype).startswith("datetime64")
        assert pd.isna(got["v"].iloc[0])

    def test_write_unavailable_is_restored_by_type(self, gateway_env, monkeypatch):
        """远端异常类型必须还原，否则调度器会把写锁冲突误判成源故障。"""
        from pa_mcp.data.store import DuckDBStore, WriteUnavailable

        st = DuckDBStore(gateway_env)
        monkeypatch.setattr(
            st._gateway, "call",
            lambda op, **args: (_ for _ in ()).throw(
                gw.GatewayCallError("只读降级", "WriteUnavailable")))
        with pytest.raises(WriteUnavailable):
            st.insert_df("kline_daily", pd.DataFrame([{"symbol": "x"}]))


class TestProtocolSecurity:
    def test_bad_token_connection_is_closed_without_response(self, gateway_env):
        """未授权连接不得触发 pickle 反序列化 / 不得拿到响应。"""
        from pa_mcp.data.store import DuckDBStore
        DuckDBStore(gateway_env).row_count("kline_daily")  # 拉起网关
        ep = gw.GatewayClient(gateway_env)._read_endpoint()
        assert ep
        s = socket.create_connection(("127.0.0.1", int(ep["port"])), timeout=5)
        try:
            wrong = "0" * gw.TOKEN_BYTES
            payload = gw.pickle.dumps({"op": "ping", "args": {}})
            s.sendall(gw.REQ_HEADER.pack(gw.MAGIC, wrong.encode(), len(payload))
                      + payload)
            s.settimeout(3)
            assert s.recv(16) == b"", "错误 token 应直接断开且不得回包"
        finally:
            s.close()

    def test_endpoint_contains_live_pid_and_port(self, gateway_env):
        from pa_mcp.data.store import DuckDBStore
        DuckDBStore(gateway_env).row_count("kline_daily")
        ep_file, _, _ = gw.gateway_paths(gateway_env)
        data = json.loads(ep_file.read_text(encoding="utf-8"))
        assert data["token"] and data["port"] > 0
        from pa_mcp.data.pipeline_runner import pid_alive
        assert pid_alive(int(data["pid"])) is True


class TestAutoRestart:
    def test_gateway_restarts_after_shutdown(self, gateway_env):
        """网关挂掉必须自愈，否则所有工具一起失效（比原来更糟）。"""
        from pa_mcp.data.store import DuckDBStore

        st = DuckDBStore(gateway_env)
        st.execute("CREATE TABLE IF NOT EXISTS restart_probe (a INTEGER)")
        st.execute("INSERT INTO restart_probe VALUES (7)")
        ep_file, _, _ = gw.gateway_paths(gateway_env)
        old_pid = json.loads(ep_file.read_text(encoding="utf-8"))["pid"]

        st._gateway.call("shutdown")
        time.sleep(1.0)  # 等旧进程清理端点文件

        st2 = DuckDBStore(gateway_env)
        assert st2.query_df("SELECT a FROM restart_probe")["a"].tolist() == [7]
        new_pid = json.loads(ep_file.read_text(encoding="utf-8"))["pid"]
        assert new_pid != old_pid


# ---- 核心回归：两个独立进程持续读 + 持续写 ----

_CONCURRENT_WORKER = textwrap.dedent(
    """
    import json, sys, time
    sys.path.insert(0, {src!r})
    import pandas as pd
    from pa_mcp.data.store import DuckDBStore

    role, db, dur = sys.argv[1], sys.argv[2], float(sys.argv[3])
    st = DuckDBStore(db)
    ok = fail = 0
    last_err = ""
    end = time.time() + dur
    i = 0
    while time.time() < end:
        try:
            if role == "writer":
                st.insert_df("kline_daily", pd.DataFrame([{{
                    "symbol": f"W{{i:05d}}", "date": pd.Timestamp("2026-11-04"),
                    "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                    "volume": 1.0, "amount": 1.0,
                }}]))
            else:
                st.query_df("SELECT COUNT(*) AS c FROM kline_daily")
            ok += 1
        except Exception as e:
            fail += 1
            last_err = str(e)[:110]
        i += 1
        time.sleep(0.01)
    print("RESULT " + json.dumps({{"role": role, "ok": ok, "fail": fail,
                                   "err": last_err}}))
    """
)


def _run_two_processes(tmp_path, db, mode: str, duration: float = 2.5):
    cfg = _write_cfg(tmp_path, db, mode=mode)
    env = dict(os.environ)
    env["PA_MCP_CONFIG"] = str(cfg)
    script = tmp_path / f"worker_{mode}.py"
    script.write_text(_CONCURRENT_WORKER.format(src=SRC), encoding="utf-8")
    procs = [
        subprocess.Popen([sys.executable, str(script), role, db, str(duration)],
                         env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
        for role in ("writer", "reader")
    ]
    results = []
    for p in procs:
        out = p.communicate(timeout=240)[0]
        line = next((l for l in out.splitlines()
                     if l.startswith("RESULT ")), None)
        results.append(json.loads(line[7:]) if line
                       else {"role": "?", "ok": 0, "fail": -1,
                             "err": out[-300:]})
    return results


def test_gateway_allows_concurrent_read_and_write(tmp_path):
    """根治验收：写进程持续占用库时，另一个进程仍须能读，0 次锁错误。"""
    db = str(tmp_path / "gw.duckdb")
    results = _run_two_processes(tmp_path, db, "gateway")
    for r in results:
        assert r["ok"] > 0, r
        assert r["fail"] == 0, r
    # 收尾：关掉这个测试拉起的网关（端点在 db 旁）
    try:
        gw.GatewayClient(db).call("shutdown")
    except Exception:  # noqa: BLE001
        pass


def test_direct_mode_reproduces_lock_contention(tmp_path):
    """对照：直连模式下同样的并发必然出现"被占用"（证明上面那条不是空测）。"""
    db = str(tmp_path / "direct.duckdb")
    results = _run_two_processes(tmp_path, db, "direct", duration=2.0)
    assert sum(r["fail"] for r in results) > 0, (
        "direct 模式应当出现排他锁冲突；如果两个进程没撞上说明测试没真正并发")
