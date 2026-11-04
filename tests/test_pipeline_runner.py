# [AI:BEGIN]
# PA_MCP - 数据更新管线独立进程执行器测试
#
# 背景（2026-11-04 事故）：run_daily_update 过去直接 await 在 MCP 请求里，
# 客户端超时 → 请求被取消 → 管线在第 3 阶段（日线）被中断，几天下来 K 线
# 只写进去几十只。现在改为拉起脱离会话的子进程，用状态文件轮询进度。
# [AI:END]

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from pa_mcp.data import pipeline_runner as pr


@pytest.fixture
def db_path():
    tmp = tempfile.mkdtemp(prefix="runner_")
    return str(Path(tmp) / "pa_mcp.duckdb")


class TestStatusFile:
    def test_paths_share_db_stem(self, db_path):
        assert pr.status_path(db_path).name == "pa_mcp.update_status.json"
        assert pr.lock_path(db_path).name == "pa_mcp.update.lock"
        assert pr.log_path(db_path).name == "pa_mcp.update.log"

    def test_roundtrip(self, db_path):
        p = pr.status_path(db_path)
        pr.write_status({"status": "running", "pid": 1, "phases": {}}, p)
        st = pr.read_status(db_path)
        assert st["status"] == "running"
        assert st["phases"] == {}

    def test_missing_returns_empty_dict(self, db_path):
        assert pr.read_status(db_path) == {}

    def test_corrupt_file_returns_empty_dict(self, db_path):
        p = pr.status_path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{not json", encoding="utf-8")
        assert pr.read_status(db_path) == {}

    def test_non_dict_payload_returns_empty_dict(self, db_path):
        p = pr.status_path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([1, 2]), encoding="utf-8")
        assert pr.read_status(db_path) == {}


class TestPidAlive:
    def test_self_is_alive(self):
        assert pr.pid_alive(os.getpid()) is True

    def test_bogus_pids_are_not_alive(self):
        assert pr.pid_alive(0) is False
        assert pr.pid_alive(-1) is False
        # 一个几乎不可能存在的 pid
        assert pr.pid_alive(2 ** 22 + 12345) is False


class TestIsRunning:
    def test_false_when_no_status(self, db_path):
        assert pr.is_running({}) is False

    def test_true_for_live_pid(self, db_path):
        st = {"status": "running", "pid": os.getpid()}
        assert pr.is_running(st) is True

    def test_false_when_finished(self, db_path):
        st = {"status": "ok", "pid": os.getpid()}
        assert pr.is_running(st) is False

    def test_false_when_pid_dead(self, db_path):
        st = {"status": "running", "pid": 2 ** 22 + 12345}
        assert pr.is_running(st) is False


class _FakeProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid


class TestSingleFlight:
    def test_does_not_respawn_when_already_running(self, db_path):
        """已有进程在跑时只回报状态，不重复拉起（否则两个管线抢写锁）。"""
        pr.write_status({
            "status": "running",
            "pid": os.getpid(),          # 本测试进程 = 活着的 pid
            "started_at": "2026-11-04T15:00:00",
            "current_phase": "3_daily_kline",
            "phases": {},
        }, pr.status_path(db_path))

        res = pr.start_update(db_path=db_path)
        assert res["started"] is False
        assert res["already_running"] is True
        assert res["pid"] == os.getpid()
        assert res["current_phase"] == "3_daily_kline"

    def test_spawns_when_idle(self, db_path, monkeypatch):
        calls: list[list[str]] = []

        def fake_popen(argv, **kwargs):
            calls.append(argv)
            assert kwargs.get("cwd")
            return _FakeProc(424242)

        monkeypatch.setattr(pr.subprocess, "Popen", fake_popen)
        res = pr.start_update(db_path=db_path)
        assert res["started"] is True
        assert res["pid"] == 424242
        assert calls and calls[0][:3] == [pr.sys.executable, "-m",
                                          "pa_mcp.data.scheduler"]
        assert "--status-file" in calls[0]
        # 已写出一份 running 状态，供轮询方立刻读到
        st = pr.read_status(db_path)
        assert st["status"] == "running"
        assert st["pid"] == 424242

    def test_force_full_passes_flag(self, db_path, monkeypatch):
        seen: list[list[str]] = []
        monkeypatch.setattr(pr.subprocess, "Popen",
                            lambda argv, **kw: (seen.append(argv),
                                                _FakeProc(1))[1])
        pr.start_update(force_full=True, db_path=db_path)
        assert "--full" in seen[0]

    def test_stale_lock_file_does_not_block_start(self, db_path, monkeypatch):
        """上一个进程崩溃留下的锁文件（pid 已死）不能挡住新的一次启动。"""
        lk = pr.lock_path(db_path)
        lk.parent.mkdir(parents=True, exist_ok=True)
        lk.write_text(str(2 ** 22 + 12345), encoding="utf-8")

        monkeypatch.setattr(pr.subprocess, "Popen",
                            lambda argv, **kw: _FakeProc(777))
        res = pr.start_update(db_path=db_path)
        assert res["started"] is True
        assert res["pid"] == 777

    def test_live_lock_holder_blocks_start(self, db_path):
        """锁文件写着活着的 pid → 认为另一个会话正在拉起，不重复拉起。"""
        lk = pr.lock_path(db_path)
        lk.parent.mkdir(parents=True, exist_ok=True)
        lk.write_text(str(os.getpid()), encoding="utf-8")
        res = pr.start_update(db_path=db_path)
        assert res["started"] is False
        assert res["already_running"] is True


class TestDetachedFlags:
    def test_windows_uses_detached_process(self):
        flags = pr._detached_flags()
        assert flags, "必须有脱离会话的创建标志"
        if os.name == "nt":
            assert flags["creationflags"] & 0x00000008  # DETACHED_PROCESS
            assert flags["creationflags"] & 0x08000000  # CREATE_NO_WINDOW
        else:
            assert flags["start_new_session"] is True
