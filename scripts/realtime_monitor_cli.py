#!/usr/bin/env python
# [AI:BEGIN]
# PA_MCP - 实时监控 CLI（供 openclaw cron --command 调用）
#
# 设计目标：**无触发就完全静默**（不打扰、不起 LLM），有触发才输出一段
# 可直接投递的文本。退出码始终 0，避免"无触发"被 cron 当成失败告警。
#
# 用法：
#   python scripts/realtime_monitor_cli.py          # 有触发打印文本
#   python scripts/realtime_monitor_cli.py --json   # 打印结构化结果（调试）
#   python scripts/realtime_monitor_cli.py --send   # 直接调 openclaw 发消息
# [AI:END]

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _format(result: dict) -> str:
    rows = result.get("triggered") or []
    if not rows:
        return ""
    # 注意：Windows 下 cron 用 GBK 控制台，emoji（如 ⚡）会直接
    # UnicodeEncodeError 让命令退出 1。这里只用中文 + ASCII 标点。
    lines = ["【实时监控触发】"]
    for r in rows:
        pct = r.get("change_pct")
        pct_text = f"{float(pct):+.2f}%" if pct is not None else "-"
        lines.append(
            f"- {r.get('name') or r.get('symbol')}({r.get('symbol')}) "
            f"{r.get('price')} {pct_text} - {r.get('reason')}")
    if result.get("missing"):
        lines.append(f"(未取到行情: {', '.join(map(str, result['missing']))})")
    lines.append(f"数据源 {result.get('source') or '-'} | {result.get('as_of', '')}")
    return "\n".join(lines)


async def _run() -> dict:
    from pa_mcp.data import realtime_monitor as mon
    from pa_mcp.data.sources.realtime_adapter import (
        RealtimeQuoteAdapter, market_session)

    items = mon.load().get("items") or {}
    if not items:
        return {"checked": 0, "triggered": [], "has_alert": False,
                "note": "监控列表为空"}

    # 只检查"该市场正在交易"的标的：否则盘后/周末会拿收盘价反复触发
    # （例如 A 股收盘涨 3%，之后每 2 分钟报一次）。
    cn_trading = True
    try:
        from datetime import date
        from pa_mcp.backtest.calendar import get_calendar
        cn_trading = get_calendar().is_trading_day(date.today())
    except Exception:  # noqa: BLE001 - 日历不可用时按交易日处理
        cn_trading = True

    def _active(item: dict) -> bool:
        market = str(item.get("market"))
        if market_session(market) == "closed":
            return False
        # A 股节假日：日历能判断；美股节假日没有本地日历，交给行情是否变化
        return not (market == "cn" and not cn_trading)

    active = {k: v for k, v in items.items() if _active(v)}
    if not active:
        return {"checked": 0, "triggered": [], "has_alert": False,
                "note": "非交易时段/非交易日，跳过"}

    queries = [str(it.get("raw") or it.get("symbol")) for it in active.values()]
    res = await RealtimeQuoteAdapter().get_quotes(queries)
    out = mon.check(res["quotes"], missing=res["missing"])
    # 非交易时段主动跳过的标的，不该算"取不到行情"
    skipped = set(items) - set(active)
    out["missing"] = [m for m in out.get("missing", []) if m not in skipped]
    out["skipped_closed"] = len(skipped)
    out["source"] = res.get("source")
    return out


def _send_via_openclaw(text: str) -> bool:
    channel = os.environ.get("PA_MCP_ALERT_CHANNEL", "qqbot")
    target = os.environ.get("PA_MCP_ALERT_TARGET", "")
    if not target:
        return False
    exe = os.environ.get("OPENCLAW_BIN", "openclaw")
    try:
        proc = subprocess.run(
            [exe, "message", "send", "--channel", channel,
             "--target", target, "--message", text],
            capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace",
        )
        if proc.returncode != 0:
            print(f"[send failed] {proc.stderr[-300:]}", file=sys.stderr)
            return False
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[send error] {e}", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        result = asyncio.run(_run())
    except Exception as e:  # noqa: BLE001 - 网络故障不该让 cron 失败
        print(f"[realtime-monitor] error: {type(e).__name__}: {e}",
              file=sys.stderr)
        return 0

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return 0

    text = _format(result)
    if not text:
        return 0                      # 无触发：静默
    if args.send and not args.dry_run:
        if _send_via_openclaw(text):
            return 0
        print("[realtime-monitor] --send 失败，回退到 stdout", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
