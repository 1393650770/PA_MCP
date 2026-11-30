"""财务生命周期预测 CLI：资产 + 负债 + 重大财务行为统一建模。

用法：
    ./venv/Scripts/python.exe scripts/lifecycle_forecast.py
    ./venv/Scripts/python.exe scripts/lifecycle_forecast.py --years 20 --target 10000000 \
        --events '[{"kind":"salary","amount":35000,"label":"工资"},
                   {"kind":"living_expense","amount":18000,"inflation":0.02}]'

输出净资产分布、目标概率、财务自由时间与事件边际影响。不连接下单/银行通道。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pa_mcp.risklab import (  # noqa: E402
    FinancialEvent,
    LifeCycleConfig,
    LifeCycleSimulator,
    build_lifecycle_dashboard,
    load_multiasset_panel,
)

DEFAULT_EVENTS = [
    {"kind": "salary", "amount": 40000, "label": "工资收入"},
    {"kind": "living_expense", "amount": 15000, "inflation": 0.02, "label": "生活支出"},
    {"kind": "bonus", "amount": 100000, "months": [12], "label": "年终奖"},
    {"kind": "dca", "amount": 5000, "label": "每月定投"},
    {"kind": "dividend", "rate": 0.02, "label": "分红再投"},
    {"kind": "lump_sum_expense", "amount": 300000, "date": "2029-06-01", "label": "购房首付"},
    {"kind": "mortgage", "amount": 800000, "rate": 0.032, "term_months": 240,
     "start_date": "2029-07-01", "label": "房贷"},
    {"kind": "lump_sum_expense", "amount": 200000, "date": "2035-09-01", "label": "教育支出"},
    {"kind": "retire", "date": "2041-12-01", "label": "退休"},
    {"kind": "withdrawal_plan", "amount": 20000, "start_date": "2042-01-01", "label": "退休提取"},
    {"kind": "tax", "rate": 0.10, "label": "所得税"},
]


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _to_events(raw: list[dict]) -> list[FinancialEvent]:
    out = []
    for d in raw:
        out.append(FinancialEvent(
            kind=str(d["kind"]),
            amount=float(d.get("amount", 0.0)),
            date=d.get("date"),
            every_months=int(d.get("every_months", 1)),
            start_date=d.get("start_date"),
            end_date=d.get("end_date"),
            rate=float(d.get("rate", 0.0)),
            term_months=int(d.get("term_months", 0)),
            inflation=float(d.get("inflation", 0.0)),
            months=tuple(int(x) for x in d.get("months", ())),
            label=str(d.get("label", "")),
        ))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="财务生命周期预测")
    ap.add_argument("--stocks", default="601728,002415,510300,518880")
    ap.add_argument("--funds", default="110022")
    ap.add_argument("--weights", default='{"601728":0.25,"002415":0.25,"510300":0.25,"OF110022":0.25}')
    ap.add_argument("--events", help="财务行为 JSON 数组；不传则用内置示例")
    ap.add_argument("--years", type=int, default=20)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--initial-assets", type=float, default=200_000)
    ap.add_argument("--initial-cash", type=float, default=50_000)
    ap.add_argument("--initial-debt", type=float, default=0)
    ap.add_argument("--target", type=float, default=1_000_000)
    ap.add_argument("--output", default=str(PROJECT_ROOT / "data/risklab/lifecycle_forecast.html"))
    ap.add_argument("--json-output", default=str(PROJECT_ROOT / "data/risklab/lifecycle_forecast.json"))
    args = ap.parse_args()

    raw = json.loads(args.events) if args.events else DEFAULT_EVENTS
    events = _to_events(raw)
    weights = json.loads(args.weights)

    returns, infos = load_multiasset_panel(
        stock_symbols=args.stocks, fund_codes=args.funds, lookback=500
    )
    print(f"[data] as_of={returns.index[-1]} rows={len(returns)}")

    cfg = LifeCycleConfig(
        initial_assets=args.initial_assets,
        initial_cash=args.initial_cash,
        initial_debt=args.initial_debt,
        years=args.years,
        n_sim=args.sims,
        target_net_worth=args.target,
    )
    sim = LifeCycleSimulator(returns, infos, weights, cfg)
    baseline = sim.run([], name="基准（无财务行为）")
    full, impacts = sim.attribute(events, name="完整情景")
    m = full.metrics
    print(f"[result] initial={m['initial_net_worth']:,.0f} final_p50={m['final_p50']:,.0f} "
          f"P(target)={m['prob_target']:.1%} ruined={m['prob_ruined']:.1%} "
          f"FI={m['fi_prob']:.1%}")

    html = build_lifecycle_dashboard({
        "diagnostics": {"as_of": returns.index[-1]},
        "results": {"baseline": baseline, "full": full},
        "primary": full,
        "baseline": baseline,
        "impacts": impacts,
    })
    out_html = Path(args.output)
    out_json = Path(args.json_output)
    for p in (out_html, out_json):
        p.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")

    payload = {
        "as_of": returns.index[-1],
        "config": cfg.to_dict(),
        "events": [e.describe() for e in events],
        "baseline": baseline.to_dict(),
        "full": full.to_dict(),
        "impacts": _json_safe(impacts),
        "html": str(out_html),
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[output] html={out_html}")
    print(f"[output] json={out_json}")
    print("[note] 示例财务行为仅为演示；未连接下单或银行通道")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
