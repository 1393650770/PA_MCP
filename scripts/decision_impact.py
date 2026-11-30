"""重大财务决策影响 CLI：历史反事实 + 未来 5 年情景分布。

用法：
    ./venv/Scripts/python.exe scripts/decision_impact.py
    ./venv/Scripts/python.exe scripts/decision_impact.py --decisions '[{"date":"2025-07-01","kind":"capital_injection","value":200000,"label":"追加本金"}]'

本脚本不连接任何下单通道。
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
    CompoundConfig,
    DecisionSimulator,
    FinancialDecision,
    build_decision_dashboard,
    load_returns,
)

DEFAULT_DECISIONS = [
    {"date": "2025-07-01", "kind": "capital_injection", "value": 100_000, "label": "追加本金"},
    {"date": "2025-10-15", "kind": "max_weight", "value": 0.15, "label": "单票上限降至15%"},
    {"date": "2026-01-06", "kind": "capital_withdrawal", "value": 30_000, "label": "购房首付抽资"},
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
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _to_decisions(raw: list[dict]) -> list[FinancialDecision]:
    out = []
    for d in raw:
        out.append(FinancialDecision(
            date=str(d["date"]),
            kind=str(d["kind"]),
            value=d["value"],
            label=str(d.get("label", "")),
        ))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="重大财务决策影响评估")
    ap.add_argument("--symbols", default="600519,000001,510300,518880,512800,515180")
    ap.add_argument("--decisions", help="决策 JSON 数组；不传则用内置示例")
    ap.add_argument("--rule", default="risk_parity",
                    choices=["fixed", "fractional_kelly", "risk_parity", "target_vol"])
    ap.add_argument("--lookback", type=int, default=250)
    ap.add_argument("--rebalance", type=int, default=21)
    ap.add_argument("--years", type=int, default=5, help="未来模拟年数")
    ap.add_argument("--sims", type=int, default=1500, help="未来模拟路径数")
    ap.add_argument("--target", type=float, default=300_000.0, help="目标终值，0=不设")
    ap.add_argument("--block", type=int, default=1, help="block bootstrap 天数；1=普通 bootstrap")
    ap.add_argument("--output", default=str(PROJECT_ROOT / "data/risklab/decision_impact_report.html"))
    ap.add_argument("--json-output", default=str(PROJECT_ROOT / "data/risklab/decision_impact_report.json"))
    args = ap.parse_args()

    raw = json.loads(args.decisions) if args.decisions else DEFAULT_DECISIONS
    decisions = _to_decisions(raw)

    panel = load_returns(args.symbols, lookback=max(args.lookback * 4, 900))
    print(f"[data] as_of={panel.as_of} rows={panel.n_obs} symbols={len(panel.symbols)}")

    cfg = CompoundConfig(
        rule=args.rule, lookback=args.lookback, rebalance_every=args.rebalance
    )
    sim = DecisionSimulator(panel, cfg)
    impact = sim.historical(decisions)
    print(f"[history] base={impact.baseline.metrics['final_value']:,.0f} "
          f"decision={impact.decision.metrics['final_value']:,.0f} "
          f"delta={impact.delta_final:+,.0f}")

    target = float(args.target) if args.target > 0 else None
    future = sim.forward(
        decisions, years=args.years, n_sim=args.sims, target_value=target, block=args.block
    )
    print(f"[future] base p50={future['baseline']['terminal_p50']:,.0f} "
          f"decision p50={future['decision']['terminal_p50']:,.0f} "
          f"delta={future['delta_terminal_p50']:+,.0f}")
    if target:
        print(f"[future] P(target) {future['baseline']['prob_target']:.1%} -> "
              f"{future['decision']['prob_target']:.1%}")

    html = build_decision_dashboard({"impact": impact, "future": future})
    out_html = Path(args.output)
    out_json = Path(args.json_output)
    for p in (out_html, out_json):
        p.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")

    payload = {
        "as_of": panel.as_of,
        "decisions": [d.describe() for d in decisions],
        "history": _json_safe(impact.to_dict()),
        "future": _json_safe(future),
        "html": str(out_html),
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[output] html={out_html}")
    print(f"[output] json={out_json}")
    print("[note] 离线情景评估，未连接任何下单通道")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
