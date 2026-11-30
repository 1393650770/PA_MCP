"""财务生命周期预测可视化。"""

from __future__ import annotations

import html
from typing import Mapping

import numpy as np
import plotly.graph_objects as go

from .lifecycle import LifeCycleResult
from .viz import BLUE, GREEN, RED, _fig_html, _kpi_card, _layout, _num, _pct, _section


def _band_figure(results: Mapping[str, LifeCycleResult]) -> go.Figure:
    fig = go.Figure()
    colors = [BLUE, RED, GREEN]
    for i, (name, res) in enumerate(results.items()):
        p05 = np.quantile(res.net_worth, 0.05, axis=1)
        p50 = np.quantile(res.net_worth, 0.50, axis=1)
        p95 = np.quantile(res.net_worth, 0.95, axis=1)
        x = list(res.months)
        color = colors[i % len(colors)]
        if len(results) == 1 or i == 0:
            fig.add_trace(go.Scatter(
                x=x + x[::-1], y=np.concatenate([p95, p05[::-1]]),
                fill="toself", fillcolor=color, opacity=0.15,
                line=dict(color="rgba(0,0,0,0)"), name=f"{name} 5%~95%", hoverinfo="skip",
            ))
        fig.add_trace(go.Scatter(
            x=x, y=p50, mode="lines", line=dict(color=color, width=2.4), name=f"{name} 中位数",
        ))
    fig.update_xaxes(title_text="月份")
    fig.update_yaxes(title_text="净资产", tickprefix="¥")
    return _layout(fig, "未来净资产路径（蒙特卡洛分位数）", 430)


def _balance_figure(res: LifeCycleResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=res.months, y=np.median(res.assets, axis=1), mode="lines",
        stackgroup="one", name="投资资产", line=dict(width=0.5, color=BLUE),
        fillcolor=BLUE,
    ))
    fig.add_trace(go.Scatter(
        x=res.months, y=np.median(res.cash, axis=1), mode="lines",
        stackgroup="one", name="现金", line=dict(width=0.5, color=GREEN),
        fillcolor=GREEN,
    ))
    fig.add_trace(go.Scatter(
        x=res.months, y=-np.median(res.debt, axis=1), mode="lines",
        name="负债", line=dict(color=RED, width=2), fill="tozeroy", fillcolor=RED,
    ))
    fig.update_xaxes(title_text="月份")
    fig.update_yaxes(title_text="金额", tickprefix="¥")
    return _layout(fig, "资产负债结构中位数演进", 400)


def _attribution_figure(impacts: Mapping[str, float]) -> go.Figure:
    items = sorted(impacts.items(), key=lambda kv: kv[1])
    if not items:
        return go.Figure()
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=[RED if v < 0 else GREEN for v in vals],
    ))
    fig.update_xaxes(title_text="对 10 年中位净资产的影响", tickprefix="¥")
    return _layout(fig, "重大财务行为边际影响（去掉该事件后的差异）", max(340, 120 + 26 * len(names)))


def _fi_figure(results: Mapping[str, LifeCycleResult]) -> go.Figure:
    fig = go.Figure()
    for name, res in results.items():
        fi = res.financial_independence_month
        arr = np.where(fi >= 0, (fi + 1) / 12.0, np.nan)
        fig.add_trace(go.Histogram(x=arr, nbinsx=40, name=name, opacity=0.7))
    fig.update_xaxes(title_text="财务自由达成时间（年）")
    fig.update_yaxes(title_text="路径数")
    return _layout(fig, "财务自由达成时间分布", 350)


def build_lifecycle_dashboard(bundle: Mapping) -> str:
    diag = dict(bundle["diagnostics"])
    results: Mapping[str, LifeCycleResult] = bundle["results"]
    primary: LifeCycleResult = bundle["primary"]
    baseline: LifeCycleResult | None = bundle.get("baseline")
    impacts: Mapping[str, float] = bundle.get("impacts", {})
    m = primary.metrics

    compare = {"完整情景": primary}
    if baseline is not None:
        compare = {"基准（无财务行为）": baseline, "完整情景": primary}

    charts = [
        ("life-networth", _band_figure(compare)),
        ("life-balance", _balance_figure(primary)),
        ("life-attribution", _attribution_figure(impacts)),
        ("life-fi", _fi_figure(compare)),
    ]
    chart_html = "".join(
        f'<div class="chart">{_fig_html(fig, cid)}</div>' for cid, fig in charts
        if fig.data
    )

    kpis = "".join([
        _kpi_card("初始净资产", f"¥{m['initial_net_worth']:,.0f}", "资产+现金-负债"),
        _kpi_card(f"{m['years']}年后中位净资产", f"¥{m['final_p50']:,.0f}",
                  f"5%~95%: {m['final_p05']/10000:.0f}万~{m['final_p95']/10000:.0f}万", "warn"),
        _kpi_card("达成目标概率", _pct(m["prob_target"]), f"目标 ¥{m['target_net_worth']:,.0f}"),
        _kpi_card("资金耗尽概率", _pct(m["prob_ruined"]), "净资产<=0", "warn"),
        _kpi_card("财务自由概率", _pct(m["fi_prob"]), "被动收入覆盖支出"),
        _kpi_card("财务自由中位时间",
                  "—" if m["fi_years_p50"] is None else f"{m['fi_years_p50']:.1f} 年",
                  "安全提取率 4%"),
        _kpi_card("期末投资资产", f"¥{m['final_assets_p50']:,.0f}", "中位数"),
        _kpi_card("期末现金", f"¥{m['final_cash_p50']:,.0f}", "中位数"),
    ])

    event_rows = "".join(
        f"<tr><td>{html.escape(str(e))}</td></tr>" for e in primary.events
    )
    event_table = "<table><thead><tr><th>已纳入的财务行为</th></tr></thead><tbody>" + event_rows + "</tbody></table>"

    attr_rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{v:+,.0f}</td></tr>"
        for k, v in sorted(impacts.items(), key=lambda kv: kv[1])
    )
    attr_table = (
        "<table><thead><tr><th>财务行为</th><th>边际影响(元)</th></tr></thead><tbody>"
        + attr_rows + "</tbody></table>"
    )

    disclaimer = (
        f"数据基准日 {m['as_of']}；收益来自历史统计情景（参数稳态假设），"
        f"{m['n_sim']} 条路径、月度步进。财务行为完全由输入参数决定。"
        " 本视图不预测具体证券涨跌，不考虑税务细则、房产估值波动与月内现金流时点；"
        "示例财务行为不代表用户真实状况。不构成财务或投资建议，未连接任何下单或银行通道。"
    )

    css = """
    :root{--ink:#1f2933;--muted:#5f6b7a;--line:#e3e8ef;--bg:#f5f7fa;--red:#ef5350;--green:#26a69a;}
    *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
      font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;}
    header{background:#fff;border-bottom:1px solid var(--line);padding:26px 34px}
    header h1{margin:0 0 6px;font-size:26px}header p{margin:0;color:var(--muted);font-size:13px}
    main{max-width:1400px;margin:0 auto;padding:24px 24px 60px}
    .kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:20px}
    .kpi{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px}
    .kpi.warn{border-left:4px solid var(--red)}
    .kpi-label{font-size:12px;color:var(--muted)}.kpi-value{font-size:23px;font-weight:700;margin:6px 0 2px}
    .kpi-hint{font-size:11px;color:var(--muted)}
    .card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin-bottom:18px}
    .card h2{margin:0 0 4px;font-size:18px}.note{margin:0 0 12px;color:var(--muted);font-size:12px}
    .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
    .chart{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px;min-width:0}
    table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}
    th{background:#f0f3f7;color:var(--muted);font-weight:600}
    footer{color:var(--muted);font-size:12px;line-height:1.7;padding:0 4px}
    @media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}}
    """
    import plotly.offline as pyo

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>财务生命周期预测 — {html.escape(str(m['as_of']))}</title>
<style>{css}</style><script>{pyo.get_plotlyjs()}</script></head><body>
<header>
  <h1>财务生命周期预测</h1>
  <p>数据基准日 <b>{html.escape(str(m['as_of']))}</b> · {m['years']} 年 · {m['n_sim']} 条路径 ·
     资产 + 负债 + 重大财务行为统一建模</p>
</header>
<main>
  <div class="kpis">{kpis}</div>
  <div class="grid">{chart_html}</div>
  {_section('已纳入的财务行为', '模型按这些参数逐月推进现金流与资产负债。', event_table)}
  {_section('行为边际影响', '完整情景中位终值 − 去掉该事件后的中位终值；未考虑事件间交互。', attr_table)}
  <footer>{html.escape(disclaimer)}</footer>
</main></body></html>"""
