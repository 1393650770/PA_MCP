"""重大财务决策影响可视化：历史反事实 + 未来分布。"""

from __future__ import annotations

import html
from typing import Mapping

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import plotly.offline as pyo

from .viz import BLUE, GREEN, RED, _fig_html, _kpi_card, _layout, _num, _pct, _section


def _history_figure(impact) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=impact.baseline.nav.index, y=impact.baseline.nav.values,
        name="基准（无决策）", line=dict(color=BLUE, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=impact.decision.nav.index, y=impact.decision.nav.values,
        name="注入决策", line=dict(color=RED, width=2),
    ))
    for ev in impact.events:
        fig.add_vline(
            x=ev["date"], line_color="#8e24aa", line_width=1, line_dash="dash",
            annotation_text=ev.get("label") or ev.get("kind", ""),
            annotation_position="top left",
        )
    fig.update_yaxes(title_text="账户价值", tickprefix="¥")
    return _layout(fig, "历史反事实：同一段真实行情下的两条路径", 420)


def _future_band_figure(future: Mapping, band_key: str, name: str, color: str) -> go.Figure:
    band = future[band_key]
    dates = future["future_dates"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates + dates[::-1],
        y=np.concatenate([band["p95"], band["p05"][::-1]]),
        fill="toself", fillcolor=color, line=dict(color="rgba(0,0,0,0)"),
        opacity=0.15, name=f"{name} 5%~95% 区间", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=band["p50"], mode="lines",
        line=dict(color=color, width=2.2), name=f"{name} 中位数",
    ))
    fig.update_yaxes(title_text="账户价值", tickprefix="¥")
    return _layout(fig, f"未来路径分位数带 — {name}", 380)


def _terminal_hist_figure(future: Mapping) -> go.Figure:
    # 分布图使用分位数摘要绘制区间条，避免把每条模拟路径都传进 HTML。
    fig = go.Figure()
    for name, color, key in [
        ("基准（无决策）", BLUE, "baseline"), ("注入决策", RED, "decision"),
    ]:
        p05 = future[key]["terminal_p05"]
        p50 = future[key]["terminal_p50"]
        p95 = future[key]["terminal_p95"]
        fig.add_trace(go.Bar(
            x=[name], y=[p95 - p05], base=[p05],
            marker_color=color, opacity=0.75,
            name=f"{name} 终值 5%~95%",
            hovertemplate=f"{name}<br>5% %{{base:,.0f}}<br>95% %{{base+y:,.0f}}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[name], y=[p50], mode="markers",
            marker=dict(size=12, color=color, symbol="diamond", line=dict(width=2, color="#fff")),
            name=f"{name} 中位数",
        ))
    if future.get("target_value"):
        fig.add_hline(
            y=float(future["target_value"]), line_color=GREEN, line_dash="dash",
            annotation_text=f"目标 ¥{future['target_value']:,.0f}",
        )
    fig.update_yaxes(title_text="终值区间", tickprefix="¥")
    return _layout(fig, "未来终值分布：5%~95% 区间与中位数", 380)


def _probability_figure(future: Mapping) -> go.Figure:
    keys = ["prob_target", "prob_loss", "prob_half"] if future.get("target_value") else ["prob_loss", "prob_half"]
    labels = {
        "prob_target": "达成目标", "prob_loss": "亏损", "prob_half": "腰斩",
    }
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[labels[k] for k in keys],
        y=[future["baseline"][k] for k in keys],
        name="基准（无决策）", marker_color=BLUE,
    ))
    fig.add_trace(go.Bar(
        x=[labels[k] for k in keys],
        y=[future["decision"][k] for k in keys],
        name="注入决策", marker_color=RED,
    ))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="概率", tickformat=".0%")
    return _layout(fig, "未来概率对比", 350)


def build_decision_dashboard(bundle: Mapping) -> str:
    impact = bundle["impact"]
    future = bundle["future"]
    m_base = impact.baseline.metrics
    m_dec = impact.decision.metrics

    charts = [
        ("decision-history", _history_figure(impact)),
        ("decision-band-base", _future_band_figure(future, "baseline_band", "基准（无决策）", BLUE)),
        ("decision-band-dec", _future_band_figure(future, "decision_band", "注入决策", RED)),
        ("decision-terminal", _terminal_hist_figure(future)),
        ("decision-prob", _probability_figure(future)),
    ]
    chart_html = "".join(
        f'<div class="chart">{_fig_html(fig, cid)}</div>' for cid, fig in charts
    )

    kpis = "".join([
        _kpi_card("历史决策终值差", f"¥{impact.delta_final:+,.0f}",
                  f"基准 ¥{m_base['final_value']:,.0f}", "warn"),
        _kpi_card("几何年化变化", f"{impact.delta_geometric:+.2%}", "同一段真实行情"),
        _kpi_card("未来中位终值差", f"¥{future['delta_terminal_p50']:+,.0f}",
                  f"{future['years']} 年 · {future['n_sim']} 条路径"),
        _kpi_card("达成目标概率变化",
                  "—" if future["delta_prob_target"] is None else f"{future['delta_prob_target']:+.1%}",
                  f"目标 ¥{future['target_value']:,.0f}" if future.get("target_value") else "未设定目标"),
        _kpi_card("基准中位数终值", f"¥{future['baseline']['terminal_p50']:,.0f}",
                  f"5%~95%: {_pct(future['baseline']['terminal_p05']/future['baseline']['terminal_p50'])} ~ {_pct(future['baseline']['terminal_p95']/future['baseline']['terminal_p50'])}"),
        _kpi_card("决策中位数终值", f"¥{future['decision']['terminal_p50']:,.0f}",
                  f"亏损概率 {_pct(future['decision']['prob_loss'])}"),
        _kpi_card("95% 最大回撤(基准)", _pct(future["baseline"]["max_dd_p95"]), "未来情景尾部", "warn"),
        _kpi_card("95% 最大回撤(决策)", _pct(future["decision"]["max_dd_p95"]), "未来情景尾部", "warn"),
    ])

    event_rows = "".join(
        f"<tr><td>{html.escape(str(e.get('date','')))}</td>"
        f"<td>{html.escape(str(e.get('kind','')))}</td>"
        f"<td>{html.escape(str(e.get('value','')))}</td>"
        f"<td>{html.escape(str(e.get('label','')))}</td>"
        f"<td>{html.escape(str(e.get('cash_change','')))}</td></tr>"
        for e in impact.events
    )
    event_table = (
        "<table><thead><tr><th>生效日</th><th>决策类型</th><th>参数</th><th>说明</th><th>资金变动</th>"
        "</tr></thead><tbody>" + event_rows + "</tbody></table>"
    )

    spec_rows = "".join(f"<li>{html.escape(str(s))}</li>" for s in future["event_specs"])
    spec_html = f"<ul>{spec_rows}</ul>" if spec_rows else "<p>无注入决策</p>"

    disclaimer = (
        f"历史反事实截至 {impact.baseline.metrics['as_of']}；未来模拟从该日启动，"
        f"{future['years']} 年、{future['n_sim']} 条 bootstrap 路径。"
        " 历史反事实的差异可归因于决策本身（同一行情）；未来结论仅是历史统计情景，"
        "bootstrap 无法产生历史上未出现过的极端事件，尾部风险被低估。"
        " 没有正期望收益源时，任何决策都只是改变风险与资金路径，不保证增加收益。"
        " 本视图不构成投资建议，也未连接任何下单通道。"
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
    .kpi-label{font-size:12px;color:var(--muted)}
    .kpi-value{font-size:23px;font-weight:700;margin:6px 0 2px}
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

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>重大财务决策影响 — {html.escape(str(impact.baseline.metrics['as_of']))}</title>
<style>{css}</style><script>{pyo.get_plotlyjs()}</script></head><body>
<header>
  <h1>重大财务决策影响评估</h1>
  <p>数据基准日 <b>{html.escape(str(impact.baseline.metrics['as_of']))}</b> ·
     历史反事实 {impact.baseline.metrics['observations']} 日 ·
     未来模拟 {future['years']} 年 / {future['n_sim']} 路径</p>
</header>
<main>
  <div class="kpis">{kpis}</div>
  <div class="grid">{chart_html}</div>
  {_section('已生效的历史决策', '这些事件在历史反事实路径上真实生效；未来模拟按相对位置映射到新路径。', event_table)}
  {_section('未来模拟中的决策清单', spec_html, '')}
  <footer>{html.escape(disclaimer)}</footer>
</main></body></html>"""
