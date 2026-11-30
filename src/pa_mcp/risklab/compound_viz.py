"""复利引擎可视化：资金曲线、复利分解、仓位与频率对比。

复用 viz.py 的 Plotly 自包含 HTML 机制与项目配色。
"""

from __future__ import annotations

import html
from typing import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import plotly.offline as pyo
from plotly.subplots import make_subplots

from .compound import CompoundResult
from .viz import BLUE, GREEN, INK, MUTED, RED, _fig_html, _kpi_card, _layout, _num, _pct, _section


def _nav_figure(results: Mapping[str, CompoundResult]) -> go.Figure:
    fig = go.Figure()
    palette = [BLUE, RED, GREEN, "#8e24aa", "#ff9800", "#00acc1"]
    for i, (name, res) in enumerate(results.items()):
        fig.add_trace(go.Scatter(
            x=res.nav.index, y=res.nav.values, mode="lines",
            line=dict(width=2.2, color=palette[i % len(palette)]),
            name=name, hovertemplate=f"{name}<br>日期 %{{x}}<br>净值 %{{y:,.0f}}<extra></extra>",
        ))
    fig.update_yaxes(title_text="账户价值", tickprefix="¥")
    return _layout(fig, "复利引擎资金曲线（walk-forward 样本外）", 420)


def _drawdown_figure(results: Mapping[str, CompoundResult]) -> go.Figure:
    fig = go.Figure()
    palette = [BLUE, RED, GREEN, "#8e24aa", "#ff9800", "#00acc1"]
    for i, (name, res) in enumerate(results.items()):
        dd = res.nav / res.nav.cummax() - 1.0
        fig.add_trace(go.Scatter(
            x=dd.index, y=dd.values, mode="lines",
            line=dict(width=1.5, color=palette[i % len(palette)]),
            name=name,
        ))
    fig.update_yaxes(title_text="回撤", tickformat=".0%")
    return _layout(fig, "回撤对比", 360)


def _decomposition_figure(comp: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=comp.index.tolist(), y=comp["arithmetic_return_ann"],
        name="算术年化收益", marker_color=BLUE,
    ))
    fig.add_trace(go.Bar(
        x=comp.index.tolist(), y=comp["geometric_return_ann"],
        name="几何年化收益(实际复利)", marker_color=RED,
    ))
    if "variance_drag" in comp.columns:
        fig.add_trace(go.Bar(
            x=comp.index.tolist(), y=-comp["variance_drag"],
            name="波动拖累", marker_color="#bdbdbd",
        ))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="年化", tickformat=".0%")
    return _layout(fig, "复利分解：算术收益 - 波动拖累 = 实际复利", 380)


def _exposure_figure(res: CompoundResult) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4])
    weights = res.weights
    for s in weights.columns:
        fig.add_trace(go.Scatter(
            x=weights.index, y=weights[s], mode="lines", stackgroup="one",
            name=s, line=dict(width=0.5),
        ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=res.exposure.index, y=res.exposure.values,
        line=dict(color=RED, width=2), fill="tozeroy", name="风险暴露",
    ), row=2, col=1)
    fig.update_yaxes(title_text="实际仓位", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="暴露系数", range=[0, 1.05], row=2, col=1)
    return _layout(fig, f"仓位漂移与回撤降仓 — {res.name}", 460)


def _frequency_figure(comp_freq: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=comp_freq.index.tolist(), y=comp_freq["geometric_return_ann"],
        name="几何年化", marker_color=RED,
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=comp_freq.index.tolist(), y=comp_freq["turnover_total"],
        name="累计换手", mode="lines+markers", line=dict(color=BLUE, width=2),
    ), secondary_y=True)
    fig.update_yaxes(title_text="几何年化收益", tickformat=".0%", secondary_y=False)
    fig.update_yaxes(title_text="累计换手(倍)", secondary_y=True)
    return _layout(fig, "再平衡频率：收益 vs 交易成本", 360)


def _return_dist_figure(res: CompoundResult) -> go.Figure:
    x = res.returns.to_numpy(dtype=float)
    fig = go.Figure(go.Histogram(x=x, nbinsx=50, marker_color=BLUE, opacity=0.8))
    q = float(np.quantile(x, 0.05))
    fig.add_vline(x=q, line_color=RED, line_width=2, annotation_text="日VaR95")
    fig.update_xaxes(title_text="日收益", tickformat=".2%")
    return _layout(fig, f"复利路径的日收益分布 — {res.name}", 330)


def _weight_heatmap_figure(res: CompoundResult) -> go.Figure:
    w = res.weights.T
    fig = go.Figure(go.Heatmap(
        z=w.to_numpy(), x=list(w.columns), y=list(w.index),
        colorscale=[[0, "#ffffff"], [0.5, "#90caf9"], [1, "#1565c0"]],
        zmin=0, zmax=float(np.nanmax(w.to_numpy())) if w.size else 1,
        colorbar=dict(title="仓位"),
        hovertemplate="%{y} / %{x}<br>%{z:.1%}<extra></extra>",
    ))
    fig.update_xaxes(tickangle=-45, nticks=20)
    return _layout(fig, f"持仓权重热力图 — {res.name}", 400)


def build_compound_dashboard(bundle: Mapping) -> str:
    """bundle: {diagnostics, comparison, results, frequency, frequency_results, primary}"""
    diag = dict(bundle["diagnostics"])
    results: Mapping[str, CompoundResult] = bundle["results"]
    comp: pd.DataFrame = bundle["comparison"]
    freq_comp: pd.DataFrame = bundle["frequency"]
    primary: CompoundResult = bundle["primary"]
    m = primary.metrics

    charts = [
        ("compound-nav", _nav_figure(results)),
        ("compound-dd", _drawdown_figure(results)),
        ("compound-decomp", _decomposition_figure(comp)),
        ("compound-exposure", _exposure_figure(primary)),
        ("compound-freq", _frequency_figure(freq_comp)),
        ("compound-dist", _return_dist_figure(primary)),
        ("compound-weights", _weight_heatmap_figure(primary)),
    ]
    chart_html = "".join(
        f'<div class="chart">{_fig_html(fig, cid)}</div>' for cid, fig in charts
    )

    kpis = "".join([
        _kpi_card("期末资金", f"¥{m['final_value']:,.0f}", f"起始 ¥{m['initial_capital']:,.0f}"),
        _kpi_card("年化几何收益", _pct(m["geometric_return_ann"]), "实际到手的复利", "warn"),
        _kpi_card("算术年化", _pct(m["arithmetic_return_ann"]), "平均值，不是复利"),
        _kpi_card("波动拖累", _pct(m["variance_drag"]), "σ²/2 的代价", "warn"),
        _kpi_card("最大回撤", _pct(m["max_drawdown"]), f"水下最长 {m['longest_underwater_days']} 日", "warn"),
        _kpi_card("年化波动", _pct(m["annual_vol"]), f"Sharpe {_num(m['sharpe'])}"),
        _kpi_card("平均暴露", _pct(m["exposure_avg"]), "回撤降仓后剩余仓位"),
        _kpi_card("再平衡次数", str(m["rebalance_count"]), f"累计换手 {m['turnover_total']:.1f} 倍"),
    ])

    table_rows = []
    for name, row in comp.iterrows():
        table_rows.append(
            f"<tr><td>{html.escape(str(name))}</td>"
            f"<td>{_pct(row['geometric_return_ann'])}</td>"
            f"<td>{_pct(row['arithmetic_return_ann'])}</td>"
            f"<td>{_pct(row['variance_drag'])}</td>"
            f"<td>{_pct(row['annual_vol'])}</td>"
            f"<td>{_pct(row['max_drawdown'])}</td>"
            f"<td>{_num(row['sharpe'])}</td>"
            f"<td>{_pct(row['exposure_avg'])}</td></tr>"
        )
    comp_table = (
        "<table><thead><tr><th>仓位方案</th><th>几何年化</th><th>算术年化</th>"
        "<th>波动拖累</th><th>波动</th><th>最大回撤</th><th>Sharpe</th><th>平均暴露</th>"
        "</tr></thead><tbody>" + "".join(table_rows) + "</tbody></table>"
    )

    rebalance_rows = []
    for rb in primary.rebalances[-12:]:
        w = " ".join(f"{k}:{v:.0%}" for k, v in rb["weights"].items())
        rebalance_rows.append(
            f"<tr><td>{rb['date']}</td><td>{rb['turnover']:.1%}</td>"
            f"<td>{rb['exposure']:.0%}</td><td>{html.escape(w)}</td></tr>"
        )
    rb_table = (
        "<table><thead><tr><th>日期</th><th>换手</th><th>暴露</th><th>目标仓位</th>"
        "</tr></thead><tbody>" + "".join(rebalance_rows) + "</tbody></table>"
    )

    disclaimer = (
        f"数据截至 {m['as_of']}；walk-forward 起点 {m['walkforward_start']}，"
        f"样本外 {m['observations']} 个交易日。每次决策只用之前 {diag.get('lookback', 250)} 天估计 "
        f"mu/Sigma（{m['cov_method']}），不存在前视偏差。"
        " 本引擎不创造 alpha，只优化仓位与再平衡；历史结果不代表未来，不构成投资建议。"
        " 未连接任何实盘或纸面下单通道。"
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
    .kpi-value{font-size:24px;font-weight:700;margin:6px 0 2px}
    .kpi-hint{font-size:11px;color:var(--muted)}
    .card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin-bottom:18px}
    .card h2{margin:0 0 4px;font-size:18px}.note{margin:0 0 12px;color:var(--muted);font-size:12px}
    .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
    .chart{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px;min-width:0}
    table{width:100%;border-collapse:collapse;font-size:13px}
    th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}
    th{background:#f0f3f7;color:var(--muted);font-weight:600}
    footer{color:var(--muted);font-size:12px;line-height:1.7;padding:0 4px}
    @media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}}
    """

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>复利引擎 — {html.escape(str(m['as_of']))}</title>
<style>{css}</style><script>{pyo.get_plotlyjs()}</script></head><body>
<header>
  <h1>投资组合复利引擎</h1>
  <p>数据基准日 <b>{html.escape(str(m['as_of']))}</b> · 样本外 {m['observations']} 日 ·
     仓位规则 <b>{html.escape(str(m['rule']))}</b> · 主方案 {html.escape(primary.name)}</p>
</header>
<main>
  <div class="kpis">{kpis}</div>
  <div class="grid">{chart_html}</div>
  {_section('仓位方案对比', '几何收益才是实际复利；算术收益减去波动拖累才是几何收益。分数 Kelly 在本样本里未必赢，这正说明 mu 估计噪声的代价。', comp_table)}
  {_section('最近再平衡记录', '每个决策点重新估计 mu/Sigma，只用过去数据；换手会带来成本。', rb_table)}
  <footer>{html.escape(disclaimer)}</footer>
</main></body></html>"""
