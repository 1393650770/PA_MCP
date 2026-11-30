"""步骤 3：风险可视化视图（Plotly 自包含 HTML，离线可打开）。

配色遵循项目约定：涨/高风险=红 #ef5350，跌/降温=绿 #26a69a。
所有图都带 as_of 与估计口径说明，防止把历史统计说成今日行情。
"""

from __future__ import annotations

import html
from typing import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from .model import OptimizationResult, RiskReport

RED = "#ef5350"
GREEN = "#26a69a"
BLUE = "#1f77b4"
GRAY = "#9e9e9e"
INK = "#1f2933"
MUTED = "#5f6b7a"


def _fig_html(fig: go.Figure, div_id: str) -> str:
    return pio.to_html(
        fig, full_html=False, include_plotlyjs=False, div_id=div_id,
        config={"displayModeBar": False, "responsive": True},
    )


def _layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=25, t=45, b=45),
        font=dict(color=INK, size=12),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def _pct(x: float | None) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.2f}%"


def _num(x: float | None, digits: int = 2) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def _kpi_card(label: str, value: str, hint: str = "", tone: str = "") -> str:
    cls = f"kpi {tone}".strip()
    return (
        f'<div class="{cls}"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-hint">{html.escape(hint)}</div></div>'
    )


def _section(title: str, note: str, body: str) -> str:
    return (
        '<section class="card">'
        f'<h2>{html.escape(title)}</h2>'
        f'<p class="note">{html.escape(note)}</p>{body}</section>'
    )


def _frontier_figure(frontier: dict, reports: Mapping[str, RiskReport], optimizations: Mapping[str, OptimizationResult]) -> go.Figure:
    fig = go.Figure()
    cloud = frontier.get("cloud")
    if cloud is not None and not cloud.empty:
        fig.add_trace(go.Scatter(
            x=cloud["vol"], y=cloud["return"], mode="markers",
            marker=dict(size=4, color=GRAY, opacity=0.35), name="随机组合采样",
            hovertemplate="波动 %{x:.2%}<br>收益 %{y:.2%}<extra></extra>",
        ))
    analytic = frontier.get("analytic")
    if analytic is not None and not analytic.empty:
        fig.add_trace(go.Scatter(
            x=analytic["vol"], y=analytic["return"], mode="lines",
            line=dict(color=BLUE, width=2, dash="dot"), name="解析前沿(可卖空)",
        ))
    ef = frontier.get("frontier")
    if ef is not None and not ef.empty:
        fig.add_trace(go.Scatter(
            x=ef["vol"], y=ef["return"], mode="lines+markers",
            line=dict(color=RED, width=3), marker=dict(size=5), name="长仓有效前沿",
        ))
    for name, rep in reports.items():
        m = rep.metrics
        fig.add_trace(go.Scatter(
            x=[m["volatility_ann"]], y=[m["expected_return_ann"]], mode="markers+text",
            marker=dict(size=13, symbol="diamond", line=dict(width=2, color="#fff")),
            text=[name], textposition="top center", name=f"持仓: {name}",
        ))
    # 优化组合的定位点由调用方作为 reports 传入，避免在此重复计算协方差。
    fig.update_xaxes(title_text="年化波动率", tickformat=".0%")
    fig.update_yaxes(title_text="年化预期收益", tickformat=".0%")
    return _layout(fig, "有效前沿与当前持仓定位", 420)


def _comparison_figure(comp: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "bar"}, {"type": "scatterpolar"}]])
    metrics = ["volatility_ann", "cvar_95", "max_drawdown", "hhi"]
    labels = ["年化波动", "CVaR95", "最大回撤", "HHI集中度"]
    for key, lab in zip(metrics, labels):
        if key in comp.columns:
            fig.add_trace(
                go.Bar(x=comp.index.tolist(), y=comp[key].astype(float), name=lab),
                row=1, col=1,
            )
    fig.update_xaxes(title_text="组合", row=1, col=1)
    fig.update_yaxes(title_text="数值(已缩放)", row=1, col=1)

    axes = ["年化收益", "低波动", "低CVaR", "高夏普", "分散度"]
    for name, row in comp.iterrows():
        vol = float(row.get("volatility_ann", 0) or 0)
        cvar = float(row.get("cvar_95", 0) or 0)
        mdd = float(row.get("max_drawdown", 0) or 0)
        vals = [
            float(row.get("expected_return_ann", 0) or 0) * 10,
            max(0.0, 1.0 - vol * 4),
            max(0.0, 1.0 - cvar * 20),
            max(0.0, float(row.get("sharpe", 0) or 0)) / 3,
            min(1.0, float(row.get("effective_n", 0) or 0) / 10),
        ]
        fig.add_trace(
            go.Scatterpolar(r=vals, theta=axes, fill="toself", name=str(name), opacity=0.5),
            row=1, col=2,
        )
    fig.update_layout(barmode="group", polar=dict(radialaxis=dict(visible=True, range=[0, 1.2])))
    return _layout(fig, "不同组合风险对比", 420)


def _contribution_figure(rep: RiskReport) -> go.Figure:
    c = rep.contributions.sort_values("pct", ascending=False)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=c.index.tolist(), y=c["pct"], marker_color=RED,
        name="风险贡献占比",
        hovertemplate="%{x}<br>风险占比 %{y:.2%}<extra></extra>",
    ))
    w = rep.weights.reindex(c.index)
    fig.add_trace(go.Bar(x=c.index.tolist(), y=w, marker_color=BLUE, name="仓位占比"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="占比", tickformat=".0%")
    return _layout(fig, f"持仓风险贡献 vs 仓位占比 — {rep.name}", 360)


def _corr_figure(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=list(corr.columns), y=list(corr.index),
        colorscale=[[0, GREEN], [0.5, "#f7f7f7"], [1, RED]],
        zmin=-1, zmax=1, colorbar=dict(title="相关系数"),
        hovertemplate="%{y} / %{x}<br>ρ=%{z:.2f}<extra></extra>",
    ))
    fig.update_xaxes(tickangle=-45)
    return _layout(fig, "收益相关矩阵（高相关 = 分散化失效）", 460)


def _distribution_figure(rep: RiskReport) -> go.Figure:
    r = rep.returns.to_numpy(dtype=float)
    fig = go.Figure(go.Histogram(x=r, nbinsx=60, marker_color=BLUE, opacity=0.75, name="日收益分布"))
    for val, color, label in [
        (rep.metrics["var_95_hist"], RED, "VaR95"),
        (rep.metrics["cvar_95"], "#8e24aa", "CVaR95"),
        (rep.metrics["var_95_param"], GRAY, "VaR95(参数)"),
    ]:
        fig.add_vline(x=-val, line_color=color, line_width=2,
                      annotation_text=label, annotation_position="top left")
    fig.update_xaxes(title_text="日收益", tickformat=".1%")
    return _layout(fig, f"日收益分布与尾部风险 — {rep.name}", 360)


def _drawdown_figure(rep: RiskReport) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4])
    fig.add_trace(go.Scatter(x=rep.nav.index, y=rep.nav.values, line=dict(color=BLUE), name="NAV"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=rep.drawdown.index, y=rep.drawdown.values,
        fill="tozeroy", line=dict(color=GREEN), name="回撤",
    ), row=2, col=1)
    fig.update_yaxes(title_text="净值", row=1, col=1)
    fig.update_yaxes(title_text="回撤", tickformat=".0%", row=2, col=1)
    return _layout(fig, f"历史净值与回撤 — {rep.name}", 420)


def _stress_figure(stress: dict) -> go.Figure:
    rows = []
    for s in stress.get("worst_historical", []):
        rows.append((f"{s['start'][5:]}~{s['end'][5:]}", s["portfolio_return"], "历史最差窗口"))
    for s in stress.get("custom_shocks", []):
        rows.append((str(s["shock"]), s["portfolio_return"], "自定义冲击"))
    if not rows:
        return go.Figure()
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [RED if v < 0 else GREEN for v in vals]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors))
    fig.update_yaxes(title_text="组合区间收益", tickformat=".0%")
    return _layout(fig, f"压力测试（{stress.get('horizon_days', 5)} 日窗口）", 340)


def _mc_figure(mc: dict) -> go.Figure:
    terminal = np.asarray(mc.get("terminal_returns", []), dtype=float)
    fig = go.Figure(go.Histogram(x=terminal, nbinsx=60, marker_color=BLUE, opacity=0.8))
    fig.add_vline(x=-mc["var_95"], line_color=RED, line_width=2, annotation_text="VaR95")
    fig.add_vline(x=-mc["cvar_95"], line_color="#8e24aa", line_width=2, annotation_text="CVaR95")
    fig.update_xaxes(title_text=f"{mc['horizon']} 日累计收益", tickformat=".0%")
    return _layout(
        fig,
        f"蒙特卡洛终端分布（{mc.get('method')}, {mc.get('n_sim')} 次）",
        360,
    )


def build_dashboard(bundle: Mapping) -> str:
    """把模型输出组装成一份自包含 HTML 报告。

    bundle 必须包含：
        diagnostics: dict
        comparison: pd.DataFrame
        reports: dict[str, RiskReport]
        corr: pd.DataFrame
        frontier: dict
        stress: dict
        monte_carlo: dict
        optimizations: dict[str, OptimizationResult] (可选)
        sectors: dict[str, RiskReport] 的可视化对象（可选）
    """
    diag = dict(bundle["diagnostics"])
    reports: Mapping[str, RiskReport] = bundle["reports"]
    comp: pd.DataFrame = bundle["comparison"]
    primary_name = next(iter(reports))
    primary = reports[primary_name]

    charts = [
        ("frontier", _frontier_figure(bundle["frontier"], reports, bundle.get("optimizations", {}))),
        ("comparison", _comparison_figure(comp)),
        ("contribution", _contribution_figure(primary)),
        ("corr", _corr_figure(bundle["corr"])),
        ("distribution", _distribution_figure(primary)),
        ("drawdown", _drawdown_figure(primary)),
        ("stress", _stress_figure(bundle["stress"])),
        ("mc", _mc_figure(bundle["monte_carlo"])),
    ]
    chart_html = "".join(
        f'<div class="chart">{_fig_html(fig, "chart-" + cid)}</div>'
        for cid, fig in charts
        if fig.data
    )

    m = primary.metrics
    kpis = "".join([
        _kpi_card("年化预期收益", _pct(m["expected_return_ann"]), "历史均值 ×252，非预测承诺"),
        _kpi_card("年化波动率", _pct(m["volatility_ann"]), f"协方差: {m['cov_method']}"),
        _kpi_card("Sharpe", _num(m["sharpe"]), f"rf={diag.get('rf_ann', 0.02):.1%}"),
        _kpi_card("VaR 95 (日)", _pct(m["var_95_hist"]), "历史模拟，损失为正", "warn"),
        _kpi_card("CVaR 95 (日)", _pct(m["cvar_95"]), "尾部条件期望", "warn"),
        _kpi_card("最大回撤", _pct(m["max_drawdown"]), f"Calmar={_num(m['calmar'])}", "warn"),
        _kpi_card("有效持仓数", _num(m["effective_n"], 1), f"HHI={_num(m['hhi'], 3)}"),
        _kpi_card("分散化比率", _num(m["diversification_ratio"]), ">1 表示相关性带来分散"),
    ])

    # 权重表
    weight_rows = []
    for name, rep in reports.items():
        for sym in rep.weights.index:
            w = float(rep.weights[sym])
            if w <= 1e-6:
                continue
            rc = float(rep.contributions.loc[sym, "pct"])
            weight_rows.append(
                f"<tr><td>{html.escape(name)}</td><td>{html.escape(sym)}</td>"
                f"<td>{html.escape(str(diag.get('sectors', {}).get(sym, '未分类')))}</td>"
                f"<td>{w:.2%}</td><td>{rc:.2%}</td>"
                f"<td>{'高' if rc > w * 1.5 else ('低' if rc < w * 0.5 else '相当')}</td></tr>"
            )
    weight_table = (
        "<table><thead><tr><th>组合</th><th>标的</th><th>行业</th><th>仓位</th>"
        "<th>风险贡献</th><th>风险/仓位</th></tr></thead><tbody>"
        + "".join(weight_rows) + "</tbody></table>"
    )

    mc = bundle["monte_carlo"]
    mc_summary = (
        f"方法={mc.get('method')}，路径={mc.get('n_sim')}， horizon={mc.get('horizon')} 日；"
        f"VaR95={_pct(mc.get('var_95'))}，CVaR95={_pct(mc.get('cvar_95'))}，"
        f"亏损概率={_pct(mc.get('prob_loss'))}。"
    )

    cov = diag.get("cov", {})
    shrink = cov.get("shrinkage")
    shrink_txt = "—" if shrink is None else f"{shrink:.3f}"
    disclaimer = (
        f"数据截至 {diag.get('as_of')}；样本 {diag.get('observations')} 个交易日，"
        f"{len(diag.get('symbols', []))} 只标的；协方差方法 {cov.get('method')}，"
        f"收缩强度 {shrink_txt}，条件数 {_num(cov.get('condition_number'), 1)}。"
        " 本视图为基于历史数据的条件风险估计，不构成投资建议；"
        "实时下单前请用实时行情复核最新价格。"
    )

    css = """
    :root{--ink:#1f2933;--muted:#5f6b7a;--line:#e3e8ef;--bg:#f5f7fa;--card:#fff;--red:#ef5350;--green:#26a69a;}
    *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
      font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;}
    header{background:#fff;border-bottom:1px solid var(--line);padding:26px 34px;}
    header h1{margin:0 0 6px;font-size:26px}header p{margin:0;color:var(--muted);font-size:13px}
    main{max-width:1400px;margin:0 auto;padding:24px 24px 60px}
    .kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:20px}
    .kpi{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px}
    .kpi.warn{border-left:4px solid var(--red)}
    .kpi-label{font-size:12px;color:var(--muted)}
    .kpi-value{font-size:26px;font-weight:700;margin:6px 0 2px}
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

    import plotly.offline as pyo

    js = pyo.get_plotlyjs()
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>组合风险预测视图 — {html.escape(str(diag.get('as_of')))}</title>
<style>{css}</style><script>{js}</script></head><body>
<header>
  <h1>投资组合风险预测视图</h1>
  <p>数据基准日 <b>{html.escape(str(diag.get('as_of')))}</b> · 样本 {diag.get('observations')} 交易日 ·
     协方差 {html.escape(str(cov.get('method')))} · 主组合 {html.escape(primary_name)}</p>
</header>
<main>
  <div class="kpis">{kpis}</div>
  <div class="grid">{chart_html}</div>
  {_section('持仓风险归因明细', '风险贡献按欧拉分解，同一组合内加总为 100%；风险/仓位 >1 表示该标的贡献的风险高于其资金占比。', weight_table)}
  {_section('蒙特卡洛摘要', mc_summary, '')}
  <footer>{html.escape(disclaimer)}</footer>
</main></body></html>"""
