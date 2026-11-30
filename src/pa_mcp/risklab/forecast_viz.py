"""多资产统计预测可视化。"""

from __future__ import annotations

import html
from typing import Mapping

import numpy as np
import plotly.graph_objects as go

from .forecast import AssetInfo, ForecastResult, ValidationResult
from .viz import BLUE, GREEN, RED, _fig_html, _kpi_card, _layout, _num, _pct, _section


def _interval_figure(results: Mapping[int, Mapping[str, ForecastResult]]) -> go.Figure:
    fig = go.Figure()
    colors = [BLUE, RED, GREEN, "#8e24aa"]
    for i, (h, items) in enumerate(results.items()):
        names = list(items.keys())
        p05 = [items[k].q05 for k in names]
        p95 = [items[k].q95 for k in names]
        fig.add_trace(go.Bar(
            x=names, y=[hi - lo for lo, hi in zip(p05, p95)], base=p05,
            marker_color=colors[i % len(colors)], opacity=0.65,
            name=f"{h}日 5%~95% 区间",
        ))
        fig.add_trace(go.Scatter(
            x=names, y=[items[k].q50 for k in names], mode="markers",
            marker=dict(size=9, symbol="diamond", line=dict(width=1, color="#fff")),
            name=f"{h}日 中位数", showlegend=False,
        ))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="区间收益", tickformat=".1%")
    return _layout(fig, "各资产多期预测区间", 420)


def _probability_figure(results: Mapping[int, Mapping[str, ForecastResult]]) -> go.Figure:
    h = max(results.keys())
    items = results[h]
    names = list(items.keys())
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=[items[k].prob_up_raw for k in names],
        name="原始上涨概率", marker_color=BLUE,
    ))
    fig.add_trace(go.Bar(
        x=names, y=[items[k].prob_up_calibrated for k in names],
        name="校准后上涨概率", marker_color=RED,
    ))
    fig.add_hline(y=0.5, line_color="#9e9e9e", line_dash="dash")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="概率", tickformat=".0%", range=[0, 1])
    return _layout(fig, f"上涨概率（{h} 日，校准前后）", 380)


def _validation_figure(valid: Mapping[int, ValidationResult]) -> go.Figure:
    hs = sorted(valid)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hs, y=[valid[h].direction_hit_rate for h in hs],
        mode="lines+markers", name="方向命中率", line=dict(color=BLUE, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=hs, y=[valid[h].coverage_95 for h in hs],
        mode="lines+markers", name="95%区间覆盖率", line=dict(color=RED, width=2),
    ))
    fig.add_hline(y=0.5, line_color="#9e9e9e", line_dash="dash")
    fig.add_hline(y=0.95, line_color="#9e9e9e", line_dash="dot")
    fig.update_xaxes(title_text="预测期（交易日）", tickmode="array", tickvals=hs)
    fig.update_yaxes(title_text="比率", tickformat=".0%", range=[0, 1])
    return _layout(fig, "Walk-forward 验证：命中率与区间覆盖率", 380)


def _calibration_figure(valid: Mapping[int, ValidationResult]) -> go.Figure:
    fig = go.Figure()
    for h, v in sorted(valid.items()):
        if not v.calibration_curve:
            continue
        x = [c["mean_raw_prob"] for c in v.calibration_curve]
        y = [c["actual_rate"] for c in v.calibration_curve]
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=f"{h}日校准曲线",
        ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="理想校准",
        line=dict(color="#9e9e9e", dash="dash"),
    ))
    fig.update_xaxes(title_text="预测概率", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title_text="实际命中率", tickformat=".0%", range=[0, 1])
    return _layout(fig, "概率校准曲线（贴近虚线才可信）", 380)


def _portfolio_figure(portfolio: Mapping[int, dict]) -> go.Figure:
    hs = sorted(portfolio)
    fig = go.Figure()
    for metric, color, name in [
        ("q05", BLUE, "5% 分位"), ("q50", "#1565c0", "中位数"), ("q95", GREEN, "95% 分位"),
    ]:
        fig.add_trace(go.Scatter(
            x=hs, y=[portfolio[h][metric] for h in hs],
            mode="lines+markers", name=name, line=dict(color=color, width=2),
        ))
    fig.update_xaxes(title_text="预测期（交易日）", tickmode="array", tickvals=hs)
    fig.update_yaxes(title_text="组合收益", tickformat=".1%")
    return _layout(fig, "组合多期预测区间", 380)


def build_forecast_dashboard(bundle: Mapping) -> str:
    diag = dict(bundle["diagnostics"])
    results: Mapping[int, Mapping[str, ForecastResult]] = bundle["results"]
    valid: Mapping[int, ValidationResult] = bundle["validation"]
    infos: list[AssetInfo] = bundle["infos"]
    portfolio: Mapping[int, dict] = bundle["portfolio"]
    pf = portfolio[max(portfolio)]

    charts = [
        ("forecast-interval", _interval_figure(results)),
        ("forecast-prob", _probability_figure(results)),
        ("forecast-valid", _validation_figure(valid)),
        ("forecast-calib", _calibration_figure(valid)),
        ("forecast-portfolio", _portfolio_figure(portfolio)),
    ]
    chart_html = "".join(
        f'<div class="chart">{_fig_html(fig, cid)}</div>' for cid, fig in charts
    )

    hv = max(valid)
    v = valid[hv]
    kpis = "".join([
        _kpi_card("组合预测中位收益", _pct(pf["q50"]), f"{pf['horizon']} 日", "warn"),
        _kpi_card("组合 95% 区间", f"{_pct(pf['q05'])} ~ {_pct(pf['q95'])}", "filtered historical simulation"),
        _kpi_card("组合 VaR95", _pct(pf["var95"]), f"CVaR {_pct(pf['cvar95'])}", "warn"),
        _kpi_card("组合上涨概率", _pct(pf["prob_up_raw"]), "未校准，接近 50% 属正常"),
        _kpi_card(f"{hv}日方向命中率", _pct(v.direction_hit_rate), f"{v.n_predictions} 次样本外预测", "warn"),
        _kpi_card("Brier Score", _num(v.brier_score, 3), "0.25 = 50/50 基线"),
        _kpi_card("95%区间覆盖率", _pct(v.coverage_95), "目标 95%；偏低说明区间偏窄", "warn"),
        _kpi_card("参与资产数", str(sum(1 for i in infos if i.included)), f"共 {len(infos)} 只/只"),
    ])

    cover_rows = "".join(
        f"<tr><td>{html.escape(str(i.symbol))}</td>"
        f"<td>{html.escape(str(i.kind))}</td>"
        f"<td>{html.escape(str(i.source))}</td>"
        f"<td>{html.escape(str(i.start or '—'))}</td>"
        f"<td>{i.observations}</td>"
        f"<td>{'是' if i.lagged else '否'}</td>"
        f"<td>{'纳入' if i.included else '排除'}</td>"
        f"<td>{html.escape(str(i.note))}</td></tr>"
        for i in infos
    )
    cover_table = (
        "<table><thead><tr><th>标的</th><th>类型</th><th>数据源</th><th>起始</th><th>样本数</th>"
        "<th>净值滞后</th><th>状态</th><th>说明</th></tr></thead><tbody>"
        + cover_rows + "</tbody></table>"
    )

    valid_rows = "".join(
        f"<tr><td>{h} 日</td><td>{_pct(x.direction_hit_rate)}</td>"
        f"<td>{_num(x.brier_score, 3)}</td><td>{_pct(x.coverage_95)}</td>"
        f"<td>{_pct(x.vol_mae)}</td><td>{x.interval_scale:.2f}</td><td>{x.n_predictions}</td></tr>"
        for h, x in sorted(valid.items())
    )
    valid_table = (
        "<table><thead><tr><th>预测期</th><th>方向命中率</th><th>Brier</th><th>95%覆盖率</th>"
        "<th>波动MAE</th><th>区间缩放</th><th>样本数</th></tr></thead><tbody>"
        + valid_rows + "</tbody></table>"
    )

    disclaimer = (
        f"数据基准日 {diag.get('as_of')}；预测使用 GARCH(1,1) + filtered historical simulation，"
        "收益均值向 0 收缩 30%。场外基金收益已按 T+1 可得性后移一日。"
        " 本视图输出的是统计条件分布与校准概率，不是涨跌预测；若命中率接近 50%、Brier 接近 0.25，"
        "说明市场接近随机游走，这是诚实结果。免费净值接口无 SLA，历史早期周频数据未参与短期预测。"
        " 不构成投资建议，未连接下单通道。"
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
<title>多资产统计预测 — {html.escape(str(diag.get('as_of')))}</title>
<style>{css}</style><script>{pyo.get_plotlyjs()}</script></head><body>
<header>
  <h1>多资产统计预测视图</h1>
  <p>数据基准日 <b>{html.escape(str(diag.get('as_of')))}</b> · 股票/ETF/场外基金统一建模 ·
     预测期 {', '.join(str(h) for h in sorted(results))} 交易日</p>
</header>
<main>
  <div class="kpis">{kpis}</div>
  <div class="grid">{chart_html}</div>
  {_section('资产覆盖与数据时滞', '场外基金收益按 T+1 可得性后移；被排除的标的显式列出，不做代理替换。', cover_table)}
  {_section('Walk-forward 验证明细', '每个预测点只用过去数据；区间缩放由覆盖率校准得出。', valid_table)}
  <footer>{html.escape(disclaimer)}</footer>
</main></body></html>"""
