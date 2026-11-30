# 复利引擎：实现、验证与使用（步骤 7）

> 本文件对应任务「复利引擎实现与端到端验证」。代码：`src/pa_mcp/risklab/compound.py`、`compound_viz.py`，入口：`scripts/compound_engine.py`。

## 7.1 模块结构

| 文件 | 职责 |
|---|---|
| `compound.py` | `CompoundConfig`（配置）、`CompoundingEngine`（walk-forward 回测）、`CompoundResult`（结果） |
| `compound_viz.py` | `build_compound_dashboard()`：7 张图 + KPI + 两张明细表 |
| `scripts/compound_engine.py` | CLI：读库 → 四方案对比 → 频率对比 → HTML + JSON |
| `tests/test_compound_engine.py` | 6 项回归 |

## 7.2 配置参数

```python
CompoundConfig(
    rule="risk_parity",          # fixed / fractional_kelly / kelly / risk_parity / target_vol
    initial_capital=100_000,
    lookback=250,                # 每次决策只用过去 250 日
    rebalance_every=21,          # 21=月；1=日；0=不再平衡
    kelly_fraction=0.30,         # 分数 Kelly，避免全 Kelly 的估计误差
    mu_shrink=0.50,              # 对 mu 再打折
    target_vol=0.15,             # 目标波动
    max_weight=0.25,             # 单票上限
    fee_bps=10,                  # 单边万分之十
    exposure_control=True,       # 回撤分级降仓
    dd_warning=0.10, dd_de_risk=0.12, dd_hard_stop=0.15,
    dd_recovery=0.05, recovery_days=20,
    cov_method="ledoit_wolf",
)
```

## 7.3 关键实现细节

1. **walk-forward 循环**：`for t in range(lookback, T)`，窗口 `r.iloc[t-lookback : t]`，决策后立即用 `r[t]` 结算。测试 `test_walkforward_uses_only_past_window` 用探针记录了每次窗口的最后日期，确认等于决策日前一日。
2. **仓位求解**：复用 `PortfolioRiskModel._project_simplex_box` 做 capped-simplex 投影；Kelly 目标函数 `max γ·μ_shrink·μ·w − 0.5 wᵀΣw`；风险平价用乘法迭代。
3. **现金与费用**：未投部分按 `cash_rate_ann` 计息；再平衡按 `turnover × fee_bps` 扣费；降仓触发时立即按比例减仓（不等下次再平衡）。
4. **可比口径的复利分解**：`arithmetic_return_ann = (1+mean_daily)^252 − 1`，`geometric_return_ann = (V_T/V_0)^(252/T) − 1`。若用 `mean×252` 做算术年化，常数收益下也会算出"负波动拖累"，属于口径错误（测试中已固定）。

## 7.4 真实数据验证（2026-11-30）

命令：

```bash
PYTHONPATH=src ./venv/Scripts/python.exe scripts/compound_engine.py \
    --rule risk_parity --lookback 250 --rebalance 21
```

输出：

```
[data] as_of=2026-11-27 rows=702 symbols=6
[rule] fixed             final=106,427 geo=+3.53% drag=0.92% mdd=10.65%
[rule] fractional_kelly  final=102,281 geo=+1.27% drag=1.11% mdd=13.68%
[rule] risk_parity       final=108,019 geo=+4.39% drag=0.95% mdd=10.65%
[rule] target_vol        final=107,944 geo=+4.35% drag=0.93% mdd=10.65%
```

样本外区间约 1.8 年（702 行 − 250 warmup = 452 交易日）。

**结果解读（很重要）**：

- 分数 Kelly 在这段样本里**跑输**固定的风险平价——这正说明 `μ̂` 的估计误差会吃掉 Kelly 的理论优势，与 DeMiguel et al. (2009) 的结论一致。不要把"理论上最优"当成"实盘最好"。
- 风险平价与目标波动几乎重合（期末差 75 元），因为这段样本里目标波动上限没有真正触发额外降仓。
- 波动拖累约 0.9~1.1 个百分点：算术年化看起来比实际复利高约 1%，这正是"看起来赚得多"与"账户实际增长"之间的差额。
- 再平衡频率对比显示日/周/月的几何收益接近，但每日换手约 5 倍、每月约 2.3 倍——**频繁再平衡多付了成本却没换来收益**，月频更划算。

## 7.5 可视化内容

`data/risklab/compound_engine_report.html`（自包含，离线可打开）含：

1. 资金曲线（四方案叠加，walk-forward 样本外）
2. 回撤对比
3. 复利分解（算术收益 / 几何收益 / 波动拖累）
4. 仓位漂移与回撤降仓（堆叠仓位 + 暴露系数）
5. 再平衡频率：收益 vs 累计换手
6. 日收益分布
7. 持仓权重热力图
8. 方案对比表 + 最近再平衡记录表

## 7.6 测试

`tests/test_compound_engine.py` 6 项：

- 常数收益下精确复利（验证连乘数学与拖累为 0）
- 买入持有了单资产精确复利
- walk-forward 无前视偏差（窗口末日 = 决策前一日）
- 几何 ≤ 算术、拖累非负、暴露在 [0,1]、权重和≈暴露
- 四方案 / 五频率对比结构正确
- HTML 视图渲染

全量相关回归：

```bash
./venv/Scripts/python.exe -m pytest tests/test_risklab.py tests/test_compound_engine.py \
    tests/test_docs_tools_sync.py tests/test_realtime.py -q
```

## 7.7 怎么用与下一步

```bash
# 用你自己关注的标的
./venv/Scripts/python.exe scripts/compound_engine.py \
    --symbols "600519,510300,518880" \
    --rule fractional_kelly --kelly-fraction 0.25 \
    --lookback 250 --rebalance 21 --fee-bps 10
```

当前引擎**只做离线回测与可视化，不会下单**。要走到实盘，按顺序：

1. 用更长历史（5~10 年）和多组参数做稳健性检验，确认不是样本偶然；
2. 纸面账户（`place_order` 默认 paper）跟踪至少数周，比较实际成交与回测假设；
3. 用户明确确认后，才考虑 QMT 实盘开关，并设置单票上限、总仓上限、日亏损上限。

**再次强调**：没有正期望收益源，复利引擎只会更高效地亏钱。它的价值在于把已有优势转化成更稳的几何增长，并诚实地告诉你波动拖累与回撤代价。
