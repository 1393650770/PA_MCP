# 多资产统计预测模型：股票 + 场内 ETF + 场外基金（步骤 10）

> 本文件对应任务「基于我投资的各种基金和股票建立数学模型进行预测」。代码：`src/pa_mcp/risklab/forecast.py`。

## 10.1 先把"预测"说清楚

本模型做的是**统计条件预测**，不是"明天涨不涨"的断言：

| 预测对象 | 输出形式 | 可信度 |
|---|---|---|
| 未来 1/5/20/60 日收益分布 | 分位数区间（5%/50%/95%） | 中（基于历史分布） |
| 未来波动率 | 点预测 + 区间 | 中高（波动比收益可预测得多） |
| 上涨概率 | 校准后的概率 | 低~中（通常接近 50%，这是诚实的） |
| VaR / CVaR | 置信水平下的损失 | 中（尾部估计不稳） |

**基线预期**：方向命中率若长期只有 50%~55%，说明市场接近随机游走，模型没有虚假的优势。任何声称 80% 命中率的收益预测都应先怀疑前视偏差。

## 10.2 三类资产的统一表示

| 类型 | 数据源 | 频率 | 可得时点 | 处理方式 |
|---|---|---|---|---|
| 股票 | 本地 `kline_daily.close` | 日频 | 当日收盘后 | 直接对齐 |
| 场内 ETF | 本地 `kline_daily.close` | 日频 | 当日收盘后 | 与股票同表，按代码识别 |
| 场外基金 | akshare `fund_open_fund_info_em` 单位净值 | 近期日频、早期周频 | **T 日净值 T+1 才公布** | 收益序列整体后移一日；周频段按周收益处理 |

### 10.2.1 净值滞后对齐（防前视偏差的核心）

设场外基金在日 `t` 公布的净值 `NAV_t`，其对应收益 `r_fund,t = NAV_t/NAV_{t-1} − 1` 实际在 `t+1` 才可得。因此预测时点 `T` 可用的最新基金收益是 `r_fund,T−1`。

实现上把基金收益序列整体后移一个交易日，再与股票收益对齐：

```
fund_returns_available[t] = fund_returns_raw[t-1]
```

若不后移，模型会用"明天的净值"预测今天，回测命中率会虚高到离谱——这是最常见的基金回测陷阱。

### 10.2.2 混合频率

历史早期基金净值是周频。对周频收益 `r_w`，转成日等效波动 `σ_d = σ_w / √5`，均值 `μ_d = μ_w / 5`。本报告主要使用近 1~2 年（都是日频），周频段只在数据拼接时做标记，不参与短期预测。

## 10.3 预测模型

### 10.3.1 收益条件预测

```
μ̂_t = shrink · EWMA_mean(r, half_life) + (1 − shrink) · 0
```

默认 `shrink=0.3`、`half_life=60`。向 0 收缩是因为历史均值对未来的预测力极弱（见 `01-research.md` 中 Michaud / DeMiguel 的结论）。

### 10.3.2 波动预测：GARCH(1,1)

```
σ²_t = ω + α·ε²_{t−1} + β·σ²_{t−1},   ω = var_long·(1 − α − β)
```

默认 `α=0.08, β=0.90`（Persistence 0.98，符合金融序列的波动聚集），用 numpy 递归估计，无 arch 依赖。同时提供 EWMA 方差作为对照。

### 10.3.3 分布预测：Filtered Historical Simulation

不用正态假设，而是：

1. 用 GARCH 得到条件波动 `σ_t`
2. 取过去 `W` 日标准化残差 `z_i = (r_i − μ̂_i)/σ_i`
3. 未来收益样本 `r_sim = μ̂_t + σ_t · z_i`（有放回抽样）

这样保留了实际的肥尾与偏度，比参数法更贴近 A 股。

多期（h 日）用 `μ̂·h + σ_t·√h·z` 缩放，并对 h>1 的尾部做经验修正（波动聚集导致 √t 缩放略低估长期尾部，视图会标注）。

### 10.3.4 方向概率与校准

原始概率 `p_raw = fraction(r_sim > 0)` 通常过度自信。做历史分桶校准：

```
在 walk-forward 历史中，按 p_raw 分 10 桶
p_calibrated(bucket) = 该桶中实际上涨的比例
```

预测时把 `p_raw` 映射到所在桶的命中率。这与项目 `PredictionService` 的 `calibrated_probability` 理念一致。

### 10.3.5 组合层预测

用预测的相关矩阵 `R̂` 与预测波动 `σ̂_i` 重构协方差 `Σ̂`，组合 `w` 的 h 日预测：

```
μ_p = wᵀ μ̂ · h
σ_p = √(wᵀ Σ̂ w) · √h
VaR_α = −(μ_p + z_α σ_p)
CVaR_α 用 filtered historical simulation 的组合收益样本计算
```

## 10.4 Walk-forward 验证（不能省）

每个预测时点 `t`：

```
用 [t−lookback, t) 的数据拟合 μ̂, GARCH, 残差库
预测 [t, t+h) 的分布与方向概率
在 t+h 用实际收益检验
```

**评估指标**：

| 指标 | 含义 | 好值 |
|---|---|---|
| `direction_hit_rate` | 预测上涨且实际上涨的比例 | >50% 才有意义 |
| `brier_score` | 概率的均方误差 | 越低越好，0.25 是 50/50 基线 |
| `coverage_95` | 95% 预测区间内实际收益的比例 | 接近 95% |
| `vol_mae` | 波动预测平均绝对误差 | 越低越好 |
| `calibration_curve` | 各概率桶的实际命中率 | 贴近对角线 |

## 10.5 数据覆盖的诚实披露

视图必须列出每个标的：

- 资产类型（股票 / 场内 ETF / 场外基金）
- 数据起止日、样本数
- 是否有时滞（基金）
- 是否纳入了预测（数据不足的标的显式排除）

不能因为某个基金没数据就静默跳过，更不能拿别的基金代理。

## 10.6 论文依据

- Engle, R. F. (1982). *Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation*. Econometrica, 50(4), 987–1007.
- Bollerslev, T. (1986). *Generalized Autoregressive Conditional Heteroskedasticity*. Journal of Econometrics, 31(3), 307–327.
- Hansen, P. R. & Lunde, A. (2005). *A forecast comparison of volatility models*. Journal of Econometrics, 131(1–2), 87–114.（GARCH 与 EWMA 的实证比较）
- Efron, B. (1979). Bootstrap Methods.（filtered historical simulation 基础）
- Brier, G. W. (1950). *Verification of Forecasts Expressed in Terms of Probability*. Monthly Weather Review, 78(1), 1–3.

## 10.7 边界

1. 预测的是**分布与概率**，不是具体点位；方向命中率若接近 50% 是正常结果。
2. 场外基金净值滞后一日，预测天然比股票慢半拍。
3. akshare 免费接口无 SLA，拉取失败时该标的会被排除并明确标注。
4. 模型不包含基本面、新闻、资金流的预测信号；它只用价格/净值序列。要加入这些信号需另建因子模型。
5. 不构成投资建议，不连接下单通道。
