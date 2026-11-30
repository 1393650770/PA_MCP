# 复利引擎：数学模型与实现（步骤 6）

> 本文件对应任务「建立自己的复利引擎」。代码：`src/pa_mcp/risklab/compound.py`，入口：`scripts/compound_engine.py`。
> 重要前提写在最前面：**复利引擎不创造 alpha**。它只决定"在已有策略优势下投多少、何时再平衡、何时降仓"，把算术收益尽量完整地转化成几何增长。

---

## 6.1 为什么"赚了 10% 又亏 10%"不等于不赚不亏

复利的数学本质是连乘：

```
V_T = V_0 · ∏_{t=1}^{T} (1 + r_{p,t})
g   = (V_T / V_0)^(1/Y) − 1,        Y = T/252（年数）
```

若日收益近似正态 `r ~ N(μ, σ²)`，则

```
E[ln(1+r)] ≈ μ − σ²/2
g ≈ μ − σ²/2
```

这就是**波动拖累（variance drag）**：算术平均收益 μ 相同的两个策略，波动大的那个复利更慢。

示例：μ=20%、σ=40% 时，近似几何收益 `20% − 8% = 12%`；σ=20% 时是 `20% − 2% = 18%`。**降波动本身就是提升复利**。这是复利引擎与单纯"追收益"最根本的区别。

引擎输出的 `arithmetic_return`、`geometric_return`、`variance_drag` 三项会并列展示，避免把算术收益误当成实际到手的复利。

## 6.2 仓位规则（决定复利速度的核心变量）

记某个再平衡时点，用**历史窗口**估计出的 `μ̂, Σ̂`（年化），仓位向量 `f`（`0≤fᵢ≤cap`, `Σfᵢ≤1`，剩余为现金）。

### 6.2.1 固定权重 `fixed`
`f = w_target`，不随估计变化。作为基线，也用于 ETF 资产配置。

### 6.2.2 Kelly 公式 `kelly`
连续近似下，最大化长期几何增长率：

```
f* = Σ̂⁻¹ μ̂
```

这是"全 Kelly"，对 `μ̂` 误差极度敏感（文献一致结论）。实际必须使用分数 Kelly：

```
f = γ · f*,      γ ∈ (0, 1]
```

默认 `γ=0.3`。引擎还允许对 μ 做收缩：`μ̂_used = μ̂ · μ_shrink`（默认 0.5），进一步抑制估计噪声。

求解用项目已有的 capped-simplex 投影梯度（见 §3.4.3），保证不加杠杆、单票有上限。

### 6.2.3 风险平价 + 目标波动 `risk_parity_vol`
不依赖 μ，先用 `risklab.optimize("risk_parity")` 得 `w_RP`，再按目标波动缩放：

```
σ_RP = √(w_RPᵀ Σ̂ w_RP)
L    = min(1, σ_target / σ_RP)      # 不加杠杆时 L≤1
f    = L · w_RP
```

这是最适合"没有可靠 alpha 预测"情形的规则：只控制风险预算，不赌方向。

### 6.2.4 目标波动 `target_vol`
给定当前组合估计波动 `σ_p`：

```
f = min(1, σ_target / σ_p) · w_base
```

`w_base` 可以是固定权重或风险平价权重。波动升高时自动降仓，是"波动目标策略"的核心。

## 6.3 再平衡（把复利路径锁住）

两次再平衡之间，持仓市值随各自收益漂移：

```
vᵢ ← vᵢ · (1 + rᵢ,t)
```

再平衡日把权重拉回目标：

```
V  = Σᵢ vᵢ
vᵢ_new = V · fᵢ
turnover = (1/V) · Σᵢ |vᵢ_new − vᵢ|
cost = V · turnover · fee_bps / 10000
```

频率选择是权衡：

- 日再平衡：紧密跟踪目标风险，但交易成本高；
- 月/季再平衡：成本低，但权重漂移会让实际风险偏离目标；
- 不再平衡：让赢家跑，但集中度会失控。

引擎支持 `daily / weekly / monthly / quarterly / never` 五档，并输出对比。

## 6.4 回撤降仓（保护复利的连续性）

复利最怕大回撤：`−50%` 需要 `+100%` 才能回本。引擎内置分级降仓（与项目 `RiskGuard` 口径一致）：

```
若 dd ≥ warning(0.10)   → exposure = 0.7
若 dd ≥ de_risk(0.12)   → exposure = 0.5
若 dd ≥ hard_stop(0.15) → exposure = 0.2
若 dd ≤ recovery(0.05) 且连续 recovery_days 日 → exposure 逐步恢复至 1
```

实际仓位 `f_actual = exposure · f`，未投部分按现金收益 `rf_cash`（默认 0）计息。

**注意**：回撤降仓是右侧机制，会牺牲部分反弹收益；它的价值在于降低"永久性损失"概率，不是提高短期收益。

## 6.5 Walk-Forward：避免前视偏差（最关键的实现约束）

**绝不能用全样本估计的 μ/Σ 再回测同一段样本**——那是"上帝视角"，结果不可信。引擎采用滚动样本外：

```
for 每个再平衡点 t:
    估计窗口 = [t − lookback, t)          ← 只用过去
    μ̂, Σ̂ = estimate(估计窗口)
    f_t   = position_rule(μ̂, Σ̂) · exposure_t
    应用到 [t, t + rebalance_every)
```

- `warmup = lookback`（默认 250 日）
- 前 `lookback` 天不产生交易，只积累估计样本
- 每个再平衡点都会重新估计并重新决策

这样得到的资金曲线才是"当时真的能做出来的决策"。

## 6.6 输出指标

| 指标 | 含义 |
|---|---|
| `final_value` | 期末资金 |
| `geometric_return_ann` | 年化几何收益（真正到手的复利） |
| `arithmetic_return_ann` | 把算术平均日收益复利 252 天的结果（与几何收益可比口径；不是简单的 `mean×252`） |
| `variance_drag` | 两者之差，波动拖累；常数收益下应为 0，波动越大越正 |
| `annual_vol` | 实现波动 |
| `sharpe / sortino / calmar` | 风险调整收益 |
| `max_drawdown / underwater_days` | 最大回撤 / 最长水下天数 |
| `turnover_total / fees_total` | 累计换手 / 交易成本 |
| `rebalance_count` | 再平衡次数 |
| `exposure_avg` | 平均仓位（降仓机制是否频繁触发） |

## 6.7 文档与论文依据

- Kelly, J. L. (1956). *A New Interpretation of Information Rate*. Bell System Technical Journal, 35(4), 917–926.
- Cover, T. M. (1991). *Universal Portfolios*. Mathematical Finance, 1(1), 1–29.（复利与再平衡的理论联系）
- MacLean, L. C., Thorp, E. O. & Ziemba, W. T. (2011). *The Kelly Capital Growth Investment Criterion*. World Scientific.
- DeMiguel, Garlappi & Uppal (2009)：等权/简单规则在样本外常优于复杂优化 —— 这是默认 `γ=0.3` 分数 Kelly 与提供固定基线的依据。
- 项目内 `RiskGuard` 的回撤阈值（0.10 / 0.12 / 0.15）与 `docs/risk-model/01-research.md` 的风险度量文献。

## 6.8 执行路径（必须先确认才启用）

项目已有 `broker_status` / `place_order`，默认 paper 账户。复利引擎到实盘需要三步：

1. **离线验证**：本引擎跑 walk-forward，确认几何收益/回撤可接受；
2. **纸面跟踪**：把每日目标仓位写入 paper 账户，观察至少数周；
3. **实盘开关**：用户明确确认后才切 QMT，且必须设置单票上限、总仓上限、日亏损上限。

本任务**只完成第 1 步**。不会自动下单。
