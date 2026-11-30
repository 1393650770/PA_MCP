# 重大财务决策注入模型（步骤 8）

> 本文件对应任务「用重大财务决策做参数，看未来几年的影响」。代码：`src/pa_mcp/risklab/decisions.py`，入口：`scripts/decision_impact.py`。

## 8.1 问题定义

用户真正想问的是这类问题：

- "如果我在 2025 年 7 月追加 20 万本金，今天账户会是多少？"
- "如果我把单票上限从 25% 降到 15%，未来 5 年的最大回撤能降多少？"
- "如果我每年抽出 10 万买房，复利链条断掉多少？"
- "如果我把再平衡从每月改成每季度，扣掉成本后到底划不划算？"

这些问题的共同结构：**在时点 τ 注入一个事件，改变资金或策略参数，比较"有该决策"与"无该决策"两条路径的差异**。

必须明确一件事：模型回答的是"在给定行情路径下，这个决策的后果是什么"，**不是**"这个决策会不会让你赚钱"。行情路径要么用真实历史（历史反事实），要么用历史统计生成的情景（未来模拟），都不包含预测 alpha。

## 8.2 决策类型（参数化）

记决策 `d = (τ, kind, value)`，生效日为 τ，之后所有决策按新参数执行。

| kind | 参数 | 含义 |
|---|---|---|
| `capital_injection` | 金额（元）或 `pct`（按当时账户价值的比例） | 追加本金，现金增加，下一再平衡日铺开 |
| `capital_withdrawal` | 金额或比例 | 抽出资金（买房、消费）；现金不足时按比例减仓 |
| `weight_shift` | `{symbol: weight}` | 重大调仓：立即切换到新目标结构（`rule=fixed`） |
| `max_exposure` | 0~1 | 总仓位上限，如从 100% 降到 60%（重大避险决策） |
| `max_weight` | 0~1 | 单票上限，如从 25% 降到 15% |
| `rebalance_every` | 交易日数 | 再平衡频率变更，0=不再平衡 |
| `target_vol` | 年化波动 | 目标波动策略的波动预算变更 |
| `fee_bps` | 基点 | 交易成本变更（换券商/换通道） |
| `dd_policy` | `{warning, de_risk, hard_stop}` | 回撤降仓阈值变更 |

决策可以叠加多个，按日期顺序生效，同一日多个决策依次应用。

### 资金类决策的精确处理

设决策日账户总价值 `V`，持仓市值 `H`，现金 `C`（`V=H+C`）。

**注资** `a`（元）：
```
C ← C + a,   V ← V + a
```
**撤资** `a`（元）：
```
若 C ≥ a:  C ← C − a
否则:      scale = (V − a) / V,  H ← H·scale,  C ← C·scale
```
撤资会同时缩小后续所有复利基数——这是"复利链条被打断"的数学表达。

## 8.3 评估路径一：历史反事实（真实行情，可信度最高）

决策发生在历史某日 τ：

```
基准路径：cfg 全程不变，walk-forward 到 as_of
决策路径：τ 之前与基准完全相同；τ 处应用 d；之后按新 cfg 继续 walk-forward
```

两条路径使用**同一段真实行情、同一个估计窗口规则**，唯一差异是决策本身。因此：

```
ΔV = V_decision(as_of) − V_baseline(as_of)
```

这是**因果归因**：差异只可能来自决策，不可能来自行情不同。

限制：只有一条历史路径。如果那段行情恰好特殊（比如注资后正好赶上大跌），结论不具普遍性。

## 8.4 评估路径二：未来情景模拟（分布，而非单点）

从 `as_of` 起生成未来 `Y` 年（默认 5 年，即 1260 个交易日）的路径。

**收益路径生成**：对历史收益矩阵做整行 bootstrap（保留当日横截面相关性）。

```
for t in 1..T:
    抽取历史日索引 i_t ~ Uniform{1..T_hist}
    r_t^{future} = r_{i_t}
```

可选块 bootstrap（连续抽 `block` 天）以保留短期序列相关，避免把波动聚集性洗掉。

**配对比较（paired）**：基准与决策使用**完全相同的随机路径**，只在决策触发点分叉。这样两者的差异只来自决策，蒙特卡洛噪声被抵消，比较效率远高于各跑各的。

**参数假设**：未来路径上每个再平衡点使用 `as_of` 时点估计的 `μ̂, Σ̂`（稳态假设），不在模拟中重新估计。这是有意的简化——在模拟中反复重估会让计算量爆炸，而且会把"估计噪声"与"决策效果"混在一起。文档与视图都会标注这一假设。

**输出分布指标**（对每个方案）：

- 终值 `P05 / P50 / P95 / mean`
- `P(终值 ≥ target)`：达成用户设定目标资金的概率
- `P(终值 < 初始资金)`：亏损概率
- 最大回撤的 `P50 / P95`
- 中位数路径与 5%~95% 分位数带

**决策效果**：
```
Δmedian = median(V_decision) − median(V_baseline)
ΔP(target) = P_decision(target) − P_baseline(target)
```

## 8.5 为什么不能只报一个"预计收益"

未来 5 年的终值分布通常极宽。假设年化几何收益 5%、波动 15%，5 年后终值的 5%~95% 区间可能从 7 万到 20 万（起点 10 万）。报一个"预计 12.8 万"会严重误导。

因此本模型**必须**输出分布与概率，并明确：

- 任何单一路径都不代表未来；
- 达成目标概率是"在历史统计所描述的世界里"的概率，不是现实世界的预测；
- 历史 bootstrap 无法产生历史上没出现过的极端事件（黑天鹅），所以尾部风险被低估。

## 8.6 使用示例

```python
from pa_mcp.risklab import DecisionSimulator, FinancialDecision, CompoundConfig

decisions = [
    FinancialDecision("2025-07-01", "capital_injection", 200_000, "追加本金"),
    FinancialDecision("2025-10-15", "max_weight", 0.15, "降低单票集中度"),
    FinancialDecision("2026-01-05", "rebalance_every", 63, "改为季度再平衡"),
]

sim = DecisionSimulator(panel, CompoundConfig(rule="risk_parity"))

# 历史反事实
impact = sim.historical(decisions)

# 未来 5 年（决策按相对年份映射到未来路径）
future = sim.forward(decisions, years=5, n_sim=3000, target_value=500_000)
```

## 8.7 论文与方法依据

- 事件研究法（Event Study）的"反事实对照"思想：MacKinlay, A. C. (1997). *Event Studies in Economics and Finance*. Journal of Economic Literature, 35(1), 13–39.
- Bootstrap 方法：Efron, B. (1979). *Bootstrap Methods: Another Look at the Jackknife*. Annals of Statistics, 7(1), 1–26.
- Block bootstrap 保留序列相关：Künsch, H. R. (1989). *The Jackknife and the Bootstrap for General Stationary Observations*. Annals of Statistics, 17(3), 1217–1241.
- 复利与波动拖累：见 `06-compound-engine.md` §6.1。
- 前视偏差防守：见 `06-compound-engine.md` §6.5。

## 8.8 边界与免责

1. 不预测具体证券涨跌；所有未来结论都是历史统计情景。
2. 不考虑税费差异（如资本利得税）、流动性冲击、涨跌停无法成交。
3. 历史 bootstrap 的低估尾部风险问题无法通过增加模拟次数解决，需要压力情景补充。
4. **本任务仍不连接任何下单通道**；决策模拟是决策辅助，不是执行。
