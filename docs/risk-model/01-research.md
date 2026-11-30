# 步骤 1 — 调研：经典组合风险模型与开源实现

> 本文件对应任务「调研经典组合风险模型与开源实现」。所有结论均来自公开论文、官方文档或开源仓库，链接与引用附在末尾。
> 调研日期：2026-11-30。

## 1.1 我们到底要预测什么

"投资组合风险预测"在业界有两层含义，本模型两层都做：

| 层次 | 问题 | 本文对应方法 |
|---|---|---|
| **静态风险度量** | 给定当前持仓，未来 1 日/ N 日亏损分布长什么样 | 波动率、历史/参数/ Cornish-Fisher VaR、CVaR/ES、最大回撤 |
| **结构性风险归因** | 风险来自哪只票/哪个行业？组合是否过度集中 | 风险贡献分解、HHI/有效持仓数、分散化比率、相关矩阵、层次聚类 |
| **决策前风险** | 换一个持仓方案，风险会怎样变 | 有效前沿、最小方差/最大夏普/风险平价/HRP、多组合对比、蒙特卡洛与历史压力情景 |

关键立场（来自文献共识）：**均值-方差的理论优雅不等于可用的预测精度**。Michaud (1989) 称均值-方差优化器为"误差最大化器"；DeMiguel, Garlappi & Uppal (2009) 发现朴素 1/N 在多数数据集上跑赢 14 种复杂优化器。因此本模型采取：

- 协方差用 **Ledoit-Wolf 收缩**（LW04）而非裸样本协方差；
- 同时提供 **风险平价 / HRP / 等权** 作为对估计误差不敏感的对冲方案；
- 所有输出带 **数据基准日 `as_of`** 与估计窗口，不把历史统计冒充"今日预测"。

## 1.2 论文与理论脉络

### 1.2.1 均值-方差与有效前沿（奠基）

Markowitz, H. (1952). *Portfolio Selection*. The Journal of Finance, 7(1), 77–91.

资产收益向量 `r ~ (μ, Σ)`，组合权重 `w`，则：

```
E[r_p] = wᵀμ
Var(r_p) = wᵀΣw
```

有效前沿 = 在给定 `wᵀμ` 下最小化 `wᵀΣw` 的权重集合。无约束解析解：

```
A = 1ᵀΣ⁻¹1,  B = 1ᵀΣ⁻¹μ,  C = μᵀΣ⁻¹μ,  D = AC − B²
σ²(m) = (A m² − 2B m + C) / D
w(m)  = Σ⁻¹(1·(C − Bm) + μ·(Am − B)) / D
```

局限：对 `μ` 的估计误差极其敏感（`μ` 的估计误差远大于 `Σ`）。

### 1.2.2 协方差收缩（解决"估计误差放大器"）

Ledoit, O. & Wolf, M. (2004). *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*. Journal of Multivariate Analysis, 88(2), 365–411.

样本协方差在 `N/T` 不小的时候条件数很差、甚至不可逆。LW 给出向单位矩阵缩放版的凸组合：

```
Σ_LW = (1 − δ) S + δ · (tr(S)/N) I
```

其中 `δ ∈ [0,1]` 由数据解析求出（无超参数、无交叉验证），在二次损失下渐近最优。这就是本项目实现的默认协方差估计器（实现时参照 scikit-learn 的 `ledoit_wolf_shrinkage` 公式，纯 numpy 实现，不引入新依赖）。

补充：Chen, Wiesel & Eldar (2010) 的 OAS 收缩在小样本下比 LW 更稳健；本项目把 OAS 一并实现作为可选方法（同为闭式解）。

### 1.2.3 VaR 与 CVaR / Expected Shortfall（尾部风险）

Rockafellar, R. T. & Uryasev, S. (2000). *Optimization of conditional value-at-risk*. Journal of Risk, 2(3), 21–41.
Rockafellar, R. T. & Uryasev, S. (2002). *Conditional value-at-risk for general loss distributions*. Journal of Banking & Finance, 26(7), 1443–1471.

- `VaR_α = inf{ l : P(L > l) ≤ 1−α }`，只看分位点，不关心尾部形状，且不满足次可加性。
- `CVaR_α = E[ L | L ≥ VaR_α ]`，是尾部条件期望，满足一致性风险度量（次可加），对尾部更敏感。

本项目同时给出三种 VaR：

1. **历史模拟**：直接用历史组合收益的经验分位数，无分布假设；
2. **参数法（正态）**：`VaR_α = −(μ_p − z_α σ_p)`，其中 `z_0.95≈1.645`、`z_0.99≈2.326`；
3. **Cornish-Fisher 展开**：用偏度 `S` 与超额峰度 `K` 修正分位数 `z_cf = z + (z²−1)S/6 + (z³−3z)K/24 − (2z³−5z)S²/36`，捕捉肥尾与偏斜（A 股尤其重要）。

### 1.2.4 风险平价与风险贡献

Qian, E. (2005). *Risk parity and diversification*. Journal of Investment Strategies.
Maillard, S., Roncalli, T. & Teïletche, J. (2010). *The Properties of Equally Weighted Risk Contribution Portfolios*. Journal of Portfolio Management.

组合波动的边际贡献 `MC_i = (Σw)_i / σ_p`，component risk `CRC_i = w_i · MC_i`，且 `Σ_i CRC_i = σ_p`（欧拉齐次性）。风险平价令所有 `CRC_i` 相等，不需要预测 `μ`，因而规避了均值估计误差。本模型用乘法迭代求解 long-only 风险平价权重（单调收敛），并输出每个持仓的风险贡献占比。

### 1.2.5 层次风险平价 HRP

Lopez de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out-of-Sample*. Journal of Portfolio Management, 42(4), 59–69.

步骤：用相关距离 `d(i,j) = sqrt((1−ρ_ij)/2)` 做层次聚类 → 按树结构做序列二分 → 每个簇内按簇方差反比分配权重。HRP 不使用 `μ`，也不要求 `Σ` 可逆，对协方差估计误差比均值-方差稳健。本项目用 numpy 实现平均联动聚类 + 二分，作为可选优化方法。

### 1.2.6 其他相关理论（未作为主实现，但作为设计依据）

- Sharpe (1964) CAPM / Lintner (1965)：系统性风险由 β 度量；本模型输出组合相对基准的 β 与跟踪误差。
- Fama & French (1993)：三因子模型说明"行业/风格暴露"是风险来源；本项目用 `stock_basic.industry/sector` 做行业集中度与行业风险贡献聚合。
- Black & Litterman (1992)：用贝叶斯把观点与均衡结合，缓解 `μ` 估计误差；本模型预留 `views` 接口（后续扩展），现阶段不做观点注入。
- Asness, Frazzini & Pedersen (2012)：杠杆风险平价的长期表现；提醒风险平价对融资成本敏感——本项目默认不加杠杆，`Σw = 1`。

## 1.3 开源实现调研

| 仓库 | 借鉴点 | 本项目的取舍 |
|---|---|---|
| [robertmartin8/PyPortfolioOpt](https://github.com/robertmartin8/PyPortfolioOpt) | `expected_returns`、`risk_models`、`EfficientFrontier` 的 API 分层；`clean_weights()` 的阈值清理 | 借鉴分层与 API 命名；不引入依赖，纯 numpy 实现 |
| [dcajasn/Riskfolio-Lib](https://github.com/dcajasn/Riskfolio-Lib) | 26+ 风险度量、风险贡献约束、HRP/HERC、`covar_matrix(method=ledoit/oas/...)`、CDaR/Ulcer | 借鉴度量清单与"风险贡献"思路；CVXPY/scipy 太重，本项目用解析/迭代实现子集 |
| [quantstats/quantstats](https://github.com/quantstats/quantstats) | 回撤、Sortino、Calmar 的口径与可视化排版 | 借鉴指标口径与报告排版 |
| [scikit-learn `covariance/_shrunk_covariance.py`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/covariance/_shrunk_covariance.py) | `ledoit_wolf_shrinkage` / `oas` 的精确闭式公式 | 直接照公式用 numpy 重写，避免新增 sklearn 依赖 |
| [cvxpy/cvxpy](https://github.com/cvxpy/cvxpy) | 凸优化建模范式 | 不引入；用投影梯度与乘法迭代求 long-only 解 |
| [arch (Python)] | GARCH/EWMA 波动率建模 | 采用 EWMA（RiskMetrics 半衰期）作为轻量替代 |

## 1.4 选型结论

1. **数据输入**：本地 DuckDB `kline_daily` 的 `close` 日收益，`stock_basic` 提供行业标签，`index_daily` 提供基准。最新数据日由库内 `MAX(date)` 决定并作为 `as_of` 输出。
2. **协方差默认**：Ledoit-Wolf 收缩；可选样本协方差、EWMA、OAS。
3. **风险度量**：年化波动、历史/参数/Cornish-Fisher VaR(95/99)、CVaR、最大回撤、Sharpe/Sortino/Calmar、β/跟踪误差、HHI/有效持仓数、分散化比率、风险贡献。
4. **决策工具**：有效前沿（解析无约束 + 长仓随机采样近似）、最小方差/最大夏普/风险平价/HRP/等权、多组合对比、历史情景 + 蒙特卡洛。
5. **依赖**：仅用项目已有的 numpy / pandas / plotly；不新增 scipy/sklearn/cvxpy。
6. **可视化**：Plotly 自包含 HTML，离线可打开；复用项目"涨红跌绿"配色约定。

## 1.5 参考文献

1. Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91. doi:10.2307/2975974
2. Ledoit, O. & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411. doi:10.1016/S0047-259X(03)00096-4
3. Chen, Y., Wiesel, A., Eldar, Y. C. & Hero, A. O. (2010). Shrinkage algorithms for MMSE covariance estimation. *IEEE TSP*, 58(10), 5016–5029.
4. Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–41.
5. Rockafellar, R. T. & Uryasev, S. (2002). Conditional value-at-risk for general loss distributions. *Journal of Banking & Finance*, 26(7), 1443–1471.
6. Qian, E. (2005). Risk Parity and Diversification. *Journal of Investment Strategies*.
7. Maillard, S., Roncalli, T. & Teïletche, J. (2010). The Properties of Equally Weighted Risk Contribution Portfolios. *Journal of Portfolio Management*, 36(4), 60–70.
8. Lopez de Prado, M. (2016). Building Diversified Portfolios that Outperform Out-of-Sample. *Journal of Portfolio Management*, 42(4), 59–69.
9. Michaud, R. O. (1989). The Markowitz Optimization Enigma: Is 'Optimized' Optimal? *Financial Analysts Journal*, 45(1), 31–42.
10. DeMiguel, V., Garlappi, L. & Uppal, R. (2009). Optimal versus Naive Diversification. *Review of Financial Studies*, 22(5), 1915–1953.
11. Black, F. & Litterman, R. (1992). Global portfolio optimization. *Financial Analysts Journal*, 48(5), 28–43.
12. Fama, E. F. & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3–56.
13. Jorion, P. (2007). *Value at Risk: The New Benchmark for Managing Financial Risk* (3rd ed.). McGraw-Hill.
