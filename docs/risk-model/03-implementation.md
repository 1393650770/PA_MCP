# 步骤 3 — 代码实现说明

> 本文件对应任务「实现数学模型」。代码位置：`src/pa_mcp/risklab/`，CLI：`scripts/portfolio_risk_lab.py`。
> 目标：不新增任何第三方依赖（只用项目已有的 numpy / pandas / plotly）。

## 3.1 模块划分

| 文件 | 职责 | 关键函数 / 类 |
|---|---|---|
| `data.py` | 从本地库构造对齐收益面板 | `ReturnPanel`, `load_returns()`, `sector_map()`, `from_returns_frame()` |
| `estimation.py` | 收益/协方差估计 | `expected_returns()`, `covariance()`, `correlation_matrix()` |
| `measures.py` | 风险度量与分解 | `var_historical()/cvar_historical()`, `var_cornish_fisher()`, `max_drawdown()`, `risk_contributions()` |
| `model.py` | 组合分析与优化主模型 | `PortfolioRiskModel`, `RiskReport`, `OptimizationResult` |
| `viz.py` | 自包含 HTML 视图 | `build_dashboard()` |
| `__init__.py` | 对外 API | 统一导出 |

## 3.2 数据入口：`load_returns`

```python
panel = load_returns(
    symbols="600519,000001,510300",
    lookback=500,
    end_date=None,
    min_rows=60,
    store=None,          # 测试时注入临时 DuckDBStore
    max_abs_return=1.0,
)
```

实现要点：

1. **不直接 `duckdb.connect()`**：生产库是 gateway 模式，单进程独占文件；统一走 `DuckDBStore.query_df()`。
2. **SQL 参数化**：`symbol IN (?,?,?)`，避免字符串拼接注入。
3. **共同交易日对齐**：先取最近 `lookback` 个交易日，再 `pivot`，最后 `dropna(how="any")`；避免不同步收益造成的伪相关。
4. **异常过滤**：`close>0 AND volume>0`；单日 `|r|>100%` 视为除权/坏数据。
5. **透明降级**：库里没有的标的从 `symbols` 中自然消失；`dropped` 记录有效样本不足的标的。
6. **`as_of`**：取面板最后一个交易日，所有输出携带。

## 3.3 协方差估计：`covariance`

```python
cov_ann, info = covariance(returns_df, method="ledoit_wolf", annualize=True)
```

- `sample`：`XᵀX/T`（分母用 T，与 LW/OAS 闭式公式一致）。
- `ewma`：权重 `λ^{T−t}`，`λ=0.5^(1/half_life)`；协方差 = `Σ w_t x_t x_tᵀ`。
- `ledoit_wolf`：完整实现 LW04 的收缩强度闭式解，逐行对应 scikit-learn `_shrunk_covariance.py:ledoit_wolf_shrinkage`，但不引入 sklearn。
- `oas`：Chen et al. (2010) Eq.23 的闭式收缩强度。
- 返回值 `info` 含 `shrinkage`、`condition_number`、`min_eigenvalue`，视图里会展示，便于判断估计质量。

## 3.4 主模型：`PortfolioRiskModel`

```python
model = PortfolioRiskModel(
    panel,
    cov_method="ledoit_wolf",
    mu_method="hist",
    rf_ann=0.02,
    benchmark=bm_series,   # 可选，sh000001 日收益
    seed=42,
)
rep = model.analyze({"600519": 0.4, "000001": 0.6}, name="我的持仓")
```

### 3.4.1 `analyze()` 返回的 `RiskReport`

- `weights`：归一化后的权重（缺失补 0）
- `metrics`：全部风险指标（见 `docs/risk-model/02-model-design.md` §2.4）
- `contributions`：逐标的 `marginal / component_vol / pct`
- `sector_contributions`：按行业聚合的风险占比
- `returns / nav / drawdown`：历史序列，供出图

### 3.4.2 权重归一化的防御逻辑

`normalize_weights()` 做四件事：缺失标的补 0、负值截断、`max_weight` 截断、重新归一化。这样即使调用方传了不存在的代码或权重和不为 1，也不会静默产生错误结果。

### 3.4.3 优化器实现细节

- **投影到 capped simplex**：二分求 λ，`wᵢ = clip(vᵢ−λ, 0, cap)`，精度 80 次迭代；这是所有 long-only 优化器的公共底座。
- **最小方差**：投影梯度，步长 `1/(2λ_max)`，`λ_max` 取协方差最大特征值。
- **最大夏普**：Sharpe 的分母不可导，改为在 `λ∈[0.05,50]` 对数网格上解 `max μ·w − λ·wᵀΣw`，再取 Sharpe 最大者。
- **风险平价**：乘法迭代 `wᵢ ← wᵢ·(bᵢ/RCᵢ)^0.5`，每次投影；目标 `bᵢ=1/N`。测试中无上限时各资产 RC 差异 <0.05。
- **HRP**：纯 numpy 平均联动聚类（相关距离 `√((1−ρ)/2)`）→ 序列二分 → 按簇方差反比分配。

### 3.4.4 有效前沿

- 解析解用 `np.linalg.pinv`，应对 `Σ` 近奇异；`D=AC−B²` 接近 0 时跳过。
- 长仓前沿用 Dirichlet 随机采样 + 投影 + 收益分箱取最小波动点，比解析解更贴近可交易约束。

### 3.4.5 压力测试与蒙特卡洛

- 压力测试用对数收益滚动窗口找真实历史最差窗口，避免"编造情景"；自定义冲击支持 `market` / `sector:XXX` / 具体代码。
- 蒙特卡洛支持 `bootstrap`（整行抽样，保留横截面相关）、`normal`、`student_t`（ν=5）；固定 seed 保证可复现。

## 3.5 CLI：`scripts/portfolio_risk_lab.py`

一次调用完成：读库 → 建模 → 多组合对比 → 优化 → 前沿 → 压力 → 蒙特卡洛 → 输出 HTML + JSON。

```bash
./venv/Scripts/python.exe scripts/portfolio_risk_lab.py --preset multi_asset
./venv/Scripts/python.exe scripts/portfolio_risk_lab.py \
  --symbols "600519,000001,510300,518880" \
  --portfolio '{"集中":{"600519":0.7,"000001":0.3},"等权":{}}' \
  --cov-method ledoit_wolf --lookback 500
```

内置预设（都使用本地库里真实存在的代码）：

- `blue_chip`：集中蓝筹 / 银行防御 / 分散蓝筹
- `multi_asset`：全股票集中 / 股债ETF均衡 / 跨资产分散
- `etf`：宽基集中 / 行业集中 / 跨资产ETF

输出：

- `data/risklab/portfolio_risk_report.html`（自包含，离线打开）
- `data/risklab/portfolio_risk_report.json`（所有指标明细，便于二次分析）

## 3.6 回归测试

`tests/test_risklab.py` 共 12 项，全部使用固定种子的合成数据，不依赖本地库：

- 四种协方差的对称性 / PSD / 收缩系数范围
- 年化换算
- 组合收益/波动与矩阵公式一致
- 风险贡献加总为 1、行业聚合加总为 1
- VaR < CVaR、99% VaR > 95% VaR、Cornish-Fisher 有限
- 回撤计算
- 五种优化器的权重和与上限约束
- 最小方差波动不高于等权
- 风险平价贡献均衡
- 前沿形状
- 压力情景自定义冲击
- 蒙特卡洛可复现
- 多组合对比与 HTML 生成

运行：

```bash
./venv/Scripts/python.exe -m pytest tests/test_risklab.py -q
```

## 3.7 已知取舍

1. 不引入 `scipy/cvxpy/sklearn`：换取零新依赖，代价是优化用迭代近似而非精确 QP/SOCP；对 N≤60 的组合足够。
2. 均值估计误差没有 Black-Litterman 观点注入；`μ` 只作为参考，不承诺预测收益。
3. VaR/CVaR 是历史条件估计；样本少于 250 日时尾部估计不稳定，视图会显示 `observations`。
4. 不含交易成本、税费、涨跌停/停牌约束；这是风险模型而非执行回测。
