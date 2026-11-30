# 步骤 5 — 使用、验证与结论

> 本文件对应任务「编写逐步文档并端到端验证交付」。

## 5.1 快速开始（Windows）

```bash
cd D:\Project\AI\PA_MCP\PA_MCP

# 1) 跑内置预设（本地库真实数据）
./venv/Scripts/python.exe scripts/portfolio_risk_lab.py --preset multi_asset

# 2) 自定义标的与组合
./venv/Scripts/python.exe scripts/portfolio_risk_lab.py ^
  --symbols "600519,000001,510300,518880" ^
  --portfolio "{\"集中\":{\"600519\":0.7,\"000001\":0.3},\"等权\":{}}" ^
  --cov-method ledoit_wolf --lookback 500 --mc-sims 5000

# 3) 打开视图
start data\risklab\portfolio_risk_report.html

# 4) 回归测试
./venv/Scripts/python.exe -m pytest tests/test_risklab.py -q
```

产物：

| 文件 | 内容 |
|---|---|
| `data/risklab/portfolio_risk_report.html` | 自包含可视化视图（约 5 MB，离线可打开） |
| `data/risklab/portfolio_risk_report.json` | 全部指标的结构化明细 |

## 5.2 Python API 示例

```python
import sys
sys.path.insert(0, r"D:/Project/AI/PA_MCP/PA_MCP/src")

from pa_mcp.risklab import load_returns, PortfolioRiskModel, build_dashboard

panel = load_returns("600519,000001,510300,518880", lookback=500)
model = PortfolioRiskModel(panel, cov_method="ledoit_wolf")

rep = model.analyze({"600519": 0.4, "000001": 0.3, "510300": 0.2, "518880": 0.1})
print(rep.metrics["var_95_hist"], rep.contributions["pct"])

opt = model.optimize("risk_parity", max_weight=0.4)
frontier = model.efficient_frontier(n_samples=4000)
stress = model.stress_test(rep.weights, shocks={"market": -0.10})
mc = model.monte_carlo(rep.weights, n_sim=10000, horizon=20)
```

## 5.3 真实数据端到端验证（2026-11-30）

运行命令：

```
python scripts/portfolio_risk_lab.py --preset multi_asset --lookback 500 \
    --frontier-samples 3000 --mc-sims 5000
```

实际输出：

```
[data] as_of=2026-11-27 rows=499 symbols=9
[model] primary=全股票集中 vol=21.11% VaR95=1.98% CVaR95=3.17%
[output] html=.../data/risklab/portfolio_risk_report.html
[output] json=.../data/risklab/portfolio_risk_report.json
```

纳入的 9 只标的：`002594, 300750, 510300, 512800, 512820, 515180, 518880, 600519, 159934`，
包含个股、宽基 ETF、行业 ETF、黄金 ETF、红利 ETF。

检查项：

- [x] 页面含 8 张图表（有效前沿、组合对比、风险贡献、相关矩阵、收益分布、净值回撤、压力测试、蒙特卡洛）
- [x] 页头标注 `as_of=2026-11-27`，没有把旧数据说成今日行情
- [x] 风险贡献按标的与行业两个维度加总均为 100%
- [x] 三种优化器（最小方差 / 风险平价 / HRP）权重和为 1、无负权重、不超 40% 上限
- [x] 有效前沿同时给出解析解与长仓采样解
- [x] 压力测试能定位到真实历史最差 5 日窗口（而非编造情景）
- [x] 蒙特卡洛可复现（固定种子）
- [x] `tests/test_risklab.py` 12 项全部通过

## 5.4 结果怎么用于决策

1. **先看风险贡献表**：红柱（风险）远高于蓝柱（仓位）的标的是首要降险对象。
2. **再看相关矩阵**：如果组合内高相关，换成低相关资产比单纯减仓更有效。
3. **对比三种优化权重**：若风险平价/HRP 的 VaR 与 CVaR 明显低于当前组合，可考虑调仓；但注意这些优化没有考虑交易成本与流动性。
4. **压力测试**：若最差历史窗口亏损超过可承受范围，应降低整体仓位，而不是只换标的。
5. **蒙特卡洛**：看亏损概率与跌超 10% 概率，作为持有周期的心理与仓位预期。

## 5.5 局限与后续

- 使用日频收盘价，未包含盘中实时价格；实时告警请用项目已有的 `realtime_quotes` / `realtime_monitor`。
- `μ` 是历史均值，预测能力弱；模型重点在**风险度量与结构归因**，不在收益预测。
- 无 Black-Litterman 观点注入、无交易成本、无涨跌停约束。
- 协方差存量窗口固定；若市场制度切换（牛熊转换），EWMA 或更短窗口可能更合适。
- 如需精确 QP/SOCP（如带基数约束、行业上限、跟踪误差约束），可在现有 API 上接 `cvxpy`，但需要新增依赖。
- 后续可把 `build_dashboard()` 的图接入 `charts.render.render_async()`，生成 PNG 供 QQBot 定时推送。

## 5.6 文档索引

| 步骤 | 文档 |
|---|---|
| 1 调研 | `docs/risk-model/01-research.md` |
| 2 数学模型 | `docs/risk-model/02-model-design.md` |
| 3 代码实现 | `docs/risk-model/03-implementation.md` |
| 4 可视化视图 | `docs/risk-model/04-visualization.md` |
| 5 使用与验证 | `docs/risk-model/05-usage-and-validation.md`（本文件） |

## 5.7 参考论文与开源仓库

见 `docs/risk-model/01-research.md` §1.2 ~ §1.5。
