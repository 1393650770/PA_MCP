# 投资组合风险预测模型 — 文档索引

本目录按实施顺序记录了完整过程，每一步都有独立文档：

| 步骤 | 文档 | 内容 |
|---|---|---|
| 1 | [01-research.md](01-research.md) | 经典论文、理论脉络、开源仓库调研与选型结论 |
| 2 | [02-model-design.md](02-model-design.md) | 数学模型的完整公式与推导（收益估计、协方差收缩、VaR/CVaR、风险贡献、优化、压力测试、蒙特卡洛） |
| 3 | [03-implementation.md](03-implementation.md) | 代码结构、接口签名、算法实现细节、测试清单、已知取舍 |
| 4 | [04-visualization.md](04-visualization.md) | 8 张图表的含义与读法、配色、防呆口径 |
| 5 | [05-usage-and-validation.md](05-usage-and-validation.md) | CLI/API 用法、真实数据端到端验证结果、决策建议与局限 |
| 6 | [06-compound-engine.md](06-compound-engine.md) | 复利引擎数学模型：几何增长/波动拖累、Kelly 仓位、再平衡、回撤降仓、walk-forward |
| 7 | [07-compound-validation.md](07-compound-validation.md) | 复利引擎实现细节、真实数据验证结果、可视化内容、通往实盘的前提条件 |
| 8 | [08-financial-decisions.md](08-financial-decisions.md) | 重大财务决策注入模型：决策类型、历史反事实与未来情景的数学定义 |
| 9 | [09-decision-validation.md](09-decision-validation.md) | 决策模拟器实现、真实数据验证、结果解读与边界 |
| 10 | [10-multiasset-forecast.md](10-multiasset-forecast.md) | 多资产统计预测模型：股票/ETF/场外基金统一建模、净值滞后对齐、GARCH + FHS、概率校准 |
| 11 | [11-multiasset-validation.md](11-multiasset-validation.md) | 多资产预测实现、真实数据验证、诚实的命中率与覆盖率解读 |
| 12 | [12-lifecycle-model.md](12-lifecycle-model.md) | 财务生命周期统一模型：资产+负债+重大财务行为的事件体系与月度模拟 |
| 13 | [13-lifecycle-validation.md](13-lifecycle-validation.md) | 生命周期模型实现、真实验证、收支结构诊断与边界 |

## OpenClaw（龙虾）接入

这五套模型已注册成 MCP 工具（加上原有工具共 128 个），OpenClaw 的 agent 可直接调用：

- `risk_portfolio_analyze` — 组合风险分析
- `risk_compound_forecast` — 复利引擎
- `risk_decision_impact` — 财务决策影响
- `risk_multiasset_forecast` — 多资产预测
- `risk_lifecycle_forecast` — 财务生命周期

配置在 `~/.openclaw/openclaw.json` 的 `mcp.servers.pa-mcp`（stdio 启动 `python -m pa_mcp.server`）。
每次新会话 OpenClaw 会重新拉起 MCP 进程并自动加载最新工具；已在运行的会话需要新开一个才能看到新工具。
工具清单由 `tests/test_docs_tools_sync.py` 与 `docs/mcp-tools.md` 双向锁定，新增工具必须同步文档。

## 一句话总览

用本地 `kline_daily` 构造对齐日收益 → Ledoit-Wolf 收缩协方差 → 对任意持仓组合计算波动/VaR/CVaR/回撤/风险贡献 → 用有效前沿、风险平价、HRP、压力测试、蒙特卡洛做多组合对比 → 输出自包含 HTML 视图。

## 最快上手

```bash
cd D:\Project\AI\PA_MCP\PA_MCP
./venv/Scripts/python.exe scripts/portfolio_risk_lab.py --preset multi_asset
start data\risklab\portfolio_risk_report.html

# 复利引擎（walk-forward 样本外）
./venv/Scripts/python.exe scripts/compound_engine.py
start data\risklab\compound_engine_report.html

# 重大财务决策影响（历史反事实 + 未来 5 年）
./venv/Scripts/python.exe scripts/decision_impact.py
start data\risklab\decision_impact_report.html

# 多资产统计预测（股票 + ETF + 场外基金）
./venv/Scripts/python.exe scripts/multiasset_forecast.py
start data\risklab\multiasset_forecast.html

# 财务生命周期（资产 + 负债 + 重大财务行为）
./venv/Scripts/python.exe scripts/lifecycle_forecast.py
start data\risklab\lifecycle_forecast.html
```

更多用法见 [05-usage-and-validation.md](05-usage-and-validation.md)、[07-compound-validation.md](07-compound-validation.md)、[09-decision-validation.md](09-decision-validation.md)、[11-multiasset-validation.md](11-multiasset-validation.md) 与 [13-lifecycle-validation.md](13-lifecycle-validation.md)。
