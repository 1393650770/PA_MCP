# 重大财务决策：实现与验证（步骤 9）

> 本文件对应任务「决策模拟器实现与端到端验证」。代码：`decisions.py`、`decision_viz.py`，入口：`scripts/decision_impact.py`。

## 9.1 文件与 API

| 文件 | 关键对象 |
|---|---|
| `src/pa_mcp/risklab/decisions.py` | `FinancialDecision`、`DecisionImpact`、`DecisionSimulator.historical()/forward()` |
| `src/pa_mcp/risklab/decision_viz.py` | `build_decision_dashboard()` |
| `scripts/decision_impact.py` | CLI：历史反事实 + 未来 5 年情景 |
| `tests/test_decision_impact.py` | 7 项回归 |

`CompoundConfig` 新增 `max_exposure`（总仓上限），`CompoundingEngine.run()` 新增可选 `decisions` 参数，使历史事件能在 walk-forward 中途改变参数与资金。

## 9.2 支持的决策参数

| kind | 示例 |
|---|---|
| `capital_injection` | `{"date":"2025-07-01","kind":"capital_injection","value":200000,"label":"追加本金"}` |
| `capital_withdrawal` | `{"date":"2026-01-06","kind":"capital_withdrawal","value":30000,"label":"购房首付"}` |
| `weight_shift` | `{"date":"2026-03-01","kind":"weight_shift","value":{"510300":0.6,"518880":0.4}}` |
| `max_exposure` | `{"date":"+1y","kind":"max_exposure","value":0.6}` |
| `max_weight` | `{"date":"2025-10-15","kind":"max_weight","value":0.15}` |
| `rebalance_every` | `{"date":"+2y","kind":"rebalance_every","value":63}` |
| `target_vol` / `fee_bps` | 同理 |
| `dd_policy` | `{"date":"+1y","kind":"dd_policy","value":{"warning":0.08,"de_risk":0.10,"hard_stop":0.12}}` |

金额可写数字，也可写 `{"pct":0.1}` 表示当时账户价值的 10%。

未来模拟的日期支持三种写法：未来交易日、历史交易日（按其在历史样本中的相对位置映射）、`+1y/+6m/+90d` 相对写法。

## 9.3 实现要点

1. **历史反事实的因果性**：两条路径使用同一段行情、同一估计规则，唯一差异是决策事件，因此终值差可归因于决策。
2. **未来模拟的配对性**：基准与决策共用同一批 bootstrap 路径，蒙特卡洛噪声被抵消；"无决策"时两条路径的终值严格相等（测试覆盖）。
3. **注资不能被误算成收益**：模拟中跟踪每条路径的累计净投入 `contributed`，几何年化与亏损概率都以它为分母，否则后期注资会凭空抬高"收益率"。
4. **回撤口径**：`max_dd_p95` 取负回撤分布的 5% 分位数（即 95% 置信下最差尾部）的绝对值，确保 `p95 >= p50`。
5. **权重上限联动**：`max_exposure` 与回撤暴露系数共同作用，实际仓位 `f × exposure × max_exposure`。

## 9.4 真实数据验证（2026-11-30）

内置示例决策：

```
2025-07-01  追加本金 100,000
2025-10-15  单票上限降至 15%
2026-01-06  购房首付抽资 30,000
```

命令：

```bash
PYTHONPATH=src ./venv/Scripts/python.exe scripts/decision_impact.py \
    --years 5 --sims 1500 --target 300000
```

输出：

```
[data]   as_of=2026-11-27 rows=702 symbols=6
[history] base=108,019 decision=183,795 delta=+75,776
[future]  base p50=128,080 decision p50=203,743 delta=+75,663
[future]  P(target) 1.5% -> 12.6%
```

未来 5 年样本分布：

| 指标 | 基准 | 注入决策 |
|---|---|---|
| 终值 P05 | ¥86,772 | ¥152,786 |
| 终值 P50 | ¥128,080 | ¥203,743 |
| 终值 P95 | ¥240,862 | ¥362,857 |
| 达成 30 万概率 | 1.5% | 12.6% |
| 亏损概率 | 20.5% | 16.5% |
| 95% 最大回撤 | 23.4% | 31.3% |
| 按累计投入的年化几何收益 | 5.1% | 3.7% |

### 怎么看这组结果

- **终值提高主要来自净投入增加**（10 万进、3 万出，净 +7 万），不是决策"变聪明"了。
- **年化几何收益反而从 5.1% 降到 3.7%**：因为部分资金在后期才投入，没有时间复利。这是按累计投入计算的正确结果，不是模型错误。看这类决策应该看终值和目标概率，而不是只看年化收益率。
- **最大回撤从 23.4% 升到 31.3%**：账户规模变大后，同样的市场波动对应更大的绝对金额；同时抽资时点正好在一段回撤中，放大了百分比冲击。
- **达成 30 万的概率从 1.5% 升到 12.6%**：这是注资的直接效果，并非策略改善。

## 9.5 可视化

`data/risklab/decision_impact_report.html`（自包含）含 5 张图：

1. 历史反事实：同一行情下两条资金曲线 + 事件竖线
2. 未来分位数带（基准）
3. 未来分位数带（决策）
4. 终值 5%~95% 区间与中位数，含目标线
5. 达成目标 / 亏损 / 腰斩概率对比

外加 KPI 卡片、历史决策明细表、未来决策清单与免责声明。

## 9.6 测试与运行

```bash
./venv/Scripts/python.exe -m pytest tests/test_decision_impact.py -q
```

全量相关回归：

```bash
./venv/Scripts/python.exe -m pytest \
  tests/test_risklab.py tests/test_compound_engine.py tests/test_decision_impact.py \
  tests/test_docs_tools_sync.py tests/test_realtime.py -q
```

自定义决策：

```bash
./venv/Scripts/python.exe scripts/decision_impact.py --decisions '[
  {"date":"2025-07-01","kind":"capital_injection","value":200000,"label":"追加本金"},
  {"date":"+1y","kind":"max_exposure","value":0.6,"label":"总仓降到六成"}
]' --years 10 --sims 3000 --target 1000000
```

## 9.7 必须记住的边界

1. 未来结论是**历史 bootstrap 情景**，不是预测；bootstrap 无法生成历史没出现过的极端事件。
2. 注资/抽资改变的是资金规模，不是策略质量；不要被终值上升误导成"决策提高了收益率"。
3. 不考虑税费、流动性与涨跌停；大额决策的实际冲击成本可能显著高于模型假设。
4. 仍未连接下单通道；这是决策辅助，不是自动执行。
