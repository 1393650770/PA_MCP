# 财务生命周期模型：实现与验证（步骤 13）

> 本文件对应任务「资产+负债+重大财务行为的统一预测」。代码：`lifecycle.py`、`lifecycle_viz.py`，入口：`scripts/lifecycle_forecast.py`。

## 13.1 文件与 API

| 文件 | 关键对象 |
|---|---|
| `src/pa_mcp/risklab/lifecycle.py` | `FinancialEvent`、`LifeCycleConfig`、`LifeCycleResult`、`LifeCycleSimulator` |
| `src/pa_mcp/risklab/lifecycle_viz.py` | `build_lifecycle_dashboard()` |
| `scripts/lifecycle_forecast.py` | CLI：负债表 + 现金流事件 + 蒙特卡洛 |
| `tests/test_lifecycle.py` | 7 项回归 |

## 13.2 事件参数速查

```python
FinancialEvent("salary", amount=40000)                                   # 月工资
FinancialEvent("living_expense", amount=15000, inflation=0.02)           # 生活费随通胀
FinancialEvent("bonus", amount=100000, months=(12,))                     # 年终奖
FinancialEvent("dca", amount=5000)                                       # 定投
FinancialEvent("dividend", rate=0.02)                                    # 分红再投
FinancialEvent("lump_sum_expense", amount=300000, date="2029-06-01")     # 一次性大额支出
FinancialEvent("mortgage", amount=800000, rate=0.032, term_months=240,
               start_date="2029-07-01")                                  # 房贷（自动建负债+按月摊还）
FinancialEvent("tuition", amount=200000, start_date="2035-01-01",
               end_date="2037-12-01")                                    # 限定年份的教育支出
FinancialEvent("retire", date="2041-12-01")                              # 停止工资
FinancialEvent("withdrawal_plan", amount=20000, start_date="2042-01-01") # 退休提取
FinancialEvent("tax", rate=0.10)                                         # 按收入比例计税
```

CLI 支持 `--events` 传同类 JSON 数组；月度步进、`every_months` 控制周期。

## 13.3 真实数据验证（2026-11-30）

命令：`python scripts/lifecycle_forecast.py --years 20 --sims 2000`

示例财务行为包含：月薪 4 万、生活费 1.5 万（2% 通胀）、年终奖 10 万、月定投 5000、分红再投、2029 年购房首付 30 万 + 80 万房贷、2035 年教育 20 万、2041 年底退休、之后每月提取 2 万、10% 所得税。

```
[data]   as_of=2026-11-27 rows=486
[result] initial=250,000 final_p50=429,652 P(target)=5.3% ruined=0.5% FI=0.0%
```

### 解读

- 20 年后中位净资产约 **43 万**，达成 100 万目标的概率只有 **5.3%**——在示例收支结构下这个目标不现实，主要被退休后 5 年 × 2 万/月的提取（120 万）与两笔大额支出（50 万）吃掉。
- **财务自由概率 0%**：资产规模不足以用 4% 安全提取率覆盖每月 1.5 万+的支出。要达成需要资产约 450 万以上。
- 资金耗尽概率 0.5%：多数路径还能留下净资产，但金额远低于目标。
- 这组示例的价值不是"结果好看"，而是**暴露收支结构不可持续**——这正是一体化模型该做的事。

## 13.4 关键实现坑（已修正并测试）

1. **现金不能变负**：初期版本在现金与资产都不够支付时让现金变负，随后 `dca` 的 `min(cash, amount)` 变成负数，把资产也变负，形成虚假的千万级债务螺旋。现在 `_pay_from_cash` 从源头截断，支付额上限为 `现金+资产`。
2. **房贷必须主动建负债**：`mortgage` 事件首次生效时把本金计入负债，之后按月摊还；否则空有还款动作、负债为 0，事件影响被算成 0。
3. **退休日期必须在未来区间**：模拟月份从 `as_of` 次月开始，历史日期会被映射到第 0 期，导致工资立刻停止。测试用相对 `as_of` 的日期避免这个误用。
4. **定投不能超过可用现金**：`invest = clip(cash, 0, amount)`。

## 13.5 可视化内容

`data/risklab/lifecycle_forecast.html` 含：

1. 净资产蒙特卡洛分位数带（基准 vs 完整情景）
2. 投资资产 / 现金 / 负债的中位数演进
3. 重大财务行为边际影响（横向条形，红=拖累、绿=贡献）
4. 财务自由达成时间分布
5. KPI 卡片与目标概率、耗尽概率
6. 已纳入事件清单与边际影响表

## 13.6 测试与运行

```bash
./venv/Scripts/python.exe -m pytest tests/test_lifecycle.py -q
```

全量相关回归：

```bash
./venv/Scripts/python.exe -m pytest tests/test_risklab.py tests/test_compound_engine.py \
  tests/test_decision_impact.py tests/test_multiasset_forecast.py tests/test_lifecycle.py \
  tests/test_docs_tools_sync.py tests/test_realtime.py -q
```

## 13.7 边界

1. 财务行为参数必须由用户提供；内置示例只是演示，不代表任何人的真实状况。
2. 投资收益用历史统计情景与参数稳态假设，不预测具体证券涨跌。
3. 不考虑税务细则、社保医保、房产估值波动；房贷按等额本息简化。
4. 月度步进无法刻画月内时点；一次性事件统一按所在月首执行。
5. 事件边际影响是"去掉单个事件"的差异，未考虑事件间交互，不是严格 Shapley 值。
6. 不构成财务或投资建议，未连接下单或银行通道。
