# 财务生命周期统一模型：资产 + 负债 + 重大财务行为（步骤 12）

> 本文件对应任务「基于投资的基金股票以及其他重大财务行为建立数学模型预测」。代码：`src/pa_mcp/risklab/lifecycle.py`。

## 12.1 为什么要统一

前面几个模块分别解决了：

- 风险度量与优化（01~05）
- 复利引擎与仓位（06~07）
- 重大财务决策注入（08~09）
- 多资产统计预测（10~11）

但真实个人财务不是这些模块的简单相加。一个人未来 10 年的净资产，同时取决于：

1. **资产端**：股票 / ETF / 场外基金的投资收益（随机）
2. **现金流端**：工资、奖金、生活支出、房贷、教育、医疗（可计划的重大财务行为）
3. **负债端**：房贷本金与利息
4. **行为端**：定投、调仓、止盈、退休提取
5. **目标**：财务自由线、退休时点、教育金

任何只算投资收益的模型，都会高估"钱会自己长出来"；任何只算收支储蓄的模型，都会忽略市场波动对目标的冲击。本模块把两者合并。

## 12.2 状态变量与时间步

采用**月度时间步**（每年 12 步），理由：

- 工资、房贷、定投、生活费都是月度节奏；
- 月度足够捕捉投资波动，又不至于让现金流事件处理过于复杂；
- 10 年 = 120 步，蒙特卡洛 5000 条路径完全可行。

每月状态：

```
A_t = 投资资产市值（股票+ETF+基金）
C_t = 现金
L_t = 负债余额（房贷等）
NW_t = A_t + C_t − L_t     （净资产）
```

月度演进：

```
1. 投资收益：A ← A · (1 + r_portfolio,m)
2. 现金流入：C += salary + bonus + dividend + ...
3. 现金流出：C -= living + mortgage_payment + tuition + tax + ...
4. 投资行为：定投从现金转入资产；调仓按目标权重；止盈/止损
5. 负债更新：L ← L − principal_payment
6. 记录 NW
```

## 12.3 财务行为事件体系

### 12.3.1 一次性事件

| kind | 参数 | 含义 |
|---|---|---|
| `lump_sum_income` | amount, date | 奖金、遗产、卖房款 |
| `lump_sum_expense` | amount, date | 买房首付、购车、医疗、教育缴费 |
| `asset_purchase` | amount, date, symbol? | 把现金转为投资资产 |
| `asset_sale` | amount/pct, date | 卖出投资转现金 |
| `debt_take` | principal, rate, term_months, date | 新增贷款（房贷/消费贷） |
| `debt_repay_extra` | amount, date | 提前还贷 |

### 12.3.2 周期性事件

| kind | 参数 | 含义 |
|---|---|---|
| `salary` | amount, every_months=1, end_date? | 工资收入 |
| `bonus` | amount, months=[12] | 年终奖 |
| `living_expense` | amount, inflation=0.02 | 生活支出（可按通胀增长） |
| `dca` | amount, target_weights? | 定期定投（现金→资产） |
| `dividend` | yield_ann, reinvest=True | 分红（默认再投） |
| `tuition` | amount, from_year, to_year | 教育支出（限定年份区间） |
| `rent_income` | amount, inflation | 租金收入 |
| `tax` | rate, on='income'/'gain' | 税费（简化比例） |

周期性事件统一用 `every_months` 与可选起止日期描述，避免为每个行为写一套逻辑。

### 12.3.3 转折点事件

| kind | 含义 |
|---|---|
| `retire` | 停止工资收入，开始退休提取 |
| `withdrawal_plan` | 退休后每月从资产提取固定金额（考虑安全提取率） |

## 12.4 投资收益分布：复用多资产模型

月度资产收益 `r_portfolio,m` 由 `MultiAssetForecaster` 的分布生成：

- 用 GARCH(1,1) + filtered historical simulation 得到日度收益分布
- 把 21 个交易日的 sims 加总成一个月度收益样本
- 组合层按权重合成，保留资产间相关性

为避免在 5000 条路径上重复拟合 GARCH，**先拟合一次，生成月度收益样本池**，再从中抽样。这是"参数稳态"假设，必须在报告中说明。

## 12.5 蒙特卡洛与配对比较

```
for path in 1..N:
    抽取月度收益序列
    按月初到月末顺序应用所有财务事件
    记录 (A_t, C_t, L_t, NW_t)

基准情景：无重大财务行为（或仅工资+生活费）
行为情景：加入用户定义的全部财务行为
```

两者用**同一批收益路径**，差异只来自财务行为，实现因果归因。

输出：

- 净资产终值分布（P05/P50/P95）
- 达成目标概率（如财务自由线 500 万）
- 资金耗尽概率（NW < 0）
- 财务自由达成时间分布（首次被动收入覆盖支出的月份）
- 事件归因：每个重大行为对终值的边际贡献
- 资产负债演进中位数路径

## 12.6 事件归因（Shapley 风格的简化版）

对每个重大事件 `e`，跑一次"去掉 e"的情景，计算：

```
Impact(e) = median(NW_final with all events) − median(NW_final without e)
```

这不是严格 Shapley 值（不考虑事件间交互），但在事件数不多时足够解释"哪个决定最关键"。报告会标注为"边际影响"。

## 12.7 论文与方法依据

- Markowitz (1952) / Merton, R. C. (1969). *Lifetime Portfolio Selection under Uncertainty: The Continuous-Time Case*. Review of Economics and Statistics, 51(3), 247–257.（生命周期投资消费框架）
- Yaari, M. E. (1965). *Uncertain Lifetime, Life Insurance, and the Theory of the Consumer*. Review of Economic Studies, 32(2), 137–150.
- Bengen, W. P. (1994). *Determining Withdrawal Rates Using Historical Data*. Journal of Financial Planning.（安全提取率）
- 剩余模块依据见 `01-research.md`、`10-multiasset-forecast.md`。

## 12.8 边界

1. 不预测具体证券涨跌；投资收益是历史统计情景。
2. 不涉及税务细则、社保、医保报销、房产估值波动；房贷按等额本息简化。
3. 月度时间步无法刻画月内现金流时点（如月中发薪）。
4. 用户必须提供真实财务行为参数，否则模型只能用示例值演示——示例结果不代表用户真实财务状况。
5. 不构成财务建议，未连接下单或银行通道。
