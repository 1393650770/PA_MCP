# 多资产预测：实现与验证（步骤 11）

> 本文件对应任务「多资产预测的实现与端到端验证」。代码：`forecast.py`、`forecast_viz.py`，入口：`scripts/multiasset_forecast.py`。

## 11.1 文件与 API

| 文件 | 关键对象 |
|---|---|
| `src/pa_mcp/risklab/forecast.py` | `AssetInfo`、`ForecastResult`、`ValidationResult`、`MultiAssetForecaster`、`load_multiasset_panel()`、`fetch_fund_nav()` |
| `src/pa_mcp/risklab/forecast_viz.py` | `build_forecast_dashboard()` |
| `scripts/multiasset_forecast.py` | CLI：多期预测 + walk-forward 验证 |
| `tests/test_multiasset_forecast.py` | 7 项回归 |

## 11.2 运行

```bash
# 默认：本地持仓 + 两只 ETF + 易方达消费行业场外基金
./venv/Scripts/python.exe scripts/multiasset_forecast.py

# 自定义
./venv/Scripts/python.exe scripts/multiasset_forecast.py \
  --stocks "601728,002415,510300,518880" \
  --funds "110022,161725" \
  --horizons 1,5,20,60 \
  --weights '{"601728":0.3,"OF110022":0.3,"510300":0.4}'
```

场外基金净值缓存在 `data/risklab/fund_nav/<code>.csv`，3 天内复用；拉取失败会在报告的"资产覆盖"表中显式标为排除，不会静默换代理。

## 11.3 真实数据验证（2026-11-30）

命令：`python scripts/multiasset_forecast.py --horizons 1,5,20,60 --sims 5000`

```
[data]  as_of=2026-11-27 rows=389 assets=5
[valid]  1d hit=49.3% brier=0.253 coverage=90.0% n=140
[valid]  5d hit=47.4% brier=0.259 coverage=85.9% n=135
[valid] 20d hit=41.7% brier=0.263 coverage=80.0% n=120
[valid] 60d hit=56.2% brier=0.298 coverage=98.8% n=80
[forecast]  1d median=-0.02% interval=[-1.19%, +1.21%] VaR95=1.19%
[forecast] 20d median=-0.14% interval=[-5.38%, +5.36%] VaR95=5.38%
[forecast] 60d median=-0.36% interval=[-9.43%, +9.17%] VaR95=9.43%
```

纳入资产：中国电信 `601728`、海康威视 `002415`（本地持仓）、沪深300ETF `510300`、黄金ETF `518880`、易方达消费行业 `OF110022`（净值已按 T+1 后移）。

### 必须诚实解读

- **方向命中率 41.7%~56.2%，Brier 0.253~0.298**：基本等于抛硬币（Brier 基线 0.25）。这说明在这段样本里，纯价格/净值序列对方向几乎没有预测力。这是**正常结果**，不是模型坏了。
- 60 日命中率 56.2% 看似不错，但 Brier 反而最高（0.298），说明概率校准差，不能用这一个数字乐观。
- **95% 区间覆盖率 80%~99%**，未稳定达到 95%；20 日只有 80%，说明区间仍偏窄。视图里给出了区间缩放系数和校准曲线，不要把区间当成严格保证。
- 预测中位数都为轻微负值，来自"均值向 0 收缩 30%"与近期弱势行情，不代表看空承诺。

结论：这套模型的价值在于**给出合理的风险区间和诚实的概率**，而不是提供能稳定赚钱的买卖信号。若要真正提高预测力，需要加入基本面、资金流、情绪等因子——那是另一层模型，本项目已有 `PredictionService` 和 `factor` 模块可作为信号源。

## 11.4 可视化内容

`data/risklab/multiasset_forecast.html` 含：

1. 各资产多期预测区间（5%~95% + 中位数）
2. 上涨概率（原始 vs 校准）
3. Walk-forward 命中率与覆盖率
4. 概率校准曲线
5. 组合多期预测区间
6. 资产覆盖表（含净值滞后标记与被排除原因）
7. 验证明细表（含区间缩放系数）

## 11.5 实现要点与坑

- **基金净值滞后**：`r.index = r.index + BDay(1)`，再按可用日对齐；测试断言第一个可用收益落在第二个净值日之后。不后移会让回测命中率虚高。
- **索引类型统一**：基金索引是 `Timestamp`、股票是字符串，拼接前统一成 `YYYY-MM-DD` 字符串，否则 `sort_index()` 报 `Timestamp` 与 `str` 不可比较。
- **周频转日频**：早期周频净值的收益映射到同一可用日会重复，需 `drop_duplicates(keep="last")`；周频段不参与短期预测。
- **GARCH 网格搜索**：只用 numpy，`α∈[0.02,0.20]`、`β∈[0.80,0.97]`，约束 `α+β<1`，按高斯似然取最优。
- **区间缩放校准**：用 walk-forward 的 `|实际−预测均值| ≤ 1.96·s·预测波动` 经验覆盖率最接近 95% 来确定 `s`，避免报出"95% 区间实际只覆盖 67%"。

## 11.6 测试

```bash
./venv/Scripts/python.exe -m pytest tests/test_multiasset_forecast.py -q
```

全量相关回归：

```bash
./venv/Scripts/python.exe -m pytest tests/test_risklab.py tests/test_compound_engine.py \
  tests/test_decision_impact.py tests/test_multiasset_forecast.py \
  tests/test_docs_tools_sync.py tests/test_realtime.py -q
```

## 11.7 边界与下一步

1. 只用价格/净值序列，不含基本面与资金流信号；方向预测力有限且已如实披露。
2. 场外基金净值 T+1 可得，天然比股票慢半拍；免费接口无 SLA。
3. 不预测具体点位，不给买卖建议；未连接下单通道。
4. 要提高预测力，可把 `PredictionService` 的方向概率、资金流因子、情绪周期作为外生特征接入，做带因子的分布预测；但必须先做严格的样本外验证，否则只是增加过拟合空间。
