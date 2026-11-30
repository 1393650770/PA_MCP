# PA_MCP MCP 工具全览

> 自动盘点：共 **128** 个 MCP 工具（与 UI 功能对等，新增工具自动入 pa_help）。研究参考，非投资建议。

## 数据（22）
| 工具 | 说明 |
|---|---|
| `analyze_stock` | 个股综合分析（数据看板对等）：K线+实时估值+资金流+策略信号+缠论。 |
| `analyze_timeframe_alignment` | 多周期对齐分析：日/周/月均线共振与背离。 |
| `calc_vwap` | VWAP 成交量加权均价计算。 |
| `get_data_source_health` | 数据源健康状态：各源熔断/成功/失败统计。 |
| `get_kline` | 历史 K 线（OHLCV）。**默认只返回最近 250 根**（单票全量约 2400 行/700KB，会撑爆上下文）；要全量用 `full=true` 或 `days=0`。`start_date/end_date` 支持 `YYYYMMDD` 或 `YYYY-MM-DD`，`compact` 控制是否附带 amount/换手等列；返回 `rows`/`as_of`/`truncated`。 |
| `get_kline_batch` | **批量取多只日线（单条 SQL）**：多只票一次查询（窗口函数按 symbol 取最近 N 根），替代逐只 get_kline 的 N+1 调用（20 只实测 0.054s vs 0.155s）。返回 `{symbol: records}` + 每只的 `as_of`；`max_symbols` 上限 60，超出截断并在 `dropped_over_cap` 说明。 |
| `get_major_events` | Get all major events for a stock: block trades, lockup expiry, insider |
| `get_market_overview` | Get current A-share market overview with key metrics. |
| `get_market_sentiment` | Get current market sentiment assessment with position suggestion. |
| `get_realtime_quote` | Get real-time stock quote with 5-level depth. |
| `realtime_monitor` | 实时监控规则管理：add/remove/clear/list/check，支持涨跌幅阈值/价格上下破/冷却期，规则存 JSON 不写库。场内 ETF 与个股/美股同样支持。 |
| `realtime_quotes` | 免费实时行情批量查询：东财主源→腾讯→新浪降级，支持 A 股/场内 ETF/港股/美股/指数，单次最多 50 只。 |
| `get_stock_capital_flow` | 个股主力资金流：主力/超大单/大单/中单/小单净流入（东财独有数据）。 |
| `get_stock_info` | Get stock basic info: name, industry, market cap, list date. |
| `get_stock_name` | 股票代码 → 名称（DB优先+内置字典兜底）。 |
| `get_valuation_snapshot` | 专业估值快照：PE/PB/市值/换手率/量比/涨跌停价（腾讯实时数据）。 |
| `review_daily_limit_up` | Daily limit-up review: seal time distribution, break rate, sector clus |
| `review_dragon_tiger` | Daily dragon-tiger board review: seat analysis, famous trader tracking |
| `scan_limit_up` | Scan limit-up stocks with chain ladder analysis (连板梯队) and seal qualit |
| `scan_volume_surge` | Scan stocks with abnormal volume surge. |
| `search_stock` | Search stocks by name or code. |
| `get_kline_geometry` | K 线几何形态特征（价格行为特征工程：影线/实体比、连续形态等）。 |

## 预测（9）
| 工具 | 说明 |
|---|---|
| `evaluate_predictions` | 验证历史预测：回填已到期预测的真实收益，计算命中率/Brier/方向一致率。 |
| `evaluate_sector_predictions` | 板块轮动预测验证：回填已到期预测的 top3 超额收益（vs 全板块平均）。 |
| `predict_future_chart` | 未来 K 线路径预测（LLM 全维分析 → 三情景 OHLC 路径）。 |
| `predict_market_multi` | 多股票批量预测对比（方向/概率/区间/周期并排比较）。 |
| `predict_position_size` | 预测驱动的仓位建议（Risk Manager 思路，借鉴 ai-hedge-fund）。 |
| `predict_sector_rotation` | 板块轮动预测：RS 动量排名 + 资金流 + LLM 解读 → 未来一周强势板块。 |
| `prediction_history` | 查看某股票的历史预测记录与验证结果（方向/概率/实际收益/命中状态）。 |
| `sector_leaders` | 板块领涨股挖掘（板块轮动 → 个股闭环）。 |
| `sector_rotation_status` | 板块轮动当前状态：RS 排名 / 轮入轮出 / 轮动速度（只读分析，不预测）。 |

## Agent/LLM（18）
| 工具 | 说明 |
|---|---|
| `agent_analyze_stock` | AI-powered multi-dimensional stock analysis. |
| `agent_compare_stocks` | Side-by-side comparison of multiple stocks across all dimensions. |
| `agent_debate_picks` | 选股多 Agent 辩论：对候选股票逐一 Bull/Bear 辩论 + 3 位投资大师裁定。 |
| `agent_earnings_analysis` | 财报专业分析：从财务表提取关键指标并生成结构化解读。 |
| `agent_experience_search` | 经验库检索（RAG）：按符号/周期位置/方向检索历史 AI 分析案例。 |
| `agent_market_diagnosis` | 两阶段分析 Stage 1：LLM 市场诊断 + 策略路由。 |
| `agent_market_state` | Get current market regime and position sizing suggestion. |
| `agent_memory_status` | 长期记忆状态：决策记录数量/胜率/盈亏比 + 认知偏差检测。 |
| `agent_morning_brief` | Daily pre-market briefing: overnight news, global markets, today's wat |
| `agent_portfolio_review` | 持仓体检：结合实时行情、估值、风险规则输出专业组合诊断。 |
| `agent_scan_market` | AI-powered full market scan — run all strategies, rank by strength sco |
| `agent_sector_analysis` | Sector/industry rotation analysis — identify leading and lagging secto |
| `portfolio_ai_analysis` | 持仓股 AI 综合分析：真实数据 + 策略信号 + LLM 解读。 |
| `agent_two_stage_analysis` | 两阶段研究分析（诊断→路由→决策，决策纪律链）。 |
| `agent_plan` | Agent 自主规划：把研究目标拆解为可执行的工具调用计划。 |
| `agent_plan_update` | Agent 计划动态重规划：反馈已执行步骤的结果，调整剩余步骤。 |
| `agent_lessons` | 检索历史教训（Reflexion 沉淀：决策未兑现 → 教训 → 后续参考）。 |
| `agent_self_improve` | 递归自我改进评估：聚合系统运行证据 → 下一轮改进建议。 |

## 选股/研究（25）
| 工具 | 说明 |
|---|---|
| `backtest_overfit_diagnosis` | 回测过拟合与多重检验诊断（DSR / Harvey-Liu / CSCV-PBO）。 |
| `chan_analysis` | 缠论结构分析（缠中说禅体系）：分型→笔→中枢→背驰。 |
| `chan_beichi_backtest` | 缠论背驰信号组合回测验证。 |
| `chan_beichi_event_study` | 缠论背驰信号事件研究（大牛方法可检验性）。 |
| `evaluate_factor` | 单因子检验（量化标准）：IC + 分层（Q1-Q5）+ 单调性 + 覆盖率。 |
| `factor_library` | 因子库清单（借鉴 factor-skill-factory）：已注册因子列表。 |
| `factor_neutralize` | 因子正交化（风格中性化，借鉴 factor-orthogonalize）。 |
| `factor_portfolio_backtest` | 因子选股组合回测（选股 → 组合闭环）。 |
| `factor_prediction_sensitivity` | 预测权重敏感性分析：AI 预测在选股里该占多大权重。 |
| `factor_scan` | 因子批量扫描：全部注册因子在一只股票上的 IC/分层检验排行。 |
| `factor_stock_selection` | 多因子截面选股（Qlib 风格，可选 AI 预测融合）。 |
| `get_strategy_guide` | 策略速查：按市场状态推荐策略 + 新手难度星级。 |
| `get_strategy_info` | 策略说明与最优策略检测。 |
| `graham_screen` | 格雷厄姆价值筛选（《聪明的投资者》防御性投资标准）。 |
| `list_strategies` | List available trading strategies. |
| `portfolio_backtest` | 组合构建回测：多票共享账本组合（信号→约束权重→联合执行）。 |
| `research_event_study` | 信号事件研究：检验策略信号的预测力（信号后5/10/20日收益 vs 基准）。 |
| `research_event_study_sector` | 板块基准事件研究（风格匹配，学术标准）。 |
| `research_walk_forward` | Walk-Forward OOS 评估：多fold真实数据验证策略可交易性。 |
| `scan_canslim` | CANSLIM 成长股扫描（欧奈尔《笑傲股市》七要素选股法）。 |
| `scan_market` | 市场扫描：板块漏斗（热门+冷门板块成分股）+ 策略买入信号候选。 |
| `strategy_compare` | 全策略事件研究对比（多策略同台检验）。 |
| `turtle_position_size` | 海龟交易仓位计算（ATR 波动率目标）。 |
| `value_momentum_backtest` | 价值×动量组合回测验证（复合选股 → 滚动调仓组合）。 |
| `value_momentum_screen` | 价值 × 动量 复合选股（Asness et al. 2013 学术框架）。 |

## 组合/自选（12）
| 工具 | 说明 |
|---|---|
| `list_alerts` | List configured price/volume alerts. |
| `portfolio_add` | Add a holding to portfolio（可登记止盈止损计划，新手友好）. |
| `portfolio_remove` | Remove a holding from portfolio (按代码删除，与 UI 同一口径). |
| `portfolio_risk_dashboard` | 持仓风险面板：实时盈亏 × 批量预测 × 集中度 × 风险评分。 |
| `portfolio_strategy_signals` | 持仓股当前策略信号：检查每只持仓是否触发买入信号。 |
| `portfolio_summary` | Get portfolio summary with P&ampL and cost basis. |
| `watch_price_alert` | Create a price alert. |
| `watch_volume_alert` | Create a volume surge alert. |
| `watchlist_add` | Add a stock to your watchlist (自选股). |
| `watchlist_overview` | Get real-time overview of all watchlist stocks with key metrics. |
| `watchlist_remove` | Remove a stock from your watchlist. |
| `watchlist_show` | Show all symbols in your watchlist (symbols only, no analysis). |

## 整合/市场（17）
| 工具 | 说明 |
|---|---|
| `ai_market_report` | AI 市场研究报告：确定性研究结果 → LLM 综述。 |
| `consensus_event_study` | 综合信号事件研究：融合投票是否有额外预测力。 |
| `evaluate_methods` | 开源方法评价：量化方法可信度 + 理财方法评估状态 + 持仓×方法评价。 |
| `export_research_data` | 研究结果导出为 CSV（可复制/Excel 导入）。 |
| `get_decision_tree` | 决策树可视化（借鉴 PA_Agent 决策树机制）：逐层闸门推演。 |
| `get_methodology_guide` | 新手决策地图：四步研究路径（看环境→选方法→做验证→增强解读）+ 四类资产编目。 |
| `market_structure` | 市场结构联合分析：上证指数缠论结构 × 情绪×轮动矩阵。 |
| `one_click_analysis` | 🚀 一站式分析：流水线整合报告（市场→选股→个股→持仓）。 |
| `predict_resonance` | 多周期预测共振：1d/5d/20d 三周期方向一致性。 |
| `regime_matrix` | 情绪 × 轮动联合矩阵（Regime Matrix）。 |
| `resonance_event_study` | 共振信号事件研究：三周期共振是否有额外预测力。 |
| `sector_hot_cold` | 今日热门/冷门板块（新浪行业板块实时榜，不依赖东财历史数据）。 |
| `sentiment_cycle` | 游资情绪周期分析（涨停梯队/连板高度/晋级率/阶段判定）。 |
| `signal_consensus` | 综合决策信号：多信号源加权投票融合。 |
| `trading_actions` | 💰 今日操作面板：持仓止盈止损 / 买入候选 / 操作建议（含 LLM 解读）。 |
| `watchlist_consensus` | 自选股综合信号扫描：批量 5 源加权投票 → 强看涨/看跌/分歧清单。 |
| `watchlist_resonance` | 自选股共振扫描：批量三周期共振 → 强共振看涨/看跌/分歧清单。 |

## 可视化图表（7）

生成 PNG 图片，落盘在 OpenClaw media 白名单目录内，返回的 `data.qqmedia` 已包成
`<qqmedia>绝对路径</qqmedia>` 标签，**原样粘贴到回复正文**即可推给 QQ Bot。

| 工具 | 说明 |
|---|---|
| `chart_kline` | K线图（蜡烛 + MA5/10/20/60 + 成交量副图）。指数必须带前缀（如 `sh000001`），裸 `000001` 是平安银行。 |
| `chart_compare` | 多股归一化对比（首日=100），PNG。 |
| `chart_fund_flow` | 个股资金流图（主力/超大/大/中/小单柱状，亿元）。东财历史被限流时自动降级新浪口径，`data.source` 会标明来源。 |
| `chart_sentiment` | 游资情绪周期图（涨停/跌停家数 + 连板高度 + 情绪评分）。 |
| `chart_limit_up_ladder` | 连板梯队堆叠图（首板/2板/3板/4板+）。梯队是否「断板」一眼可见。 |
| `chart_prediction_review` | 预测验证图（按方向命中/未中 + 预测概率 vs 实际收益散点）。只统计已到期预测，`data.samples` 为样本数。 |
| `chart_sector_rotation` | 板块强度图（当日涨幅横向柱状）。当日板块装载不完整时回退到最近一个完整交易日，并返回 `data.as_of`——**简报里必须写明"数据截至 <as_of>"**。 |

## ETF（4）
| 工具 | 说明 |
|---|---|
| `etf_market` | ETF 市场全景：沪深 ETF 列表 + 实时行情 + IOPV 折溢价。 |
| `get_etf_quote` | 单只 ETF 行情详情（含 IOPV 参考净值与折溢价）。 |
| `scan_etf` | ETF 策略信号扫描（池 = 沪深 ETF 列表，与股票同等信号逻辑）。 |
| `etf_backfill` | 批量回填 ETF K 线到本地库（扫描提速治本）。 |

## 系统（9）
| 工具 | 说明 |
|---|---|
| `data_update_status` | 查询后台数据更新管线状态（detached 子进程）：阶段进度/行数/耗时；`run_daily_update` 调用后用它轮询，客户端超时不代表后台失败。 |
| `data_quality_report` | 数据质量体检：表覆盖 + K 线完整性（OHLC 一致性/非正/NaN/缺口）。 |
| `data_freshness_check` | 数据新鲜度体检：各表最新交易日 vs 应到达交易日 —— 日线 phase 被限流熔断会导致当天 K 线缺失却不报错，本工具显式暴露滞后（stale_trading_days）并给出补跑建议。 |
| `pa_help` | Get a complete guide to PA_MCP — all tools, common workflows, and data |
| `run_daily_update` | 每日数据自动更新：调度器 11-phase 全链路（日历/股票池/日线/分钟线/财务/资金流/龙虎榜/指标/指数日线/游资情绪/板块日线）。 |
| `compress_context` | 上下文压缩：长文本 LLM 精炼（保留关键数字/结论/风险，≤max_chars）。 |
| `compress_kline_data` | K 线上下文压缩：近期明细 + 早期周聚合 + 整体统计。 |
| `broker_status` | 📊 交易通道状态：当前模式（paper/qmt）、账户现金/持仓/盈亏。 |
| `place_order` | 📤 下单（默认纸面账户，零风险；QMT 实盘需配置并开启总闸）。 | |

## 量化风险模型（5）
| 工具 | 说明 |
|---|---|
| `risk_portfolio_analyze` | 组合风险分析：波动/VaR/CVaR/最大回撤/欧拉风险贡献与行业聚合；协方差支持 Ledoit-Wolf 收缩。 |
| `risk_compound_forecast` | 复利引擎：walk-forward 仓位决策（固定/分数Kelly/风险平价/目标波动）+ 未来蒙特卡洛终值分布、达成目标概率。 |
| `risk_decision_impact` | 重大财务决策影响：注资/撤资/调仓/降杠杆等事件的历史反事实 + 未来配对模拟。 |
| `risk_multiasset_forecast` | 股票+场内ETF+场外基金统一预测：GARCH+FHS 多期区间、校准概率、walk-forward 命中率/Brier/覆盖率；基金净值按 T+1 可得性后移。 |
| `risk_lifecycle_forecast` | 财务生命周期：资产+负债+工资/支出/房贷/定投/退休提取等重大行为统一建模，输出净资产分布、目标概率、事件边际影响。 |

*分类共 128 个；其余工具见 `pa_help` 动态清单。*