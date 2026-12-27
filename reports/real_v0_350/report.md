# KLineFM P1 单股 PatchTST 主干与三任务头 · 训练实验报告

## 1. 口径与数据

- 数据来源：../klinefm_bars_2011_2021.csv
- 数据指纹（sha256 前 16 位）：`1b20d758466c623b`；行数 434938，股票数 350，日期 2014-01-02 ~ 2020-12-31
- 切分（DataConfig）：train_end=2018-01-01，val_end=2019-01-01，test_end=2021-01-01，embargo_days=21，window_len=120，horizons=[1, 5, 20]
- 训练样本 166931（2014-07-01 ~ 2017-11-30，273 只股票）
- 验证样本 62192（2018-01-02 ~ 2018-11-29，305 只股票）
- leakage_audit（建模子集）：schema_complete=✓，includes_delisted_symbols=✓，pit_adj_factor_present=✓，no_posthoc_forward_adjusted_price=✓，embargo_covers_horizon=✓，bench_present=✓，trade_flags_present=✓，ohlcv_valid=✓，unique_symbol_date=✓，split_no_label_overlap=✓
- leakage_audit（全市场真相源）：schema_complete=✓，includes_delisted_symbols=✓，pit_adj_factor_present=✓，no_posthoc_forward_adjusted_price=✓，embargo_covers_horizon=✓，bench_present=✓，trade_flags_present=✓，ohlcv_valid=✓，unique_symbol_date=✓，split_no_label_overlap=✓
- 中等规模抽样：sha256(seed:symbol) deterministic top-N over full universe；350/597 只标的（434938/756204 行），保留完整交易日历与 embargo。
- 评估口径：主 horizon H=5 日；模型打分 = 超额收益回归头 H=5 输出；分层数=5，单边成本=10.0bps，持有/调仓间隔=5 交易日，T+1 次日开盘成交（复用 klinefm_eval）。
- 随机种子：[42]；设备：cpu；torch=2.16.0+cpu；python=3.12.3

## 2. 模型与训练配置（v0）

- 主干：PatchTST 风格单股时序 Transformer，window_len=120，patch_len=10（12 个 patch），d_model=192，nhead=6，temporal_layers=6，ffn_ratio=4，dropout=0.1，RoPE=True；参数量 2,695,896
- 三任务头：方向分档 H=[1, 5, 20] × 3 档（CrossEntropy）；超额收益回归 H=[1, 5, 20]（Huber δ=1.0）；风险 max_dd/future_vol（Huber + Pinball q=0.9）
- 联合损失权重：dir=0.4 / excess=0.4 / risk=0.2；先冻结主干训练头 1 epoch，再全参微调；lr_head=0.001，lr_backbone=3e-05，AdamW weight_decay=0.05，warmup_steps=1000，cosine，grad_clip=1.0，amp=auto，batch_size=256
- 早停：metric=val_rankic_5d，patience=4，epochs=2；模型选择只用验证集，未使用测试集调参。

## 3. 验证集多随机种子结果

| Seed | 最佳 epoch | 实跑 epoch | 早停 | 最佳 val_rankic | RankIC | ICIR | 正IC占比 | 标签分层单调性 | 组合分层单调性 | 分层价差 | 年化超额 | 最大回撤 | 年化换手 |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1 | 2 | 否 | 0.0270 | 0.0270 | 0.2994 | 64.86% | 0.9000 | 0.3000 | 0.21% | -6.60% | -37.09% | 47.36x |
| **均值±标准差** | — | — | — | — | 0.0270±0.0000 | 0.2994±0.0000 | 64.86% | 0.9000 | 0.3000 | 0.21% | -6.60% | -37.09% | 47.36x |

各分层组合持有期实际收益均值（低→高，扣费回测口径）：

- seed 42：-0.75% / -0.53% / -0.62% / -0.71% / -0.54%

各 horizon RankIC / ICIR（验证集）：

- seed 42：H=1: RankIC=0.0084，ICIR=0.0824；H=5: RankIC=0.0270，ICIR=0.2994；H=20: RankIC=0.0398，ICIR=0.5294；方向分档 Acc(H=5)=34.99%

### 3.1 测试集最终评估（配置冻结后仅评估一次）

| Seed | RankIC | ICIR | 正IC占比 | 组合分层单调性 | 分层价差 | 年化超额 | 最大回撤 | 年化换手 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.0391 | 0.3941 | 70.45% | 0.7000 | 0.48% | 10.18% | -18.95% | 49.71x |

## 4. 与朴素基线对比（同一验证样本、同一口径）

| 策略 | RankIC | ICIR | 正IC占比 | 组合分层单调性 | 分层价差 | 年化超额 | 最大回撤 | 年化换手 | 多空年化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| buy_and_hold | — | — | — | — | — | -5.86% | -36.58% | 1.12x | — |
| momentum_20d | -0.0343 | -0.2662 | 43.24% | -0.3000 | -0.31% | -22.20% | -45.35% | 39.37x | -32.30% |
| reversal_5d | 0.0351 | 0.2722 | 58.56% | -0.7000 | -0.20% | -19.83% | -48.28% | 74.51x | -31.43% |
| moving_average_cross | -0.0235 | -0.1865 | 47.30% | -0.4000 | -0.43% | -23.15% | -46.98% | 46.11x | -37.18% |
| **klinefm_patchtst（1 seeds 均值）** | 0.0270 | 0.2994 | 64.86% | 0.3000 | 0.21% | -6.60% | -37.09% | 47.36x | -10.48% |


### 4.1 测试集朴素基线对照（配置冻结后仅评估一次）

| 策略 | RankIC | ICIR | 正IC占比 | 组合分层单调性 | 分层价差 | 年化超额 | 最大回撤 | 年化换手 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| buy_and_hold | — | — | — | — | — | 11.08% | -19.31% | 0.54x |
| momentum_20d | -0.0480 | -0.3528 | 34.05% | -1.0000 | -0.41% | -14.41% | -26.67% | 40.27x |
| reversal_5d | 0.0370 | 0.2862 | 61.24% | 0.1000 | 0.13% | -10.26% | -28.58% | 80.10x |
| moving_average_cross | -0.0461 | -0.3573 | 33.83% | -0.6000 | -0.23% | -9.77% | -24.14% | 48.55x |
| **klinefm_patchtst** | 0.0391 | 0.3941 | 70.45% | 0.7000 | 0.48% | 10.18% | -18.95% | 49.71x |

## 5. 验收对照（自动汇总，仅陈述数值事实）

- 5 日 RankIC：模型种子均值 0.0270 vs 最强信号基线 reversal_5d 0.0351；各 seed 均高于最强基线：False
- 5 日 ICIR：模型种子均值 0.2994 vs 最强信号基线 reversal_5d 0.2722；各 seed 均高于最强基线：True
- 分层组合收益单调（quantile_monotonicity>0 且 quantile_spread>0）各 seed：{'42': True}；全部通过：True

## 6. 训练曲线（每个 seed）

### seed 42

| epoch | 阶段 | train_loss | val_loss | val_rankic_5d | val_icir_5d | lr_backbone | lr_head |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | head_only | 1.0922 | 1.1262 | 0.0270 | 0.2994 | 1.96e-05 | 6.54e-04 |
| 2 | full_finetune | 1.0691 | 1.1246 | 0.0258 | 0.2198 | 0.00e+00 | 0.00e+00 |

## 7. 数据口径降级项与阻塞项

- degraded_fields：
  - `delisted_date` (missing)：当前窗口内 delisted_date 全为空（无退市股或 delisted.csv 未命中），幸存者偏差审计将失败
  - `industry_code` (missing)：无 PIT 行业表 industry_pit.csv（stockinfo.industry 为静态快照，不作 PIT）；industry_code 回退空串
  - `is_suspended` (missing)：无 PIT 状态表 security_status.csv；仅对已观测 bar 置 False，停牌日未覆盖
  - `limit_flags` (derived)：涨跌停由前收盘价与板块规则因果推导，未按历史板块规则日期切换，非交易所原始标志
- tdx_probe / blockers：1 项
  - `tdx_probe`：TDX 握手全部超时或空响应，无法经 TDX 拉取日线与 xdxr；已改用 akshare Sina/Tencent
- 训练窗口 PIT 因子覆盖：['2011-01-01', '2026-01-01']，5448/5590 标的，12751929 symbol-days，覆盖率 1.0，阻断标的 0

## 8. 指标定义与备注

- `val_rankic_5d`：验证集 5 日超额收益回归输出的逐日截面 Spearman RankIC 均值
- `val_icir_5d`：验证集 5 日 RankIC 均值 / 标准差（日频，未年化）
- `val_direction_acc_5d`：验证集 5 日方向分档 Top-1 准确率（诊断用，非早停指标）
- `label_monotonicity`：按预测分分 Q 层后各层 5 日 label 均值的 Spearman 单调性（低→高）
- `quantile_monotonicity`：扣费回测中各分层组合持有期实际收益均值的 Spearman 单调性
- `quantile_returns`：各分层组合在持有期内的等权实际收益均值（低→高）
- `quantile_spread`：最高层 - 最低层持有期收益（回测口径）
- `annualized_excess_return`：最高分位多头扣费后年化收益 - 基准指数买入持有年化收益
- `long_short_annualized_return`：多空组合（最高层 +1 / 最低层 -1）扣费后年化收益
- P1 仅训练单股时序主干与三任务头；未启用横截面注意力、自监督预训练与视觉分支。
- 模型选择与早停只看验证集 val_rankic_5d；测试集仅在最终评估一次。
- 验证集方向分档阈值来自训练集拟合的 FittedLabelSpec，验证/测试不重拟合。
- 边界说明：结论仅针对本次使用的数据真相源、标的抽样与时间切分；未启用横截面注意力、自监督预训练与视觉分支（P2/P3），不得外推为投资收益承诺。
- 仅用于量化研究，不构成投资建议，不做实盘下单。
