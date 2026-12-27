# KLineFM · A股 K 线基础模型

从「看 K 线判势」出发的金融时序基础模型：以全市场日线 OHLCV 为数据源，先自监督预训练学习形态与市场状态表征，再微调到超额收益、波动率与回撤研判。

> 仅用于量化研究，不构成投资建议，不做实盘下单。

## 硬约束
- 禁止未来函数：PIT 复权因子、特征窗口内归一化、标签与特征不重叠、交易日 embargo
- 禁止幸存者偏差：包含退市标的与退市日期
- 禁止测试集调参：标签分档阈值只在训练集拟合并冻结
- 评估以 RankIC / ICIR / 分层单调性、扣费后 walk-forward 回测为准，与朴素基线对照

## 当前进展（P0 / P0.5 / P1 骨架已完成）
现有实现位于 `sjzsdu/AiStock` 的 `ai_stocks/klinefm*`，将逐步迁入本仓库：

| 模块 | 内容 | 状态 |
|---|---|---|
| `ai_stocks/klinefm` | PIT 数据 schema、时间切分、120 根 → 10 维特征、1/5/20 日多任务标签、`leakage_audit` | 已合并 |
| `ai_stocks/klinefm_eval` | RankIC/ICIR/分层单调性、4 个朴素基线、T+1 开盘 + 10bps、6 个月 walk-forward | 已合并 |
| `klinefm_sources.py` / `klinefm_backfill.py` | TongStock SQLite 只读适配、akshare 全市场 PIT 因子回补与覆盖率报告 | 已合并 |
| `ai_stocks/klinefm_model` | v0 单股 PatchTST 主干（L=120, P=10, d_model=192, 6 层）、三任务头、配置化训练 | 已合并（仅合成闭环验证） |

## 数据口径
- 训练区间 2011-01-01 ~ 2026-01-01，唯一真相源 `klinefm_cache/`；PIT 因子覆盖率 100%（5,590 标的 / 12,751,929 symbol-days）
- 已知降级字段：`industry_code`、`is_suspended`、`delisted_date` 缺失，`limit_flags` 为因果推导，均在 `degraded_fields` 显式告警
- 公网 TDX 7709 不可达，回补依赖 akshare Sina/Tencent

## 路线
1. P1 真实信号训练与基线对照（进行中）
2. P2 横截面注意力 + 自监督预训练（掩码 patch 分布重建 + 形态对比学习）
3. P3 视觉分支、置信度解释与研判界面
