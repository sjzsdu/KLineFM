# KLineFM · A股 K 线基础模型

**完全独立的项目**：独立代码库、独立技术栈、独立数据管道与功能边界，不依赖、不复用、不迁入 `AiStock` 或其他仓库的模块与包结构。

从「看 K 线判势」出发的金融时序基础模型：以全市场日线 OHLCV 为数据源，自监督预训练学习形态与市场状态表征，再微调到超额收益、波动率与回撤研判。

> 仅用于量化研究，不构成投资建议，不做实盘下单。

## 独立技术栈

| 层 | 选型 |
|---|---|
| 语言 / 包管理 | Python 3.11+，`uv` 管理依赖与锁文件（独立 `pyproject.toml`） |
| 数据处理 | NumPy、Pandas、PyArrow（Parquet 列式缓存） |
| 建模 | PyTorch 2.x（PatchTST 风格时序 Transformer；后续扩展横截面注意力与自监督预训练） |
| 配置 / 实验 | YAML 配置 + CLI 子命令（`ingest` / `train` / `eval`），固定 seed 与实验配置快照 |
| 质量 | pytest、ruff、GitHub Actions CI |

## 独立功能边界

- `klinefm/data`：PIT 数据 schema、直连公开行情源（akshare Sina/Tencent）回补与本地 Parquet 缓存、交易日 embargo 切分、120 根 → 10 维窗口内相对特征、1/5/20 日多任务标签、`leakage_audit`
- `klinefm/model`：PatchTST 主干 + 方向分档 / 超额收益 / 风险三任务头；后续 P2 自监督预训练（掩码 patch 分布重建 + 形态对比学习）与横截面注意力
- `klinefm/eval`：RankIC / ICIR / 分层单调性、四个朴素基线、T+1 开盘 + 10bps 扣费回测、walk-forward
- `klinefm/cli`：`ingest` / `train` / `eval` 独立入口

## 硬约束
- 禁止未来函数：PIT 复权因子、窗口内归一化、标签与特征窗口不重叠、交易日 embargo
- 禁止幸存者偏差：包含退市标的与退市日期
- 禁止测试集调参：标签分档阈值只在训练集拟合并冻结
- 评估以 RankIC / ICIR / 分层单调性、扣费后 walk-forward 回测为准，与朴素基线对照；跑不赢就如实记录

## 路线
1. P0 独立数据层与防穿越自检（直接落在本仓库 main）
2. P1 独立模型骨架 + 真实全市场信号训练与基线对照
3. P2 横截面注意力 + 自监督预训练
4. P3 视觉分支、置信度解释与研判界面
