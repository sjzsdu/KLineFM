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

## 本地运行与复现

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

统一入口 `python -m klinefm`（或 `uv run python -m klinefm`）：

| 子命令 | 作用 | 关键参数 |
|---|---|---|
| `ingest` | 行情回补 → Parquet 缓存 | `--source akshare\|seed`、`--seed-dir`、`--cache-dir`、`--start`、`--end`、`--max-symbols`、`--seed`、`--symbols-file` |
| `train` | 固定 seed 训练 + 报告 + checkpoint | `--config`、`--cache-dir`、`--out-dir`、`--bars-start`、`--max-symbols`、`--patch-len`、`--batch-size`、`--eval-test` |
| `eval` | checkpoint 复评指定切分 | `--checkpoint`、`--split val\|test`、`--config`、`--cache-dir`、`--bars-start`、`--max-symbols`、`--out-dir` |

`configs/v0.yaml` 定义窗口 L=120、patch P=10、d_model=192、6 层、1/5/20 日三任务标签、切分与 embargo（21 交易日）、评估与四基线配置。训练前对抽样前与建模子集各执行一次 `leakage_audit`，任一项失败即阻断训练；测试集仅在 `--eval-test` 且配置冻结后评估一次。

### 直连 akshare 回补并训练

```bash
uv run python -m klinefm ingest \
  --source akshare --start 2011-01-01 --end 2021-01-01 \
  --max-symbols 600 --seed 42 --cache-dir data/parquet

uv run python -m klinefm train \
  --config configs/v0.yaml --cache-dir data/parquet \
  --max-symbols 350 --eval-test --out-dir reports/v0_350
```

注：`ingest_akshare` 不回填 `delisted_date`，该路径仅用于行情回补；训练前需用退市名单补齐 `delisted_date`，否则 `leakage_audit` 会在 `includes_delisted_symbols` 安全失败并阻断训练。

### 从公开行情 CSV 回补（真实全市场可复现运行）

若已有公开行情 CSV 目录（结构：`bars/<symbol>.csv`、`adj_factor.csv`、`bench_close.csv`、`delisted.csv`；本次运行使用外部公开的 A 股日线/除权因子/指数/退市名单 CSV，均属公共市场数据），用 `--source seed` 转换为本仓库 Parquet 缓存。`--max-symbols` 使用 `sha256(seed:symbol)` 从全市场确定性抽取标的，保留完整交易日历与 embargo；`--bars-start` 仅裁剪训练历史起点，不改动切分边界。

```bash
uv run python -m klinefm ingest \
  --source seed --seed-dir /path/to/public_csv \
  --cache-dir data/parquet --start 2011-01-01 --end 2021-01-01 \
  --max-symbols 600 --seed 42

uv run python -m klinefm train \
  --config configs/v0.yaml --cache-dir data/parquet --bars-start 2015-01-01 \
  --max-symbols 350 --patch-len 10 --batch-size 512 --eval-test --out-dir reports/v0_350

uv run python -m klinefm eval \
  --config configs/v0.yaml --cache-dir data/parquet --bars-start 2015-01-01 \
  --max-symbols 350 --checkpoint reports/v0_350/checkpoint.pt --split test \
  --out-dir reports/v0_350_eval
```

产物位于 `--out-dir`：`report.md`、`report.json`、`experiment_config.json`、`checkpoint.pt`（`reports/` 已加入 `.gitignore`，训练产物以 issue 附件交付）。`report.json` 含 `meta.audit_before` / `meta.audit_after` / `meta.data.fingerprint` / `meta.bars_start` / `meta.max_symbols`、`val`、`baselines_val`、`test`、`baselines_test`、`conclusion`，由当前代码直接生成，固定 seed 可复现。

### 首次真实全市场信号训练结果（350 标的，seed=42，指纹 `fa03570c480f1ffc`）

样本数字链：seed CSV 4,219 只候选 → hash 抽 600 只 / 1,000,175 行（2011-01-04 ~ 2020-12-31）→ `--bars-start 2015-01-01` 后 596 只 / 671,610 行 → 建模 350 只 / 389,748 行（train 121,654 / val 61,872 / test 142,522）。两次独立进程同 seed 训练得到一致的报告指标与 checkpoint 权重哈希（`471e0d60f774f4c4d2644d42ebe0cc08e89da07411226e36806e5e3d7579727f`）。

| 切分 | 5日 RankIC | ICIR | 分层单调性 | 扣费年化超额 | 最强信号基线 RankIC / ICIR |
|---|---:|---:|---:|---:|---:|
| val | 0.0309 | 0.2832 | 0.7000 | -23.53% | reversal_5d 0.0341 / 0.2641 |
| test（仅最终评估一次） | 0.0361 | 0.2868 | 0.3000 | 16.70% | reversal_5d 0.0363 / 0.2801 |

RankIC 两切分均低于最强信号基线（val 低 0.0032、test 低 0.0002），未胜出；ICIR 与分层单调性两切分均高于三个信号基线（`buy_and_hold` 无此两项指标）；扣费后验证集表现弱于 `buy_and_hold`（-0.11%），测试集则高于 `buy_and_hold`（-0.05%），仅针对本数据与本切分。

> 仅用于量化研究，不构成投资建议；结论仅针对本数据与本切分，不得外推为投资收益承诺。

## 路线
1. P0 独立数据层与防穿越自检（直接落在本仓库 main）
2. P1 独立模型骨架 + 真实全市场信号训练与基线对照
3. P2 横截面注意力 + 自监督预训练
4. P3 视觉分支、置信度解释与研判界面
