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
| `ingest` | 行情回补 → Parquet 缓存与覆盖率审计 | `--source akshare\|seed`、`--seed-dir`、`--cache-dir`、`--start`、`--end`、`--max-symbols`、`--seed`、`--symbols-file`、`--coverage-out-dir` |
| `train` | 固定 seed 训练 + 报告 + checkpoint | `--config`、`--cache-dir`、`--out-dir`、`--bars-start`、`--max-symbols`、`--patch-len`、`--batch-size`、`--eval-test` |
| `eval` | checkpoint 复评指定切分 | `--checkpoint`、`--split val\|test`、`--config`、`--walk-forward-config`、`--window`、`--cache-dir`、`--bars-start`、`--max-symbols`、`--out-dir` |
| `walk-forward` | 多窗口全市场扩样复核 | `--config configs/walk_forward.yaml`、`--cache-dir`、`--out-dir`、`--stage all\|train\|val\|test\|finalize_val\|finalize_test\|assemble`、`--chunk-range`、`--windows`、`--max-symbols`、`--eval-chunk-symbols` |

`configs/v0.yaml` 定义窗口 L=120、patch P=10、d_model=192、6 层、1/5/20 日三任务标签、切分与 embargo（21 交易日）、评估与四基线配置。训练前对抽样前与建模子集各执行一次 `leakage_audit`，任一项失败即阻断训练；测试集仅在 `--eval-test` 且配置冻结后评估一次。`configs/walk_forward.yaml` 定义 4 个滚动窗口与 CPU 受限的训练预算（训练 500 标的 / 1 epoch；评估始终覆盖全部可用标的）。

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

### P1.5 全市场扩样与多窗口 walk-forward 复核（seed=42，指纹 `aecc290cb75ad89f`）

原 WAN-496 公开行情缓存目录已随任务工作区回收，本轮使用独立公开数据源重建同 schema CSV seed：Qlib CN 1d 日线数据集（`SunsetWolf/qlib_dataset` v2 `qlib_data_cn_1d_latest.zip`，1999–2020-09-25，含 PIT 复权 $factor 与退市 NaN 尾段）+ 上交所/深交所退市名单 + 腾讯行情补齐少量退市股；`amount` 由 `close × volume` 近似，OHLC 不一致的 764 行予以剔除。经 `ingest --source seed` 转为 Parquet：**3,806 只标的 / 6,377,362 行（2011-01-04 ~ 2020-09-25，PIT 因子覆盖率 100%，含 47 只退市股）**；与 WAN-498 的 350 标的结论不可直接逐数值对比。

数字链：公开源 3,806 只候选 → 全量 Parquet 3,806 只 / 6,377,362 行 → 每窗口 `sha256(42:symbol)` 确定性取 **250 只 / 405,618 行**建模（受 CPU/内存限制，显式披露）；评估按 50 标的/块预测后在**全部可用标的完整横截面**统一计算 RankIC / ICIR / 分层 / 扣费回测（各窗口 val 425,464~709,743 样本，test 1,248,103~1,625,023 样本，覆盖 3,626~3,806 只标的）。全量面板与建模子集逐窗口 `leakage_audit` 均 10/10 通过；embargo 21 交易日，分档阈值仅在该窗口训练集拟合，测试集仅最终评估一次。

```bash
# 从公开 Qlib CSV seed 生成 Parquet（--source seed，max-symbols=0 表示全量）
uv run python -m klinefm ingest \
  --source seed --seed-dir /path/to/public_csv \
  --cache-dir data/parquet --start 2011-01-01 --end 2020-12-31 --max-symbols 0

# 一次跑完 3 窗口（CPU 受限时可按 --stage train/val/test/finalize_*/assemble 与 --chunk-range 断点续算）
uv run python -m klinefm walk-forward \
  --config configs/walk_forward.yaml --cache-dir data/parquet --out-dir reports/walk_forward

# 用 checkpoint 在全可用标的上复评，指标与窗口报告一致
uv run python -m klinefm eval \
  --walk-forward-config configs/walk_forward.yaml --window w1_2011_2018 \
  --cache-dir data/parquet --checkpoint reports/walk_forward/w1_2011_2018/checkpoint.pt \
  --split test --out-dir reports/walk_forward/w1_2011_2018/eval_check
```

| 窗口（测试段） | 模型 RankIC / ICIR / 单调性 / 扣费年化超额 | 最强信号基线 RankIC / ICIR | buy_and_hold 扣费年化超额 |
|---|---|---|---:|
| w1_2011_2018（2016–2018） | 0.0307 / 0.4814 / 1.0000 / -0.65% | reversal_5d 0.0512 / 0.4635 | -0.05% |
| w2_2013_2020（2018–2020-01） | 0.0153 / 0.1905 / 0.6000 / -12.23% | reversal_5d 0.0395 / 0.3474 | -0.05% |
| w3_2015_2020（2019–2020-09） | 0.0378 / 0.4577 / 1.0000 / 6.73% | reversal_5d 0.0428 / 0.3694 | -0.06% |

明确判定：**5 日 RankIC 稳定高于最强信号基线 — 否（0/3 窗口）**；**ICIR / 分层单调性优势跨窗口成立 — ICIR 否（2/3）、单调性 是（3/3）**；**扣费后稳定跑赢 `buy_and_hold` — 否（1/3 窗口）**。固定 seed 两次独立进程训练得到完全一致的 checkpoint 权重哈希（`f0dfd8518b9d438882f7bab3f4ef3be2174dd079f36b40907a34c0280298444f`）与报告指标；`eval` 子命令复评与窗口报告一致。详细逐窗口表与口径见 `reports/walk_forward/walk_forward_summary.md`（以 issue 附件交付）。

降级字段：`industry_code` / `is_suspended` 缺失，`limit_flags` 因果推导，`amount` 近似，退市覆盖仅 47 只存在残余幸存者偏差风险；公网 TDX 7709 仍阻塞。P2 自监督预训练暂不启动，等待本轮负结果复核决策。

> 仅用于量化研究，不构成投资建议；结论仅针对本公开数据与本组窗口，不得外推为投资收益承诺。

### P0.6 全 A 股数据覆盖与 PIT 字段补齐（指纹 `bd5a49d2e74d0d86`）

权威 `universe.csv` 共 **5,917 只 A 股**（沪主板/深主板/创业板/科创板/北交所，明确排除 B 股 `900xxx.SH` / `200xxx.SZ`；含全部历史退市标的，2011-01-01 起窗口内退市 265 只）。落盘 Parquet **5,835 只 / 14,309,005 行（2011-01-04 ~ 2026-09-30）**，其中成交 13,920,304 行、PIT 停牌 388,701 行。与 P1.5 的 3,806 只 / 47 只退市股相比，残余幸存者偏差已大幅收敛；本单不重跑 P1.5 walk-forward，复核另开任务。

| 验收指标 | 实测 | 阈值 | 结果 |
|---|---:|---:|---|
| 权威交易日历命中（`seed/csv/calendar.csv`） | 100%（3825/3825） | 100% | PASS |
| 逐日在市覆盖率（最低 / 均值） | 99.8984% / 99.9879% | ≥99% | PASS |
| 退市标的覆盖率（263/265） | 99.2453% | ≥99% | PASS |
| PIT 因子覆盖率（全行 / 成交行） | 100% / 100% | 100% | PASS |
| `leakage_audit`（含 `no_bars_after_delist`） | 10/10 | 全绿 | PASS |

- `volume`：全市场统一为「手 = 100 股」；沪深 Qlib 原始即为手，北交所 Sina 股数已 `/100`，`amount` 仍取真实成交额（元）。
- `is_suspended`：权威日线源交易日历内「标的在市但无成交 bar」判定为 PIT 停牌并保留行（OHLC 前值、volume/amount=0、行业与因子按 PIT 对齐），共 388,701 行；不再对已观测 bar 置 False。
- `industry_code`：沪深申万一级（SW2014/SW2021）按生效日期区间 asof 对齐，全行非空率 96.68%；北交所明确标 `missing`（留空不伪造），可行替代来源清单见 `coverage/blockers.json` 的 `BSE-PIT-INDUSTRY`。
- `limit_flags`：沪深直接按交易所官方 `up_limit`/`down_limit` 价判定，覆盖主板 10%、ST 5%、创业板/科创板注册制后 20% 与新股前 N 日无涨跌幅；历史规则核对 13,635,737 条，一致率 99.2594%。北交所为 30% 规则推导标志（`rule_derived`），无官方涨跌停价源，**不计入**上述沪深一致率。
- `amount`：沪深 `vwap × volume(手) × 100`、北交所 Sina 真实成交额（元），不再用 `close × volume` 近似；7 项公开源抽检（含北交所成交额/单位、停牌、复权因子）全部 PASS，见 `coverage/field_evidence.json`。
- 审计窗口：权威日线源截止 2026-09-30，审计窗口对齐至该日；权威交易日历与基准指数覆盖至 2026-12-28，其后仍有 58 个交易日（2026-10-08 ~ 2026-12-28）无全市场日线，未近似回补，计入 `coverage.json.calendar_cutoff` 与 `BAR-DATE-CUTOFF`。

**可复现构建（公开源矩阵见 `coverage/coverage.json` 的 `source_matrix`，产物在 `coverage/`）**：

```bash
# 1) 按 HTTP Range 选择性下载公开 Qlib CN 1d 数据集（Tushare 派生，跳过财务块）
uv run python scripts/fetch_qlib_public.py --out-dir seed/qlib

# 2) 合并交易所退市名单、北交所名单 + Sina 日线、腾讯上证指数，构建 CSV seed、universe.csv 与 calendar.csv
uv run python scripts/build_public_seed.py --workers 8

# 3) 转换为本仓库 Parquet 并生成 coverage.json / coverage_report.md / blockers.json
uv run python -m klinefm ingest --source seed --seed-dir seed/csv \
  --cache-dir data/parquet --start 2011-01-01 --end 2026-12-31 \
  --max-symbols 0 --seed 42 --coverage-out-dir coverage

# 4) 对照公开源抽检 amount / is_suspended / industry_code / limit_flags 及北交所三项字段
uv run python scripts/verify_field_evidence.py
```

固定 seed 两次独立进程 ingest 到不同 cache 目录的 Parquet 面板指纹一致（`bd5a49d2e74d0d86`）。来源矩阵：HuggingFace `joshuaxql/qlib_data`（Qlib CN 1d，2010-01-04 ~ 2026-09-30，含 PIT 复权因子、官方涨跌停价、SW 一级 PIT 行业、ST 区间、stock_basic、交易日历）、上交所/深交所退市名单、北交所上市公司名单、Sina 日线（北交所 OHLCV + 真实成交额 + 前复权/不复权因子）、腾讯上证综指日线（`index_zh_daily_tx`，用于基准价与日历延展）。降级与阻塞项（`TDX-7709`、`EASTMONEY-RATE-LIMIT`、`BAR-DATE-CUTOFF`、`BSE-PIT-INDUSTRY`、`BSE-LIMIT-FLAGS`、`BSE-DELIST-TRANSFER`、`DELISTED-NO-PUBLIC-BARS`、`SOURCE-OHLC-INCONSISTENCY`）逐条记录于 `coverage/blockers.json` 与 `coverage/coverage_report.md`。

> 仅用于量化研究，不构成投资建议；结论仅针对本公开数据，不得外推为投资收益承诺。

### P1.6 全 A 股干净数据多窗口 walk-forward 复核（seed=42，面板指纹 `9a5dd38fcced86ec`）

从同一公开源重建 WAN-502 数据底座并 `ingest --source seed`：落盘 **5,835 只 / 14,309,005 行（2011-01-04 ~ 2026-09-30）**，官方涨跌停规则核对 13,635,737 条（一致率 99.2594%）与 WAN-502 完全一致，`coverage/field_evidence.json` 抽检一致。重建时 BSE 在市名单多 1 只（权威 universe 5,918 vs 5,917，不含面板行），且 pandas 3.1 `StringDtype` 的 `hash_pandas_object` 结果与旧 pandas 不同，故本轮面板指纹为 `9a5dd38fcced86ec`（WAN-502 旧记录 `bd5a49d2e74d0d86`）；两者为同值重建，非数据口径改变。

数字链：每窗口 `sha256(42:symbol)` 确定性取 **500 只 / 1,220,944 行**建模（高于 P1.5 的 250 只 / 405,618 行；受 CPU/内存限制显式披露）；评估按 50 标的/块预测后在**全部可用标的完整横截面**统一计算 RankIC / ICIR / 分层 / 扣费回测（不缩样，test 覆盖 3,287~5,612 只标的、1,300,832~4,597,637 样本）。逐窗口全量面板与建模子集 `leakage_audit` 均 10/10 通过；embargo 21 交易日，分档阈值仅在该窗口训练集拟合，测试集仅最终评估一次。

```bash
uv run python -m klinefm walk-forward \
  --config configs/walk_forward.yaml --cache-dir data/parquet --out-dir reports/walk_forward
uv run python -m klinefm eval \
  --walk-forward-config configs/walk_forward.yaml --window w1_2016_2018 \
  --cache-dir data/parquet --checkpoint reports/walk_forward/w1_2016_2018/checkpoint.pt \
  --split test --out-dir reports/walk_forward/w1_2016_2018/eval_check
```

| 窗口（测试段） | 模型 RankIC / ICIR / 单调性 / 扣费年化超额 | 最强信号基线 RankIC / ICIR | buy_and_hold 扣费年化超额 |
|---|---|---|---:|
| w1_2016_2018（2016–2017） | 0.0276 / 0.4591 / 1.0000 / -5.05% | reversal_5d 0.0463 / 0.3989 | -0.05% |
| w2_2018_2020（2018–2019） | 0.0253 / 0.3883 / 0.4000 / -4.07% | reversal_5d 0.0374 / 0.3348 | -0.05% |
| w3_2020_2022（2020–2021） | 0.0208 / 0.1937 / 0.1000 / 3.16% | reversal_5d 0.0310 / 0.2708 | -0.05% |
| w4_2023_2026（2023–2026-09-30） | 0.0193 / 0.2521 / 0.0000 / 0.63% | reversal_5d 0.0318 / 0.2221 | -0.03% |

明确判定：**5 日 RankIC 稳定高于最强信号基线 — 否（0/4 窗口）**；**ICIR / 分层单调性优势跨窗口成立 — ICIR 否（3/4）、单调性 否（2/4）**；**扣费后稳定跑赢 `buy_and_hold` — 否（2/4 窗口）**。与 WAN-501（0/3 RankIC、2/3 ICIR、3/3 单调性、1/3 扣费跑赢）相比，数据底座扩至全 A 股并新增 2021 年后窗口后，**单调性优势不再跨窗口成立，总体负结果结论未变，不启动 P2**。逐窗口 val/test 全表、四基线对比与口径变化详见 `reports/walk_forward/walk_forward_summary.md`（以 issue 附件交付）。

残余降级项：北交所 `industry_code` missing（沪深 96.68%）、北交所 `limit_up/down` 规则推导（未计入沪深 99.2594% 官方一致率）、日线源止于 2026-09-30（其后 58 个交易日无全市场日线，未回补）、2 只退市股无公开日线（000787.SZ / 000805.SZ）、北交所历史退市/转板清单缺失、TDX 7709 与东财 push2 仍阻塞。

> 仅用于量化研究，不构成投资建议；结论仅针对本公开数据与本组窗口，不得外推为投资收益承诺。

## 路线
1. P0 独立数据层与防穿越自检（直接落在本仓库 main）
2. P1 独立模型骨架 + 真实全市场信号训练与基线对照
3. P1.5 全市场扩样与多窗口 walk-forward 复核（未稳定胜出朴素基线）
4. P0.6 全 A 股数据覆盖与 PIT 字段补齐（覆盖率与字段证据达标）
5. P1.6 全 A 股干净数据多窗口 walk-forward 复核（本轮完成，负结果结论未变，不启动 P2）
6. P2 横截面注意力 + 自监督预训练（暂不启动，待结论复核后再决定）
7. P3 视觉分支、置信度解释与研判界面
