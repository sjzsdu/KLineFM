# KLineFM · A股 K 线基础模型

从「看 K 线判势」出发的金融时序基础模型：以全市场日线 OHLCV 为数据源，构建 PIT 无穿越的数据管道与多任务标签，用 v0 单股 PatchTST 主干做信号验证，后续再扩展横截面注意力与自监督预训练。

> 仅用于量化研究，不构成投资建议，不做实盘下单。结论仅针对本数据与本切分，不外推为投资收益承诺。

## 硬约束

- 禁止未来函数：PIT 复权因子、特征窗口内归一化、标签与特征不重叠、交易日 embargo
- 禁止幸存者偏差：universe 包含退市标的与退市日期
- 禁止测试集调参：方向分档阈值只在训练集拟合并冻结；模型/早停只看验证集，测试集仅最终评估一次
- 评估以 5 日 RankIC / ICIR、分层单调性、扣 10bps 成本后的组合表现为准，与四个朴素基线对照

## 安装与环境

Python >= 3.10；依赖 `numpy>=1.26`、`pandas>=2.2`、`scipy>=1.14`、`torch>=2.5`、`PyYAML>=6.0`、`akshare>=1.20.64`。

**akshare 版本要求**：`stock_zh_a_hist_sina` 自 1.20.64 更名引入，`index_zh_daily_tx` 自 1.20.44~1.20.54 更名引入；低于 1.20.64 会触发 `AttributeError`。本仓库不约束 `poetry.lock`，以 `pyproject.toml` 与本节说明为准（已验证 1.20.97）。

```bash
pip install -e .
pytest -q
```

CPU 环境建议先装 CPU 版 torch：`pip install torch --index-url https://download.pytorch.org/whl/cpu`。

## 模块布局

| 模块 | 内容 |
|---|---|
| `klinefm/` | PIT 数据 schema、时间切分、120 根 → 10 维特征、1/5/20 日多任务标签、`leakage_audit` |
| `klinefm.eval/` | RankIC/ICIR/分层单调性、4 个朴素基线、T+1 开盘 + 10bps、`degraded_fields` 与阻塞项覆盖报告 |
| `klinefm.model/` | v0 单股 PatchTST 主干（L=120、P=10、d_model=192、6 层、约 2.70M 参数）+ 三任务头、配置 `configs/v0.yaml` |
| `klinefm_sources.py` | TongStock SQLite 只读适配、akshare Sina/Tencent 交叉核对、`load_daily_bars('cache', ...)` |
| `klinefm_backfill.py` | 全市场 PIT 复权因子回补、断点续传、覆盖率与降级字段报告 |

## 使用说明

```bash
# 1. 合成数据闭环冒烟（离线、确定性）
python -m klinefm --synthetic
python -m klinefm.eval --synthetic --out-dir reports/eval_smoke
python -m klinefm.model --synthetic --epochs 1 --head-epochs 1 --seeds 42 --out-dir reports/model_smoke

# 2. 从 klinefm_cache 真相源确定性导出 bars（复现首次真实训练的输入）
python -m klinefm_backfill report --aux-dir ./klinefm_cache
python scripts/export_bars.py \
  --aux-dir ./klinefm_cache --start 2011-01-01 --end 2021-01-01 \
  --max-symbols 600 --seed 42 --output ./klinefm_bars_2011_2021.csv

# 3. 复现首次真实全市场信号训练（350/597 标的、2 epoch、seed=42）
python -m klinefm.model \
  --bars ./klinefm_bars_2011_2021.csv --bars-start 2014-01-01 --max-symbols 350 \
  --config klinefm/model/configs/v0.yaml \
  --train-end 2018-01-01 --val-end 2019-01-01 --test-end 2021-01-01 \
  --embargo-days 21 --epochs 2 --head-epochs 1 --batch-size 256 \
  --seeds 42 --num-threads 6 --device cpu --eval-test --save-checkpoints \
  --provenance-file ./klinefm_cache/coverage_report.json \
  --out-dir ./reports/real_v0_350
```

`scripts/export_bars.py` 从 `klinefm_cache/`（2011-01-01 ~ 2021-01-01，4,219 只有 bar 标的）按 `sha256(42:symbol)` 抽取前 600 只标的并写出完整 `BARS_SCHEMA`；`--bars-start 2014-01-01` 过滤后为 597 只标的 / 756,204 行，再按同一哈希规则抽取 350 只建模标的（434,938 行，data fingerprint `1b20d758466c623b`）。`--max-symbols` 保留完整交易日历与 embargo，`--bars-start` 只裁剪训练历史起点，不改动切分边界。`leakage_audit` 在抽样前 bars 与建模子集上各执行一次，作用域与标的数显式写入报告；`--provenance-file` 将 `degraded_fields`、`tdx_probe`/`blockers` 与因子覆盖率写入 `report.md` / `report.json` / `experiment_config.json`。

训练产物文本版随仓库提交于 `reports/real_v0_350/`（`report.md`、`report.json`、`experiment_config.json`；`reports/` 在 `.gitignore` 中仅忽略本地再跑输出），`checkpoints/seed42.pt` 作为 issue 附件交付。

## 数据口径与已知降级项

- 唯一真相源：`klinefm_cache/`（bars + PIT `adj_factor.csv` + `bench_close.csv` + `delisted.csv`），训练窗口 2011-01-01 ~ 2026-01-01，5,590 标的 / 12,751,929 symbol-days，PIT 因子覆盖率 100%，0 阻断（见 `coverage_report.json`）
- `leakage_audit` 作用域分层记录：全市场真相源覆盖率由 `coverage_report.json` 给出；本次训练对抽样前 bars（597 标的 / 756,204 行，2014-01-02 起）与建模子集（350 标的 / 434,938 行）各执行一次 10/10 全绿审计，报告中标明各自作用域，不混称「全市场真相源审计」
- `degraded_fields`（显式记录于 `coverage_report.json` 与训练报告）：
  - `industry_code`：missing，无 PIT 行业表 `industry_pit.csv`（静态 `stockinfo.industry` 不作 PIT），回退空串
  - `is_suspended`：missing，无 PIT 状态表 `security_status.csv`，仅对已观测 bar 置 `False`，停牌日未覆盖
  - `delisted_date`：missing（最近 31 日抽样窗口内无退市股或 `delisted.csv` 未命中）；全历史加载时由 `delisted.csv` 回填 371 只退市股，幸存者偏差审计通过
  - `limit_flags`：`derived`，涨跌停由前收盘价与板块规则因果推导，未按历史板块规则日期切换，非交易所原始标志
- `tdx_probe` 阻塞项：公网 TDX 7709 全部握手超时或空响应，无法经 TDX 拉取日线与 xdxr；已改用 akshare Sina/Tencent 回补，记录于 `klinefm_cache/tdx_probe.json` / `blockers.json`

## 首次真实全市场信号训练结果（v0，seed=42）

数据来自 `klinefm_cache/` 同源导出（2014-01-01 ~ 2020-12-31，确定性哈希抽样 350/597 只标的，保留完整交易日历与 21 交易日 embargo）；切分 train < 2018-01-01、val 2018-01-01 ~ 2019-01-01、test 2019-01-01 ~ 2021-01-01；v0 PatchTST 2,695,896 参数，1 epoch 冻结主干头训练 + 1 epoch 全参微调，早停只看 `val_rankic_5d`。完整结果见 `reports/real_v0_350/report.md` 与 `report.json`。

| 切分 | 5 日 RankIC | ICIR | 分层单调性 | 分层价差 | 扣 10bps 年化超额 | 最强信号基线 RankIC / ICIR |
|---|---:|---:|---:|---:|---:|---|
| 验证集 | 0.0270 | 0.2994 | 0.3000 | +0.21% | -6.60% | reversal_5d 0.0351 / 0.2722 |
| 测试集（仅最终评估一次） | 0.0391 | 0.3941 | 0.7000 | +0.48% | +10.18% | reversal_5d 0.0370 / 0.2862 |

结论（如实记录，不调参美化）：
- **ICIR 与分层单调性在两个切分均高于三个信号基线**（`buy_and_hold` 无信号指标）；分层价差为正，且扣费后组合表现显著优于动量/反转/均线交叉。
- **5 日 RankIC 并非稳定高于最强基线**：验证集 0.0270 低于 `reversal_5d` 0.0351，测试集 0.0391 才略高于 `reversal_5d` 0.0370；扣费后年化超额在验证集/测试集均略低于 `buy_and_hold`（-6.60% vs -5.86%；+10.18% vs +11.08%）。
- 单 seed、350 只标的抽样、仅 2 epoch 的中等规模训练，结论仅针对本数据与本切分，不外推为投资收益承诺。

## 路线

1. P1 真实信号训练与基线对照（本仓库已完成）
2. P2 横截面注意力 + 自监督预训练（掩码 patch 分布重建 + 形态对比学习）
3. P3 视觉分支、置信度解释与研判界面
