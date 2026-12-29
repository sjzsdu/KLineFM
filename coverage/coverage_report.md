# KLineFM 全 A 股数据覆盖与 PIT 字段审计报告

- 审计窗口：2011-01-01 ~ 2026-12-31（3825 个交易日）
- 权威 universe：5917 只 A 股（明确排除 B 股：B shares (900xxx.SH / 200xxx.SZ)），窗口内退市 265 只
- 落盘面板：5835 只 / 14,309,005 行（成交 13,920,304 行，PIT 停牌 388,701 行；2011-01-04 ~ 2026-09-30）

## 验收指标

| 指标 | 实测 | 阈值 | 结果 |
|---|---:|---:|---|
| 逐日在市覆盖率（最低 / 均值） | 99.8984% / 99.9879% | ≥99% | PASS |
| 退市标的覆盖率 | 99.2453%（263/265） | ≥99% | PASS |
| PIT 因子覆盖率（全行 / 成交行） | 100.0000% / 100.0000% | 100% | PASS |
| leakage_audit | 10/10 通过 | 全绿 | PASS |

- 低于 99% 的交易日数：0；缺失标的-日合计：1055
- 暂停上市（静态上市/退市区间内但无实际交易）标的-日：18,355（335 只标的，逐标的天数见 coverage.json；不计入在市分母）
- 源数据 OHLC 不一致剔除行：1（如实剔除，不修补）

## 字段非空率（全行 / 成交行）

| 字段 | 全行 | 成交行 |
|---|---:|---:|
| `open` | 100.0000% | 100.0000% |
| `high` | 100.0000% | 100.0000% |
| `low` | 100.0000% | 100.0000% |
| `close` | 100.0000% | 100.0000% |
| `volume` | 100.0000% | 100.0000% |
| `amount` | 100.0000% | 100.0000% |
| `adj_factor` | 100.0000% | 100.0000% |
| `bench_close` | 100.0000% | 100.0000% |
| `industry_code` | 96.6757% | 96.6758% |
| `delisted_date` | 4.7571% | 4.4292% |
| `is_suspended` | 100.0000% | 100.0000% |
| `limit_up` | 100.0000% | 100.0000% |
| `limit_down` | 100.0000% | 100.0000% |

## 来源矩阵

- **Qlib CN 1d (Tushare-derived)**（https://huggingface.co/datasets/joshuaxql/qlib_data/resolve/main/cn_data.zip?download=true）：daily OHLCV, vwap -> real amount, PIT adj_factor, official up_limit/down_limit, SW L1 PIT industry, ST intervals, stock_basic universe (A shares, 333 delisted), trade calendar
- **SSE delisted list**（akshare.stock_info_sh_delist）：delisted cross-check
- **SZSE delisted list**（akshare.stock_info_sz_delist）：delisted cross-check
- **BSE listed universe**（akshare.stock_info_bj_name_code）：BSE symbols & list_date
- **Sina daily bars (BSE)**（akshare.stock_zh_a_hist_sina）：BSE OHLCV, real amount (元), qfq/raw -> PIT adj_factor
- **SSE Composite index**（akshare.index_zh_daily_tx(sh000001)）：bench_close daily

## 涨跌停口径核对

- 交易所官方 `up_limit` 与历史规则（主板 10% / ST 5% / 创业板与科创板注册制后 20% / 北交所 30% / 新股前 N 日无涨跌幅）核对 13,635,737 条，不一致 100,982 条，一致率 99.2594%；残差来自除权除息参考价与个别特别处理标的。
- 落盘 `limit_up` / `limit_down` 直接取自交易所官方涨跌停价，非仅由收盘价近似推导。

## 降级清单与阻塞项

- `[TDX-7709] blocked`：公网 TDX 7709 行情服务不可用；改用 Qlib/Tushare 派生公开日线与 Sina 回补
- `[EASTMONEY-RATE-LIMIT] blocked`：东方财富 push2 行情接口对当前出口 IP 限流，akshare stock_zh_a_hist_em/stock_zh_a_stop_em 不可用；停牌状态由交易日历与缺失 bar 交叉校验，行业由申万 PIT 分类表提供
- `[BAR-DATE-CUTOFF] disclosed`：全市场日线权威源最新交易日 2026-09-30；基准指数覆盖至 2026-12-28；2026-10-01 起尚无覆盖全市场且含真实成交额的公开源，未做近似回补
- `[BSE-PIT-INDUSTRY] disclosed`：BSE 标的缺少申万 PIT 行业分类（Qlib SW2014/SW2021 仅含沪深），industry_code 留空并如实披露
- 未覆盖退市标的（前 100）：000787.SZ, 000805.SZ

## 逐日未覆盖样例（前 100 条，全量见 coverage.json）

| 交易日 | 标的 | 原因 |
|---|---|---|
| 2011-01-04 | 000787.SZ | no_bar_in_panel |
| 2011-01-04 | 000805.SZ | no_bar_in_panel |
| 2011-01-05 | 000787.SZ | no_bar_in_panel |
| 2011-01-05 | 000805.SZ | no_bar_in_panel |
| 2011-01-06 | 000787.SZ | no_bar_in_panel |
| 2011-01-06 | 000805.SZ | no_bar_in_panel |
| 2011-01-07 | 000787.SZ | no_bar_in_panel |
| 2011-01-07 | 000805.SZ | no_bar_in_panel |
| 2011-01-10 | 000787.SZ | no_bar_in_panel |
| 2011-01-10 | 000805.SZ | no_bar_in_panel |
| 2011-01-11 | 000787.SZ | no_bar_in_panel |
| 2011-01-11 | 000805.SZ | no_bar_in_panel |
| 2011-01-12 | 000787.SZ | no_bar_in_panel |
| 2011-01-12 | 000805.SZ | no_bar_in_panel |
| 2011-01-13 | 000787.SZ | no_bar_in_panel |
| 2011-01-13 | 000805.SZ | no_bar_in_panel |
| 2011-01-14 | 000787.SZ | no_bar_in_panel |
| 2011-01-14 | 000805.SZ | no_bar_in_panel |
| 2011-01-17 | 000787.SZ | no_bar_in_panel |
| 2011-01-17 | 000805.SZ | no_bar_in_panel |
| 2011-01-18 | 000787.SZ | no_bar_in_panel |
| 2011-01-18 | 000805.SZ | no_bar_in_panel |
| 2011-01-19 | 000787.SZ | no_bar_in_panel |
| 2011-01-19 | 000805.SZ | no_bar_in_panel |
| 2011-01-20 | 000787.SZ | no_bar_in_panel |
| 2011-01-20 | 000805.SZ | no_bar_in_panel |
| 2011-01-21 | 000787.SZ | no_bar_in_panel |
| 2011-01-21 | 000805.SZ | no_bar_in_panel |
| 2011-01-24 | 000787.SZ | no_bar_in_panel |
| 2011-01-24 | 000805.SZ | no_bar_in_panel |
| 2011-01-25 | 000787.SZ | no_bar_in_panel |
| 2011-01-25 | 000805.SZ | no_bar_in_panel |
| 2011-01-26 | 000787.SZ | no_bar_in_panel |
| 2011-01-26 | 000805.SZ | no_bar_in_panel |
| 2011-01-27 | 000787.SZ | no_bar_in_panel |
| 2011-01-27 | 000805.SZ | no_bar_in_panel |
| 2011-01-28 | 000787.SZ | no_bar_in_panel |
| 2011-01-28 | 000805.SZ | no_bar_in_panel |
| 2011-01-31 | 000787.SZ | no_bar_in_panel |
| 2011-01-31 | 000805.SZ | no_bar_in_panel |
| 2011-02-01 | 000787.SZ | no_bar_in_panel |
| 2011-02-01 | 000805.SZ | no_bar_in_panel |
| 2011-02-09 | 000787.SZ | no_bar_in_panel |
| 2011-02-09 | 000805.SZ | no_bar_in_panel |
| 2011-02-10 | 000787.SZ | no_bar_in_panel |
| 2011-02-10 | 000805.SZ | no_bar_in_panel |
| 2011-02-11 | 000787.SZ | no_bar_in_panel |
| 2011-02-11 | 000805.SZ | no_bar_in_panel |
| 2011-02-14 | 000787.SZ | no_bar_in_panel |
| 2011-02-14 | 000805.SZ | no_bar_in_panel |
| 2011-02-15 | 000787.SZ | no_bar_in_panel |
| 2011-02-15 | 000805.SZ | no_bar_in_panel |
| 2011-02-16 | 000787.SZ | no_bar_in_panel |
| 2011-02-16 | 000805.SZ | no_bar_in_panel |
| 2011-02-17 | 000787.SZ | no_bar_in_panel |
| 2011-02-17 | 000805.SZ | no_bar_in_panel |
| 2011-02-18 | 000787.SZ | no_bar_in_panel |
| 2011-02-18 | 000805.SZ | no_bar_in_panel |
| 2011-02-21 | 000787.SZ | no_bar_in_panel |
| 2011-02-21 | 000805.SZ | no_bar_in_panel |
| 2011-02-22 | 000787.SZ | no_bar_in_panel |
| 2011-02-22 | 000805.SZ | no_bar_in_panel |
| 2011-02-23 | 000787.SZ | no_bar_in_panel |
| 2011-02-23 | 000805.SZ | no_bar_in_panel |
| 2011-02-24 | 000787.SZ | no_bar_in_panel |
| 2011-02-24 | 000805.SZ | no_bar_in_panel |
| 2011-02-25 | 000787.SZ | no_bar_in_panel |
| 2011-02-25 | 000805.SZ | no_bar_in_panel |
| 2011-02-28 | 000787.SZ | no_bar_in_panel |
| 2011-02-28 | 000805.SZ | no_bar_in_panel |
| 2011-03-01 | 000787.SZ | no_bar_in_panel |
| 2011-03-01 | 000805.SZ | no_bar_in_panel |
| 2011-03-02 | 000787.SZ | no_bar_in_panel |
| 2011-03-02 | 000805.SZ | no_bar_in_panel |
| 2011-03-03 | 000787.SZ | no_bar_in_panel |
| 2011-03-03 | 000805.SZ | no_bar_in_panel |
| 2011-03-04 | 000787.SZ | no_bar_in_panel |
| 2011-03-04 | 000805.SZ | no_bar_in_panel |
| 2011-03-07 | 000787.SZ | no_bar_in_panel |
| 2011-03-07 | 000805.SZ | no_bar_in_panel |
| 2011-03-08 | 000787.SZ | no_bar_in_panel |
| 2011-03-08 | 000805.SZ | no_bar_in_panel |
| 2011-03-09 | 000787.SZ | no_bar_in_panel |
| 2011-03-09 | 000805.SZ | no_bar_in_panel |
| 2011-03-10 | 000787.SZ | no_bar_in_panel |
| 2011-03-10 | 000805.SZ | no_bar_in_panel |
| 2011-03-11 | 000787.SZ | no_bar_in_panel |
| 2011-03-11 | 000805.SZ | no_bar_in_panel |
| 2011-03-14 | 000787.SZ | no_bar_in_panel |
| 2011-03-14 | 000805.SZ | no_bar_in_panel |
| 2011-03-15 | 000787.SZ | no_bar_in_panel |
| 2011-03-15 | 000805.SZ | no_bar_in_panel |
| 2011-03-16 | 000787.SZ | no_bar_in_panel |
| 2011-03-16 | 000805.SZ | no_bar_in_panel |
| 2011-03-17 | 000787.SZ | no_bar_in_panel |
| 2011-03-17 | 000805.SZ | no_bar_in_panel |
| 2011-03-18 | 000787.SZ | no_bar_in_panel |
| 2011-03-18 | 000805.SZ | no_bar_in_panel |
| 2011-03-21 | 000787.SZ | no_bar_in_panel |
| 2011-03-21 | 000805.SZ | no_bar_in_panel |

## 字段抽检证据（对照公开源）

- **真实成交额**（amount）：PASS — Qlib vwap*volume(手)*100 对照 Sina 真实成交额（元），非 close*volume 近似
- **PIT 停牌**（is_suspended）：PASS — PIT 停牌行保留在面板（volume/amount=0，OHLC 前值填充），对照腾讯日线无成交 bar
- **PIT 行业**（industry_code）：PASS — 按申万一级行业生效日期区间 asof 对齐，变更日前后的 industry_code 不同
- **涨跌停**（limit_flags）：PASS — limit_up 取自交易所官方涨跌停价；与主板 10% 历史规则交叉核对

```json
{
  "amount": {
    "symbol": "600000.SH",
    "trade_date": "2021-11-15",
    "panel_amount_yuan": 240602619.3408966,
    "sina_amount_yuan": 240602624.0,
    "abs_diff_yuan": 4.6591033935546875,
    "rel_diff": 1.9364308319242135e-08,
    "pass": true,
    "note": "Qlib vwap*volume(手)*100 对照 Sina 真实成交额（元），非 close*volume 近似"
  },
  "is_suspended": {
    "symbol": "000029.SZ",
    "year": 2017,
    "panel_rows": 244,
    "suspended_rows": 244,
    "zero_volume_rows": 244,
    "tencent_sz000029_bars": 0,
    "tencent_sz000001_bars": 244,
    "pass": true,
    "note": "PIT 停牌行保留在面板（volume/amount=0，OHLC 前值填充），对照腾讯日线无成交 bar"
  },
  "industry_code": {
    "symbol": "000408.SZ",
    "pit_intervals": [
      {
        "start_date": "2010-01-04",
        "end_date": "2018-07-12",
        "industry_code": "801200.SI"
      },
      {
        "start_date": "2021-07-30",
        "end_date": "2023-07-03",
        "industry_code": "801030.SI"
      },
      {
        "start_date": "2023-07-04",
        "end_date": "2026-06-30",
        "industry_code": "801050.SI"
      },
      {
        "start_date": "2026-07-01",
        "end_date": "2099-12-31",
        "industry_code": "801030.SI"
      }
    ],
    "samples": [
      {
        "trade_date": "2018-07-12",
        "panel_industry": "801200.SI",
        "pit_start_date": "2010-01-04",
        "pit_rows_match": true
      },
      {
        "trade_date": "2021-07-30",
        "panel_industry": "801030.SI",
        "pit_start_date": "2021-07-30",
        "pit_rows_match": true
      },
      {
        "trade_date": "2024-07-01",
        "panel_industry": "801050.SI",
        "pit_start_date": "2023-07-04",
        "pit_rows_match": true
      }
    ],
    "pass": true,
    "note": "按申万一级行业生效日期区间 asof 对齐，变更日前后的 industry_code 不同"
  },
  "limit_flags": {
    "symbol": "000001.SZ",
    "trade_date": "2020-07-06",
    "panel_close": 15.680000305175781,
    "panel_limit_up": true,
    "official_up_limit": 15.680000305175781,
    "prev_close": 14.25,
    "rule_10pct_price": 15.68,
    "pass": true,
    "note": "limit_up 取自交易所官方涨跌停价；与主板 10% 历史规则交叉核对"
  },
  "all_pass": true
}
```