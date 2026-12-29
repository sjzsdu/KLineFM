"""Independent public-source spot checks for PIT fields.

Covers amount / is_suspended / industry_code / limit_flags (SH/SZ) plus
BSE amount-volume unit, suspension and adj_factor evidence.
Replaces its own section in coverage_report.md idempotently.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import pandas as pd
import requests

T = TypeVar("T")
MARKER = "## 字段抽检证据（对照公开源）"


def _retry(fn: Callable[[], T], attempts: int = 4) -> T:
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(1.0 + i)
    raise AssertionError("unreachable")


def _sina(code: str, start: str, end: str, adjust: str = "") -> pd.DataFrame:
    import akshare as ak

    return _retry(lambda: ak.stock_zh_a_hist_sina(symbol=code, start_date=start, end_date=end, adjust=adjust))


def verify(panel_path: Path, seed_dir: Path, qlib_dir: Path, out_dir: Path) -> dict:
    panel = pd.read_parquet(panel_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. amount: real turnover in yuan vs Sina public daily bar (SH/SZ)
    row = panel[(panel["symbol"] == "600000.SH") & (panel["trade_date"] == "2021-11-15")].iloc[0]
    sina = _sina("sh600000", "20211115", "20211115")
    sina_amount = float(sina.loc[sina["date"].astype(str) == "2021-11-15", "amount"].iloc[0])
    panel_amount = float(row["amount"])
    amount_check = {
        "symbol": "600000.SH", "trade_date": "2021-11-15",
        "panel_amount_yuan": panel_amount, "sina_amount_yuan": sina_amount,
        "abs_diff_yuan": abs(panel_amount - sina_amount),
        "rel_diff": abs(panel_amount - sina_amount) / sina_amount,
        "pass": abs(panel_amount - sina_amount) / sina_amount < 1e-5,
        "note": "Qlib vwap*volume(手)*100 对照 Sina 真实成交额（元），非 close*volume 近似",
    }

    # 2. is_suspended: 000029.SZ 2017 full-year suspension vs Tencent kline absence
    sub = panel[(panel["symbol"] == "000029.SZ") & panel["trade_date"].between("2017-01-01", "2017-12-31")]
    susp_check = {
        "symbol": "000029.SZ", "year": 2017,
        "panel_rows": int(len(sub)), "suspended_rows": int(sub["is_suspended"].sum()),
        "zero_volume_rows": int((sub["volume"] == 0).sum()),
    }
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    for code in ("sz000029", "sz000001"):
        r = _retry(lambda c=code: requests.get(
            url, params={"param": f"{c},day,2017-01-01,2017-12-31,300,"}, timeout=20))
        data = r.json()["data"][code]
        susp_check[f"tencent_{code}_bars"] = len(data.get("day", []))
    susp_check["pass"] = (
        susp_check["suspended_rows"] == susp_check["panel_rows"] > 200
        and susp_check["zero_volume_rows"] == susp_check["panel_rows"]
        and susp_check["tencent_sz000029_bars"] == 0
        and susp_check["tencent_sz000001_bars"] > 200
    )
    susp_check["note"] = "PIT 停牌行保留在面板（volume/amount=0，OHLC 前值填充），对照腾讯日线无成交 bar"

    # 3. industry_code: PIT SW L1 interval alignment for 000408.SZ
    g = panel[(panel["symbol"] == "000408.SZ") & panel["trade_date"].between("2011-01-01", "2026-09-30")]
    pit = pd.read_csv(seed_dir / "industry_pit.csv")
    pit = pit[pit["symbol"] == "000408.SZ"].sort_values("start_date")
    samples = []
    for d in ("2018-07-12", "2021-07-30", "2024-07-01"):
        hit = g[g["trade_date"] == d]
        if hit.empty:
            continue
        code = str(hit["industry_code"].iloc[0])
        match = pit[(pit["start_date"] <= d) & (pit["end_date"] >= d)]
        sdate = pd.Timestamp(match["start_date"].max()) if not match.empty else pd.NaT
        samples.append({
            "trade_date": d, "panel_industry": code,
            "pit_start_date": str(sdate.date()) if pd.notna(sdate) else None,
            "pit_rows_match": bool(not match.empty and code in set(match["industry_code"])),
        })
    industry_check = {
        "symbol": "000408.SZ", "pit_intervals": pit[["start_date", "end_date", "industry_code"]].to_dict("records"),
        "samples": samples,
        "pass": bool(samples) and all(x["pit_rows_match"] for x in samples),
        "note": "沪深按申万一级行业生效日期区间 asof 对齐；北交所 industry_code 标 missing（见 blockers.json）",
    }

    # 4. limit_flags: official up_limit price from Qlib/Tushare exchange limits (SH/SZ only)
    cal = pd.to_datetime((qlib_dir / "calendars/day.txt").read_text(encoding="utf-8").splitlines())
    sym = "000001.SZ"
    d = pd.Timestamp("2020-07-06")
    arr = np.fromfile(qlib_dir / f"features/{sym}/up_limit.day.bin", dtype="<f4")
    start = int(arr[0])
    up_limit = float(arr[1:][int(np.searchsorted(cal, d)) - start])
    hit = panel[(panel["symbol"] == sym) & (panel["trade_date"] == d)].iloc[0]
    prev = panel[(panel["symbol"] == sym) & (panel["trade_date"] < d)]["close"].iloc[-1]
    limit_check = {
        "symbol": sym, "trade_date": str(d.date()),
        "panel_close": float(hit["close"]), "panel_limit_up": bool(hit["limit_up"]),
        "official_up_limit": up_limit, "prev_close": float(prev),
        "rule_10pct_price": round(float(prev) * 1.10, 2),
        "pass": bool(hit["limit_up"]) and abs(float(hit["close"]) - up_limit) < 0.005
                and abs(round(float(prev) * 1.10, 2) - up_limit) < 0.011,
        "note": "沪深 limit_up 取自交易所官方涨跌停价；北交所为 30% 规则推导，不计入 99.26% 官方核对口径",
    }

    # 5. bse_amount: BSE volume unit (手 = 股/100) cross-check against Sina turnover
    bse_sym = "920000.BJ"
    bse_date = "2025-12-31"
    brow = panel[(panel["symbol"] == bse_sym) & (panel["trade_date"] == bse_date)].iloc[0]
    bsina = _sina("bj920000", "20251231", "20251231")
    bsina = bsina[bsina["date"].astype(str) == bse_date].iloc[0]
    sina_vol_lots = float(bsina["volume"]) / 100.0
    sina_amt = float(bsina["amount"])
    vol_implied_amt = float(brow["volume"]) * 100.0 * float(brow["close"])
    bse_amount_check = {
        "symbol": bse_sym, "trade_date": bse_date,
        "panel_volume_lots": float(brow["volume"]), "sina_volume_shares": float(bsina["volume"]),
        "sina_volume_lots": sina_vol_lots, "panel_amount_yuan": float(brow["amount"]),
        "sina_amount_yuan": sina_amt, "volume_lots_100x_close_yuan": vol_implied_amt,
        "volume_lots_rel_diff": abs(float(brow["volume"]) - sina_vol_lots) / sina_vol_lots,
        "amount_rel_diff": abs(float(brow["amount"]) - sina_amt) / sina_amt,
        "amount_vs_volume100xclose_rel_diff": abs(float(brow["amount"]) - vol_implied_amt) / sina_amt,
        "pass": (abs(float(brow["volume"]) - sina_vol_lots) / sina_vol_lots < 1e-3
                 and abs(float(brow["amount"]) - sina_amt) / sina_amt < 1e-5
                 and abs(float(brow["amount"]) - vol_implied_amt) / sina_amt < 0.01),
        "note": "Sina 北交所 volume 为股，面板已 /100 统一为手；amount≈volume(手)×100×close 交叉核对",
    }

    # 6. bse_is_suspended: BSE suspension against Sina missing bar + peer trading bar
    bse_susp_date = "2021-07-09"
    srow = panel[(panel["symbol"] == bse_sym) & (panel["trade_date"] == bse_susp_date)].iloc[0]
    sina_self = _sina("bj920000", "20210707", "20210715")
    sina_peer = _sina("bj920010", "20210707", "20210715")
    self_dates = set(sina_self["date"].astype(str))
    peer_dates = set(sina_peer["date"].astype(str))
    bse_susp_check = {
        "symbol": bse_sym, "trade_date": bse_susp_date, "peer_symbol": "920010.BJ",
        "panel_is_suspended": bool(srow["is_suspended"]),
        "panel_volume": float(srow["volume"]), "panel_amount": float(srow["amount"]),
        "bench_close": float(srow["bench_close"]),
        "sina_self_has_bar": bse_susp_date in self_dates,
        "sina_peer_has_bar": bse_susp_date in peer_dates,
        "pass": (bool(srow["is_suspended"]) and float(srow["volume"]) == 0.0
                 and float(srow["amount"]) == 0.0 and np.isfinite(float(srow["bench_close"]))
                 and bse_susp_date not in self_dates and bse_susp_date in peer_dates),
        "note": "北交所停牌日保留行（volume/amount=0）；对照 Sina 本标的无 bar、同日北交所同业有 bar、基准指数有收盘",
    }

    # 7. bse_adj_factor: PIT factor step on Sina ex-rights/ex-dividend date
    ex_date = "2021-06-17"
    before_date = "2021-06-16"
    raw = _sina("bj920000", "20210610", "20210625", "")
    qfq = _sina("bj920000", "20210610", "20210625", "qfq")
    raw = raw.set_index(raw["date"].astype(str))
    qfq = qfq.set_index(qfq["date"].astype(str))
    sina_ratio_ex = float(qfq.loc[ex_date, "close"]) / float(raw.loc[ex_date, "close"])
    f_ex = float(panel[(panel["symbol"] == bse_sym) & (panel["trade_date"] == ex_date)]["adj_factor"].iloc[0])
    f_before = float(panel[(panel["symbol"] == bse_sym) & (panel["trade_date"] == before_date)]["adj_factor"].iloc[0])
    sina_ratio_before = float(qfq.loc[before_date, "close"]) / float(raw.loc[before_date, "close"])
    bse_factor_check = {
        "symbol": bse_sym, "ex_date": ex_date,
        "sina_raw_close": float(raw.loc[ex_date, "close"]),
        "sina_qfq_close": float(qfq.loc[ex_date, "close"]),
        "sina_ex_date_ratio": sina_ratio_ex,
        "panel_factor_ex_date": f_ex,
        "panel_factor_before": f_before,
        "sina_before_date_ratio": sina_ratio_before,
        "outstanding_share_before": float(raw.loc[before_date, "outstanding_share"]),
        "outstanding_share_ex": float(raw.loc[ex_date, "outstanding_share"]),
        "factor_step": f_ex / f_before,
        "pass": (abs(f_ex - sina_ratio_ex) < 0.002
                 and abs(f_before - sina_ratio_before) < 0.005
                 and f_ex / f_before > 1.15),
        "note": "北交所 PIT 复权因子按 Sina raw/qfq 除权除息跳变构造阶梯函数，避免分位取整噪声",
    }

    checks = {
        "amount": amount_check, "is_suspended": susp_check,
        "industry_code": industry_check, "limit_flags": limit_check,
        "bse_amount": bse_amount_check, "bse_is_suspended": bse_susp_check,
        "bse_adj_factor": bse_factor_check,
    }
    evidence = {**checks, "all_pass": all(x["pass"] for x in checks.values())}
    (out_dir / "field_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = out_dir / "coverage_report.md"
    if md.is_file():
        text = md.read_text(encoding="utf-8")
        head = text.split(MARKER)[0].rstrip()
        labels = (
            ("amount", "真实成交额（沪深）"), ("is_suspended", "PIT 停牌（沪深）"),
            ("industry_code", "PIT 行业（沪深）"), ("limit_flags", "涨跌停（沪深官方）"),
            ("bse_amount", "真实成交额与 volume 单位（北交所）"),
            ("bse_is_suspended", "PIT 停牌（北交所）"), ("bse_adj_factor", "PIT 复权因子（北交所）"),
        )
        lines = ["", MARKER, ""]
        for key, label in labels:
            x = checks[key]
            lines.append(f"- **{label}**（{key}）：{'PASS' if x['pass'] else 'FAIL'} — {x['note']}")
        lines += ["", "```json", json.dumps(evidence, ensure_ascii=False, indent=2), "```", ""]
        md.write_text(head + "\n" + "\n".join(lines), encoding="utf-8")
    return evidence


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=Path("data/parquet/bars/panel.parquet"))
    ap.add_argument("--seed-dir", type=Path, default=Path("seed/csv"))
    ap.add_argument("--qlib-dir", type=Path, default=Path("seed/qlib"))
    ap.add_argument("--out-dir", type=Path, default=Path("coverage"))
    args = ap.parse_args()
    print(json.dumps(verify(args.panel, args.seed_dir, args.qlib_dir, args.out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
