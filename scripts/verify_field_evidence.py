"""Independent public-source spot checks for PIT fields (amount / is_suspended /
industry_code / limit_flags). Appends evidence to coverage_report.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests


def verify(panel_path: Path, seed_dir: Path, qlib_dir: Path, out_dir: Path) -> dict:
    panel = pd.read_parquet(panel_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. amount: real turnover in yuan vs Sina public daily bar
    import akshare as ak

    row = panel[(panel["symbol"] == "600000.SH") & (panel["trade_date"] == "2021-11-15")].iloc[0]
    sina = ak.stock_zh_a_hist_sina(symbol="sh600000", start_date="20211115", end_date="20211115", adjust="")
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
        r = requests.get(url, params={"param": f"{code},day,2017-01-01,2017-12-31,300,"}, timeout=20)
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
        "note": "按申万一级行业生效日期区间 asof 对齐，变更日前后的 industry_code 不同",
    }

    # 4. limit_flags: official up_limit price from Qlib/Tushare exchange limits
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
        "note": "limit_up 取自交易所官方涨跌停价；与主板 10% 历史规则交叉核对",
    }

    evidence = {
        "amount": amount_check, "is_suspended": susp_check,
        "industry_code": industry_check, "limit_flags": limit_check,
        "all_pass": all(x["pass"] for x in (amount_check, susp_check, industry_check, limit_check)),
    }
    (out_dir / "field_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = out_dir / "coverage_report.md"
    if md.is_file():
        lines = ["", "## 字段抽检证据（对照公开源）", ""]
        for key, label in (("amount", "真实成交额"), ("is_suspended", "PIT 停牌"),
                           ("industry_code", "PIT 行业"), ("limit_flags", "涨跌停")):
            x = evidence[key]
            lines.append(f"- **{label}**（{key}）：{'PASS' if x['pass'] else 'FAIL'} — {x['note']}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(evidence, ensure_ascii=False, indent=2))
        lines.append("```")
        md.write_text(md.read_text(encoding="utf-8").rstrip() + "\n" + "\n".join(lines), encoding="utf-8")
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
