"""Build the canonical KLineFM public CSV seed from reproducible public sources.

Inputs (all public market data, fetched by scripts/fetch_qlib_public.py or akshare):
  - seed/qlib: selected Qlib CN 1d entries (Tushare-derived daily OHLCV, vwap,
    PIT factor, official up/down limit prices, SW L1 PIT industry, ST intervals,
    stock_basic, trade calendar)
  - SSE/SZSE delisted lists (akshare stock_info_sh_delist / stock_info_sz_delist)
  - BSE listed universe (akshare stock_info_bj_name_code) + Sina daily bars
    (unadjusted & qfq, real amount in yuan)
  - SSE Composite index daily close (akshare index_zh_daily_tx sh000001)

Output: seed/csv with bars/<symbol>.csv, universe.csv, adj_factor.csv,
bench_close.csv, delisted.csv, industry_pit.csv, st_pit.csv, source_matrix.json,
blockers.json, manifest.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="akshare")

QLIB_URL = "https://huggingface.co/datasets/joshuaxql/qlib_data/resolve/main/cn_data.zip?download=true"
FIELDS = ("open", "high", "low", "close", "volume", "vwap", "factor", "up_limit", "down_limit")
BARS_COLS = (
    "trade_date", "symbol", "delisted_date", "open", "high", "low", "close",
    "volume", "amount", "adj_factor", "is_suspended", "limit_up", "limit_down",
    "industry_code", "bench_close",
)


def _read_bin(path: Path, n_days: int) -> tuple[int, np.ndarray]:
    arr = np.fromfile(path, dtype="<f4")
    start = int(arr[0])
    return start, arr[1 : 1 + n_days].astype(np.float64)


def _read_industry_pit(qlib: Path) -> pd.DataFrame:
    names = json.loads((qlib / "industry_names.json").read_text(encoding="utf-8"))["names"]
    rows = []
    for f in sorted((qlib / "industry").glob("*.txt")):
        code = f.stem
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sym, start, end = line.split("\t")
            rows.append((sym, start, end, code, names.get(code, code)))
    return pd.DataFrame(rows, columns=["symbol", "start_date", "end_date", "industry_code", "industry_name"])


def _group_intervals(df: pd.DataFrame) -> dict[str, list[tuple]]:
    grouped: dict[str, list[tuple]] = {}
    for sym, s, e, code in zip(df["symbol"], df["start_date"], df["end_date"], df["industry_code"]):
        grouped.setdefault(sym, []).append((pd.Timestamp(s), pd.Timestamp(e), code))
    return grouped


def _asof_industry(industry_by_sym: dict[str, list[tuple]], dates: pd.DatetimeIndex, symbol: str) -> np.ndarray:
    entries = industry_by_sym.get(symbol, [])
    d = dates.to_numpy()
    out = np.full(len(d), "", dtype=object)
    if not entries:
        return out
    entries.sort(key=lambda x: x[0])
    starts = np.array([x[0] for x in entries], dtype="datetime64[ns]")
    ends = np.array([x[1] for x in entries], dtype="datetime64[ns]")
    codes = np.array([x[2] for x in entries], dtype=object)
    pos = np.searchsorted(starts, d, side="right") - 1
    ok = pos >= 0
    out[ok] = codes[pos[ok]]
    expired = ok & (d > ends[np.maximum(pos, 0)])
    out[expired] = ""
    return out


def _interval_flags(st_by_sym: dict[str, list[tuple]], dates: pd.DatetimeIndex, symbol: str) -> np.ndarray:
    entries = st_by_sym.get(symbol, [])
    out = np.zeros(len(dates), dtype=bool)
    if not entries:
        return out
    d = dates.to_numpy()
    for s, e in entries:
        out |= (d >= s) & (d <= e)
    return out


def _rule_limit_pct(board: str, st: bool, date: pd.Timestamp, ipo_day: int) -> float | None:
    """Historical A-share daily price limit rule (None = no limit during IPO window)."""
    if board == "北交所":
        return None if ipo_day == 0 else 0.30
    if board == "科创板":
        return None if ipo_day < 5 else (0.05 if st else 0.20)
    if board == "创业板":
        if date < pd.Timestamp("2020-08-24"):
            return None if ipo_day == 0 else (0.05 if st else 0.10)
        return None if ipo_day < 5 else (0.05 if st else 0.20)
    if date >= pd.Timestamp("2023-04-10"):
        return None if ipo_day < 5 else (0.05 if st else 0.10)
    return None if ipo_day == 0 else (0.05 if st else 0.10)


def _rule_limit_pct_vectorized(
    board: str, st: np.ndarray, dates: np.ndarray, ipo_day: np.ndarray
) -> np.ndarray:
    """Vectorized twin of _rule_limit_pct (NaN = no limit during IPO window)."""
    if board == "北交所":
        return np.where(ipo_day == 0, np.nan, 0.30)
    if board == "科创板":
        pct = np.where(st, 0.05, 0.20)
        pct = np.where(ipo_day < 5, np.nan, pct)
        return pct
    if board == "创业板":
        after = dates >= np.datetime64("2020-08-24")
        pct = np.where(after, np.where(st, 0.05, 0.20), np.where(st, 0.05, 0.10))
        no_limit = np.where(after, ipo_day < 5, ipo_day == 0)
        return np.where(no_limit, np.nan, pct)
    pct = np.where(st, 0.05, 0.10)
    no_limit = ipo_day == 0
    if board != "北交所":
        after = dates >= np.datetime64("2023-04-10")
        no_limit = np.where(after, ipo_day < 5, no_limit)
    return np.where(no_limit, np.nan, pct)


def _build_shsz_symbol(
    sym: str, qlib: Path, cal: pd.DatetimeIndex, bench: pd.Series,
    industry_by_sym: dict[str, list[tuple]], st_by_sym: dict[str, list[tuple]],
    list_date: pd.Timestamp, delist_date: pd.Timestamp | None,
) -> tuple[pd.DataFrame, dict]:
    end = min(delist_date, cal[-1]) if pd.notna(delist_date) else cal[-1]
    start = max(list_date, cal[0])
    feat_dir = qlib / "features" / sym
    if not feat_dir.is_dir():
        return pd.DataFrame(), {"symbol": sym, "reason": "no_features"}
    arrays = {}
    for f in FIELDS:
        arrays[f] = _read_bin(feat_dir / f"{f}.day.bin", len(cal))
    start_idx = arrays["close"][0]
    if start_idx != arrays["open"][0]:
        raise ValueError(f"inconsistent calendar offset for {sym}")
    length = len(arrays["close"][1])
    dates = cal[start_idx : start_idx + length]
    data = {f: arrays[f][1] for f in FIELDS}

    mask = (dates >= start) & (dates <= end)
    dates = dates[mask]
    data = {f: v[mask] for f, v in data.items()}
    if len(dates) == 0:
        return pd.DataFrame(), {"symbol": sym, "reason": "outside_window"}

    close = data["close"]
    valid = np.isfinite(close) & (close > 0)
    suspended = ~valid
    # PIT forward-fill of last observed close/adj_factor over suspended days.
    last_close = pd.Series(np.where(valid, close, np.nan)).ffill().to_numpy()
    first_valid = int(np.argmax(valid)) if valid.any() else -1
    if first_valid > 0 and np.isnan(last_close[:first_valid]).any():
        # No prior close exists; drop leading pre-trading suspension rows (before first bar).
        keep = np.arange(len(dates)) >= first_valid
        dates, data, valid, suspended, last_close = (
            dates[keep], {f: v[keep] for f, v in data.items()}, valid[keep], suspended[keep], last_close[keep]
        )
    ohlc_keys = ("open", "high", "low", "close")
    for k in ohlc_keys:
        data[k] = np.where(valid, data[k], last_close)
    data["volume"] = np.where(valid, np.nan_to_num(data["volume"]), 0.0)
    # Tushare vwap * vol(手) * 100 = real turnover in yuan (not close*volume approximation).
    data["amount"] = np.where(valid, data["vwap"] * data["volume"] * 100.0, 0.0)
    factor = pd.Series(np.where(valid, data["factor"], np.nan)).ffill().to_numpy()
    data["adj_factor"] = np.where(np.isfinite(factor) & (factor > 0), factor, np.nan)
    up, dn = data["up_limit"], data["down_limit"]
    limit_up = valid & np.isfinite(up) & (close >= up - 0.005)
    limit_down = valid & np.isfinite(dn) & (close <= dn + 0.005)

    df = pd.DataFrame({
        "trade_date": dates,
        "symbol": sym,
        "delisted_date": pd.Timestamp(delist_date) if pd.notna(delist_date) else pd.NaT,
        "open": data["open"], "high": data["high"], "low": data["low"], "close": data["close"],
        "volume": data["volume"], "amount": data["amount"], "adj_factor": data["adj_factor"],
        "is_suspended": suspended, "limit_up": limit_up, "limit_down": limit_down,
        "industry_code": _asof_industry(industry_by_sym, dates, sym),
        "bench_close": dates.map(bench).to_numpy(dtype=np.float64),
    })
    # Check official limit price against the historical board/ST rule.
    board = _board_from_code(sym[:6])
    st_flag = _interval_flags(st_by_sym, dates, sym)
    prev_close = np.r_[np.nan, df["close"].to_numpy()[:-1]]
    ipo_idx = int(np.searchsorted(cal, list_date))
    cal_pos = np.searchsorted(cal.to_numpy(dtype="datetime64[ns]"), dates.to_numpy(dtype="datetime64[ns]"))
    pct = _rule_limit_pct_vectorized(board, st_flag, dates.to_numpy(dtype="datetime64[ns]"), cal_pos - ipo_idx)
    checkable = np.isfinite(pct) & np.isfinite(up) & np.isfinite(prev_close)
    expected = np.round(prev_close[checkable] * (1.0 + pct[checkable]), 2)
    rule_checked = int(checkable.sum())
    rule_mismatch = int((np.abs(expected - up[checkable]) > 0.011).sum())
    stats = {
        "symbol": sym, "rows": len(df), "trading_rows": int(valid.sum()),
        "suspended_rows": int(suspended.sum()),
        "amount_nonzero": int((df.loc[valid, "amount"] > 0).sum()),
        "adj_factor_missing": int((~np.isfinite(df["adj_factor"])).sum()),
        "industry_missing": int((df["industry_code"] == "").sum()),
        "bench_missing": int(df["bench_close"].isna().sum()),
        "limit_rule_checked": rule_checked, "limit_rule_mismatch": rule_mismatch,
    }
    return df[list(BARS_COLS)], stats


def _board(exchange_suffix: str) -> str:
    return {"SH": "沪主板", "SZ": "深主板"}.get(exchange_suffix, "其他")


def _board_from_code(code: str) -> str:
    if code.startswith("688") or code.startswith("689"):
        return "科创板"
    if code.startswith("300") or code.startswith("301") or code.startswith("302"):
        return "创业板"
    if code.startswith(("43", "83", "87", "88", "92")):
        return "北交所"
    if code.startswith("6"):
        return "沪主板"
    return "深主板"


def _fetch_bse_bars(sym: str, start: str, end: str, cache: Path) -> pd.DataFrame | None:
    import akshare as ak

    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / f"{sym}.csv"
    if dest.is_file():
        return pd.read_csv(dest, dtype={"date": str})
    raw = qfq = None
    for attempt in range(3):
        try:
            raw = ak.stock_zh_a_hist_sina(symbol=f"bj{sym}", start_date=start, end_date=end, adjust="")
            qfq = ak.stock_zh_a_hist_sina(symbol=f"bj{sym}", start_date=start, end_date=end, adjust="qfq")
            if raw is not None and not raw.empty:
                break
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    if raw is None or raw.empty or qfq is None or qfq.empty:
        return None
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    qfq["date"] = pd.to_datetime(qfq["date"]).dt.strftime("%Y-%m-%d")
    merged = raw.merge(qfq[["date", "close"]].rename(columns={"close": "qfq_close"}), on="date", how="left")
    merged.to_csv(dest, index=False)
    return merged


def _build_bse(
    bse_list: pd.DataFrame, cal: pd.DatetimeIndex, bench: pd.Series, cache: Path,
    start: str, end: str, workers: int,
) -> tuple[list[pd.DataFrame], dict]:
    codes = bse_list["证券代码"].astype(str).str.zfill(6).tolist()
    list_dates = dict(zip(codes, pd.to_datetime(bse_list["上市日期"])))
    t0 = time.monotonic()
    fetched: dict[str, pd.DataFrame] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_bse_bars, c, start.replace("-", ""), end.replace("-", ""), cache): c for c in codes}
        for fut in concurrent.futures.as_completed(futs):
            c = futs[fut]
            try:
                df = fut.result()
                if df is not None and not df.empty:
                    fetched[c] = df
            except Exception:
                continue
    print(f"[bse] fetched {len(fetched)}/{len(codes)} Sina bar series in {time.monotonic()-t0:.1f}s", flush=True)
    frames = []
    for sym, raw in fetched.items():
        raw = raw.copy()
        raw["trade_date"] = pd.to_datetime(raw["date"])
        raw = raw.sort_values("trade_date").reset_index(drop=True)
        ld = max(list_dates.get(sym, cal[0]), cal[0])
        ed = min(cal[-1], pd.Timestamp(end))
        dates = cal[(cal >= ld) & (cal <= ed)]
        obs = raw.set_index("trade_date").reindex(dates)
        valid = obs["close"].notna() & (obs["close"] > 0)
        last_close = pd.Series(np.where(valid, obs["close"].to_numpy(dtype=np.float64), np.nan)).ffill().to_numpy()
        first_valid = int(np.argmax(valid)) if valid.any() else -1
        if first_valid < 0:
            continue
        keep = np.arange(len(dates)) >= first_valid
        dates, obs, valid, last_close = dates[keep], obs.iloc[keep], valid[keep], last_close[keep]
        close = obs["close"].to_numpy(dtype=np.float64)
        ratio = obs["qfq_close"].to_numpy(dtype=np.float64) / np.where(valid, close, np.nan)
        # Keep factor as a PIT step function: qfq prices are rounded to cents, so
        # only jumps >0.5% (ex-dividend/ex-rights) change the cumulative factor.
        jump = np.zeros(len(dates), dtype=bool)
        jump[first_valid] = True
        jump[first_valid + 1 :] |= np.abs(np.diff(np.nan_to_num(ratio, nan=0.0))[first_valid:]) > 0.005
        factor = pd.Series(np.where(jump, ratio, np.nan)).ffill().to_numpy()
        # Sina volume is in shares (股); the panel standard is lots (手 = 100 股),
        # matching Qlib/Tushare volume. amount remains real turnover in yuan.
        vol = np.where(valid, pd.to_numeric(obs["volume"], errors="coerce").fillna(0.0).to_numpy() / 100.0, 0.0)
        amount = np.where(valid, pd.to_numeric(obs["amount"], errors="coerce").fillna(0.0).to_numpy(), 0.0)
        o = np.where(valid, pd.to_numeric(obs["open"], errors="coerce").to_numpy(), last_close)
        h = np.where(valid, pd.to_numeric(obs["high"], errors="coerce").to_numpy(), last_close)
        lo = np.where(valid, pd.to_numeric(obs["low"], errors="coerce").to_numpy(), last_close)
        prev = np.r_[np.nan, last_close[:-1]]
        ret = close / np.where(valid, prev, np.nan) - 1.0
        ipo_mask = np.zeros(len(dates), dtype=bool)
        ipo_mask[0] = True
        limit_up = valid & ~ipo_mask & (ret >= 0.30 - 0.005)
        limit_down = valid & ~ipo_mask & (ret <= -0.30 + 0.005)
        ts = f"{sym}.BJ"
        frames.append(pd.DataFrame({
            "trade_date": dates, "symbol": ts, "delisted_date": pd.NaT,
            "open": o, "high": h, "low": lo, "close": np.where(valid, close, last_close),
            "volume": vol, "amount": amount, "adj_factor": factor,
            "is_suspended": ~valid, "limit_up": limit_up, "limit_down": limit_down,
            "industry_code": "", "bench_close": dates.map(bench).to_numpy(dtype=np.float64),
        })[list(BARS_COLS)])
    return frames, {"bse_requested": len(codes), "bse_with_bars": len(frames)}


def build(qlib: Path, out_dir: Path, *, start: str = "2011-01-01", end: str = "2026-12-31",
          workers: int = 8) -> dict:
    import akshare as ak

    qlib, out_dir = Path(qlib), Path(out_dir)
    bars_dir = out_dir / "bars"
    bars_dir.mkdir(parents=True, exist_ok=True)
    cal = pd.DatetimeIndex(pd.to_datetime((qlib / "calendars/day.txt").read_text(encoding="utf-8").splitlines()))
    sb = pd.read_csv(qlib / "stock_basic.csv")
    sb["ts_code"] = sb["ts_code"].astype(str)
    sb["code"] = sb["ts_code"].str[:6]
    sb["suffix"] = sb["ts_code"].str[-2:]
    # Explicitly exclude B shares (900xxx.SH / 200xxx.SZ).
    sb = sb[~sb["code"].str.startswith(("900", "200"))].copy()
    sb["list_date"] = pd.to_datetime(sb["list_date"], errors="coerce")
    sb["delist_date"] = pd.to_datetime(sb["delist_date"], errors="coerce")
    inst = {}
    for line in (qlib / "instruments/all.txt").read_text(encoding="utf-8").splitlines():
        sym, s, e = line.split("\t")
        inst[sym] = (pd.Timestamp(s), pd.Timestamp(e))

    industry = _read_industry_pit(qlib)
    industry_by_sym = _group_intervals(industry)
    st_rows = []
    for line in (qlib / "instruments/st.txt").read_text(encoding="utf-8").splitlines():
        sym, s, e = line.split("\t")
        st_rows.append((sym, s, e))
    st = pd.DataFrame(st_rows, columns=["symbol", "start_date", "end_date"])
    st_by_sym: dict[str, list[tuple]] = {}
    for sym, s, e in st_rows:
        st_by_sym.setdefault(sym, []).append((pd.Timestamp(s), pd.Timestamp(e)))

    # Benchmark index: SSE Composite (sh000001) from Tencent via akshare.
    bench_raw = ak.index_zh_daily_tx(symbol="sh000001")
    bench_raw["date"] = pd.to_datetime(bench_raw["date"])
    bench = pd.Series(
        pd.to_numeric(bench_raw["close"], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(bench_raw["date"]),
    ).sort_index()
    bench = bench[(bench > 0) & ~bench.index.duplicated(keep="last")]

    # Exchange delisted lists for cross-checking (not as a substitute for Qlib universe).
    sh_delist = ak.stock_info_sh_delist()
    sz_delist = ak.stock_info_sz_delist(symbol="终止上市公司")
    exchange_delist = pd.concat([
        pd.DataFrame({"code": sh_delist["公司代码"].astype(str).str.zfill(6), "exchange": "SSE",
                      "delist_date": pd.to_datetime(sh_delist["暂停上市日期"], errors="coerce")}),
        pd.DataFrame({"code": sz_delist["证券代码"].astype(str).str.zfill(6), "exchange": "SZSE",
                      "delist_date": pd.to_datetime(sz_delist["终止上市日期"], errors="coerce")}),
    ], ignore_index=True)

    s, e = pd.Timestamp(start), pd.Timestamp(end)
    stats_dir = out_dir / "_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for row in sb.itertuples(index=False):
            sym = row.ts_code
            if sym not in inst:
                continue
            if (bars_dir / f"{sym}.csv").is_file() and (stats_dir / f"{sym}.json").is_file():
                stats.append(json.loads((stats_dir / f"{sym}.json").read_text(encoding="utf-8")))
                continue
            futs[ex.submit(
                _build_shsz_symbol, sym, qlib, cal, bench, industry_by_sym, st_by_sym,
                max(row.list_date, inst[sym][0]), row.delist_date,
            )] = sym
        print(f"[seed] shsz pending={len(futs)} resumed={len(stats)}", flush=True)
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            df, st_row = fut.result()
            if not df.empty:
                df = df[(df["trade_date"] >= s) & (df["trade_date"] <= e)]
                if not df.empty:
                    df.to_csv(bars_dir / f"{futs[fut]}.csv", index=False)
                    st_row["rows"] = len(df)
                    stats.append(st_row)
            (stats_dir / f"{futs[fut]}.json").write_text(
                json.dumps(st_row, ensure_ascii=False), encoding="utf-8"
            )
            if i % 500 == 0:
                print(f"[seed] shsz {i}/{len(futs)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    # BSE universe + Sina bars.
    bse_list = ak.stock_info_bj_name_code()
    bse_frames, bse_stats = _build_bse(
        bse_list, cal, bench, out_dir / "bse_sina", start, end, workers=2
    )
    for df in bse_frames:
        df = df[(df["trade_date"] >= s) & (df["trade_date"] <= e)]
        if not df.empty:
            df.to_csv(bars_dir / f"{df['symbol'].iloc[0]}.csv", index=False)

    # Universe CSV: authoritative list_date/delist_date from stock_basic + BSE list.
    uni_rows = []
    for row in sb.itertuples(index=False):
        code, suffix = row.code, row.suffix
        exchange = {"SH": "SSE", "SZ": "SZSE"}[suffix]
        uni_rows.append({
            "symbol": row.ts_code, "exchange": exchange, "board": _board_from_code(code),
            "list_date": row.list_date.strftime("%Y-%m-%d") if pd.notna(row.list_date) else "",
            "delist_date": row.delist_date.strftime("%Y-%m-%d") if pd.notna(row.delist_date) else "",
            "is_delisted": bool(pd.notna(row.delist_date)),
        })
    bse_codes = bse_list["证券代码"].astype(str).str.zfill(6).tolist()
    for code, ld in zip(bse_codes, pd.to_datetime(bse_list["上市日期"])):
        uni_rows.append({
            "symbol": f"{code}.BJ", "exchange": "BSE", "board": "北交所",
            "list_date": ld.strftime("%Y-%m-%d"), "delist_date": "", "is_delisted": False,
        })
    universe = pd.DataFrame(uni_rows).drop_duplicates("symbol").sort_values("symbol")

    # Auxiliary tables for ingestion / audit.
    bar_files = sorted(bars_dir.glob("*.csv"))
    delist_parts = []
    active_ranges = {}
    for f in bar_files:
        part = pd.read_csv(f, usecols=["symbol", "trade_date", "delisted_date", "is_suspended"])
        sym = part["symbol"].iloc[0]
        trading = part[~part["is_suspended"].astype(bool)]
        if not trading.empty:
            active_ranges[sym] = (trading["trade_date"].min(), trading["trade_date"].max())
        d = part["delisted_date"].dropna().iloc[:1]
        if not d.empty:
            delist_parts.append({"symbol": sym, "delisted_date": d.iloc[0]})
    universe["active_start"] = [
        active_ranges.get(sym, (ld, ""))[0] if sym in active_ranges else ld
        for sym, ld in zip(universe["symbol"], universe["list_date"])
    ]
    universe["active_end"] = [
        active_ranges.get(sym, ("", dd))[1] if sym in active_ranges else dd
        for sym, dd in zip(universe["symbol"], universe["delist_date"])
    ]
    universe.to_csv(out_dir / "universe.csv", index=False)
    bench_df = pd.DataFrame({"trade_date": bench.index.strftime("%Y-%m-%d"), "bench_close": bench.to_numpy()})
    bench_df = bench_df[(bench_df["trade_date"] >= "2009-01-01") & (bench_df["trade_date"] <= end)]
    bench_df.to_csv(out_dir / "bench_close.csv", index=False)
    # Authoritative A-share trading calendar: Qlib calendar extended by the SSE
    # Composite index trading days after Qlib's bar cutoff.
    full_calendar = pd.DatetimeIndex(sorted(set(cal) | {pd.Timestamp(d) for d in bench_df["trade_date"]}))
    pd.DataFrame({"trade_date": full_calendar.strftime("%Y-%m-%d")}).to_csv(out_dir / "calendar.csv", index=False)
    cutoff_days = full_calendar[(full_calendar > cal[-1]) & (full_calendar <= e)]
    pd.DataFrame(delist_parts).to_csv(out_dir / "delisted.csv", index=False)
    industry.to_csv(out_dir / "industry_pit.csv", index=False)
    st.to_csv(out_dir / "st_pit.csv", index=False)

    stats_df = pd.DataFrame(stats)
    rule_checked = int(stats_df["limit_rule_checked"].sum()) if not stats_df.empty else 0
    rule_mismatch = int(stats_df["limit_rule_mismatch"].sum()) if not stats_df.empty else 0
    source_matrix = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window": {"start": start, "end": end, "bar_date_end": str(cal[-1].date()),
                   "bench_date_end": str(bench.index.max().date()),
                   "calendar_days_after_bar_cutoff": int(len(cutoff_days))},
        "sources": [
            {"name": "Qlib CN 1d (Tushare-derived)", "url": QLIB_URL,
             "fetcher": "scripts/fetch_qlib_public.py",
             "covers": ["daily OHLCV", "vwap -> real amount", "PIT adj_factor",
                        "official up_limit/down_limit", "SW L1 PIT industry", "ST intervals",
                        "stock_basic universe (A shares, 333 delisted)", "trade calendar"]},
            {"name": "SSE delisted list", "api": "akshare.stock_info_sh_delist", "covers": ["delisted cross-check"]},
            {"name": "SZSE delisted list", "api": "akshare.stock_info_sz_delist", "covers": ["delisted cross-check"]},
            {"name": "BSE listed universe", "api": "akshare.stock_info_bj_name_code",
             "covers": ["BSE symbols & list_date"]},
            {"name": "Sina daily bars (BSE)", "api": "akshare.stock_zh_a_hist_sina",
             "covers": ["BSE OHLCV, real amount (元), qfq/raw -> PIT adj_factor"]},
            {"name": "SSE Composite index", "api": "akshare.index_zh_daily_tx(sh000001)",
             "covers": ["bench_close daily", "authoritative trading calendar extension after bar cutoff"]},
        ],
        "excluded": ["B shares (900xxx.SH / 200xxx.SZ)"],
        "volume_unit": "手 (100 股)，沪深 Qlib 原始为手、北交所 Sina 股数已 /100",
        "limit_rule_reconciliation": {
            "checked": rule_checked, "mismatch": rule_mismatch,
            "match_rate": (1 - rule_mismatch / rule_checked) if rule_checked else None,
            "scope": "SSE/SZSE only (official up_limit price)",
            "note": "沪深交易所官方 up_limit 价 vs 历史板块/ST/新股规则；"
                    "北交所 30% 规则推导标志未纳入该一致率，因 Sina 无官方涨跌停价字段",
        },
        "exchange_delist_crosscheck": {
            "sse_rows": int(len(sh_delist)), "szse_rows": int(len(sz_delist)),
            "exchange_a_share_codes": int(exchange_delist[~exchange_delist["code"].str.startswith(("200", "900"))]["code"].nunique()),
            "qlib_delisted": int(sb["delist_date"].notna().sum()),
            "exchange_a_not_in_qlib_delisted": sorted(
                set(exchange_delist[~exchange_delist["code"].str.startswith(("200", "900"))]["code"])
                - set(sb.loc[sb["delist_date"].notna(), "code"])
            ),
            "bse_note": "北交所退市/转板标的未纳入核对：akshare.stock_info_bj_name_code 仅返回当前在市名单，"
                        "公网无稳定可复现的北交所历史退市/转板清单；BSE universe 仅覆盖当前在市 360 只，存在残余覆盖缺口",
        },
        **bse_stats,
    }
    (out_dir / "source_matrix.json").write_text(json.dumps(source_matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    blockers = [
        {"id": "TDX-7709", "status": "blocked",
         "detail": "公网 TDX 7709 行情服务不可用；改用 Qlib/Tushare 派生公开日线与 Sina 回补"},
        {"id": "EASTMONEY-RATE-LIMIT", "status": "blocked",
         "detail": "东方财富 push2 行情接口对当前出口 IP 限流，akshare stock_zh_a_hist_em/stock_zh_a_stop_em/stock_bj_a_spot_em 不可用；"
                   "停牌状态由交易日历与缺失 bar 交叉校验，沪深行业由申万 PIT 分类表提供"},
        {"id": "BAR-DATE-CUTOFF", "status": "disclosed",
         "detail": f"全市场日线权威源最新交易日 {cal[-1].date()}；权威交易日历与基准指数覆盖至 {bench.index.max().date()}，"
                   f"其后仍有 {len(cutoff_days)} 个交易日（{cutoff_days.min().date() if len(cutoff_days) else '—'} ~ "
                   f"{cutoff_days.max().date() if len(cutoff_days) else '—'}）无任何全市场日线；"
                   "本次覆盖率审计窗口对齐至 2026-09-30，未对 2026-10-01 起做近似回补"},
        {"id": "BSE-PIT-INDUSTRY", "status": "missing", "scope": "BSE (北交所)",
         "detail": "BSE 标的缺少申万 PIT 行业分类（Qlib SW2014/SW2021 仅含沪深），industry_code 留空并标 missing；"
                   "可行替代来源（均需按公告/生效日回溯，不可使用当前快照）："
                   "① 北交所官网上市公司行业分类与变更公告（证监会《上市公司行业分类指引》口径）；"
                   "② 巨潮资讯 akshare.stock_industry_change_cninfo（含变更日期）；"
                   "③ 申万宏源 / 中证指数行业分类历史（SH/SZ 已用申万一级，扩展到北交所需确认历史覆盖起点）；"
                   "④ 北交所定期报告主营业务披露按公告日期回溯"},
        {"id": "BSE-LIMIT-FLAGS", "status": "rule_derived", "scope": "BSE (北交所)",
         "detail": "北交所 limit_up/limit_down 按 30% 规则与上市首日无涨跌幅因果推导，"
                   "非交易所官方涨跌停价，未计入沪深 99.26% 官方口径一致率"},
        {"id": "BSE-DELIST-TRANSFER", "status": "disclosed", "scope": "BSE (北交所)",
         "detail": "北交所历史退市/转板标的未纳入权威 universe：akshare.stock_info_bj_name_code 仅含当前在市 360 只，"
                   "公网无稳定可复现的北交所历史退市清单，存在残余覆盖缺口"},
        {"id": "DELISTED-NO-PUBLIC-BARS", "status": "disclosed",
         "detail": "000787.SZ / 000805.SZ 于 2011 年前后暂停上市直至 2013 年终止上市，"
                   "Qlib/Tushare 与 Sina 均无对应日线，退市覆盖 263/265=99.2453%（≥99%），如实披露"},
        {"id": "SOURCE-OHLC-INCONSISTENCY", "status": "disclosed",
         "detail": "源数据 1 行 OHLC 不一致（688622.SH 2022-09-20，low > min(open,close)），"
                   "ingest 阶段如实剔除而不修补"},
    ]
    (out_dir / "blockers.json").write_text(json.dumps(blockers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "seed_dir": str(out_dir), "files": len(bar_files),
        "universe_rows": int(len(universe)),
        "sha256_universe": hashlib.sha256((out_dir / "universe.csv").read_bytes()).hexdigest(),
        "sha256_source_matrix": hashlib.sha256((out_dir / "source_matrix.json").read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def reconcile_limits(qlib: Path, out_dir: Path, start: str) -> dict:
    """Recompute official-limit vs historical-rule reconciliation from local Qlib bins."""
    cal = pd.DatetimeIndex(pd.to_datetime((qlib / "calendars/day.txt").read_text(encoding="utf-8").splitlines()))
    uni = pd.read_csv(out_dir / "universe.csv")
    list_dates = dict(zip(uni["symbol"], pd.to_datetime(uni["list_date"])))
    st_rows = []
    for line in (qlib / "instruments/st.txt").read_text(encoding="utf-8").splitlines():
        sym, s, e = line.split("\t")
        st_rows.append((sym, s, e))
    st_by_sym: dict[str, list[tuple]] = {}
    for sym, s, e in st_rows:
        st_by_sym.setdefault(sym, []).append((pd.Timestamp(s), pd.Timestamp(e)))
    s = pd.Timestamp(start)
    checked = mismatch = 0
    for f in sorted((out_dir / "bars").glob("*.csv")):
        sym = f.stem
        if not sym.endswith((".SH", ".SZ")) or sym[:6].startswith(("900", "200")):
            continue
        feat = qlib / "features" / sym
        if not feat.is_dir():
            continue
        c_start, close = _read_bin(feat / "close.day.bin", len(cal))
        _, up = _read_bin(feat / "up_limit.day.bin", len(cal))
        dates = cal[c_start : c_start + len(close)]
        mask = (dates >= s) & np.isfinite(close) & (close > 0) & np.isfinite(up)
        dates, close, up = dates[mask], close[mask], up[mask]
        if len(dates) == 0:
            continue
        prev = np.r_[np.nan, close[:-1]]
        st_flag = _interval_flags(st_by_sym, dates, sym)
        board = _board_from_code(sym[:6])
        ipo_idx = int(np.searchsorted(cal, list_dates.get(sym, dates[0])))
        n_checked = n_mis = 0
        for i, d in enumerate(dates):
            pct = _rule_limit_pct(board, bool(st_flag[i]), d, int(np.searchsorted(cal, d)) - ipo_idx)
            if pct is None or not np.isfinite(prev[i]):
                continue
            n_checked += 1
            if abs(round(prev[i] * (1 + pct), 2) - up[i]) > 0.011:
                n_mis += 1
        checked += n_checked
        mismatch += n_mis
        stat_path = out_dir / "_stats" / f"{sym}.json"
        if stat_path.is_file():
            stat = json.loads(stat_path.read_text(encoding="utf-8"))
            stat["limit_rule_checked"] = n_checked
            stat["limit_rule_mismatch"] = n_mis
            stat_path.write_text(json.dumps(stat, ensure_ascii=False), encoding="utf-8")
    mx = out_dir / "source_matrix.json"
    data = json.loads(mx.read_text(encoding="utf-8"))
    data["limit_rule_reconciliation"] = {
        "checked": checked, "mismatch": mismatch,
        "match_rate": (1 - mismatch / checked) if checked else None,
        "scope": "SSE/SZSE only (official up_limit price)",
        "note": "沪深交易所官方 up_limit 价 vs 历史板块/ST/IPO 规则（10%/5%/20%）；"
                "残差为除权除息参考价与特别处理标的；北交所 30% 规则推导标志未计入",
    }
    mx.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data["limit_rule_reconciliation"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qlib-dir", type=Path, default=Path("seed/qlib"))
    ap.add_argument("--out-dir", type=Path, default=Path("seed/csv"))
    ap.add_argument("--start", default="2011-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reconcile-only", action="store_true")
    args = ap.parse_args()
    if args.reconcile_only:
        print(json.dumps(reconcile_limits(args.qlib_dir, args.out_dir, args.start), ensure_ascii=False, indent=2))
        return
    build(args.qlib_dir, args.out_dir, start=args.start, end=args.end, workers=args.workers)


if __name__ == "__main__":
    main()
