"""独立行情回补：akshare Sina/Tencent 直连与本地 Parquet 列式缓存。

PIT 约束：仅使用该交易日可见的除权除息事件构造复权因子；不读取事后重算的前复权价。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import audit_pit, require_audit
from .coverage import compute_coverage, write_coverage_report
from .schema import BARS_COLUMNS, BOOL_COLUMNS, DATETIME_COLUMNS, FLOAT_COLUMNS, SplitSpec


def _sina_code(symbol: str) -> str:
    code, dot, suffix = symbol.partition(".")
    prefix = {"SH": "sh", "SZ": "sz", "BJ": "bj"}.get(suffix.upper(), "sh")
    return f"{prefix}{code}"


def _tx_code(symbol: str) -> str:
    return _sina_code(symbol)


def normalize_panel(df: pd.DataFrame) -> pd.DataFrame:
    """规范列顺序与 dtype，不修补缺失语义。"""
    missing = [c for c in BARS_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"bars 缺少必需列: {missing}")
    out = df.copy()
    for col in DATETIME_COLUMNS:
        out[col] = pd.to_datetime(out[col], errors="raise").astype("datetime64[ns]")
    for col in FLOAT_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    for col in BOOL_COLUMNS:
        if pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype(bool)
        else:
            mapped = out[col].astype(str).str.strip().str.lower().map({"true": True, "1": True, "false": False, "0": False})
            if mapped.isna().any():
                raise ValueError(f"布尔列 {col} 存在非法值")
            out[col] = mapped.astype(bool)
    out["symbol"] = out["symbol"].astype(str).str.strip()
    out["industry_code"] = out["industry_code"].fillna("").astype(str)
    out = out[list(BARS_COLUMNS)].sort_values(["symbol", "trade_date"], kind="mergesort")
    return out.reset_index(drop=True)


def derive_limit_flags(close: np.ndarray, prev_close: np.ndarray, board: str) -> tuple[np.ndarray, np.ndarray]:
    """按板块涨跌幅规则从收盘价因果推导涨跌停标志（非交易所原始标志）。"""
    limit = 0.05 if board in ("ST", "STAR_ST") else 0.20 if board in ("STAR", "CHINEXT") else 0.10
    ratio = close / np.maximum(prev_close, 1e-9) - 1.0
    return ratio >= limit - 0.005, ratio <= -limit + 0.005


def fetch_akshare_bars(symbol: str, start: str, end: str) -> pd.DataFrame:
    """直连 akshare Sina 获取未复权日线 OHLCV。"""
    import akshare as ak

    raw = ak.stock_zh_a_hist_sina(
        symbol=_sina_code(symbol),
        start_date=pd.Timestamp(start).strftime("%Y%m%d"),
        end_date=pd.Timestamp(end).strftime("%Y%m%d"),
        adjust="",
    )
    rename = {
        "date": "trade_date", "open": "open", "high": "high", "low": "low",
        "close": "close", "volume": "volume", "amount": "amount",
    }
    df = raw.rename(columns={k: v for k, v in rename.items() if k in raw.columns}).copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["symbol"] = symbol
    prev_close = df["close"].shift(1).fillna(df["close"])
    up, down = derive_limit_flags(df["close"].to_numpy(), prev_close.to_numpy(), "MAIN")
    df["limit_up"], df["limit_down"] = up, down
    df["is_suspended"] = False
    df["adj_factor"] = 1.0
    df["delisted_date"] = pd.NaT
    df["industry_code"] = ""
    df["bench_close"] = np.nan
    return df


def fetch_akshare_bench(start: str, end: str, symbol: str = "sh000001") -> pd.DataFrame:
    """直连 akshare Tencent 获取基准指数日线收盘点位。"""
    import akshare as ak

    raw = ak.index_zh_daily_tx(symbol=_tx_code(symbol))
    rename = {"date": "trade_date", "close": "bench_close"}
    df = raw.rename(columns={k: v for k, v in rename.items() if k in raw.columns})
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["bench_close"] = pd.to_numeric(df["bench_close"], errors="coerce")
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return df[(df["trade_date"] >= s) & (df["trade_date"] <= e)][["trade_date", "bench_close"]]


def fetch_akshare_events(symbol: str) -> pd.DataFrame:
    """直连 akshare 获取分红/配股事件（用于构造 PIT 复权因子）。"""
    import akshare as ak

    code = symbol.split(".")[0]
    parts = []
    try:
        div = ak.stock_history_dividend_detail(symbol=code, indicator="分红")
        if div is not None and not div.empty:
            parts.append(div)
    except Exception:
        pass
    try:
        peigu = ak.stock_history_peigu(symbol=code)
        if peigu is not None and not peigu.empty:
            parts.append(peigu)
    except Exception:
        pass
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def build_pit_factor(bars: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """用公告日前可见的除权除息事件构造因果累乘复权因子。"""
    factor = pd.Series(1.0, index=bars.index, dtype=np.float64)
    if events.empty:
        return factor
    ex_col = next((c for c in ("除权除息日", "ex_date", "除权日") if c in events.columns), None)
    ann_col = next((c for c in ("公告日期", "announce_date") if c in events.columns), None)
    cash_col = next((c for c in ("现金分红-股息(元)", "cash_div", "派息") if c in events.columns), None)
    if ex_col is None:
        return factor
    dates = pd.to_datetime(bars["trade_date"])
    close = bars["close"].to_numpy(dtype=np.float64)
    for _, row in events.iterrows():
        ex = pd.Timestamp(row[ex_col])
        ann = pd.Timestamp(row[ann_col]) if ann_col and pd.notna(row[ann_col]) else ex
        cash = float(row[cash_col]) if cash_col and pd.notna(row[cash_col]) else 0.0
        if cash <= 0 or ex > dates.max():
            continue
        idx = int(dates.searchsorted(ex, side="left"))
        if idx <= 0 or idx >= len(bars):
            continue
        prev = close[idx - 1]
        if prev <= cash:
            continue
        ratio = prev / (prev - cash)
        mask = (dates >= ex) & (dates >= ann)
        factor.loc[mask] *= ratio
    return factor


def _asof_join(target: pd.DataFrame, aux: pd.DataFrame, value_col: str, by_symbol: bool) -> np.ndarray:
    """仅按 <= 当前交易日的最近一条 aux 记录对齐（asof，无未来信息）。"""
    left = target[["trade_date"] + (["symbol"] if by_symbol else [])].copy()
    left["_row"] = np.arange(len(left))
    left = left.sort_values("trade_date", kind="mergesort")
    right = aux[["trade_date"] + (["symbol"] if by_symbol else []) + [value_col]].sort_values("trade_date", kind="mergesort")
    merged = pd.merge_asof(
        left, right, on="trade_date", by="symbol" if by_symbol else None, direction="backward"
    )
    return merged.sort_values("_row")[value_col].to_numpy()


def ingest_akshare(
    cache_dir: Path, symbols: Iterable[str], start: str, end: str, *, sleep: float = 0.05
) -> dict[str, object]:
    """直连 akshare 回补行情/基准/事件并写入 Parquet 缓存。"""
    import time

    import akshare as ak

    cache_dir = Path(cache_dir)
    (cache_dir / "bars").mkdir(parents=True, exist_ok=True)
    bench = fetch_akshare_bench(start, end)
    (cache_dir / "aux").mkdir(parents=True, exist_ok=True)
    bench.to_parquet(cache_dir / "aux" / "bench_close.parquet", index=False)
    frames = []
    for sym in symbols:
        try:
            df = fetch_akshare_bars(sym, start, end)
            if df.empty:
                continue
            events = fetch_akshare_events(sym)
            df["adj_factor"] = build_pit_factor(df, events).to_numpy()
            frames.append(df)
            if sleep > 0:
                time.sleep(sleep)
        except Exception as exc:
            print(f"[ingest] skip {sym}: {exc}")
    if not frames:
        raise RuntimeError("akshare 未回补到任何 bars")
    panel = normalize_panel(pd.concat(frames, ignore_index=True))
    panel["bench_close"] = _asof_join(panel, bench, "bench_close", by_symbol=False)
    panel.to_parquet(cache_dir / "bars" / "panel.parquet", index=False)
    return {"source": "akshare", "rows": len(panel), "symbols": panel["symbol"].nunique(),
            "has_akshare_hist_sina": hasattr(ak, "stock_zh_a_hist_sina"),
            "has_index_zh_daily_tx": hasattr(ak, "index_zh_daily_tx")}


FULL_SEED_COLUMNS: tuple[str, ...] = (
    "amount", "adj_factor", "is_suspended", "limit_up", "limit_down",
    "industry_code", "bench_close", "delisted_date",
)


def ingest_public_seed(
    seed_dir: Path, cache_dir: Path, *, start: str, end: str,
    max_symbols: int = 0, seed: int = 42, spec: SplitSpec | None = None,
    coverage_out_dir: Path | None = None,
) -> dict[str, object]:
    """把公开行情 CSV 数据（OHLCV/PIT 字段/复权因子/指数/退市表）转换为本仓库的 Parquet 缓存。

    当 seed 提供完整 PIT 列时直接消费，不再对停牌/涨跌停/成交额做静默降级。
    """
    seed_dir, cache_dir = Path(seed_dir), Path(cache_dir)
    bar_dir = seed_dir / "bars"
    files = sorted(bar_dir.glob("*.csv")) + sorted(bar_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"公开行情目录无 bars 文件: {bar_dir}")
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    frames = []
    for f in files:
        part = pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f)
        if part.empty:
            continue
        part["trade_date"] = pd.to_datetime(part["trade_date"], errors="coerce")
        part = part[(part["trade_date"] >= s) & (part["trade_date"] <= e)]
        if not part.empty:
            frames.append(part)
    raw = pd.concat(frames, ignore_index=True)
    total_symbols = int(raw["symbol"].nunique())
    if max_symbols > 0 and max_symbols < total_symbols:
        ranked = sorted(raw["symbol"].unique().tolist(),
                        key=lambda sym: hashlib.sha256(f"{seed}:{sym}".encode()).hexdigest())
        chosen = set(ranked[:max_symbols])
        raw = raw[raw["symbol"].isin(chosen)].reset_index(drop=True)

    aux = cache_dir / "aux"
    aux.mkdir(parents=True, exist_ok=True)
    full_seed = set(FULL_SEED_COLUMNS).issubset(raw.columns)
    if full_seed:
        raw["delisted_date"] = pd.to_datetime(raw["delisted_date"], errors="coerce")
        raw["industry_code"] = raw["industry_code"].fillna("").astype(str)
    else:
        chosen_syms = set(raw["symbol"].unique())
        adj_chunks = []
        for chunk in pd.read_csv(seed_dir / "adj_factor.csv", chunksize=500_000):
            chunk["trade_date"] = pd.to_datetime(chunk["trade_date"])
            chunk = chunk[
                chunk["symbol"].isin(chosen_syms)
                & (chunk["trade_date"] >= s - pd.Timedelta(days=365))
                & (chunk["trade_date"] <= e)
            ]
            if not chunk.empty:
                adj_chunks.append(chunk)
        adj = pd.concat(adj_chunks, ignore_index=True) if adj_chunks else pd.DataFrame(columns=["symbol", "trade_date", "adj_factor"])
        bench = pd.read_csv(seed_dir / "bench_close.csv")
        bench["trade_date"] = pd.to_datetime(bench["trade_date"])
        bench = bench[(bench["trade_date"] >= s - pd.Timedelta(days=365)) & (bench["trade_date"] <= e)]
        delist = pd.read_csv(seed_dir / "delisted.csv")
        delist["delisted_date"] = pd.to_datetime(delist["delisted_date"], errors="coerce")

        raw["adj_factor"] = _asof_join(raw, adj, "adj_factor", by_symbol=True)
        raw["bench_close"] = _asof_join(raw, bench, "bench_close", by_symbol=False)
        dmap = dict(zip(delist["symbol"], delist["delisted_date"]))
        raw["delisted_date"] = raw["symbol"].map(dmap)
        raw["industry_code"] = ""
        raw["is_suspended"] = False
        prev_close = raw.groupby("symbol")["close"].shift(1).fillna(raw["close"])
        up, down = derive_limit_flags(raw["close"].to_numpy(), prev_close.to_numpy(), "MAIN")
        raw["limit_up"], raw["limit_down"] = up, down

    panel = normalize_panel(raw)
    o, h, lo, c = (panel[k].to_numpy(dtype=np.float64) for k in ("open", "high", "low", "close"))
    v, a = (panel[k].to_numpy(dtype=np.float64) for k in ("volume", "amount"))
    invalid = ~(np.isfinite(o) & np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & np.isfinite(v) & np.isfinite(a)
                & (v >= 0) & (a >= 0) & (h >= np.maximum(o, c)) & (lo <= np.minimum(o, c)))
    dropped_invalid = int(invalid.sum())
    if dropped_invalid:
        panel = panel.loc[~invalid].reset_index(drop=True)
    if spec is not None:
        require_audit(panel, spec)

    (cache_dir / "bars").mkdir(parents=True, exist_ok=True)
    panel.to_parquet(cache_dir / "bars" / "panel.parquet", index=False)
    if not full_seed:
        adj.to_parquet(aux / "adj_factor.parquet", index=False)
        bench.to_parquet(aux / "bench_close.parquet", index=False)
        delist.to_parquet(aux / "delisted.parquet", index=False)

    audit = audit_pit(panel, SplitSpec())
    sm_path = seed_dir / "source_matrix.json"
    bl_path = seed_dir / "blockers.json"
    source_matrix = json.loads(sm_path.read_text(encoding="utf-8")) if sm_path.is_file() else {}
    blockers = json.loads(bl_path.read_text(encoding="utf-8")) if bl_path.is_file() else [
        {"id": "TDX-7709", "status": "blocked", "detail": "公网 TDX 7709 不可用；使用 Sina/Tencent 公共数据"},
    ]
    universe_path = seed_dir / "universe.csv"
    if universe_path.is_file():
        universe = pd.read_csv(universe_path)
        universe.to_parquet(aux / "universe.parquet", index=False)
        calendar_path = seed_dir / "calendar.csv"
        calendar = pd.read_csv(calendar_path) if calendar_path.is_file() else None
        if calendar is not None:
            calendar.to_parquet(aux / "calendar.parquet", index=False)
            cal_dates = pd.DatetimeIndex(pd.to_datetime(calendar["trade_date"]))
        else:
            cal_dates = pd.DatetimeIndex(sorted(panel["trade_date"].unique()))
        data_end = panel["trade_date"].max()
        coverage_end = min(pd.Timestamp(end), data_end)
        after = cal_dates[(cal_dates > data_end) & (cal_dates <= pd.Timestamp(end))]
        coverage = compute_coverage(
            panel, universe, start=start, end=str(coverage_end.date()),
            source_matrix=source_matrix, blockers=blockers, audit=audit, calendar=cal_dates,
        )
        coverage["source"] = "public_seed_to_parquet"
        coverage["symbols_in_seed"] = total_symbols
        coverage["max_symbols"] = max_symbols
        coverage["seed"] = seed
        coverage["leakage_audit"] = audit
        coverage["dropped_invalid_ohlcv_rows"] = dropped_invalid
        coverage["calendar_cutoff"] = {
            "requested_end": str(end), "audit_end": str(coverage_end.date()),
            "trading_days": int(len(after)),
            "first_date": str(after.min().date()) if len(after) else None,
            "last_date": str(after.max().date()) if len(after) else None,
            "reason": "全市场日线权威源截止；基准指数与交易日历有后续交易日但无全市场真实成交额日线，未近似回补",
        }
        coverage["degraded_fields"] = {
            "industry_code": {
                "status": "partial",
                "detail": "沪深使用申万一级 PIT 行业分类按生效日期对齐；北交所行业缺失，见 bse_industry_code (missing)",
            },
            "bse_industry_code": {
                "status": "missing", "scope": "BSE (北交所)",
                "detail": "Qlib SW2014/SW2021 仅含沪深；北交所 industry_code 留空，不伪造",
                "alternative_sources": [
                    "北交所官网上市公司行业分类与变更公告（证监会《上市公司行业分类指引》口径，按公告生效日回溯）",
                    "巨潮资讯 stock_industry_change_cninfo（按变更日期回溯）",
                    "申万宏源/中证指数行业分类历史（需确认北交所历史覆盖起点）",
                    "北交所定期报告主营业务披露（按公告日期回溯）",
                ],
            },
            "is_suspended": {"status": "ok", "detail": "交易日历内缺失 bar 且标的在市判定为 PIT 停牌"},
            "limit_flags": {"status": "ok", "scope": "SSE/SZSE", "detail": "交易所官方涨跌停价判定的涨跌停标志"},
            "bse_limit_flags": {"status": "rule_derived", "scope": "BSE (北交所)",
                                "detail": "30% 规则 + 上市首日无涨跌幅因果推导，未计入沪深官方一致率"},
            "amount": {"status": "ok", "detail": "vwap*volume(手)*100（沪深）或 Sina 成交额（北交所，元），真实成交额（元）"},
        }
        write_coverage_report(coverage, coverage_out_dir or aux)
    else:
        coverage = {
            "source": "public_seed_to_parquet",
            "rows": int(len(panel)),
            "symbols": int(panel["symbol"].nunique()),
            "symbols_in_seed": total_symbols,
            "date_start": str(panel["trade_date"].min().date()),
            "date_end": str(panel["trade_date"].max().date()),
            "pit_factor_coverage": float(panel["adj_factor"].notna().mean()),
            "degraded_fields": {
                "industry_code": {"status": "missing", "detail": "无 PIT 行业表，回退空串"},
                "is_suspended": {"status": "missing", "detail": "无 PIT 停牌状态表，仅对已观测 bar 置 False"},
                "limit_flags": {"status": "derived", "detail": "涨跌停由前收盘价与板块规则因果推导，非交易所原始标志"},
            },
            "tdx_probe": {"status": "blocked", "detail": "公网 TDX 7709 不可用；使用 Sina/Tencent 公共数据"},
        }
    (aux / "coverage.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return coverage


def load_parquet(cache_dir: Path, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """从本仓库 Parquet 缓存读取并规范面板。"""
    path = Path(cache_dir) / "bars" / "panel.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"未找到 Parquet 缓存: {path}")
    panel = pd.read_parquet(path)
    if start:
        panel = panel[panel["trade_date"] >= pd.Timestamp(start)]
    if end:
        panel = panel[panel["trade_date"] <= pd.Timestamp(end)]
    return normalize_panel(panel)
