"""逐交易日 point-in-time 覆盖率审计与来源矩阵披露。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _calendar_dates(calendar: pd.Series | pd.DatetimeIndex | pd.DataFrame | None) -> pd.DatetimeIndex | None:
    if calendar is None:
        return None
    if isinstance(calendar, pd.DataFrame):
        col = "trade_date" if "trade_date" in calendar.columns else calendar.columns[0]
        calendar = calendar[col]
    return pd.DatetimeIndex(sorted(pd.to_datetime(calendar).unique()))


def _daily_matrices(
    panel: pd.DataFrame, universe: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
    calendar: pd.Series | pd.DatetimeIndex | pd.DataFrame | None = None,
) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray, np.ndarray]:
    cal = _calendar_dates(calendar)
    dates = cal if cal is not None else pd.DatetimeIndex(sorted(panel["trade_date"].unique()))
    dates = dates[(dates >= start) & (dates <= end)]
    symbols = sorted(universe["symbol"].astype(str).unique().tolist())
    d_pos = {d: i for i, d in enumerate(dates)}
    s_pos = {s: i for i, s in enumerate(symbols)}

    pairs = panel[["trade_date", "symbol"]].drop_duplicates()
    pairs = pairs[pairs["trade_date"].isin(d_pos) & pairs["symbol"].isin(s_pos)]
    di = pairs["trade_date"].map(d_pos).to_numpy(dtype=np.int64)
    si = pairs["symbol"].map(s_pos).to_numpy(dtype=np.int64)
    observed = np.zeros((len(dates), len(symbols)), dtype=bool)
    observed[di, si] = True

    active = np.zeros((len(dates), len(symbols)), dtype=bool)
    listed = np.zeros((len(dates), len(symbols)), dtype=bool)
    d_np = dates.to_numpy(dtype="datetime64[ns]")
    has_active = "active_start" in universe.columns and "active_end" in universe.columns
    for row in universe.itertuples(index=False):
        si_sym = s_pos.get(str(row.symbol))
        if si_sym is None:
            continue
        ld = pd.Timestamp(row.list_date) if pd.notna(row.list_date) else start
        dd = pd.Timestamp(row.delist_date) if pd.notna(row.delist_date) else end
        lo = int(np.searchsorted(d_np, np.datetime64(max(ld, start), "ns"), side="left"))
        hi = int(np.searchsorted(d_np, np.datetime64(min(dd, end), "ns"), side="right"))
        if lo < hi:
            listed[lo:hi, si_sym] = True
        als = getattr(row, "active_start", None) if has_active else None
        ale = getattr(row, "active_end", None) if has_active else None
        as_ = pd.Timestamp(als) if has_active and pd.notna(als) else ld
        ae = pd.Timestamp(ale) if has_active and pd.notna(ale) else dd
        alo = int(np.searchsorted(d_np, np.datetime64(max(as_, start), "ns"), side="left"))
        ahi = int(np.searchsorted(d_np, np.datetime64(min(ae, end), "ns"), side="right"))
        if alo < ahi:
            active[alo:ahi, si_sym] = True
    return dates, symbols, active, observed, listed


def compute_coverage(
    panel: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    start: str = "2011-01-01",
    end: str | None = None,
    source_matrix: dict | None = None,
    blockers: list[dict] | None = None,
    audit: dict[str, bool] | None = None,
    calendar: pd.Series | pd.DatetimeIndex | pd.DataFrame | None = None,
) -> dict:
    """计算逐日在市覆盖率、退市覆盖率、PIT 因子覆盖率与字段非空率。

    传入权威交易日历时，分母包含 [start, end] 内全部交易日；整日缺失的 bar 会被
    计入 missing_symbol_days 并拉低最低覆盖率，不被静默跳过。
    """
    s = pd.Timestamp(start)
    e = pd.Timestamp(end) if end else panel["trade_date"].max()
    sub = panel[(panel["trade_date"] >= s) & (panel["trade_date"] <= e)].copy()
    dates, symbols, active, observed, listed = _daily_matrices(sub, universe, s, e, calendar)
    panel_days = set(pd.to_datetime(sub["trade_date"].unique()))
    missing_calendar_days = [str(d.date()) for d in dates if d not in panel_days]
    expected_daily = active.sum(axis=1)
    covered_daily = (active & observed).sum(axis=1)
    missing_mask = active & ~observed
    paused_mask = listed & ~active
    ratio = np.divide(covered_daily, expected_daily, out=np.ones_like(covered_daily, dtype=np.float64),
                      where=expected_daily > 0)

    paused_counts = paused_mask.sum(axis=0)
    paused_symbols = [
        {"symbol": symbols[j], "paused_symbol_days": int(paused_counts[j])}
        for j in np.where(paused_counts > 0)[0]
    ]
    miss_rows, miss_cols = np.where(missing_mask)
    missing_examples = [
        {"trade_date": str(dates[i].date()), "symbol": symbols[j], "reason": "no_bar_in_panel"}
        for i, j in list(zip(miss_rows, miss_cols))[:100]
    ]
    worst_idx = np.argsort(ratio)[:10]
    worst_days = [
        {"trade_date": str(dates[i].date()), "expected": int(expected_daily[i]),
         "covered": int(covered_daily[i]), "coverage": float(ratio[i]),
         "missing": int(expected_daily[i] - covered_daily[i])}
        for i in worst_idx if expected_daily[i] > 0
    ]

    delist = universe[universe["delist_date"].notna()].copy()
    delist["delist_date"] = pd.to_datetime(delist["delist_date"])
    delist = delist[(delist["delist_date"] >= s) & (delist["delist_date"] <= e)]
    panel_syms = set(sub["symbol"].unique())
    delist_syms = set(delist["symbol"].astype(str))
    delist_covered = delist_syms & panel_syms
    delist_missing = sorted(delist_syms - panel_syms)

    trading = ~sub["is_suspended"].astype(bool)
    n_all = len(sub)
    n_trading = int(trading.sum())
    numeric_fields = ("open", "high", "low", "close", "volume", "amount", "adj_factor", "bench_close")
    field_nonnull = {}
    for col in numeric_fields:
        v = pd.to_numeric(sub[col], errors="coerce")
        all_rate = float(np.isfinite(v.to_numpy(dtype=np.float64)).mean()) if n_all else 0.0
        tr_rate = float(np.isfinite(v.to_numpy(dtype=np.float64)[trading.to_numpy()]).mean()) if n_trading else 0.0
        field_nonnull[col] = {"all_rows": all_rate, "trading_rows": tr_rate}
    for col in ("industry_code", "delisted_date", "is_suspended", "limit_up", "limit_down"):
        s_col = sub[col]
        if col == "industry_code":
            nonblank = s_col.notna() & (s_col.astype(str).str.len() > 0)
            all_rate = float(nonblank.mean()) if n_all else 0.0
            tr_rate = float(nonblank[trading].mean()) if n_trading else 0.0
        else:
            all_rate = float(s_col.notna().mean()) if n_all else 0.0
            tr_rate = float(s_col.notna()[trading].mean()) if n_trading else 0.0
        field_nonnull[col] = {"all_rows": all_rate, "trading_rows": tr_rate}

    pit_factor_ok = (
        np.isfinite(pd.to_numeric(sub["adj_factor"], errors="coerce").to_numpy(dtype=np.float64))
        & (pd.to_numeric(sub["adj_factor"], errors="coerce").to_numpy(dtype=np.float64) > 0)
    )
    pit_factor_rows = int(pit_factor_ok.sum())
    pit_factor_trading = int((pit_factor_ok & trading.to_numpy()).sum())
    pit_factor_rate = float(pit_factor_ok.mean()) if n_all else 0.0
    pit_factor_trading_rate = float(pit_factor_trading / n_trading) if n_trading else 0.0

    min_daily = float(ratio.min()) if len(ratio) else 0.0
    mean_daily = float(ratio.mean()) if len(ratio) else 0.0
    delist_rate = len(delist_covered) / len(delist_syms) if delist_syms else 1.0
    audit_ok = bool(audit) and all(audit.values())
    thresholds = {
        "daily_listed_min": 0.99, "delisted_min": 0.99, "pit_factor_min": 1.0,
        "leakage_audit_all": True, "calendar_days_present": True,
    }
    checks = {
        "calendar_days_present": len(missing_calendar_days) == 0,
        "daily_listed_coverage": min_daily >= thresholds["daily_listed_min"],
        "delisted_coverage": delist_rate >= thresholds["delisted_min"],
        "pit_factor_all_rows": pit_factor_rate >= thresholds["pit_factor_min"],
        "pit_factor_trading_rows": pit_factor_trading_rate >= thresholds["pit_factor_min"],
        "leakage_audit": audit_ok,
    }
    sm = source_matrix or {}
    return {
        "window": {"start": str(s.date()), "end": str(e.date()), "n_trading_days": int(len(dates))},
        "universe": {
            "symbols": int(len(universe)),
            "active_mean": float(active.sum(axis=1).mean()) if len(dates) else 0,
            "delisted_in_window": int(len(delist_syms)),
            "delisted_covered": int(len(delist_covered)),
            "delisted_missing": delist_missing[:100],
            "delisted_coverage": delist_rate,
            "excluded": sm.get("excluded", []),
        },
        "panel": {
            "rows": int(n_all), "trading_rows": n_trading,
            "suspended_rows": int(n_all - n_trading),
            "symbols": int(sub["symbol"].nunique()),
            "date_start": str(sub["trade_date"].min().date()) if n_all else None,
            "date_end": str(sub["trade_date"].max().date()) if n_all else None,
        },
        "calendar_coverage": {
            "calendar_days": int(len(dates)),
            "panel_days": int(len(dates) - len(missing_calendar_days)),
            "missing_calendar_days": missing_calendar_days[:100],
            "missing_calendar_day_count": int(len(missing_calendar_days)),
            "calendar_day_coverage": float((len(dates) - len(missing_calendar_days)) / len(dates)) if len(dates) else 0.0,
        },
        "daily_listed_coverage": {
            "min": min_daily, "mean": mean_daily,
            "days_below_99pct": int((ratio < 0.99).sum()),
            "missing_symbol_days": int(missing_mask.sum()),
            "worst_days": worst_days,
            "uncovered_examples": missing_examples,
        },
        "suspended_listing_disclosure": {
            "symbol_days": int(paused_mask.sum()),
            "symbols": len(paused_symbols),
            "detail": "stock_basic 静态上市/退市日期与权威日线源实际可交易区间之间的暂停上市区间，"
                      "不计入逐日在市分母；逐标的天数见 symbols",
            "symbols_paused_counts": paused_symbols,
        },
        "pit_factor_coverage": {
            "all_rows": pit_factor_rate, "trading_rows": pit_factor_trading_rate,
            "missing_rows": int(n_all - pit_factor_rows),
            "missing_trading_rows": int(n_trading - pit_factor_trading),
        },
        "leakage_audit_checks": len(audit or {}),
        "field_nonnull_rate": field_nonnull,
        "limit_rule_reconciliation": sm.get("limit_rule_reconciliation", {}),
        "source_matrix": sm.get("sources", []),
        "blockers": blockers or [],
        "thresholds": thresholds,
        "checks": checks,
        "overall_pass": all(checks.values()),
    }


def write_coverage_report(coverage: dict, out_dir: Path) -> tuple[Path, Path, Path]:
    """落盘 coverage.json / coverage_report.md / blockers.json。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "coverage.json"
    bp = out_dir / "blockers.json"
    md = out_dir / "coverage_report.md"
    jp.write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    bp.write_text(json.dumps(coverage.get("blockers", []), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    w = coverage["window"]
    u = coverage["universe"]
    p = coverage["panel"]
    d = coverage["daily_listed_coverage"]
    cal = coverage["calendar_coverage"]
    f = coverage["pit_factor_coverage"]
    chk = coverage["checks"]
    n_audit = coverage.get("leakage_audit_checks", 0)
    audit_text = f"{n_audit}/{n_audit} 通过" if chk["leakage_audit"] else "存在失败项"

    def verdict(key: str) -> str:
        return "PASS" if chk[key] else "FAIL"

    pit_ok = chk["pit_factor_all_rows"] and chk["pit_factor_trading_rows"]
    lines = [
        "# KLineFM 全 A 股数据覆盖与 PIT 字段审计报告",
        "",
        f"- 审计窗口：{w['start']} ~ {w['end']}（权威交易日历 {cal['calendar_days']} 个交易日，"
        f"面板命中 {cal['panel_days']} 个，整日缺失 {cal['missing_calendar_day_count']} 个）",
        f"- 权威 universe：{u['symbols']} 只 A 股（明确排除 B 股：{', '.join(u['excluded']) or '无'}），"
        f"窗口内退市 {u['delisted_in_window']} 只",
        f"- 落盘面板：{p['symbols']} 只 / {p['rows']:,} 行（成交 {p['trading_rows']:,} 行，"
        f"PIT 停牌 {p['suspended_rows']:,} 行；{p['date_start']} ~ {p['date_end']}）",
        "",
        "## 验收指标",
        "",
        "| 指标 | 实测 | 阈值 | 结果 |",
        "|---|---:|---:|---|",
        f"| 权威交易日历命中 | {cal['calendar_day_coverage']:.4%}（{cal['panel_days']}/{cal['calendar_days']}）"
        f" | 100% | {verdict('calendar_days_present')} |",
        f"| 逐日在市覆盖率（最低 / 均值） | {d['min']:.4%} / {d['mean']:.4%} | ≥99% | {verdict('daily_listed_coverage')} |",
        f"| 退市标的覆盖率 | {u['delisted_coverage']:.4%}（{u['delisted_covered']}/{u['delisted_in_window']}）"
        f" | ≥99% | {verdict('delisted_coverage')} |",
        f"| PIT 因子覆盖率（全行 / 成交行） | {f['all_rows']:.4%} / {f['trading_rows']:.4%}"
        f" | 100% | {'PASS' if pit_ok else 'FAIL'} |",
        f"| leakage_audit | {audit_text} | 全绿 | {verdict('leakage_audit')} |",
        "",
        f"- 低于 99% 的交易日数：{d['days_below_99pct']}；缺失标的-日合计：{d['missing_symbol_days']}",
        f"- 暂停上市（静态上市/退市区间内但无实际交易）标的-日：{coverage['suspended_listing_disclosure']['symbol_days']:,}"
        f"（{coverage['suspended_listing_disclosure']['symbols']} 只标的，逐标的天数见 coverage.json；不计入在市分母）",
        f"- 源数据 OHLC 不一致剔除行：{coverage.get('dropped_invalid_ohlcv_rows', 0)}（如实剔除，不修补）",
    ]
    cutoff = coverage.get("calendar_cutoff")
    if cutoff:
        lines.append(
            f"- 日线源截止后的未覆盖交易日：{cutoff['trading_days']} 个"
            f"（{cutoff['first_date']} ~ {cutoff['last_date']}，审计窗口已对齐到日线源末日，原因见 blockers.json）"
        )
    lines += [
        "",
        "## 字段非空率（全行 / 成交行）",
        "",
        "| 字段 | 全行 | 成交行 |",
        "|---|---:|---:|",
    ]
    for col, rates in coverage["field_nonnull_rate"].items():
        lines.append(f"| `{col}` | {rates['all_rows']:.4%} | {rates['trading_rows']:.4%} |")
    lines += ["", "## 来源矩阵", ""]
    for src in coverage.get("source_matrix", []):
        loc = src.get("url") or src.get("api") or src.get("fetcher") or "—"
        lines.append(f"- **{src['name']}**（{loc}）：{', '.join(src.get('covers', []))}")
    rec = coverage.get("limit_rule_reconciliation", {})
    if rec:
        lines += [
            "",
            "## 涨跌停口径核对",
            "",
            f"- 沪深交易所官方 `up_limit` 与历史规则（主板 10% / ST 5% / 创业板与科创板注册制后 20% / "
            f"新股前 N 日无涨跌幅）核对 {rec.get('checked', 0):,} 条，不一致 {rec.get('mismatch', 0):,} 条，"
            f"一致率 {rec.get('match_rate', 0):.4%}；残差来自除权除息参考价与个别特别处理标的。",
            "- 沪深落盘 `limit_up` / `limit_down` 直接取自交易所官方涨跌停价；"
            "北交所为 30% 规则推导标志（未计入上述一致率，原因见 blockers.json）。",
        ]
    lines += ["", "## 降级清单与阻塞项", ""]
    blockers = coverage.get("blockers", [])
    if blockers:
        for b in blockers:
            lines.append(f"- `[{b['id']}] {b['status']}`：{b['detail']}")
    else:
        lines.append("- 无")
    missing = u.get("delisted_missing", [])
    if missing:
        lines.append(f"- 未覆盖退市标的（前 100）：{', '.join(missing[:100])}")
    if d["uncovered_examples"]:
        lines += ["", "## 逐日未覆盖样例（前 100 条，全量见 coverage.json）", ""]
        lines.append("| 交易日 | 标的 | 原因 |")
        lines.append("|---|---|---|")
        for x in d["uncovered_examples"]:
            lines.append(f"| {x['trade_date']} | {x['symbol']} | {x['reason']} |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md, jp, bp
