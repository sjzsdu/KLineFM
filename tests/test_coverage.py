"""逐日覆盖率审计、PIT 字段落盘与降级消除测试。"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from klinefm.data import (
    BARS_COLUMNS,
    SplitSpec,
    audit_pit,
    compute_coverage,
    ingest_public_seed,
    load_parquet,
    write_coverage_report,
)

SPEC = SplitSpec(window_len=20, horizons=(1, 5, 20), train_end="2017-08-01",
                 val_end="2017-10-15", test_end="2017-12-01", embargo_days=21, min_history=10)


def test_audit_has_ten_checks_including_no_bars_after_delist(panel):
    result = audit_pit(panel, SPEC)
    assert len(result) == 10 and all(result.values())
    bad = panel.copy()
    bad.loc[bad["symbol"] == bad["symbol"].iloc[-1], "delisted_date"] = pd.Timestamp("2017-01-01")
    assert not audit_pit(bad, SPEC)["no_bars_after_delist"]


def test_daily_coverage_and_report(tmp_path, panel):
    uni = panel[["symbol"]].drop_duplicates().copy()
    uni["exchange"] = "SSE"
    uni["board"] = "沪主板"
    uni["list_date"] = panel.groupby("symbol")["trade_date"].min().reindex(uni["symbol"]).values
    uni["delist_date"] = panel.groupby("symbol")["delisted_date"].max().reindex(uni["symbol"]).values
    uni["is_delisted"] = uni["delist_date"].notna()
    uni["active_start"] = uni["list_date"]
    uni["active_end"] = uni["delist_date"].fillna(panel["trade_date"].max())
    cov = compute_coverage(panel, uni, start="2017-01-01", end="2017-12-31",
                           source_matrix={"sources": [{"name": "test", "covers": ["bars"]}], "excluded": ["B shares"]},
                           blockers=[{"id": "X", "status": "blocked", "detail": "d"}], audit=audit_pit(panel, SPEC))
    assert cov["overall_pass"] and all(cov["checks"].values())
    assert cov["daily_listed_coverage"]["min"] == 1.0
    assert cov["pit_factor_coverage"]["all_rows"] == 1.0
    assert cov["universe"]["delisted_coverage"] == 1.0
    md, jp, bp = write_coverage_report(cov, tmp_path)
    assert md.is_file() and jp.is_file() and bp.is_file()
    assert "PASS" in md.read_text(encoding="utf-8")
    assert json.loads(bp.read_text(encoding="utf-8"))[0]["id"] == "X"

    # Remove one symbol's bars -> daily coverage drops and failure is disclosed.
    gap = panel[panel["symbol"] != uni["symbol"].iloc[0]]
    cov2 = compute_coverage(gap, uni, start="2017-01-01", end="2017-12-31", audit=audit_pit(gap, SPEC))
    assert not cov2["overall_pass"] and cov2["daily_listed_coverage"]["missing_symbol_days"] > 0
    assert any(x["symbol"] == uni["symbol"].iloc[0] for x in cov2["daily_listed_coverage"]["uncovered_examples"])

    # Authoritative calendar: deleting all bars of one trading day must be visible.
    cal = pd.Series(sorted(panel["trade_date"].unique()))
    day = cal.iloc[len(cal) // 2]
    gap_day = panel[panel["trade_date"] != day]
    cov3 = compute_coverage(gap_day, uni, start="2017-01-01", end="2017-12-31",
                            calendar=cal, audit=audit_pit(gap_day, SPEC))
    assert cov3["window"]["n_trading_days"] == len(cal)
    assert cov3["calendar_coverage"]["missing_calendar_day_count"] == 1
    assert str(day.date()) in cov3["calendar_coverage"]["missing_calendar_days"]
    assert cov3["daily_listed_coverage"]["min"] < 0.99
    assert not cov3["checks"]["calendar_days_present"]
    assert not cov3["overall_pass"]


def test_full_pit_seed_ingest_no_silent_degradation(tmp_path, panel_factory):
    panel = panel_factory(n_symbols=5, n_days=160)
    panel["amount"] = panel["volume"] * panel["close"] * 1.001
    panel["industry_code"] = "801010.SI"
    panel["limit_up"] = panel["close"] / panel["close"].shift(1).fillna(panel["close"]) >= 1.098
    panel["limit_down"] = panel["close"] / panel["close"].shift(1).fillna(panel["close"]) <= 0.902
    seed = tmp_path / "seed"
    (seed / "bars").mkdir(parents=True)
    for sym, g in panel.groupby("symbol"):
        g[list(BARS_COLUMNS)].to_csv(seed / "bars" / f"{sym}.csv", index=False)
    uni = panel[["symbol"]].drop_duplicates().copy()
    uni["exchange"] = "SSE"
    uni["board"] = "沪主板"
    uni["list_date"] = panel.groupby("symbol")["trade_date"].min().reindex(uni["symbol"]).values
    uni["delist_date"] = panel.groupby("symbol")["delisted_date"].max().reindex(uni["symbol"]).values
    uni["is_delisted"] = uni["delist_date"].notna()
    uni["active_start"] = uni["list_date"]
    uni["active_end"] = uni["delist_date"].fillna(panel["trade_date"].max())
    uni.to_csv(seed / "universe.csv", index=False)
    (seed / "source_matrix.json").write_text(json.dumps({"sources": [], "excluded": []}), encoding="utf-8")
    (seed / "blockers.json").write_text("[]", encoding="utf-8")

    cache, cov_out = tmp_path / "cache", tmp_path / "coverage"
    cov = ingest_public_seed(seed, cache, start="2017-01-01", end="2018-06-01",
                             coverage_out_dir=cov_out, spec=SPEC)
    assert cov["overall_pass"]
    assert cov["degraded_fields"]["is_suspended"]["status"] == "ok"
    assert cov["degraded_fields"]["amount"]["status"] == "ok"
    assert cov["field_nonnull_rate"]["industry_code"]["all_rows"] == 1.0
    loaded = load_parquet(cache)
    assert tuple(loaded.columns) == BARS_COLUMNS
    assert loaded["is_suspended"].sum() == panel["is_suspended"].sum()
    assert loaded["industry_code"].eq("801010.SI").all()
    assert np.allclose(loaded["amount"].to_numpy(), panel.sort_values(["symbol", "trade_date"])["amount"].to_numpy())

    # Fixed seed: a second independent ingest into a different cache produces the same fingerprint.
    cache2 = tmp_path / "cache2"
    ingest_public_seed(seed, cache2, start="2017-01-01", end="2018-06-01",
                       coverage_out_dir=tmp_path / "coverage2", spec=SPEC)
    loaded2 = load_parquet(cache2)
    def fp(df: pd.DataFrame) -> str:
        return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()

    assert fp(loaded) == fp(loaded2)
