"""多窗口 walk-forward、分块全市场评估与复现测试。"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from klinefm.cli import main as cli_main
from klinefm.data import build_samples
from klinefm.eval import (
    WindowSpec,
    evaluate_scores,
    evaluate_universe_chunked,
    load_walk_forward_config,
)
from klinefm.eval.baselines import baseline_scores


def _write_seed(tmp_path, panel) -> tuple:
    seed = tmp_path / "seed"
    (seed / "bars").mkdir(parents=True)
    for sym, g in panel.groupby("symbol"):
        g[["trade_date", "symbol", "open", "high", "low", "close", "volume", "amount"]].to_csv(
            seed / "bars" / f"{sym}.csv", index=False
        )
    panel[["symbol", "trade_date", "adj_factor"]].to_csv(seed / "adj_factor.csv", index=False)
    panel[["trade_date", "bench_close"]].drop_duplicates().to_csv(seed / "bench_close.csv", index=False)
    panel[["symbol", "delisted_date"]].dropna().drop_duplicates().to_csv(seed / "delisted.csv", index=False)
    cfg = tmp_path / "wf.yaml"
    cfg.write_text(
        "seed: 42\n"
        "data:\n  window_len: 20\n  horizons: [1, 5]\n  n_buckets: 3\n"
        "  train_end: '2017-08-01'\n  val_end: '2017-10-01'\n  test_end: '2017-12-01'\n"
        "  embargo_days: 21\n  min_history: 10\n"
        "model:\n  d_model: 8\n  nhead: 2\n  layers: 1\n  ffn_ratio: 2\n"
        "train:\n  epochs: 1\n  head_epochs: 0\n  batch_size: 32\n  warmup_steps: 2\n"
        "eval:\n  horizon: 5\n  n_quantiles: 3\n  cost_bps: 10.0\n  holding_days: 5\n"
        "walk_forward:\n  train_max_symbols: 6\n  eval_chunk_symbols: 3\n"
        "  windows:\n"
        "    - name: w1\n      train_end: '2017-08-01'\n      val_end: '2017-10-01'\n      test_end: '2017-12-01'\n"
        "    - name: w2\n      train_end: '2017-10-01'\n      val_end: '2017-12-01'\n      test_end: '2018-03-01'\n",
        encoding="utf-8",
    )
    cache = tmp_path / "cache"
    assert cli_main(["ingest", "--source", "seed", "--seed-dir", str(seed),
                     "--cache-dir", str(cache), "--start", "2017-01-01", "--end", "2019-01-01",
                     "--config", str(cfg)]) == 0
    return cfg, cache


def test_default_walk_forward_windows_valid():
    wf = load_walk_forward_config("configs/walk_forward.yaml")
    assert len(wf.windows) >= 4
    assert wf.train_max_symbols > 250
    assert wf.windows[0].embargo_days >= max(wf.base.data.horizons)
    assert any(w.test_end > "2021-01-01" for w in wf.windows)
    for w in wf.windows:
        assert w.train_end < w.val_end < w.test_end
        spec = w.to_split_spec(wf.base)
        assert spec.embargo_days >= max(spec.horizons)


def test_chunked_eval_matches_monolithic(panel_factory):
    panel = panel_factory(n_symbols=6, n_days=260)
    wf = load_walk_forward_config("configs/walk_forward.yaml")
    from dataclasses import replace
    cfg = replace(wf.base, data=replace(wf.base.data, window_len=20, horizons=(1, 5), min_history=10))
    w = WindowSpec("unit", train_end="2017-06-01", val_end="2017-09-01", test_end="2017-12-01")
    spec = w.to_split_spec(cfg)
    train = build_samples(panel, spec, "train")
    test = build_samples(panel, spec, "test")
    test.bucket_edges = train.bucket_edges
    mono = evaluate_scores(baseline_scores("reversal_5d", test), test, horizon=cfg.eval.horizon)
    _, chunked, counts = evaluate_universe_chunked(
        panel, spec, "test", None, cfg, train.bucket_edges, chunk_symbols=2
    )
    assert counts["n_samples"] == len(test)
    for key in ("rank_ic_mean", "icir", "quantile_monotonicity", "annualized_excess_return", "turnover"):
        assert np.isclose(chunked["reversal_5d"][key], mono[key], equal_nan=True)


def test_walk_forward_cli_all_stages_and_eval_consistency(tmp_path, panel_factory):
    panel = panel_factory(n_symbols=6, n_days=420)
    cfg, cache = _write_seed(tmp_path, panel)
    out = tmp_path / "wf_out"
    assert cli_main(["walk-forward", "--cache-dir", str(cache), "--config", str(cfg),
                     "--out-dir", str(out)]) == 0
    summary = (out / "walk_forward_summary.md").read_text(encoding="utf-8")
    assert "5 日 RankIC 是否稳定高于最强信号基线" in summary
    assert "扣费后是否稳定跑赢 buy_and_hold" in summary
    assert "与 WAN-501（P1.5）旧结果的分节对比" in summary
    for name in ("w1", "w2"):
        d = out / name
        assert (d / "report.md").is_file() and (d / "report.json").is_file()
        assert (d / "experiment_config.json").is_file() and (d / "checkpoint.pt").is_file()
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        assert all(rep["meta"]["audit_before"].values()) and all(rep["meta"]["audit_after"].values())
        assert set(rep["baselines_test"]) == {"buy_and_hold", "momentum_20d", "reversal_5d", "moving_average_cross"}
        eval_out = tmp_path / f"eval_{name}"
        assert cli_main(["eval", "--cache-dir", str(cache), "--walk-forward-config", str(cfg),
                         "--window", name, "--checkpoint", str(d / "checkpoint.pt"), "--split", "test",
                         "--out-dir", str(eval_out)]) == 0
        rerun = json.loads((eval_out / "report.json").read_text(encoding="utf-8"))
        for key in ("rank_ic_mean", "icir", "quantile_monotonicity", "annualized_excess_return"):
            a, b = rerun["test"][key], rep["test"][key]
            assert (a is None and b is None) or np.isclose(a, b, equal_nan=True)


def test_walk_forward_staged_reproducible(tmp_path, panel_factory):
    panel = panel_factory(n_symbols=6, n_days=420)
    cfg, cache = _write_seed(tmp_path, panel)
    results = []
    for i in range(2):
        out = tmp_path / f"staged{i}"
        assert cli_main(["walk-forward", "--cache-dir", str(cache), "--config", str(cfg),
                         "--out-dir", str(out), "--stage", "train", "--windows", "w1"]) == 0
        assert cli_main(["walk-forward", "--cache-dir", str(cache), "--config", str(cfg),
                         "--out-dir", str(out), "--stage", "val", "--windows", "w1",
                         "--chunk-range", "0:1"]) == 0
        ckpt = torch.load(out / "w1" / "checkpoint.pt", map_location="cpu", weights_only=False)
        state = hashlib.sha256(
            b"".join(v.detach().numpy().tobytes() for _, v in sorted(ckpt["state_dict"].items()))
        ).hexdigest()
        meta = json.loads((out / "w1" / "train_meta.json").read_text(encoding="utf-8"))
        with np.load(out / "w1" / "val_eval_part_0_1.npz", allow_pickle=True) as z:
            score = z["klinefm_patchtst__score"]
        results.append((state, meta["val_selection_rankic_subset"], score))
    assert results[0][0] == results[1][0]
    assert results[0][1] == results[1][1]
    assert np.array_equal(results[0][2], results[1][2])
