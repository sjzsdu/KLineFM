"""模型、评估与 CLI 端到端测试。"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from klinefm.cli import main as cli_main
from klinefm.data import SplitSpec, build_samples
from klinefm.eval import evaluate_all_baselines, evaluate_scores
from klinefm.model import PatchTSTTriplet


def test_patchtst_forward_shapes_and_freeze():
    m = PatchTSTTriplet(window_len=20, patch_len=5, d_model=16, nhead=2, layers=1, ffn_ratio=2)
    out = m(torch.randn(4, 20, 10))
    assert out["direction"].shape == (4, 3, 3)
    assert out["excess"].shape == (4, 3)
    assert out["max_dd"].shape == (4, 3) and out["future_vol"].shape == (4, 3)
    m.freeze_backbone()
    assert not m.proj.weight.requires_grad and m.excess_head.weight.requires_grad
    m.unfreeze_backbone()
    assert m.proj.weight.requires_grad


def test_eval_metrics_and_baselines(panel_factory):
    spec = SplitSpec(window_len=20, horizons=(1, 5, 20), train_end="2017-07-01",
                     val_end="2017-09-01", test_end="2017-10-15", embargo_days=21, min_history=10)
    panel = panel_factory(n_symbols=8, n_days=220)
    train = build_samples(panel, spec, "train")
    val = build_samples(panel, spec, "val")
    val.bucket_edges = train.bucket_edges
    scores = np.arange(len(val), dtype=np.float64)
    metrics = evaluate_scores(scores, val, horizon=5, n_quantiles=3, cost_bps=10.0, holding_days=5)
    assert metrics["eval_sample_count"] == len(val)
    assert np.isfinite(metrics["rank_ic_mean"]) and len(metrics["quantile_returns"]) == 3
    baselines = evaluate_all_baselines(val, horizon=5, n_quantiles=3)
    assert set(baselines) == {"buy_and_hold", "momentum_20d", "reversal_5d", "moving_average_cross"}


def test_cli_ingest_train_eval_end_to_end(tmp_path, panel_factory):
    panel = panel_factory(n_symbols=6, n_days=220)
    seed = tmp_path / "seed"
    (seed / "bars").mkdir(parents=True)
    for sym, g in panel.groupby("symbol"):
        g[["trade_date", "symbol", "open", "high", "low", "close", "volume", "amount"]].to_csv(
            seed / "bars" / f"{sym}.csv", index=False
        )
    panel[["symbol", "trade_date", "adj_factor"]].to_csv(seed / "adj_factor.csv", index=False)
    panel[["trade_date", "bench_close"]].drop_duplicates().to_csv(seed / "bench_close.csv", index=False)
    panel[["symbol", "delisted_date"]].dropna().drop_duplicates().to_csv(seed / "delisted.csv", index=False)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "seed: 42\n"
        "data:\n  window_len: 20\n  horizons: [1, 5]\n  n_buckets: 3\n"
        "  train_end: '2017-07-01'\n  val_end: '2017-08-15'\n  test_end: '2017-10-01'\n"
        "  embargo_days: 21\n  min_history: 10\n"
        "model:\n  d_model: 16\n  nhead: 2\n  layers: 1\n  ffn_ratio: 2\n"
        "train:\n  epochs: 1\n  head_epochs: 0\n  batch_size: 32\n  warmup_steps: 2\n"
        "eval:\n  horizon: 5\n  n_quantiles: 3\n  cost_bps: 10.0\n  holding_days: 5\n",
        encoding="utf-8",
    )
    cache = tmp_path / "cache"
    assert cli_main(["ingest", "--source", "seed", "--seed-dir", str(seed), "--cache-dir", str(cache),
                     "--start", "2017-01-01", "--end", "2018-06-01", "--config", str(cfg_path)]) == 0
    out = tmp_path / "run"
    assert cli_main(["train", "--cache-dir", str(cache), "--config", str(cfg_path),
                     "--out-dir", str(out), "--patch-len", "5", "--eval-test"]) == 0
    payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert all(payload["meta"]["audit_before"].values()) and all(payload["meta"]["audit_after"].values())
    assert set(payload["baselines_test"]) == {"buy_and_hold", "momentum_20d", "reversal_5d", "moving_average_cross"}
    assert (out / "checkpoint.pt").is_file() and (out / "experiment_config.json").is_file()
    assert "5日 RankIC" in (out / "report.md").read_text(encoding="utf-8")
    assert cli_main(["eval", "--cache-dir", str(cache), "--config", str(cfg_path),
                     "--checkpoint", str(out / "checkpoint.pt"), "--split", "test",
                     "--out-dir", str(tmp_path / "eval_out")]) == 0


def test_train_fixed_seed_reproducible(tmp_path, panel_factory):
    panel = panel_factory(n_symbols=6, n_days=220)
    seed = tmp_path / "seed"
    (seed / "bars").mkdir(parents=True)
    for sym, g in panel.groupby("symbol"):
        g[["trade_date", "symbol", "open", "high", "low", "close", "volume", "amount"]].to_csv(
            seed / "bars" / f"{sym}.csv", index=False
        )
    panel[["symbol", "trade_date", "adj_factor"]].to_csv(seed / "adj_factor.csv", index=False)
    panel[["trade_date", "bench_close"]].drop_duplicates().to_csv(seed / "bench_close.csv", index=False)
    panel[["symbol", "delisted_date"]].dropna().drop_duplicates().to_csv(seed / "delisted.csv", index=False)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "seed: 42\n"
        "data:\n  window_len: 20\n  horizons: [1, 5]\n  n_buckets: 3\n"
        "  train_end: '2017-07-01'\n  val_end: '2017-08-15'\n  test_end: '2017-10-01'\n"
        "  embargo_days: 21\n  min_history: 10\n"
        "model:\n  d_model: 8\n  nhead: 2\n  layers: 1\n  ffn_ratio: 2\n"
        "train:\n  epochs: 2\n  head_epochs: 1\n  batch_size: 32\n  warmup_steps: 2\n"
        "eval:\n  horizon: 5\n  n_quantiles: 3\n  cost_bps: 10.0\n  holding_days: 5\n",
        encoding="utf-8",
    )
    cache = tmp_path / "cache"
    assert cli_main(["ingest", "--source", "seed", "--seed-dir", str(seed), "--cache-dir", str(cache),
                     "--start", "2017-01-01", "--end", "2018-06-01", "--config", str(cfg_path)]) == 0

    results = []
    for i in range(2):
        out = tmp_path / f"run{i}"
        assert cli_main(["train", "--cache-dir", str(cache), "--config", str(cfg_path),
                         "--out-dir", str(out), "--patch-len", "5", "--eval-test"]) == 0
        payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
        ckpt = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        state = hashlib.sha256(
            b"".join(v.detach().numpy().tobytes() for _, v in sorted(ckpt["state_dict"].items()))
        ).hexdigest()
        results.append((payload["val"], payload["test"], state))
    assert results[0] == results[1]
