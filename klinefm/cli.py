"""独立 CLI：ingest / train / eval。"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from klinefm.data import (
    attach_bucket_edges,
    audit_pit,
    build_samples,
    ingest_akshare,
    ingest_public_seed,
    load_parquet,
    require_audit,
)
from klinefm.eval import evaluate_all_baselines, evaluate_scores, write_report
from klinefm.model import PatchTSTTriplet, fit_model, load_config, predict_excess, set_seed


def _fingerprint(panel: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(panel.reset_index(drop=True), index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _select_symbols(panel: pd.DataFrame, max_symbols: int, seed: int) -> tuple[pd.DataFrame, dict[str, object]]:
    symbols = sorted(panel["symbol"].unique().tolist())
    if max_symbols <= 0 or max_symbols >= len(symbols):
        return panel, {"enabled": False, "symbols_total": len(symbols), "symbols_selected": len(symbols)}
    ranked = sorted(symbols, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    chosen = set(ranked[:max_symbols])
    return panel[panel["symbol"].isin(chosen)].reset_index(drop=True), {
        "enabled": True,
        "method": "sha256(seed:symbol) deterministic top-N",
        "seed": int(seed),
        "symbols_before": len(symbols),
        "symbols_after": len(chosen),
        "rows_before": int(len(panel)),
        "rows_after": int(panel["symbol"].isin(chosen).sum()),
    }


def _cmd_ingest(args: argparse.Namespace) -> None:
    if args.source == "seed":
        if not args.seed_dir:
            raise SystemExit("--source seed 需要 --seed-dir")
        coverage = ingest_public_seed(
            Path(args.seed_dir), Path(args.cache_dir), start=args.start, end=args.end,
            max_symbols=args.max_symbols, seed=args.seed,
        )
    else:
        all_syms = None
        if args.symbols_file:
            all_syms = [line.strip() for line in Path(args.symbols_file).read_text(encoding="utf-8").splitlines()
                        if line.strip() and not line.startswith("#")]
        if not all_syms:
            import akshare as ak
            all_syms = ak.stock_info_a_code_name()["code"].tolist()
        if args.max_symbols > 0:
            all_syms = all_syms[: args.max_symbols]
        coverage = ingest_akshare(Path(args.cache_dir), all_syms, args.start, args.end, sleep=args.sleep)
    print(json.dumps(coverage, ensure_ascii=False, indent=2))


def _cmd_train(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    if args.batch_size:
        cfg = replace(cfg, train=replace(cfg.train, batch_size=args.batch_size))
    spec = cfg.data.to_spec()
    panel = load_parquet(args.cache_dir, start=args.bars_start)
    pre_audit = {k: bool(v) for k, v in audit_pit(panel, spec).items()}
    modeling, subsample = _select_symbols(panel, args.max_symbols, cfg.seed)
    audit_after = require_audit(modeling, spec)
    if not all(pre_audit.values()):
        raise ValueError(f"抽样前 leakage_audit 失败: {[k for k, v in pre_audit.items() if not v]}")

    train = build_samples(modeling, spec, "train")
    val = attach_bucket_edges(build_samples(modeling, spec, "val"), train)
    test = attach_bucket_edges(build_samples(modeling, spec, "test"), train) if args.eval_test else None
    print(
        f"[train] samples train={len(train)} val={len(val)} test={len(test) if test is not None else 0} "
        f"elapsed={time.monotonic() - t0:.1f}s",
        flush=True,
    )

    n_patches = spec.window_len // args.patch_len
    model = PatchTSTTriplet(
        window_len=spec.window_len, patch_len=args.patch_len, horizons=spec.horizons,
        n_buckets=spec.n_buckets, d_model=cfg.model.d_model, nhead=cfg.model.nhead,
        layers=cfg.model.layers, ffn_ratio=cfg.model.ffn_ratio,
        dropout=cfg.model.dropout, pooling=cfg.model.pooling,
    )
    fit = fit_model(model, train, val, cfg, horizon=cfg.eval.horizon)
    val_pred = predict_excess(fit.model, val)[:, spec.horizons.index(cfg.eval.horizon)]
    val_metrics = evaluate_scores(
        val_pred, val, horizon=cfg.eval.horizon, n_quantiles=cfg.eval.n_quantiles,
        cost_bps=cfg.eval.cost_bps, holding_days=cfg.eval.holding_days,
    )
    baselines_val = evaluate_all_baselines(
        val, horizon=cfg.eval.horizon, n_quantiles=cfg.eval.n_quantiles,
        cost_bps=cfg.eval.cost_bps, holding_days=cfg.eval.holding_days, names=cfg.eval.baselines,
    )
    test_metrics, baselines_test = None, {}
    if test is not None:
        pred = predict_excess(fit.model, test)[:, spec.horizons.index(cfg.eval.horizon)]
        test_metrics = evaluate_scores(
            pred, test, horizon=cfg.eval.horizon, n_quantiles=cfg.eval.n_quantiles,
            cost_bps=cfg.eval.cost_bps, holding_days=cfg.eval.holding_days,
        )
        baselines_test = evaluate_all_baselines(
            test, horizon=cfg.eval.horizon, n_quantiles=cfg.eval.n_quantiles,
            cost_bps=cfg.eval.cost_bps, holding_days=cfg.eval.holding_days, names=cfg.eval.baselines,
        )

    signal_names = ("momentum_20d", "reversal_5d", "moving_average_cross")
    best_val_ic = max(baselines_val[n]["rank_ic_mean"] for n in signal_names)
    best_val_icir = max(baselines_val[n]["icir"] for n in signal_names)
    best_test_ic = max((baselines_test[n]["rank_ic_mean"] for n in signal_names), default=float("nan"))
    best_test_icir = max((baselines_test[n]["icir"] for n in signal_names), default=float("nan"))
    conclusion = [
        f"验证集 5 日 RankIC={val_metrics['rank_ic_mean']:.4f} vs 最强信号基线 {best_val_ic:.4f}；"
        f"ICIR={val_metrics['icir']:.4f} vs {best_val_icir:.4f}；分层单调性={val_metrics['quantile_monotonicity']:.4f}",
        f"扣 {cfg.eval.cost_bps}bps 后验证集年化超额={val_metrics['annualized_excess_return']:.2%}，"
        f"buy_and_hold={baselines_val['buy_and_hold']['annualized_excess_return']:.2%}",
    ]
    if test_metrics:
        conclusion += [
            f"测试集（仅最终评估一次）5 日 RankIC={test_metrics['rank_ic_mean']:.4f} vs 最强信号基线 {best_test_ic:.4f}；"
            f"ICIR={test_metrics['icir']:.4f} vs {best_test_icir:.4f}；分层单调性={test_metrics['quantile_monotonicity']:.4f}",
            f"扣费后测试集年化超额={test_metrics['annualized_excess_return']:.2%}，"
            f"buy_and_hold={baselines_test['buy_and_hold']['annualized_excess_return']:.2%}",
        ]
    conclusion.append("结论仅针对本数据与本切分，不外推为投资收益承诺；不调参美化负结果。")

    cov_path = Path(args.cache_dir) / "aux" / "coverage.json"
    provenance = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.is_file() else {}
    report = {
        "meta": {
            "tool": "klinefm.cli train",
            "data_source": str(args.cache_dir),
            "seed": cfg.seed,
            "horizon": cfg.eval.horizon,
            "n_quantiles": cfg.eval.n_quantiles,
            "cost_bps": cfg.eval.cost_bps,
            "holding_days": cfg.eval.holding_days,
            "n_parameters": model.count_parameters(),
            "best_epoch": fit.best_epoch,
            "epochs_run": fit.epochs_run,
            "history": fit.history,
            "spec": {**asdict(cfg.data), "horizons": list(cfg.data.horizons)},
            "model": {**cfg.model.__dict__, "window_len": spec.window_len, "patch_len": args.patch_len, "num_patches": n_patches},
            "train": cfg.train.__dict__,
            "bars_start": args.bars_start,
            "max_symbols": args.max_symbols,
            "pre_audit_scope": f"抽样前 Parquet 面板（{subsample.get('symbols_before', modeling['symbol'].nunique())} 只标的）",
            "audit_before": pre_audit,
            "audit_after": audit_after,
            "subsample": subsample,
            "data": {
                "fingerprint": _fingerprint(modeling),
                "rows": int(len(modeling)),
                "symbols": int(modeling["symbol"].nunique()),
                "date_start": str(modeling["trade_date"].min().date()),
                "date_end": str(modeling["trade_date"].max().date()),
                "n_train": len(train), "n_val": len(val), "n_test": len(test) if test is not None else 0,
            },
            "provenance": provenance,
        },
        "val": val_metrics,
        "baselines_val": baselines_val,
        "test": test_metrics,
        "baselines_test": baselines_test,
        "conclusion": conclusion,
    }
    out = Path(args.out_dir)
    md, _ = write_report(report, out)
    (out / "experiment_config.json").write_text(
        json.dumps({"config": cfg.to_dict(), "bars_start": args.bars_start,
                    "max_symbols": args.max_symbols, "subsample": subsample, "audit_before": pre_audit},
                   ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    torch.save({"model_config": report["meta"]["model"], "state_dict": fit.best_state}, out / "checkpoint.pt")
    print(f"report_md={md}")
    print(f"val_rankic={val_metrics['rank_ic_mean']:.4f} val_icir={val_metrics['icir']:.4f} "
          f"val_mono={val_metrics['quantile_monotonicity']:.4f}")
    if test_metrics:
        print(f"test_rankic={test_metrics['rank_ic_mean']:.4f} test_icir={test_metrics['icir']:.4f} "
              f"test_mono={test_metrics['quantile_monotonicity']:.4f}")


def _cmd_eval(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    spec = cfg.data.to_spec()
    panel = load_parquet(args.cache_dir, start=args.bars_start)
    panel, subsample = _select_symbols(panel, args.max_symbols, cfg.seed)
    require_audit(panel, spec)
    train = build_samples(panel, spec, "train")
    samples = attach_bucket_edges(build_samples(panel, spec, args.split), train)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mc = ckpt["model_config"]
    model = PatchTSTTriplet(
        window_len=mc["window_len"], patch_len=mc["patch_len"], horizons=spec.horizons,
        n_buckets=spec.n_buckets, d_model=mc["d_model"], nhead=mc["nhead"],
        layers=mc["layers"], ffn_ratio=mc["ffn_ratio"], dropout=mc["dropout"], pooling=mc["pooling"],
    )
    model.load_state_dict(ckpt["state_dict"])
    pred = predict_excess(model, samples)[:, spec.horizons.index(cfg.eval.horizon)]
    metrics = evaluate_scores(
        pred, samples, horizon=cfg.eval.horizon, n_quantiles=cfg.eval.n_quantiles,
        cost_bps=cfg.eval.cost_bps, holding_days=cfg.eval.holding_days,
    )
    baselines = evaluate_all_baselines(
        samples, horizon=cfg.eval.horizon, n_quantiles=cfg.eval.n_quantiles,
        cost_bps=cfg.eval.cost_bps, holding_days=cfg.eval.holding_days, names=cfg.eval.baselines,
    )
    report = {
        "meta": {"tool": "klinefm.cli eval", "split": args.split, "checkpoint": str(args.checkpoint),
                 "data_source": str(args.cache_dir), "bars_start": args.bars_start,
                 "max_symbols": args.max_symbols, "subsample": subsample,
                 "horizon": cfg.eval.horizon, "cost_bps": cfg.eval.cost_bps,
                 "n_quantiles": cfg.eval.n_quantiles,
                 "data": {"fingerprint": _fingerprint(panel), "rows": int(len(panel)),
                          "symbols": int(panel["symbol"].nunique()),
                          "date_start": str(panel["trade_date"].min().date()),
                          "date_end": str(panel["trade_date"].max().date())}},
        "val": metrics if args.split == "val" else None,
        "test": metrics if args.split == "test" else None,
        "baselines_val": baselines if args.split == "val" else {},
        "baselines_test": baselines if args.split == "test" else {},
        "conclusion": [
            f"split={args.split} RankIC={metrics['rank_ic_mean']:.4f} "
            f"ICIR={metrics['icir']:.4f} 单调性={metrics['quantile_monotonicity']:.4f}"
        ],
    }
    md, jp = write_report(report, args.out_dir)
    print(f"report_md={md}")
    print(f"report_json={jp}")
    print(json.dumps({"rank_ic": metrics["rank_ic_mean"], "icir": metrics["icir"],
                      "monotonicity": metrics["quantile_monotonicity"]}, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="klinefm", description="KLineFM 独立数据/训练/评估 CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("ingest", help="回补行情并写入 Parquet 缓存")
    pi.add_argument("--source", choices=("akshare", "seed"), default="akshare")
    pi.add_argument("--seed-dir", default=None, help="公开行情 CSV 目录（--source seed 时必填）")
    pi.add_argument("--cache-dir", type=Path, default=Path("data/parquet"))
    pi.add_argument("--config", type=Path, default=Path("configs/v0.yaml"))
    pi.add_argument("--start", default="2011-01-01")
    pi.add_argument("--end", default="2021-01-01")
    pi.add_argument("--symbols-file", default=None)
    pi.add_argument("--max-symbols", type=int, default=0)
    pi.add_argument("--seed", type=int, default=42)
    pi.add_argument("--sleep", type=float, default=0.05)
    pi.set_defaults(func=_cmd_ingest)

    pt = sub.add_parser("train", help="训练 v0 PatchTST 并生成报告/checkpoint")
    pt.add_argument("--cache-dir", type=Path, default=Path("data/parquet"))
    pt.add_argument("--config", type=Path, default=Path("configs/v0.yaml"))
    pt.add_argument("--out-dir", type=Path, default=Path("reports/v0"))
    pt.add_argument("--bars-start", default=None)
    pt.add_argument("--max-symbols", type=int, default=0)
    pt.add_argument("--patch-len", type=int, default=10)
    pt.add_argument("--batch-size", type=int, default=0)
    pt.add_argument("--eval-test", action="store_true")
    pt.set_defaults(func=_cmd_train)

    pe = sub.add_parser("eval", help="用 checkpoint 评估指定切分并与四基线对照")
    pe.add_argument("--cache-dir", type=Path, default=Path("data/parquet"))
    pe.add_argument("--config", type=Path, default=Path("configs/v0.yaml"))
    pe.add_argument("--checkpoint", type=Path, required=True)
    pe.add_argument("--split", choices=("val", "test"), default="test")
    pe.add_argument("--bars-start", default=None)
    pe.add_argument("--max-symbols", type=int, default=0)
    pe.add_argument("--out-dir", type=Path, default=Path("reports/eval"))
    pe.set_defaults(func=_cmd_eval)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
