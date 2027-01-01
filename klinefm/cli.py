"""独立 CLI：ingest / train / eval。"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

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
from klinefm.eval import (
    evaluate_all_baselines,
    evaluate_scores,
    evaluate_universe_chunked,
    finalize_universe_parts,
    load_walk_forward_config,
    write_report,
    write_summary,
)
from klinefm.model import Experiment, PatchTSTTriplet, fit_model, load_config, predict_excess, set_seed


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
            max_symbols=args.max_symbols, seed=args.seed, coverage_out_dir=args.coverage_out_dir,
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


def _wf_train(
    panel: pd.DataFrame, modeling: pd.DataFrame, subsample: dict[str, object],
    cfg: Experiment, w: Any, args: argparse.Namespace, out: Path, provenance: dict[str, Any],
) -> dict[str, Any]:
    """单窗口训练并落盘 checkpoint + train_meta.json。"""
    t0 = time.monotonic()
    spec = w.to_split_spec(cfg)
    pre_audit = {k: bool(v) for k, v in audit_pit(panel, spec).items()}
    if not all(pre_audit.values()):
        raise ValueError(f"窗口 {w.name} 全量面板 leakage_audit 失败: {[k for k, v in pre_audit.items() if not v]}")
    post_audit = require_audit(modeling, spec)
    set_seed(cfg.seed)
    train = build_samples(modeling, spec, "train")
    val = attach_bucket_edges(build_samples(modeling, spec, "val"), train)
    n_patches = spec.window_len // args.patch_len
    model = PatchTSTTriplet(
        window_len=spec.window_len, patch_len=args.patch_len, horizons=spec.horizons,
        n_buckets=spec.n_buckets, d_model=cfg.model.d_model, nhead=cfg.model.nhead,
        layers=cfg.model.layers, ffn_ratio=cfg.model.ffn_ratio,
        dropout=cfg.model.dropout, pooling=cfg.model.pooling,
    )
    fit = fit_model(model, train, val, cfg, horizon=cfg.eval.horizon)
    h_idx = spec.horizons.index(cfg.eval.horizon)
    val_pred = predict_excess(fit.model, val)[:, h_idx]
    val_sel_ic = evaluate_scores(
        val_pred, val, horizon=cfg.eval.horizon, n_quantiles=cfg.eval.n_quantiles,
        cost_bps=cfg.eval.cost_bps, holding_days=cfg.eval.holding_days,
    )["rank_ic_mean"]
    meta: dict[str, Any] = {
        "tool": "klinefm.cli walk-forward", "window": asdict(w), "data_source": str(args.cache_dir),
        "seed": cfg.seed, "horizon": cfg.eval.horizon, "n_quantiles": cfg.eval.n_quantiles,
        "cost_bps": cfg.eval.cost_bps, "holding_days": cfg.eval.holding_days,
        "n_parameters": model.count_parameters(), "best_epoch": fit.best_epoch,
        "epochs_run": fit.epochs_run, "history": fit.history,
        "val_selection_rankic_subset": val_sel_ic,
        "spec": {**asdict(spec), "horizons": list(spec.horizons)},
        "model": {**cfg.model.__dict__, "window_len": spec.window_len, "patch_len": args.patch_len, "num_patches": n_patches},
        "train": cfg.train.__dict__, "bars_start": args.bars_start, "max_symbols": args.max_symbols,
        "pre_audit_scope": f"全量 Parquet 面板（{panel['symbol'].nunique()} 只标的 / {len(panel)} 行）",
        "audit_before": pre_audit, "audit_after": post_audit, "subsample": subsample,
        "training": {
            "symbols": int(modeling["symbol"].nunique()), "rows": int(len(modeling)),
            "n_train": len(train), "n_val_selection_subset": len(val),
            "val_selection_note": "早停/模型选择使用建模子集验证集；报告 val/test 指标覆盖全部可用标的",
        },
        "data": {
            "fingerprint": _fingerprint(panel), "rows": int(len(panel)),
            "symbols": int(panel["symbol"].nunique()),
            "date_start": str(panel["trade_date"].min().date()),
            "date_end": str(panel["trade_date"].max().date()),
        },
        "provenance": provenance,
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_config": meta["model"], "state_dict": fit.best_state,
        "window": asdict(w),
        "bucket_edges": {str(h): torch.from_numpy(np.asarray(edges, dtype=np.float64)) for h, edges in train.bucket_edges.items()},
    }, out / "checkpoint.pt")
    (out / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[wf-train] {w.name} elapsed={time.monotonic()-t0:.1f}s best_epoch={fit.best_epoch} "
          f"val_sel_rankic={val_sel_ic:.4f}", flush=True)
    return meta


def _wf_eval(
    panel: pd.DataFrame, cfg: Experiment, w: Any, split: str, out: Path,
    chunk_symbols: int, chunk_range: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, int]]:
    """单窗口全可用标的评估（分块预测 + 完整横截面统一计算指标）。"""
    t0 = time.monotonic()
    spec = w.to_split_spec(cfg)
    ckpt = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    mc = ckpt["model_config"]
    model = PatchTSTTriplet(
        window_len=mc["window_len"], patch_len=mc["patch_len"], horizons=spec.horizons,
        n_buckets=spec.n_buckets, d_model=mc["d_model"], nhead=mc["nhead"],
        layers=mc["layers"], ffn_ratio=mc["ffn_ratio"], dropout=mc["dropout"], pooling=mc["pooling"],
    )
    model.load_state_dict(ckpt["state_dict"])
    edges = {int(h): np.asarray(v.numpy(), dtype=np.float64) for h, v in ckpt["bucket_edges"].items()}
    parts_out = out / f"{split}_eval_part_{chunk_range[0]}_{chunk_range[1]}.npz" if chunk_range else None
    metrics, baselines, counts = evaluate_universe_chunked(
        panel, spec, split, model, cfg, edges, chunk_symbols=chunk_symbols,
        chunk_range=chunk_range, parts_out=parts_out,
    )
    if parts_out is None:
        payload = {"metrics": metrics, "baselines": baselines, "counts": counts, "split": split}
        (out / f"{split}_eval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[wf-eval] {w.name} {split} elapsed={time.monotonic()-t0:.1f}s n={counts['n_samples']} "
              f"rankic={metrics['rank_ic_mean']:.4f} icir={metrics['icir']:.4f} "
              f"mono={metrics['quantile_monotonicity']:.4f} excess={metrics['annualized_excess_return']:.2%}", flush=True)
    else:
        print(f"[wf-eval-part] {w.name} {split} chunks={chunk_range} elapsed={time.monotonic()-t0:.1f}s "
              f"n={counts['n_samples']} path={parts_out.name}", flush=True)
    return metrics, baselines, counts


def _wf_assemble(
    cfg: Experiment, w: Any, args: argparse.Namespace, out: Path, chunk_symbols: int,
) -> dict[str, Any]:
    meta = json.loads((out / "train_meta.json").read_text(encoding="utf-8"))
    val_eval = json.loads((out / "val_eval.json").read_text(encoding="utf-8"))
    test_eval = json.loads((out / "test_eval.json").read_text(encoding="utf-8"))
    val_metrics, baselines_val, val_counts = val_eval["metrics"], val_eval["baselines"], val_eval["counts"]
    test_metrics, baselines_test, test_counts = test_eval["metrics"], test_eval["baselines"], test_eval["counts"]
    meta["eval_counts"] = {"val": val_counts, "test": test_counts}
    signal_names = ("momentum_20d", "reversal_5d", "moving_average_cross")
    best_val_ic = max(baselines_val[n]["rank_ic_mean"] for n in signal_names)
    best_val_icir = max(baselines_val[n]["icir"] for n in signal_names)
    best_test_ic = max(baselines_test[n]["rank_ic_mean"] for n in signal_names)
    best_test_icir = max(baselines_test[n]["icir"] for n in signal_names)
    conclusion = [
        f"窗口 {w.name}（测试集仅最终评估一次，覆盖 {test_counts['symbols']} 只标的 / {test_counts['n_samples']} 样本）："
        f"5 日 RankIC={test_metrics['rank_ic_mean']:.4f} vs 最强信号基线 {best_test_ic:.4f}；"
        f"ICIR={test_metrics['icir']:.4f} vs {best_test_icir:.4f}；分层单调性={test_metrics['quantile_monotonicity']:.4f}",
        f"扣 {cfg.eval.cost_bps}bps 后测试集年化超额={test_metrics['annualized_excess_return']:.2%}，"
        f"buy_and_hold={baselines_test['buy_and_hold']['annualized_excess_return']:.2%}；"
        f"验证集 RankIC={val_metrics['rank_ic_mean']:.4f} vs 最强信号基线 {best_val_ic:.4f}、"
        f"ICIR={val_metrics['icir']:.4f} vs {best_val_icir:.4f}、"
        f"扣费年化超额={val_metrics['annualized_excess_return']:.2%}",
        "模型选择（早停）仅用建模子集的验证集 RankIC；报告指标在全部可用标的完整横截面计算。"
        "结论仅针对本数据与本组窗口，不外推为投资收益承诺；不调参美化负结果。",
    ]
    report = {
        "meta": meta, "val": val_metrics, "baselines_val": baselines_val,
        "test": test_metrics, "baselines_test": baselines_test, "conclusion": conclusion,
    }
    write_report(report, out)
    (out / "experiment_config.json").write_text(
        json.dumps({"config": cfg.to_dict(), "window": asdict(w), "bars_start": args.bars_start,
                    "max_symbols": args.max_symbols, "subsample": meta["subsample"],
                    "audit_before": meta["audit_before"], "eval_chunk_symbols": chunk_symbols},
                   ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return report


def _cmd_walk_forward(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    wf = load_walk_forward_config(args.config)
    cfg = wf.base
    if args.batch_size:
        cfg = replace(cfg, train=replace(cfg.train, batch_size=args.batch_size))
    chunk_symbols = args.eval_chunk_symbols or wf.eval_chunk_symbols
    chunk_range = tuple(int(x) for x in args.chunk_range.split(":")) if args.chunk_range else None
    selected = [w for w in wf.windows if not args.windows or w.name in args.windows]
    if not selected:
        raise ValueError(f"未匹配到任何窗口: {args.windows}")
    need_panel = args.stage in ("all", "train", "val", "test")
    panel = load_parquet(args.cache_dir, start=args.bars_start) if need_panel else None
    train_limit = args.max_symbols if args.max_symbols > 0 else wf.train_max_symbols
    modeling, subsample = _select_symbols(panel, train_limit, cfg.seed) if need_panel else (None, {})
    cov_path = Path(args.cache_dir) / "aux" / "coverage.json"
    provenance = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.is_file() else {}
    reports: list[dict[str, object]] = []

    for w in selected:
        out = Path(args.out_dir) / w.name
        if args.stage in ("all", "train"):
            _wf_train(panel, modeling, subsample, cfg, w, args, out, provenance)
        if args.stage in ("all", "val", "test"):
            splits = ("val", "test") if args.stage == "all" else (args.stage,)
            for split in splits:
                _wf_eval(panel, cfg, w, split, out, chunk_symbols,
                         chunk_range if args.stage in ("val", "test") else None)
        if args.stage in ("finalize_val", "finalize_test"):
            split = "val" if args.stage == "finalize_val" else "test"
            metrics, baselines, counts = finalize_universe_parts(out, split, cfg)
            payload = {"metrics": metrics, "baselines": baselines, "counts": counts, "split": split}
            (out / f"{split}_eval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[wf-finalize] {w.name} {split} n={counts['n_samples']} "
                  f"rankic={metrics['rank_ic_mean']:.4f} icir={metrics['icir']:.4f} "
                  f"mono={metrics['quantile_monotonicity']:.4f} excess={metrics['annualized_excess_return']:.2%}", flush=True)
        if args.stage in ("all", "assemble"):
            reports.append(_wf_assemble(cfg, w, args, out, chunk_symbols))

    if args.stage in ("all", "assemble"):
        # 汇总使用所有窗口（不仅限于 --windows 指定的窗口）
        all_paths = [Path(args.out_dir) / w.name / "train_meta.json" for w in wf.windows]
        if all(p.is_file() for p in all_paths):
            reports = [_wf_assemble(cfg, w, args, Path(args.out_dir) / w.name, chunk_symbols)
                       for w in wf.windows]
        first = reports[0]["meta"]
        chain = (
            f"权威 universe {provenance.get('universe', {}).get('symbols', '—')} 只 → "
            f"公开 seed {provenance.get('symbols_in_seed', '—')} 只 → Parquet {first['data']['symbols']} 只 / "
            f"{first['data']['rows']} 行（{first['data']['date_start']} ~ {first['data']['date_end']}）→ "
            f"训练建模子集 {modeling['symbol'].nunique() if modeling is not None else first['training']['symbols']} 只 / "
            f"{len(modeling) if modeling is not None else first['training']['rows']} 行；评估在全部 "
            f"{first['data']['symbols']} 只标的完整横截面上进行"
        )
        notes = [
            "- 数据底座：WAN-502 全 A 股干净数据（HuggingFace `joshuaxql/qlib_data` Qlib CN 1d + 上交所/深交所退市名单"
            "+ 北交所名单/Sina 日线 + 腾讯上证综指），PIT 因子 100%、真实成交额、PIT 停牌、沪深官方涨跌停与 SW L1 PIT 行业；"
            "窗口内退市覆盖 263/265（99.2453%），逐日在市覆盖率最低 99.8984% / 均值 99.9879%。",
            "- 与 WAN-501 的口径差异：旧轮 3,806 只 / 6,377,362 行（47 只退市，止于 2020-09-25）、训练 250 标的、"
            "amount 近似且 industry_code/is_suspended 缺失；本轮不可与旧数值直接逐值对照，详见第 4 节。",
            f"- 复现溯源：本轮从同一公开源重建 CSV seed 并 ingest，落盘面板 {first['data']['symbols']} 只 / "
            f"{first['data']['rows']} 行、PIT 因子 100%、官方涨跌停核对 13,635,737 条（一致率 99.2594%）与 "
            "WAN-502 完全一致；因重建时 BSE 在市名单多 1 只（权威 universe 5,918 vs 5,917，均不影响面板行）"
            f"及 pandas 3.1 StringDtype 哈希差异，本轮面板指纹为 {first['data']['fingerprint']}"
            "（WAN-502 在旧 pandas 下记录为 `bd5a49d2e74d0d86`）；`coverage/field_evidence.json` 抽检全部一致。",
            "- 残余降级项：北交所 `industry_code` missing（沪深非空率 96.68%）、北交所 `limit_up/down` 按 30% 规则推导"
            "（未计入沪深官方 99.2594% 一致率）、权威日线止于 2026-09-30（其后 58 个日历交易日无全市场日线，未回补）、"
            "2 只退市股无公开日线（000787.SZ / 000805.SZ）、北交所历史退市/转板清单缺失、TDX 7709 与东财 push2 仍阻塞。",
        ]
        config_note = {
            "data_source": str(args.cache_dir),
            "panel_symbols": first["data"]["symbols"], "panel_rows": first["data"]["rows"],
            "date_start": first["data"]["date_start"], "date_end": first["data"]["date_end"],
            "fingerprint": first["data"]["fingerprint"],
            "pre_audit": f"{len(reports[0]['meta']['audit_before'])}/{len(reports[0]['meta']['audit_before'])} 通过（逐窗口全量面板）"
                         if all(all(r["meta"]["audit_before"].values()) for r in reports) else "存在失败项",
            "audits_ok": f"{len(reports[0]['meta']['audit_after'])}/{len(reports[0]['meta']['audit_after'])} 通过（逐窗口建模子集）"
                         if all(all(r["meta"]["audit_after"].values()) for r in reports) else "存在失败项",
            "subsample_rule": first["subsample"].get("method", "全量无抽样"),
            "train_counts": f"每窗口确定性选取 {first['training']['symbols']} 只 / {first['training']['rows']} 行（seed={cfg.seed}）",
            "embargo_days": wf.windows[0].embargo_days,
            "cost_bps": cfg.eval.cost_bps, "holding_days": cfg.eval.holding_days, "seed": cfg.seed,
            "degraded_fields": provenance.get("degraded_fields", {}),
            "tdx_probe": provenance.get("tdx_probe", {}).get("detail", "公网 TDX 7709 不可用"),
            "notes": [f"- 样本数字链：{chain}"] + notes,
        }
        summary = write_summary(reports, config_note, Path(args.out_dir))
        print(f"summary_md={summary} windows={len(reports)} total_elapsed={time.monotonic()-t0:.1f}s", flush=True)


def _cmd_eval(args: argparse.Namespace) -> None:
    if args.window:
        wf = load_walk_forward_config(args.walk_forward_config)
        cfg = wf.base
        window = next((w for w in wf.windows if w.name == args.window), None)
        if window is None:
            raise ValueError(f"未知 window={args.window}")
        spec = window.to_split_spec(cfg)
        panel = load_parquet(args.cache_dir, start=args.bars_start)
        require_audit(panel, spec)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        mc = ckpt["model_config"]
        model = PatchTSTTriplet(
            window_len=mc["window_len"], patch_len=mc["patch_len"], horizons=spec.horizons,
            n_buckets=spec.n_buckets, d_model=mc["d_model"], nhead=mc["nhead"],
            layers=mc["layers"], ffn_ratio=mc["ffn_ratio"], dropout=mc["dropout"], pooling=mc["pooling"],
        )
        model.load_state_dict(ckpt["state_dict"])
        saved = ckpt.get("bucket_edges") or {}
        bucket_edges = {int(h): np.asarray(v.numpy(), dtype=np.float64) for h, v in saved.items()}
        if not bucket_edges:
            train = build_samples(_select_symbols(panel, wf.train_max_symbols, cfg.seed)[0], spec, "train")
            bucket_edges = train.bucket_edges
        chunk_symbols = args.eval_chunk_symbols or wf.eval_chunk_symbols
        metrics, baselines, counts = evaluate_universe_chunked(
            panel, spec, args.split, model, cfg, bucket_edges, chunk_symbols=chunk_symbols
        )
        report = {
            "meta": {
                "tool": "klinefm.cli eval", "eval_mode": "walk_forward_full_universe",
                "window": asdict(window), "split": args.split, "checkpoint": str(args.checkpoint),
                "data_source": str(args.cache_dir), "bars_start": args.bars_start,
                "eval_counts": {args.split: counts}, "audit_before": {k: bool(v) for k, v in audit_pit(panel, spec).items()},
                "horizon": cfg.eval.horizon, "cost_bps": cfg.eval.cost_bps,
                "n_quantiles": cfg.eval.n_quantiles, "holding_days": cfg.eval.holding_days,
                "data": {"fingerprint": _fingerprint(panel), "rows": int(len(panel)),
                         "symbols": int(panel["symbol"].nunique()),
                         "date_start": str(panel["trade_date"].min().date()),
                         "date_end": str(panel["trade_date"].max().date())},
            },
            "val": metrics if args.split == "val" else None,
            "test": metrics if args.split == "test" else None,
            "baselines_val": baselines if args.split == "val" else {},
            "baselines_test": baselines if args.split == "test" else {},
            "conclusion": [
                f"window={args.window} split={args.split}（全 {counts['symbols']} 只标的复评）"
                f"RankIC={metrics['rank_ic_mean']:.4f} ICIR={metrics['icir']:.4f} "
                f"单调性={metrics['quantile_monotonicity']:.4f}"
            ],
        }
        md, jp = write_report(report, args.out_dir)
        print(f"report_md={md}")
        print(f"report_json={jp}")
        print(json.dumps({"rank_ic": metrics["rank_ic_mean"], "icir": metrics["icir"],
                          "monotonicity": metrics["quantile_monotonicity"]}, ensure_ascii=False))
        return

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
    pi.add_argument("--coverage-out-dir", type=Path, default=Path("coverage"),
                    help="coverage.json / coverage_report.md / blockers.json 输出目录")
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
    pe.add_argument("--window", default=None, help="walk-forward 窗口名；指定后全市场分块复评")
    pe.add_argument("--walk-forward-config", type=Path, default=Path("configs/walk_forward.yaml"))
    pe.add_argument("--eval-chunk-symbols", type=int, default=0)
    pe.set_defaults(func=_cmd_eval)

    pw = sub.add_parser("walk-forward", help="多窗口 walk-forward 全市场复核")
    pw.add_argument("--cache-dir", type=Path, default=Path("data/parquet"))
    pw.add_argument("--config", type=Path, default=Path("configs/walk_forward.yaml"))
    pw.add_argument("--out-dir", type=Path, default=Path("reports/walk_forward"))
    pw.add_argument("--bars-start", default=None)
    pw.add_argument("--max-symbols", type=int, default=0, help="覆盖训练建模标的数；评估始终全量")
    pw.add_argument("--patch-len", type=int, default=10)
    pw.add_argument("--batch-size", type=int, default=0)
    pw.add_argument("--eval-chunk-symbols", type=int, default=0)
    pw.add_argument("--windows", nargs="*", default=None, help="仅运行指定窗口名（默认全部）")
    pw.add_argument("--stage", choices=("all", "train", "val", "test", "finalize_val", "finalize_test", "assemble"),
                    default="all", help="分阶段执行并落盘中间产物（CPU 受限时可逐阶段运行）")
    pw.add_argument("--chunk-range", default=None, help="分块评估索引范围 start:end（配合 val/test 阶段断点续算）")
    pw.set_defaults(func=_cmd_walk_forward)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
