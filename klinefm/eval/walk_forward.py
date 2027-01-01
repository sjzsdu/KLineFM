"""多窗口 walk-forward 复核：分块全市场评估与汇总判定。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from klinefm.data.dataset import Samples, build_samples
from klinefm.data.schema import SplitSpec
from klinefm.model.config import Experiment, load_config
from klinefm.model.patchtst import PatchTSTTriplet

from .backtest import buy_and_hold_backtest
from .baselines import SIGNAL_BASELINES, baseline_scores
from .evaluator import evaluate_frame
from .report import jsonable


@dataclass(frozen=True)
class WindowSpec:
    name: str
    train_end: str
    val_end: str
    test_end: str
    embargo_days: int = 21

    def to_split_spec(self, base: Experiment) -> SplitSpec:
        d = base.data
        return SplitSpec(
            window_len=d.window_len, horizons=d.horizons, n_buckets=d.n_buckets,
            train_end=self.train_end, val_end=self.val_end, test_end=self.test_end,
            embargo_days=self.embargo_days, min_history=d.min_history,
        )


@dataclass(frozen=True)
class WalkForwardConfig:
    base: Experiment
    windows: tuple[WindowSpec, ...]
    train_max_symbols: int = 350
    eval_chunk_symbols: int = 25


def load_walk_forward_config(path: str | Path) -> WalkForwardConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    base = load_config(path)
    windows = tuple(
        WindowSpec(
            name=str(w["name"]), train_end=str(w["train_end"]),
            val_end=str(w["val_end"]), test_end=str(w["test_end"]),
            embargo_days=int(w.get("embargo_days", base.data.embargo_days)),
        )
        for w in raw["walk_forward"]["windows"]
    )
    wf = raw.get("walk_forward", {})
    return WalkForwardConfig(
        base=base, windows=windows,
        train_max_symbols=int(wf.get("train_max_symbols", 350)),
        eval_chunk_symbols=int(wf.get("eval_chunk_symbols", 25)),
    )


def _accumulate(
    strategy_parts: dict[str, list[dict[str, np.ndarray]]], name: str,
    samples: Samples, scores: np.ndarray, h_idx: int,
) -> None:
    strategy_parts.setdefault(name, []).append({
        "date": samples.dates,
        "symbol": np.asarray(samples.symbols, dtype=str),
        "score": np.asarray(scores, dtype=np.float64).ravel(),
        "label": samples.excess[:, h_idx],
        "forward_ret": samples.forward_excess[:, h_idx],
    })


def _finalize(strategy_parts: dict[str, list[dict[str, np.ndarray]]], cfg: Experiment) -> dict[str, dict[str, Any]]:
    ev = cfg.eval
    out: dict[str, dict[str, Any]] = {}
    dates_all = next(iter(strategy_parts.values()))[0]["date"] if strategy_parts else np.array([])
    for name, parts in strategy_parts.items():
        if len(parts) > 1:
            merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
        else:
            merged = parts[0]
        out[name] = evaluate_frame(
            merged["date"], merged["symbol"], merged["score"], merged["label"], merged["forward_ret"],
            n_quantiles=ev.n_quantiles, cost_bps=ev.cost_bps, holding_days=ev.holding_days,
        )
    if dates_all.size:
        out["buy_and_hold"] = {
            **buy_and_hold_backtest(pd.DataFrame({"date": dates_all}), cost_bps=ev.cost_bps),
            "rank_ic_mean": float("nan"), "icir": float("nan"), "ic_positive_ratio": float("nan"),
            "quantile_monotonicity": float("nan"), "quantile_spread": float("nan"),
            "eval_sample_count": 0, "eval_signal_days": 0,
        }
    return out


def evaluate_universe_chunked(
    panel: pd.DataFrame, spec: SplitSpec, split: str, model: PatchTSTTriplet | None,
    cfg: Experiment, bucket_edges: dict[int, np.ndarray], *, chunk_symbols: int = 25,
    chunk_range: tuple[int, int] | None = None, parts_out: Path | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, int]]:
    """按标的块构建窗口并预测，最后在全部可用标的的完整横截面上统一计算指标。

    内存有界：仅缓存 (date, symbol, score, label, forward_ret)，不缓存完整 X 张量。
    指定 chunk_range/parts_out 时把原始分块结果落盘，供跨进程断点续算后统一合并。
    """
    from klinefm.model.trainer import predict_excess

    ev = cfg.eval
    h_idx = spec.horizons.index(ev.horizon)
    groups = dict(tuple(panel.groupby("symbol", sort=False)))
    symbols = sorted(groups)
    parts: dict[str, list[dict[str, np.ndarray]]] = {}
    counts = {"symbols": len(symbols), "rows": int(len(panel)), "n_samples": 0}
    n_chunks = (len(symbols) + chunk_symbols - 1) // chunk_symbols
    indices = range(chunk_range[0], min(chunk_range[1], n_chunks)) if chunk_range else range(n_chunks)
    for ci in indices:
        chunk_syms = symbols[ci * chunk_symbols : (ci + 1) * chunk_symbols]
        chunk = pd.concat([groups[s] for s in chunk_syms], ignore_index=True)
        try:
            samples = build_samples(chunk, spec, split)
        except ValueError as exc:
            if "未生成任何样本" not in str(exc):
                raise
            continue
        samples.bucket_edges = bucket_edges
        counts["n_samples"] += len(samples)
        if model is not None:
            pred = predict_excess(model, samples)[:, h_idx]
            _accumulate(parts, "klinefm_patchtst", samples, pred, h_idx)
        for name in SIGNAL_BASELINES:
            if name in ev.baselines:
                _accumulate(parts, name, samples, baseline_scores(name, samples), h_idx)

    if parts_out is not None:
        flat = {f"{name}__{key}": np.concatenate([p[key] for p in plist], axis=0)
                for name, plist in parts.items() for key in plist[0]}
        np.savez(parts_out, **flat)
        return {}, {}, counts
    metrics = _finalize(parts, cfg)
    model_metrics = metrics.pop("klinefm_patchtst", None)
    return model_metrics, metrics, counts


def finalize_universe_parts(out_dir: Path, split: str, cfg: Experiment) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, int]]:
    """合并跨进程落盘的分块结果，按完整横截面计算最终指标。"""
    files = sorted(Path(out_dir).glob(f"{split}_eval_part_*.npz"))
    if not files:
        raise FileNotFoundError(f"未找到分块评估产物: {out_dir}/{split}_eval_part_*.npz")
    raw: dict[str, list[np.ndarray]] = {}
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            for k in z.files:
                raw.setdefault(k, []).append(z[k])
    merged = {k: np.concatenate(v, axis=0) for k, v in raw.items()}
    for k in list(merged):
        if k.endswith("__symbol"):
            merged[k] = merged[k].astype(str)
    strategies = sorted({k.split("__", 1)[0] for k in merged})
    parts: dict[str, list[dict[str, np.ndarray]]] = {}
    for s in strategies:
        prefix = s + "__"
        parts[s] = [{key[len(prefix):]: merged[key] for key in merged if key.startswith(prefix)}]
    metrics = _finalize(parts, cfg)
    model_metrics = metrics.pop("klinefm_patchtst", None)
    counts = {"symbols": int(len(np.unique(merged["klinefm_patchtst__symbol"]))),
              "n_samples": int(len(merged["klinefm_patchtst__date"]))}
    return model_metrics, metrics, counts


def _best(rows: list[dict[str, Any]], key: str) -> float:
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and np.isfinite(r[key])]
    return max(vals) if vals else float("nan")


def _f(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v:.{digits}f}" if np.isfinite(v) else "—"


def _pct(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v * 100:.2f}%" if np.isfinite(v) else "—"


def _row(label: str, m: dict[str, Any] | None) -> list[str]:
    if not m:
        return [label] + ["—"] * 8
    return [
        label, _f(m.get("rank_ic_mean")), _f(m.get("icir")), _pct(m.get("ic_positive_ratio")),
        _f(m.get("quantile_monotonicity")), _pct(m.get("quantile_spread")),
        _pct(m.get("annualized_excess_return")), _pct(m.get("max_drawdown")), _f(m.get("turnover"), 2) + "x",
    ]


HEADER = ["窗口/策略", "5日 RankIC", "ICIR", "正IC占比", "分层单调性", "分层价差", "扣费年化超额", "最大回撤", "年化换手"]


def _table(rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(HEADER) + " |", "|---" + "---:|" * (len(HEADER) - 1),
            *("| " + " | ".join(r) + " |" for r in rows)]


WAN501_REFERENCE = {
    "data": "Qlib CN 1d 3,806 只 / 6,377,362 行（2011-01-04 ~ 2020-09-25，47 只退市，指纹 `aecc290cb75ad89f`）；"
            "训练每窗口 250 标的 / 405,618 行；评估覆盖 3,626~3,806 只；`amount` 近似、`industry_code`/`is_suspended` 缺失、涨跌停规则推导",
    "rows": [
        ("w1_2011_2018（2016–2018）", "0.0307", "0.4814", "1.0000", "-0.65%", "reversal_5d 0.0512 / 0.4635", "-0.05%"),
        ("w2_2013_2020（2018–2020-01）", "0.0153", "0.1905", "0.6000", "-12.23%", "reversal_5d 0.0395 / 0.3474", "-0.05%"),
        ("w3_2015_2020（2019–2020-09）", "0.0378", "0.4577", "1.0000", "6.73%", "reversal_5d 0.0428 / 0.3694", "-0.06%"),
    ],
    "verdict": "RankIC 稳定高于最强信号基线：否（0/3）；ICIR：否（2/3）；单调性：是（3/3）；扣费后稳定跑赢 buy_and_hold：否（1/3）。",
}


def _render_wan501_section() -> list[str]:
    ref = WAN501_REFERENCE
    return [
        "## 4. 与 WAN-501（P1.5）旧结果的分节对比与数据口径变化", "",
        "**WAN-501 旧口径（冻结记录，不重算）**", "",
        f"- 数据：{ref['data']}",
        "",
        "| 窗口（测试段） | 模型 RankIC | ICIR | 单调性 | 扣费年化超额 | 最强信号基线 RankIC / ICIR | buy_and_hold 扣费年化超额 |",
        "|---|---:|---:|---:|---:|---|---:|",
        *("| " + " | ".join(row) + " |" for row in ref["rows"]),
        "",
        f"- 旧判定：{ref['verdict']}",
        "",
        "**口径变化（WAN-502 → WAN-507）**：权威 universe 5,917 只、落盘 5,835 只 / 14,309,005 行"
        "（2011-01-04 ~ 2026-09-30），窗口内退市覆盖 263/265（99.2453%），逐日在市覆盖率最低 99.8984% / 均值 99.9879%；"
        "真实 `amount`（沪深 vwap×volume×100 / 北交所 Sina 成交额）、PIT `is_suspended` 388,701 行、"
        "SW L1 PIT `industry_code`（沪深 96.68%，北交所 missing）、沪深官方 `limit_up/down`（核对一致率 99.2594%，北交所 rule_derived）。"
        "训练建模标的数提升，评估始终为全部可用标的完整横截面；窗口重划为 4 个并覆盖 2021 年后的 2020–2022 与 2023–2026-09-30。"
        "因此本轮与 WAN-501 数值**不可直接逐数值对照**，仅作同口径指标方向比较；是否发生结论变化以本轮四窗口实测为准。",
        "",
    ]


def render_summary(reports: list[dict[str, Any]], config_note: dict[str, Any]) -> str:
    lines = [
        "# KLineFM P1.6 · 全 A 股干净数据多窗口 walk-forward 复核汇总", "",
        "## 1. 数据与口径", "",
        f"- 数据来源：{config_note['data_source']}",
        f"- 全量 Parquet：{config_note['panel_symbols']} 只标的 / {config_note['panel_rows']} 行"
        f"（{config_note['date_start']} ~ {config_note['date_end']}，指纹 {config_note['fingerprint']}）",
        f"- 抽样前审计：{config_note['pre_audit']}；各窗口建模子集审计：{config_note['audits_ok']}",
        f"- 训练阶段确定性采样：{config_note['subsample_rule']}；{config_note['train_counts']}",
        f"- 评估范围：全部可用标的完整横截面（逐标的块预测后合并计算 RankIC / ICIR / 分层 / 扣费回测），"
        f"不缩样；每窗口 embargo={config_note['embargo_days']} 交易日，分档阈值仅在该窗口训练集拟合，测试集仅最终评估一次",
        f"- 口径：5 日标签、5 分层、T+1 开盘、单边 {config_note['cost_bps']}bps、"
        f"每 {config_note['holding_days']} 交易日调仓、seed={config_note['seed']}",
        "", "## 2. 逐窗口结果（全可用标的评估）", "",
    ]
    for rep in reports:
        m = rep["meta"]
        w = m["window"]
        ev = m["eval_counts"]
        lines += [
            f"### {w['name']}（train < {w['train_end']} / val < {w['val_end']} / test < {w['test_end']}）", "",
            f"- 建模子集 {m['training']['symbols']} 只 / {m['training']['rows']} 行；"
            f"评估覆盖 {ev['val']['symbols']} 只标的（val {ev['val']['n_samples']} 样本）、"
            f"{ev['test']['symbols']} 只标的（test {ev['test']['n_samples']} 样本）",
            "",
            "**验证集（模型选择）**", "",
            *_table([
                _row("buy_and_hold", rep["baselines_val"].get("buy_and_hold")),
                *( _row(n, rep["baselines_val"].get(n)) for n in SIGNAL_BASELINES ),
                _row("**klinefm_patchtst**", rep["val"]),
            ]),
            "",
            "**测试集（配置冻结后仅评估一次）**", "",
            *_table([
                _row("buy_and_hold", rep["baselines_test"].get("buy_and_hold")),
                *( _row(n, rep["baselines_test"].get(n)) for n in SIGNAL_BASELINES ),
                _row("**klinefm_patchtst**", rep["test"]),
            ]),
            "",
        ]

    # 三个明确判定
    def _best_signal(r: dict[str, Any], key: str) -> float:
        return _best([r["baselines_test"].get(n, {}) for n in SIGNAL_BASELINES], key)

    ic_win = [r["test"]["rank_ic_mean"] > _best_signal(r, "rank_ic_mean") for r in reports]
    icir_win = [r["test"]["icir"] > _best_signal(r, "icir") for r in reports]
    mono_win = [r["test"]["quantile_monotonicity"] > _best_signal(r, "quantile_monotonicity") for r in reports]
    bh_win = [
        r["test"]["annualized_excess_return"] > r["baselines_test"]["buy_and_hold"]["annualized_excess_return"]
        for r in reports
    ]
    n = len(reports)
    ic_detail = ", ".join(
        f"{r['meta']['window']['name']} {_f(r['test']['rank_ic_mean'])} vs {_f(_best_signal(r, 'rank_ic_mean'))}"
        for r in reports
    )
    bh_detail = ", ".join(
        f"{r['meta']['window']['name']} {_pct(r['test']['annualized_excess_return'])} vs "
        f"{_pct(r['baselines_test']['buy_and_hold']['annualized_excess_return'])}"
        for r in reports
    )
    verdicts = [
        "## 3. 明确判定", "",
        f"1. **5 日 RankIC 是否稳定高于最强信号基线**：{'是' if all(ic_win) else '否'}"
        f"（测试集 {sum(ic_win)}/{n} 个窗口胜出；逐窗口 模型 vs 最强：{ic_detail}）。",
        f"2. **ICIR / 分层单调性优势是否跨窗口成立**：ICIR {'是' if all(icir_win) else '否'}（{sum(icir_win)}/{n}）、"
        f"单调性 {'是' if all(mono_win) else '否'}（{sum(mono_win)}/{n}）；均为与三个信号基线的最优值比较。",
        f"3. **扣费后是否稳定跑赢 buy_and_hold**：{'是' if all(bh_win) else '否'}"
        f"（测试集 {sum(bh_win)}/{n} 个窗口；逐窗口 模型 vs buy_and_hold：{bh_detail}）。",
        "",
    ]
    lines += verdicts
    lines += _render_wan501_section()
    lines += ["## 5. 残余降级项、来源差异与阻塞项", ""]
    for field, info in config_note.get("degraded_fields", {}).items():
        lines.append(f"- `{field}` ({info.get('status')})：{info.get('detail')}")
    lines.append(f"- tdx_probe：{config_note.get('tdx_probe', '公网 TDX 7709 不可用')}")
    lines.append("")
    lines += config_note.get("notes", [])
    lines += [
        "",
        "> 仅用于量化研究，不构成投资建议；结论仅针对本公开数据与本组窗口，不得外推为投资收益承诺。",
        "",
    ]
    return "\n".join(lines)


def write_summary(reports: list[dict[str, Any]], config_note: dict[str, Any], out_dir: Path) -> Path:
    path = Path(out_dir) / "walk_forward_summary.md"
    path.write_text(render_summary(reports, jsonable(config_note)), encoding="utf-8")
    return path
