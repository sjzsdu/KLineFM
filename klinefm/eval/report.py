"""报告 Markdown/JSON 渲染与 JSON 安全序列化。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return obj


def _f(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v:.{digits}f}" if math.isfinite(v) else "—"


def _pct(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v * 100:.2f}%" if math.isfinite(v) else "—"


def _table(rows: dict[str, dict[str, Any]], model_row: dict[str, Any] | None = None, label: str = "klinefm_patchtst") -> list[str]:
    lines = [
        "| 策略 | 5日 RankIC | ICIR | 正IC占比 | 分层单调性 | 分层价差 | 扣费年化超额 | 最大回撤 | 年化换手 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rows.items():
        lines.append(
            f"| {name} | {_f(m.get('rank_ic_mean'))} | {_f(m.get('icir'))} | {_pct(m.get('ic_positive_ratio'))} | "
            f"{_f(m.get('quantile_monotonicity'))} | {_pct(m.get('quantile_spread'))} | "
            f"{_pct(m.get('annualized_excess_return'))} | {_pct(m.get('max_drawdown'))} | {_f(m.get('turnover'), 2)}x |"
        )
    if model_row:
        lines.append(
            f"| **{label}** | {_f(model_row.get('rank_ic_mean'))} | {_f(model_row.get('icir'))} | "
            f"{_pct(model_row.get('ic_positive_ratio'))} | {_f(model_row.get('quantile_monotonicity'))} | "
            f"{_pct(model_row.get('quantile_spread'))} | {_pct(model_row.get('annualized_excess_return'))} | "
            f"{_pct(model_row.get('max_drawdown'))} | {_f(model_row.get('turnover'), 2)}x |"
        )
    return lines


def render_report(report: dict[str, Any]) -> str:
    meta = report["meta"]
    d = meta.get("data") or {}
    spec = meta.get("spec") or {}
    prov = meta.get("provenance") or {}
    sub = meta.get("subsample") or {}
    lines = [
        "# KLineFM v0 · 真实全市场信号训练报告", "",
        "## 1. 数据与口径", "",
        f"- 数据来源：{meta['data_source']}",
        f"- 样本指纹：{d.get('fingerprint', '—')}；输入面板 {d.get('rows', '—')} 行 / "
        f"{d.get('symbols', '—')} 只标的，{d.get('date_start', '—')} ~ {d.get('date_end', '—')}",
    ]
    if prov.get("symbols_in_seed"):
        lines.append(
            f"- 样本数字链：公开行情 CSV（seed）{prov['symbols_in_seed']} 只候选 → "
            f"确定性抽样 {prov.get('symbols', '—')} 只 / {prov.get('rows', '—')} 行"
            f"（{prov.get('date_start', '—')} ~ {prov.get('date_end', '—')}，来源 {prov.get('source', '—')}）"
            f" → bars_start={meta.get('bars_start', '—')} 后 {sub.get('symbols_before', '—')} 只 / "
            f"{sub.get('rows_before', '—')} 行 → 建模 {d.get('symbols', '—')} 只 / {d.get('rows', '—')} 行"
        )
    if meta.get("pre_audit_scope"):
        lines.append(f"- 抽样前审计作用域：{meta['pre_audit_scope']}")
    for key, label in (("audit_before", "抽样前"), ("audit_after", "建模子集")):
        if meta.get(key):
            lines.append(f"- leakage_audit（{label}）：" + "、".join(f"{k}={'✓' if v else '✗'}" for k, v in meta[key].items()))
    if d:
        lines.append(
            f"- 训练样本 {d.get('n_train', '—')}、验证样本 {d.get('n_val', '—')}、测试样本 {d.get('n_test', '—')}；"
            f"切分 train_end={spec.get('train_end', '—')}、val_end={spec.get('val_end', '—')}、"
            f"test_end={spec.get('test_end', '—')}、embargo={spec.get('embargo_days', '—')} 交易日"
        )
    lines += [
        f"- 主评估 horizon={meta['horizon']}，分 {meta['n_quantiles']} 层，单边成本 {meta['cost_bps']}bps，"
        f"T+1 开盘建仓、每 {meta.get('holding_days', '—')} 交易日调仓；seed={meta.get('seed', '—')}",
        "", "## 2. 模型与训练", "",
    ]
    if meta.get("model"):
        m = meta["model"]
        lines.append(
            f"- PatchTST：L={m['window_len']}、P={m['patch_len']}、d_model={m['d_model']}、"
            f"层数={m['layers']}、参数量 {meta.get('n_parameters', 0):,}"
        )
    if meta.get("train"):
        t = meta["train"]
        lines.append(
            f"- 训练：共 {t['epochs']} epoch（其中前 {t['head_epochs']} epoch 冻结主干只训三任务头，"
            f"其余 {max(0, t['epochs'] - t['head_epochs'])} epoch 全参微调）；"
            f"早停指标 val_rankic_5d，模型选择仅用验证集，测试集仅最终评估一次"
        )
    if meta.get("split"):
        lines.append(f"- 独立评估切分：{meta['split']}（checkpoint={meta.get('checkpoint', '—')}）")
    lines += [
        "", "## 3. 验证集结果", "",
        *_table(report["baselines_val"], report["val"], "klinefm_patchtst（验证集）"),
        "", "## 4. 测试集结果（配置冻结后仅评估一次）", "",
        *_table(report["baselines_test"], report["test"], "klinefm_patchtst（测试集）"),
        "", "## 5. 判定与口径说明", "",
    ]
    for line in report["conclusion"]:
        lines.append(f"- {line}")
    lines.append("")
    if prov:
        lines.append("## 6. 数据降级字段与阻塞项")
        lines.append("")
        lines.append("（摘自 `coverage.json`，为公开行情回补的窗口级观测；训练面板实际状态以 leakage_audit 为准）")
        for field, info in prov.get("degraded_fields", {}).items():
            lines.append(f"- `{field}` ({info.get('status')})：{info.get('detail')}")
        lines.append(f"- tdx_probe：{prov.get('tdx_probe', {}).get('detail', '无')}")
        lines.append("")
    lines.append("> 仅用于量化研究，不构成投资建议；结论仅针对本数据与本切分，不得外推为投资收益承诺。")
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = jsonable(report)
    (out / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = out / "report.md"
    md.write_text(render_report(payload), encoding="utf-8")
    return md, out / "report.json"
