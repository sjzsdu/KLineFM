"""从 klinefm_cache 真相源确定性导出训练 bars CSV。

用于复现报告中的 data fingerprint：先按 sha256(seed:symbol) 从全市场抽取
--max-symbols 只标的，再写出完整 BARS_SCHEMA（含 PIT adj_factor、bench_close、
delisted_date 与因果推导的 trade flags）。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from klinefm_sources import load_daily_bars


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出 klinefm_cache 确定性标的子集的 bars CSV")
    parser.add_argument("--aux-dir", type=Path, required=True, help="klinefm_cache 目录（含 bars/ 与 aux CSV）")
    parser.add_argument("--start", default="2011-01-01")
    parser.add_argument("--end", default="2021-01-01")
    parser.add_argument("--max-symbols", type=int, default=600, help="sha256 确定性抽取的标的数（0=全量）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    bars = load_daily_bars("cache", start=args.start, end=args.end, aux_dir=args.aux_dir)
    symbols = sorted(bars["symbol"].unique().tolist())
    if args.max_symbols > 0 and args.max_symbols < len(symbols):
        ranked = sorted(symbols, key=lambda s: hashlib.sha256(f"{args.seed}:{s}".encode("utf-8")).hexdigest())
        chosen = set(ranked[:args.max_symbols])
        bars = bars[bars["symbol"].isin(chosen)].reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(args.output, index=False)
    print(f"source_symbols={len(symbols)} exported_symbols={bars['symbol'].nunique()} rows={len(bars)} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
