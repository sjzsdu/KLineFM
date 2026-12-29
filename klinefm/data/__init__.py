"""独立 PIT 数据层。"""

from .audit import audit_pit, require_audit, split_calendar
from .coverage import compute_coverage, write_coverage_report
from .dataset import Samples, attach_bucket_edges, build_samples, fit_bucket_edges
from .ingest import (
    build_pit_factor,
    derive_limit_flags,
    fetch_akshare_bars,
    fetch_akshare_bench,
    fetch_akshare_events,
    ingest_akshare,
    ingest_public_seed,
    load_parquet,
    normalize_panel,
)
from .schema import BARS_COLUMNS, FEATURE_CHANNELS, N_FEATURES, SplitSpec

__all__ = [
    "BARS_COLUMNS", "FEATURE_CHANNELS", "N_FEATURES", "SplitSpec", "Samples",
    "audit_pit", "require_audit", "split_calendar", "build_samples", "attach_bucket_edges",
    "fit_bucket_edges", "normalize_panel", "derive_limit_flags", "build_pit_factor",
    "compute_coverage", "write_coverage_report",
    "fetch_akshare_bars", "fetch_akshare_bench", "fetch_akshare_events",
    "ingest_akshare", "ingest_public_seed", "load_parquet",
]
