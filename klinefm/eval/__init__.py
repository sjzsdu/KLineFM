"""独立评估层。"""

from .backtest import buy_and_hold_backtest, quantile_backtest
from .baselines import ALL_BASELINES, SIGNAL_BASELINES, baseline_scores
from .evaluator import evaluate_all_baselines, evaluate_frame, evaluate_scores
from .metrics import daily_rank_ic, monotonicity, quantile_returns, signal_metrics, summarize_ic
from .report import render_report, write_report
from .walk_forward import (
    WalkForwardConfig,
    WindowSpec,
    evaluate_universe_chunked,
    finalize_universe_parts,
    load_walk_forward_config,
    render_summary,
    write_summary,
)

__all__ = [
    "ALL_BASELINES", "SIGNAL_BASELINES", "baseline_scores", "evaluate_scores", "evaluate_frame",
    "evaluate_all_baselines", "daily_rank_ic", "summarize_ic", "quantile_returns",
    "monotonicity", "signal_metrics", "quantile_backtest", "buy_and_hold_backtest",
    "render_report", "write_report", "WindowSpec", "WalkForwardConfig",
    "evaluate_universe_chunked", "finalize_universe_parts",
    "load_walk_forward_config", "render_summary", "write_summary",
]
