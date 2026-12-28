"""独立评估层。"""

from .backtest import buy_and_hold_backtest, quantile_backtest
from .baselines import ALL_BASELINES, SIGNAL_BASELINES, baseline_scores
from .evaluator import evaluate_all_baselines, evaluate_scores
from .metrics import daily_rank_ic, monotonicity, quantile_returns, signal_metrics, summarize_ic
from .report import render_report, write_report

__all__ = [
    "ALL_BASELINES", "SIGNAL_BASELINES", "baseline_scores", "evaluate_scores",
    "evaluate_all_baselines", "daily_rank_ic", "summarize_ic", "quantile_returns",
    "monotonicity", "signal_metrics", "quantile_backtest", "buy_and_hold_backtest",
    "render_report", "write_report",
]
