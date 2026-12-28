"""PIT 日线 schema 与窗口特征定义。"""

from __future__ import annotations

from dataclasses import dataclass

BARS_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "symbol",
    "delisted_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adj_factor",
    "is_suspended",
    "limit_up",
    "limit_down",
    "industry_code",
    "bench_close",
)

FLOAT_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close", "volume", "amount", "adj_factor", "bench_close"
)
BOOL_COLUMNS: tuple[str, ...] = ("is_suspended", "limit_up", "limit_down")
DATETIME_COLUMNS: tuple[str, ...] = ("trade_date", "delisted_date")

# 10 个窗口内无量纲通道，全部以窗口首日 PIT 复权收盘价为参照
FEATURE_CHANNELS: tuple[str, ...] = (
    "log_open", "log_high", "log_low", "log_close",
    "log_volume", "log_amount", "amplitude", "upper_shadow", "lower_shadow", "body",
)
N_FEATURES = len(FEATURE_CHANNELS)


@dataclass(frozen=True)
class SplitSpec:
    """时间切分与编码参数；embargo 以交易日计，必须覆盖最长标签周期。"""

    window_len: int = 120
    horizons: tuple[int, ...] = (1, 5, 20)
    n_buckets: int = 3
    train_end: str = "2018-01-01"
    val_end: str = "2019-01-01"
    test_end: str = "2021-01-01"
    embargo_days: int = 21
    min_history: int = 60

    def __post_init__(self) -> None:
        if self.window_len < 2 or self.embargo_days < max(self.horizons):
            raise ValueError("window_len 需 >=2，且 embargo_days 必须覆盖最长 horizon")
        if self.n_buckets < 2 or self.min_history < 1:
            raise ValueError("n_buckets >=2 且 min_history >=1")
        if not (self.train_end < self.val_end < self.test_end):
            raise ValueError("切分边界需满足 train_end < val_end < test_end")
