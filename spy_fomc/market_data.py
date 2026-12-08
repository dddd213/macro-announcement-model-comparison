"""Build close-to-close SPY forecasting samples from the local CSV files."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DATE_COLUMN = "미국 거래일"
EVENT_COLUMN = "FOMC 정례 발표일(1=발표·0=기타)"
MARKET_COLUMNS = (
    "vix_prev_close_points",
    "us_equity_abnormal_share_volume_lag0_proxy",
    "huh_tms",
)
SPY_FEATURES = ("spy_logret_1d", "spy_logret_21d", "russell_logret")
EVENT_FEATURES = ("regular_fomc", "mp1_bp", "ois1y_bp")
VARIANTS = ("market", "schedule", "surprises")

# The input files already align these returns to U.S. trading dates.
ASSETS = ("SPY", "Russell 2000", "Nikkei 225", "Hang Seng", "Shanghai Composite")
ASSET_COLUMNS = ("spy_logret_1d", "russell_logret", "nikkei_logret", "hsi_logret", "sse_logret")
CONCEPTS = ("US", "US", "Asia", "Asia", "Asia")
ASSET_FEATURES = ("logret_1d", "logret_21obs", "volatility_20obs")


@dataclass
class MarketData:
    dates: np.ndarray
    event: np.ndarray
    shocks: np.ndarray
    returns: np.ndarray
    anchors: np.ndarray
    splits: dict[str, np.ndarray]
    market: np.ndarray
    spy: np.ndarray
    asset_features: np.ndarray | None


def read_rows(path: Path, date_column: str) -> tuple[np.ndarray, list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"{path.name} contains no data rows.")
    dates = np.array([row[date_column] for row in rows], dtype="datetime64[D]")
    if np.isnat(dates).any() or np.any(dates[1:] <= dates[:-1]):
        raise ValueError(f"{path.name} requires unique, increasing dates.")
    return dates, rows


def numeric_columns(rows: list[dict], columns: tuple[str, ...]) -> np.ndarray:
    values = np.array([
        [float(row[column]) if row[column].strip() else np.nan for column in columns]
        for row in rows
    ])
    if np.isinf(values).any():
        raise ValueError(f"Infinite value found in {', '.join(columns)}.")
    return values


def make_asset_features(daily_returns: np.ndarray, spy_21d: np.ndarray) -> np.ndarray:
    # Roll over observed returns within each asset. A missing date stays missing.
    features = np.full((*daily_returns.shape, len(ASSET_FEATURES)), np.nan)
    features[:, :, 0] = daily_returns
    for node, series in enumerate(daily_returns.T):
        observed = np.flatnonzero(np.isfinite(series))
        values = series[observed]
        if len(values) >= 21:
            windows = np.lib.stride_tricks.sliding_window_view(values, 21)
            features[observed[20:], node, 1] = windows.sum(axis=1)
        if len(values) >= 20:
            windows = np.lib.stride_tricks.sliding_window_view(values, 20)
            features[observed[19:], node, 2] = windows.std(axis=1)
    # The supplied SPY momentum already uses the documented pre-2016 history.
    features[:, 0, 1] = spy_21d
    return features


def load_data(
    directory: Path, lookback: int, train_end: str, validation_end: str, with_graph: bool
) -> MarketData:
    dates, complete = read_rows(directory / "spy_daily_complete.csv", DATE_COLUMN)
    shock_dates, daily = read_rows(directory / "fomc_daily_surprises.csv", "date")
    if not np.array_equal(dates, shock_dates):
        raise ValueError("The complete and surprise CSV files have different trading dates.")

    close, event_flag = numeric_columns(daily, ("adjusted_close", "regular_fomc")).T
    event_in_complete = numeric_columns(complete, (EVENT_COLUMN,))[:, 0]
    if not np.isin(event_flag, (0, 1)).all() or not np.array_equal(event_flag, event_in_complete):
        raise ValueError("FOMC flags must agree across both CSV files and contain 0 or 1.")
    event = event_flag.astype(bool)
    shocks = numeric_columns(daily, EVENT_FEATURES[1:])
    if not np.isfinite(shocks[event]).all() or not np.isnan(shocks[~event]).all():
        raise ValueError("MP1 and OIS must be observed on FOMC dates and blank on other dates.")

    spy = numeric_columns(complete, SPY_FEATURES)
    market = numeric_columns(complete, MARKET_COLUMNS)
    if not (np.isfinite(close).all() and (close > 0).all()):
        raise ValueError("SPY adjusted closes must be finite and positive.")
    if not np.isfinite(spy).all() or not np.isfinite(market).all():
        raise ValueError("The SPY and market input columns must be fully observed.")

    # At anchor t, input rows stop at t. The target is the next trading day's return.
    returns = 100 * np.diff(np.log(close))
    anchors = np.arange(max(lookback - 1, 19), len(dates) - 1)
    target_dates = dates[anchors + 1]
    train_cutoff, validation_cutoff = np.datetime64(train_end), np.datetime64(validation_end)
    splits = {
        "train": np.flatnonzero(target_dates <= train_cutoff),
        "validation": np.flatnonzero(
            (target_dates > train_cutoff) & (target_dates <= validation_cutoff)
        ),
        "test": np.flatnonzero(target_dates > validation_cutoff),
    }
    if any(len(indices) == 0 for indices in splits.values()):
        raise ValueError("The lookback and date cutoffs must leave samples in all three splits.")

    asset_features = None
    if with_graph:
        full_dates, full = read_rows(directory / "spy_daily_full.csv", DATE_COLUMN)
        if not np.array_equal(dates, full_dates):
            raise ValueError("The full and complete CSV files have different trading dates.")
        other_returns = numeric_columns(full, ASSET_COLUMNS[1:])
        daily_returns = np.column_stack((spy[:, 0], other_returns))
        asset_features = make_asset_features(daily_returns, spy[:, 1])

    return MarketData(dates, event, shocks, returns, anchors, splits, market, spy, asset_features)


def standardize(values: np.ndarray, train_stop: int) -> tuple[np.ndarray, dict]:
    history = values[:train_stop]
    observed = np.isfinite(history)
    count = np.maximum(observed.sum(axis=0), 1)
    mean = np.where(observed, history, 0.0).sum(axis=0) / count
    std = np.sqrt(np.sum(np.where(observed, history - mean, 0.0) ** 2, axis=0) / count)
    scale = np.where(std > 1e-8, std, 1.0)
    return (values - mean) / scale, {"mean": mean.tolist(), "scale": scale.tolist()}
