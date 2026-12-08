"""PyTorch forecast windows and the shared market data interface."""

import numpy as np
import torch
from torch.utils.data import Dataset

from market_data import (
    ASSETS, ASSET_COLUMNS, ASSET_FEATURES, CONCEPTS, DATE_COLUMN, EVENT_COLUMN,
    EVENT_FEATURES, MARKET_COLUMNS, SPY_FEATURES, VARIANTS, MarketData, load_data,
    make_asset_features, numeric_columns, read_rows, standardize,
)


class ForecastWindows(Dataset):
    def __init__(self, data: MarketData, values: np.ndarray, observed: np.ndarray, lookback: int):
        # Layout of each sample is (asset, trading day, channel).
        self.inputs = torch.from_numpy(values.astype(np.float32)).unfold(0, lookback, 1)
        self.inputs = self.inputs.movedim(-1, -2)
        self.observed = torch.from_numpy(observed).unfold(0, lookback, 1)
        self.window_indices = data.anchors - lookback + 1
        self.targets = torch.from_numpy(data.returns[data.anchors].astype(np.float32))
        self.event = torch.from_numpy(data.event[data.anchors])

    def __len__(self) -> int:
        return len(self.window_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        window = self.window_indices[index]
        return self.inputs[window], self.observed[window], self.targets[index], self.event[index]


def prepare_inputs(
    data: MarketData, model: str, variant: str, lookback: int,
    additional_features: tuple[np.ndarray, tuple[str, ...]] | None = None,
) -> tuple[ForecastWindows, list[str], dict]:
    train_stop = int(data.anchors[data.splits["train"][-1]]) + 1
    market, market_stats = standardize(data.market, train_stop)
    training_events = data.shocks[:train_stop][data.event[:train_stop]]
    shock_scale = training_events.std(axis=0) if len(training_events) else np.ones(2)
    shock_scale = np.where(shock_scale > 1e-8, shock_scale, 1.0)
    shock_values = np.where(data.event[:, None], data.shocks / shock_scale, 0.0)
    event_inputs = np.column_stack((data.event, shock_values))
    # Keep identical dimensions and initialization in the feature comparisons.
    event_inputs[:, {"market": 0, "schedule": 1, "surprises": 3}[variant]:] = 0
    shared = np.column_stack((market, event_inputs))
    additional_names = ()
    additional_stats = None
    if additional_features is not None:
        raw, additional_names = additional_features
        standardized, additional_stats = standardize(raw, train_stop)
        shared = np.column_stack((shared, standardized))

    if model == "tgns":
        if data.asset_features is None:
            raise ValueError("TGNS requires the multi-asset feature panel.")
        local_values, local_stats = standardize(data.asset_features, train_stop)
        observed = np.isfinite(local_values).all(axis=-1)
        local_names = ASSET_FEATURES
    else:
        local_values, local_stats = standardize(data.spy, train_stop)
        local_values = local_values[:, None, :]
        observed = np.ones(local_values.shape[:2], dtype=bool)
        local_names = SPY_FEATURES

    shared = np.broadcast_to(shared[:, None, :], (*local_values.shape[:2], shared.shape[-1]))
    values = np.concatenate((local_values, shared), axis=-1)
    values = np.where(observed[..., None], values, 0.0)
    names = [*local_names, *MARKET_COLUMNS, *EVENT_FEATURES, *additional_names]
    scaling = {
        "last_training_input_date": str(data.dates[train_stop - 1]),
        "local": local_stats,
        "market": market_stats,
        "shocks_scale_bp": shock_scale.tolist(),
    }
    if additional_stats is not None:
        scaling["additional_features"] = additional_stats
    return ForecastWindows(data, values, observed, lookback), names, scaling
