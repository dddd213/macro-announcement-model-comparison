"""Read the shared SPY and first-release panel for the model comparisons."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from build_macro_event_data import INDICATORS, MARKET_FEATURES
from market_data import load_data, numeric_columns, read_rows


EXCLUDED = ("headline_cpi_mom_pct", "core_cpi_mom_pct")


@dataclass(frozen=True)
class FeatureBlock:
    name: str
    group: str
    columns: tuple[str, ...]
    event: np.ndarray
    values: np.ndarray


def read_release_panel(directory: Path, lookback: int, train_end: str,
                       validation_end: str, *, with_graph: bool = False):
    dates, rows = read_rows(directory / "spy_macro_event_panel.csv", "forecast_date")
    data = load_data(directory, lookback, train_end, validation_end, with_graph=with_graph)
    if not np.array_equal(dates, data.dates):
        raise ValueError("The feature panel dates differ from the SPY data.")
    market = numeric_columns(rows, MARKET_FEATURES)
    np.testing.assert_array_equal(market, np.column_stack((data.spy, data.market)))
    target_dates = data.dates[data.anchors + 1].astype(str)
    if [rows[i]["target_date"] for i in data.anchors] != target_dates.tolist():
        raise ValueError("The target dates differ from the SPY next trading dates.")
    np.testing.assert_allclose(
        numeric_columns(rows, ("target_spy_logret_pct",))[data.anchors, 0],
        data.returns[data.anchors], rtol=0, atol=1e-12,
    )
    definitions = [("fomc_mp1_ois", "fomc", ("mp1_bp", "ois1y_bp"))]
    definitions += [(s.column, s.group, (s.column,)) for s in INDICATORS if s.column not in EXCLUDED]
    blocks = []
    for name, group, columns in definitions:
        flag_name = "regular_fomc" if group == "fomc" else f"{group}_release"
        flag = numeric_columns(rows, (flag_name,))[:, 0]
        values = numeric_columns(rows, columns)
        if not np.isin(flag, (0, 1)).all():
            raise ValueError(f"Invalid release flag for {group}.")
        event = flag.astype(bool)
        if not np.isfinite(values[event]).all() or not np.isnan(values[~event]).all():
            raise ValueError(f"Incorrect release values for {name}.")
        blocks.append(FeatureBlock(name, group, columns, event, np.where(event[:, None], values, 0.0)))
    np.testing.assert_array_equal(blocks[0].event, data.event)
    if not np.array_equal(blocks[0].values[data.event], data.shocks[data.event]):
        raise ValueError("MP1 and OIS values differ between the release panel and daily FOMC data.")
    return data, market, blocks


def release_matrix(blocks: list[FeatureBlock], mask: int, keep_dimensions: bool) -> tuple:
    inputs, names, groups = [], [], set()
    active_groups = {block.group for bit, block in enumerate(blocks) if mask & (1 << bit)}
    for bit, block in enumerate(blocks):
        enabled = bool(mask & (1 << bit))
        if not enabled and not keep_dimensions:
            continue
        if block.group not in groups:
            names.append(f"{block.group}_flag")
            inputs.append((block.event & (block.group in active_groups))[:, None])
            groups.add(block.group)
        names.extend(block.columns)
        inputs.append(block.values if enabled else np.zeros_like(block.values))
    values = np.column_stack(inputs) if inputs else np.empty((len(blocks[0].event), 0))
    return values, tuple(names)
