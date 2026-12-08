"""Compare linear and tree models with one added U.S. macro release or yield feature."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from build_macro_event_data import INDICATORS, MARKET_FEATURES, TREASURY_FEATURES
from forecast_metrics import scoring
from lightgbm_experiment import PARAMETERS, ROUNDS
from macro_experiment import ROOT, TRAIN_END, VALIDATION_END, linear_prediction, rank_ic
from market_data import load_data, numeric_columns, read_rows


EXCLUDED = ("headline_cpi_mom_pct", "core_cpi_mom_pct")
TREE_SETTINGS = {
    "lightgbm": PARAMETERS,
    "lightgbm_leaf15": {**PARAMETERS, "min_data_in_leaf": 15},
}


@dataclass(frozen=True)
class Design:
    name: str
    group: str
    columns: tuple[str, ...]
    values: np.ndarray
    event: np.ndarray | None = None


def read_designs(directory: Path):
    source = directory / "spy_macro_event_panel.csv"
    dates, rows = read_rows(source, "forecast_date")
    data = load_data(directory, 60, TRAIN_END, VALIDATION_END, with_graph=False)
    if not np.array_equal(dates, data.dates):
        raise ValueError("The release panel dates must match the original SPY panel.")
    market = numeric_columns(rows, MARKET_FEATURES)[data.anchors]
    np.testing.assert_array_equal(market, np.column_stack((data.spy, data.market))[data.anchors])
    target_dates = data.dates[data.anchors + 1]
    if [rows[i]["target_date"] for i in data.anchors] != list(target_dates.astype(str)):
        raise ValueError("The release panel target dates do not match the original next closes.")
    actual = numeric_columns(rows, ("target_spy_logret_pct",))[data.anchors, 0]
    np.testing.assert_allclose(actual, data.returns[data.anchors], rtol=0, atol=1e-12)

    groups = tuple(dict.fromkeys(indicator.group for indicator in INDICATORS))
    flags = numeric_columns(rows, ("regular_fomc", *(f"{g}_release" for g in groups)))[data.anchors]
    if not np.isin(flags, (0, 1)).all() or not np.array_equal(flags[:, 0], data.event[data.anchors]):
        raise ValueError("The release flags must be binary and the FOMC dates must match the original.")
    group_flags = dict(zip(("fomc", *groups), flags.T.astype(bool), strict=True))
    designs = [Design("market", "market", (), market)]

    release_inputs = [("fomc", "fomc_mp1_ois", ("mp1_bp", "ois1y_bp"))]
    release_inputs.extend((indicator.group, indicator.column, (indicator.column,))
                          for indicator in INDICATORS if indicator.column not in EXCLUDED)
    for group, name, columns in release_inputs:
        event = group_flags[group]
        values = numeric_columns(rows, columns)[data.anchors]
        if not event.any() or not np.isfinite(values[event]).all() or not np.isnan(values[~event]).all():
            raise ValueError(f"{name} must contain all release-day values and blanks elsewhere.")
        # An observed zero and a non-release day remain distinct through the release flag.
        release_values = np.where(event[:, None], values, 0.0)
        designs.append(Design(name, group, columns, np.column_stack((market, event, release_values)), event))

    observation_dates = np.array([r["treasury_observation_date"] for r in rows], dtype="datetime64[D]")
    if np.isnat(observation_dates).any() or np.any(observation_dates >= dates):
        raise ValueError("Treasury dates must be strictly earlier than each forecast date.")
    for column in TREASURY_FEATURES[2:]:
        values = numeric_columns(rows, (column,))[data.anchors]
        if not np.isfinite(values).all():
            raise ValueError(f"Missing Treasury values for {column}.")
        designs.append(Design(column, "treasury", (column,), np.column_stack((market, values))))
    return source, dates[data.anchors], target_dates, actual, flags.sum(axis=1), data.splits, designs


def evaluation_folds(target_dates: np.ndarray, splits: dict[str, np.ndarray]) -> dict:
    monthly = []
    target_months = target_dates.astype("datetime64[M]")
    for month in np.unique(target_months[target_dates >= np.datetime64("2020-01-01")]):
        test = np.flatnonzero(target_months == month)
        monthly.append((int(test[0]), test))
    return {"walk_forward_monthly": monthly, "fixed_test": [(len(splits["train"]), splits["test"])]}


def forecast(design: Design, actual: np.ndarray, folds: list) -> tuple[dict, dict]:
    market_values = design.values
    linear_design = np.column_stack((np.ones(len(market_values)), market_values))
    forecasts = {model: [] for model in ("ols", "ridge", *TREE_SETTINGS)}
    added_splits = {model: 0 for model in TREE_SETTINGS}
    flag = np.zeros(len(actual), dtype=bool) if design.event is None else design.event
    for stop, indices in folds:
        forecasts["ols"].append(linear_prediction(linear_design, actual, flag, stop, indices, "ols"))
        forecasts["ridge"].append(linear_prediction(market_values, actual, flag, stop, indices, "ridge"))
        for name, params in TREE_SETTINGS.items():
            train = lgb.Dataset(market_values[:stop], label=actual[:stop])
            model = lgb.train(params, train, num_boost_round=ROUNDS)
            forecasts[name].append(model.predict(market_values[indices], num_threads=params["num_threads"]))
            if model.feature_importance(importance_type="split")[len(MARKET_FEATURES):].sum() > 0:
                added_splits[name] += 1
    output = {name: np.concatenate(forecasts[name]) for name in forecasts}
    if not all(np.isfinite(values).all() for values in output.values()):
        raise FloatingPointError(f"Invalid forecasts for {design.name}.")
    return output, added_splits


def paired_interval(delta: np.ndarray, block: int) -> tuple[float | None, float | None]:
    if len(delta) < block:
        return None, None
    n = len(delta)
    blocks, remainder = divmod(n, block)
    generator = np.random.default_rng(2026)
    starts = generator.integers(0, n, size=(20000, blocks + int(bool(remainder))))
    sums = delta[(np.arange(n)[:, None] + np.arange(block)) % n].sum(axis=1)
    resampled = sums[starts[:, :blocks]].sum(axis=1)
    if remainder:
        last = starts[:, -1, None] + np.arange(remainder)
        resampled += delta[last % n].sum(axis=1)
    low, high = np.quantile(resampled / n, (0.025, 0.975))
    return float(low), float(high)


def summarize(
    period: str, design: Design, subset: str, selected: np.ndarray,
    actual: np.ndarray, predictions: dict, baseline: dict,
) -> dict:
    y = actual[selected]
    result = {"period": period, "indicator": design.name, "group": design.group, "subset": subset, "n": len(y)}
    selected_forecasts = {name: values[selected] for name, values in {**baseline, **predictions}.items()}
    errors = {name: values - y for name, values in selected_forecasts.items()}
    for name, error in errors.items():
        result[f"{name}_mae_pct"] = scoring(error)["mae_pct"]
    for name in TREE_SETTINGS:
        delta = np.abs(errors[name]) - np.abs(errors["ols"])
        low, high = paired_interval(delta, 20 if subset == "all" else 4)
        result[f"{name}_minus_ols_mae_pct"] = float(delta.mean()) if len(delta) else None
        result[f"{name}_delta_ci95_low_pct"] = low
        result[f"{name}_delta_ci95_high_pct"] = high
    for name, error in errors.items():
        result[f"{name}_rmse_pct"] = scoring(error)["rmse_pct"]
        result[f"{name}_rank_ic"] = rank_ic(y, selected_forecasts[name])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "runs" / datetime.now(timezone.utc).strftime(
        "macro-single-%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(file.name != "training.log" for file in output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")
    source, forecast_dates, target_dates, actual, release_count, splits, designs = read_designs(args.data_dir)
    forecast_folds = evaluation_folds(target_dates, splits)
    summaries, tree_usage = [], {}
    fields = ("period", "indicator", "group", "forecast_date", "target_date", "training_n",
              "is_release", "release_count", "actual_log_return_pct", "historical_mean", "market_ols",
              "market_lightgbm", "market_lightgbm_leaf15", "ols", "ridge", *TREE_SETTINGS)
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for period, folds in forecast_folds.items():
            indices = np.concatenate([samples for _, samples in folds])
            training_n = np.concatenate([np.full(len(samples), stop) for stop, samples in folds])
            if np.any(target_dates[training_n - 1] > forecast_dates[indices]):
                raise ValueError("A training label was not yet observed at the forecast origin.")
            market, _ = forecast(designs[0], actual, folds)
            baseline = {
                "historical_mean": np.concatenate([
                    np.full(len(samples), actual[:stop].mean()) for stop, samples in folds
                ]),
                "market_ols": market["ols"],
                **{f"market_{name}": market[name] for name in TREE_SETTINGS},
            }
            tree_usage[period] = {}
            for design in designs:
                prediction, used = (market, dict.fromkeys(TREE_SETTINGS, 0)) if design.group == "market" else forecast(
                    design, actual, folds
                )
                tree_usage[period][design.name] = used
                y = actual[indices]
                release = design.event[indices] if design.event is not None else None
                subsets = {"all": np.arange(len(indices))} if release is None else {
                    "release": np.flatnonzero(release),
                    "isolated_release": np.flatnonzero(release & (release_count[indices] == 1)),
                }
                report = [summarize(period, design, subset, selected, y, prediction, baseline)
                          for subset, selected in subsets.items() if len(selected)]
                summaries.extend(report)
                writer.writerows({
                    "period": period, "indicator": design.name, "group": design.group,
                    "forecast_date": forecast_dates[i], "target_date": target_dates[i], "training_n": training_n[j],
                    "is_release": int(release[j]) if release is not None else "",
                    "release_count": int(release_count[i]), "actual_log_return_pct": float(y[j]),
                    **{name: float(values[j]) for name, values in {**baseline, **prediction}.items()},
                } for j, i in enumerate(indices))
                if report:
                    primary = report[0]
                    print(f"{period} {design.name} n={primary['n']} "
                          f"OLS {primary['ols_mae_pct']:.4f} LightGBM {primary['lightgbm_mae_pct']:.4f} "
                          f"LightGBM leaf15 {primary['lightgbm_leaf15_mae_pct']:.4f}", flush=True)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    metadata = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "market_features": MARKET_FEATURES, "excluded_features": EXCLUDED,
        "designs": {design.name: {"group": design.group, "indicator_columns": design.columns}
                    for design in designs},
        "fixed_training_end": TRAIN_END, "fixed_test_start": "2025-01-01",
        "monthly_training_rule": "Refit using all training labels known at the first forecast close for each target month",
        "fold_counts": {name: len(folds) for name, folds in forecast_folds.items()},
        "lightgbm_parameters": TREE_SETTINGS, "rounds": ROUNDS,
        "indicator_split_fit_counts": tree_usage,
        "bootstrap": {"resamples": 20000, "block_announcement_observations": 4, "block_daily_observations": 20},
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output.resolve() / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
