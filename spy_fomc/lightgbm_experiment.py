"""Compare LightGBM with the saved SPY/FOMC research results on matching dates."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from fomc_residual_experiment import (
    EVALUATION_START, EVENT_ALPHA, MARKET_FEATURES, RESIDUAL_START, Samples, load_samples,
    ridge_predict,
)
from forecast_metrics import scoring


ROOT = Path(__file__).resolve().parent
TRAIN_END = "2022-12-31"
TEST_START = "2025-01-01"
ROUNDS = 120
PARAMETERS = {
    "objective": "regression_l1",
    "num_leaves": 4,
    "max_depth": 3,
    "min_data_in_leaf": 40,
    "learning_rate": 0.03,
    "num_threads": 1,
    "seed": 2026,
    "deterministic": True,
    "force_col_wise": True,
    "use_missing": True,
    "zero_as_missing": False,
    "verbosity": -1,
}
MARKET = "lightgbm_market"
SCHEDULE = "lightgbm_schedule"
SURPRISES = "lightgbm_surprises"
INTERCEPT = "lightgbm_market_event_intercept"
CORRECTION = "lightgbm_market_event_ridge"
MODELS = (MARKET, SCHEDULE, SURPRISES, INTERCEPT, CORRECTION)


@dataclass
class Forecasts:
    indices: np.ndarray
    market_counts: np.ndarray
    event_counts: np.ndarray
    values: dict[str, np.ndarray]


def make_designs(samples: Samples) -> dict[str, np.ndarray]:
    schedule = np.column_stack((samples.market, samples.event))
    return {
        MARKET: samples.market,
        SCHEDULE: schedule,
        SURPRISES: np.column_stack((schedule, samples.shocks)),
    }


def tree_forecast(
    design: np.ndarray, target: np.ndarray, train_stop: int, indices: np.ndarray | list[int],
    *, objective: str | None = None, overrides: dict | None = None, rounds: int = ROUNDS,
) -> np.ndarray:
    train = lgb.Dataset(design[:train_stop], label=target[:train_stop])
    parameters = PARAMETERS if objective is None else {**PARAMETERS, "objective": objective}
    if overrides:
        parameters = {**parameters, **overrides}
    model = lgb.train(parameters, train, num_boost_round=rounds)
    return model.predict(design[indices], num_threads=parameters["num_threads"])


def event_adjustments(samples: Samples, residual: np.ndarray, past: list[int], i: int) -> tuple:
    history = residual[past]
    intercept = history.sum() / (len(history) + EVENT_ALPHA)
    with_shocks = ridge_predict(
        samples.shocks[past], history, samples.shocks[i], EVENT_ALPHA, shrink_intercept=True
    )
    return intercept, float(with_shocks)


def walk_forward(
    samples: Samples, designs: dict[str, np.ndarray],
) -> tuple[Forecasts, np.ndarray]:
    warm = int(np.searchsorted(samples.target_dates, np.datetime64(RESIDUAL_START)))
    begin = int(np.searchsorted(samples.target_dates, np.datetime64(EVALUATION_START)))
    if not 0 < warm < begin < len(samples.target_dates) or not samples.event[warm:begin].any():
        raise ValueError("The expanding experiment requires market and FOMC warm-up samples.")
    target = samples.targets[:, 0]
    indices = np.arange(begin, len(target))
    values = {name: np.empty(len(indices)) for name in MODELS}
    event_counts = np.empty(len(indices), dtype=int)
    residual = np.full(len(target), np.nan)
    past = []
    print(f"Scoring {len(indices)} dates with one expanding fit per forecast date.", flush=True)
    for i in range(warm, len(target)):
        is_event = samples.event[i]
        # Before evaluation, only event dates are needed for the residual model.
        if i < begin and not is_event:
            continue
        base = tree_forecast(designs[MARKET], target, i, [i])[0]
        if i >= begin:
            row = i - begin
            event_counts[row] = len(past)
            values[MARKET][row] = base
            for name in (SCHEDULE, SURPRISES):
                values[name][row] = tree_forecast(designs[name], target, i, [i])[0]
            intercept, correction = event_adjustments(samples, residual, past, i) if is_event else (0, 0)
            values[INTERCEPT][row] = base + intercept
            values[CORRECTION][row] = base + correction
            if (row + 1) % 100 == 0 or i == indices[-1]:
                print(
                    f"Walk-forward {row + 1}/{len(indices)} through {samples.target_dates[i]}",
                    flush=True,
                )
        if is_event:
            # Later predictions may use this error after its target close is observed.
            residual[i] = target[i] - base
            past.append(i)
    return Forecasts(indices, indices, event_counts, values), residual


def fixed_forecasts(
    samples: Samples, designs: dict[str, np.ndarray], residual: np.ndarray
) -> Forecasts:
    train_stop = int(np.searchsorted(samples.target_dates, np.datetime64(TRAIN_END), side="right"))
    test_start = int(np.searchsorted(samples.target_dates, np.datetime64(TEST_START)))
    if not 0 < train_stop < test_start < len(samples.target_dates):
        raise ValueError("The fixed experiment requires separate training and test dates.")
    indices = np.arange(test_start, len(samples.target_dates))
    past = np.flatnonzero(np.isfinite(residual[:train_stop])).tolist()
    if not past:
        raise ValueError("The fixed experiment requires historical FOMC residuals.")
    target = samples.targets[:, 0]
    values = {
        name: tree_forecast(design, target, train_stop, indices)
        for name, design in designs.items()
    }
    values[INTERCEPT] = values[MARKET].copy()
    values[CORRECTION] = values[MARKET].copy()
    for row in np.flatnonzero(samples.event[indices]):
        intercept, correction = event_adjustments(samples, residual, past, indices[row])
        values[INTERCEPT][row] += intercept
        values[CORRECTION][row] += correction
    return Forecasts(
        indices, np.full(len(indices), train_stop), np.full(len(indices), len(past)), values,
    )


def read_reference(
    path: Path, samples: Samples, indices: np.ndarray, columns: dict[str, str],
    *, fixed: bool = False,
) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if not fixed or r["split"] == "test"]
    dates = [(r["forecast_date"], r["target_date"], int(r["regular_fomc"])) for r in rows]
    expected = [
        (str(samples.forecast_dates[i]), str(samples.target_dates[i]), int(samples.event[i]))
        for i in indices
    ]
    if dates != expected:
        raise ValueError(f"{path} has different forecast dates, targets or FOMC flags.")
    actual_column = "actual_log_return_pct" if fixed else "actual_close_to_close_pct"
    actual = [float(r[actual_column]) for r in rows]
    np.testing.assert_allclose(actual, samples.targets[indices, 0], atol=1e-12, rtol=0)
    return {name: np.array([float(r[column]) for r in rows]) for name, column in columns.items()}


def summarize(
    samples: Samples, forecasts: Forecasts, protocol: str, reference: str
) -> list[dict]:
    indices = forecasts.indices
    years = samples.target_dates[indices].astype("datetime64[Y]").astype(str)
    periods = [("all_dates", np.ones(len(indices), dtype=bool))]
    if protocol == "walk_forward":
        periods.extend([
            ("prior_test", years >= "2025"),
            *((year, years == year) for year in np.unique(years)),
        ])
    event = samples.event[indices]
    actual = samples.targets[indices, 0]
    rows = []
    for period, dates in periods:
        for subset, selected in (("all", dates), ("fomc", dates & event), ("non_fomc", dates & ~event)):
            if not selected.any():
                continue
            base = np.abs(actual[selected] - forecasts.values[reference][selected])
            for model, estimates in forecasts.values.items():
                errors = actual[selected] - estimates[selected]
                delta = np.abs(errors) - base
                rows.append({
                    "protocol": protocol, "period": period, "subset": subset, "model": model,
                    **scoring(errors),
                    "reference": reference,
                    "mae_delta_pct": float(delta.mean()),
                    "wins_vs_reference": int((delta < -1e-12).sum()),
                })
    return rows


def export_predictions(path: Path, samples: Samples, forecasts: Forecasts) -> None:
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "forecast_date", "target_date", "regular_fomc", "mp1_bp", "ois1y_bp",
            "market_training_n", "event_residual_training_n", "actual_close_to_close_pct",
            *(f"{model}_pct" for model in forecasts.values),
        ])
        for row, i in enumerate(forecasts.indices):
            shocks = samples.shocks[i] if samples.event[i] else ("", "")
            writer.writerow([
                str(samples.forecast_dates[i]), str(samples.target_dates[i]), int(samples.event[i]),
                *shocks, forecasts.market_counts[row], forecasts.event_counts[row],
                samples.targets[i, 0], *(values[row] for values in forecasts.values.values()),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--ridge-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--tgns-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or ROOT / "runs" / f"lightgbm-{timestamp}"
    output.mkdir(parents=True, exist_ok=True)
    files = ("walk_forward_predictions.csv", "fixed_predictions.csv", "comparison.csv", "experiment.json")
    if any((output / name).exists() for name in files):
        raise FileExistsError(f"Results already exist in {output}.")

    samples = load_samples(args.data_dir)
    designs = make_designs(samples)
    walk, residual = walk_forward(samples, designs)
    fixed = fixed_forecasts(samples, designs, residual)
    ridge_models = {name: f"{name}_close_to_close_pct" for name in
                    ("market_ridge", "fomc_intercept", "fomc_surprises")}
    walk.values.update(read_reference(
        args.ridge_run / "predictions.csv", samples, walk.indices, ridge_models
    ))
    (temporal,) = args.baseline_run.glob("*/temporal-surprises/predictions.csv")
    for name, path in (
        ("ols_market", args.baseline_run / "ols-market_predictions.csv"),
        ("temporal_surprises", temporal),
        ("tgns_surprises", args.tgns_run / "predictions.csv"),
    ):
        fixed.values.update(read_reference(
            path, samples, fixed.indices, {name: "predicted_log_return_pct"}, fixed=True,
        ))
    for forecasts in (walk, fixed):
        forecasts.values["zero"] = np.zeros(len(forecasts.indices))
        if not all(np.isfinite(values).all() for values in forecasts.values.values()):
            raise FloatingPointError("Evaluation contains a non-finite prediction.")
    scores = summarize(samples, walk, "walk_forward", "market_ridge")
    scores.extend(summarize(samples, fixed, "fixed", "ols_market"))
    export_predictions(output / files[0], samples, walk)
    export_predictions(output / files[1], samples, fixed)
    with (output / files[2]).open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    settings = {
        "lightgbm_version": lgb.__version__,
        "market_features": MARKET_FEATURES,
        "parameters": PARAMETERS,
        "boosting_rounds": ROUNDS,
        "event_alpha": EVENT_ALPHA,
        "residual_start": RESIDUAL_START,
        "walk_evaluation_start": EVALUATION_START,
        "fixed_train_end": TRAIN_END,
        "fixed_test_start": TEST_START,
        "ridge_reference": str(args.ridge_run.resolve()),
        "fixed_baseline_reference": str(args.baseline_run.resolve()),
        "fixed_tgns_reference": str(args.tgns_run.resolve()),
        "target": "100 * log(adjusted_close[t+1] / adjusted_close[t])",
    }
    with (output / files[3]).open("x", encoding="utf-8") as file:
        json.dump(settings, file, ensure_ascii=False, indent=2)
        file.write("\n")
    for row in scores:
        if row["period"] == "all_dates" and row["subset"] == "fomc":
            print(
                f"{row['protocol']} {row['model']} (n={row['n']}) "
                f"MAE {row['mae_pct']:.4f}%p RMSE {row['rmse_pct']:.4f}%p"
            )
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
