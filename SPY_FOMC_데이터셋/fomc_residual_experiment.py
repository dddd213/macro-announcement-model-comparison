"""Walk-forward evaluation of FOMC corrections to a market-only SPY Ridge forecast."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from forecast_metrics import scoring
from market_data import MARKET_COLUMNS, SPY_FEATURES, load_data, numeric_columns, read_rows, standardize


ROOT = Path(__file__).resolve().parent
MARKET_FEATURES = SPY_FEATURES + MARKET_COLUMNS
HORIZONS = ("close_to_close", "overnight", "intraday")
MODELS = ("market_ridge", "fomc_intercept", "fomc_surprises")
RESIDUAL_START = "2018-01-01"
EVALUATION_START = "2020-01-01"
MARKET_ALPHA = 10.0
EVENT_ALPHA = 10.0


@dataclass(frozen=True)
class Samples:
    forecast_dates: np.ndarray
    target_dates: np.ndarray
    market: np.ndarray
    event: np.ndarray
    shocks: np.ndarray
    targets: np.ndarray


def load_samples(directory: Path) -> Samples:
    # Use the incumbent experiment's eligible dates for direct comparisons.
    data = load_data(directory, 60, "2022-12-31", "2024-12-31", with_graph=False)
    dates, bars = read_rows(directory / "fomc_daily_surprises.csv", "date")
    if not np.array_equal(dates, data.dates):
        raise ValueError("The price and feature dates must agree.")
    opens, closes = numeric_columns(bars, ("adjusted_open", "adjusted_close")).T
    if not np.isfinite(opens).all() or (opens <= 0).any():
        raise ValueError("SPY adjusted opens must be finite and positive.")

    anchors = data.anchors
    overnight = 100 * (np.log(opens[anchors + 1]) - np.log(closes[anchors]))
    intraday = 100 * (np.log(closes[anchors + 1]) - np.log(opens[anchors + 1]))
    total = data.returns[anchors]
    np.testing.assert_allclose(total, overnight + intraday, rtol=0, atol=1e-12)
    return Samples(
        forecast_dates=dates[anchors],
        target_dates=dates[anchors + 1],
        market=np.column_stack((data.spy[anchors], data.market[anchors])),
        event=data.event[anchors],
        shocks=data.shocks[anchors],
        targets=np.column_stack((total, overnight, intraday)),
    )


def ridge_predict(
    history: np.ndarray, targets: np.ndarray, current: np.ndarray, alpha: float,
    *, shrink_intercept: bool = False,
) -> np.ndarray:
    # Fit the scaler on labeled historical rows only, then transform the current row.
    scaled, _ = standardize(np.vstack((history, current)), len(history))
    design = np.column_stack((np.ones(len(scaled)), scaled))
    train = design[:-1]
    penalty = np.eye(train.shape[1]) * alpha
    if not shrink_intercept:
        penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(train.T @ train + penalty, train.T @ targets)
    return design[-1] @ coefficients


def walk_forward(samples: Samples) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    residual_start = np.searchsorted(samples.target_dates, np.datetime64(RESIDUAL_START))
    evaluation_start = np.searchsorted(samples.target_dates, np.datetime64(EVALUATION_START))
    if not 0 < residual_start < evaluation_start < len(samples.target_dates):
        raise ValueError("The data must span the market, event and evaluation warm-ups.")
    if not samples.event[residual_start:evaluation_start].any():
        raise ValueError("At least one historical FOMC residual is required before evaluation.")

    predictions = np.full((len(samples.target_dates), len(MODELS), len(HORIZONS)), np.nan)
    residuals = np.full_like(samples.targets, np.nan)
    event_history = []
    event_counts = np.zeros(len(samples.target_dates), dtype=int)
    for i in range(residual_start, len(samples.target_dates)):
        base = ridge_predict(
            samples.market[:i], samples.targets[:i], samples.market[i], MARKET_ALPHA
        )
        if i >= evaluation_start:
            predictions[i] = base
            event_counts[i] = len(event_history)
            if samples.event[i]:
                history = residuals[event_history]
                predictions[i, 1] += history.sum(axis=0) / (len(history) + EVENT_ALPHA)
                predictions[i, 2] += ridge_predict(
                    samples.shocks[event_history], history, samples.shocks[i], EVENT_ALPHA,
                    shrink_intercept=True,
                )
        if samples.event[i]:
            # This outcome is used starting at the next forecast, when its close is known.
            residuals[i] = samples.targets[i] - base
            event_history.append(i)

    evaluation = np.arange(evaluation_start, len(samples.target_dates))
    if not np.isfinite(predictions[evaluation]).all():
        raise FloatingPointError("Evaluation contains non-finite forecasts.")
    np.testing.assert_allclose(
        predictions[evaluation, :, 0], predictions[evaluation, :, 1:].sum(axis=-1),
        rtol=0, atol=1e-12,
    )
    return evaluation, predictions, event_counts


def summarize(samples: Samples, evaluation: np.ndarray, predictions: np.ndarray) -> list[dict]:
    dates = samples.target_dates[evaluation]
    years = dates.astype("datetime64[Y]").astype(str)
    periods = [
        ("walk_forward", np.ones(len(dates), dtype=bool)),
        ("prior_validation", (years >= "2023") & (years <= "2024")),
        ("prior_test", years >= "2025"),
        *((year, years == year) for year in np.unique(years)),
    ]
    rows = []
    for period, date_mask in periods:
        within = evaluation[date_mask]
        if not len(within):
            continue
        for subset, selected in (("all", within), ("fomc", within[samples.event[within]])):
            if not len(selected):
                continue
            for h, horizon in enumerate(HORIZONS):
                base_error = np.abs(samples.targets[selected, h] - predictions[selected, 0, h])
                for m, model in enumerate(MODELS):
                    errors = samples.targets[selected, h] - predictions[selected, m, h]
                    delta = np.abs(errors) - base_error
                    rows.append({
                        "period": period,
                        "subset": subset,
                        "horizon": horizon,
                        "model": model,
                        **scoring(errors),
                        "mae_delta_vs_market_pct": float(delta.mean()),
                        "wins_vs_market": int((delta < -1e-12).sum()),
                        "ties_vs_market": int((np.abs(delta) <= 1e-12).sum()),
                    })
    return rows


def export(
    output: Path, samples: Samples, evaluation: np.ndarray, predictions: np.ndarray,
    event_counts: np.ndarray, scores: list[dict],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("predictions.csv", "comparison.csv", "experiment.json"):
        if (output / filename).exists():
            raise FileExistsError(f"Results already exist in {output}.")

    with (output / "predictions.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "forecast_date", "target_date", "regular_fomc", "mp1_bp", "ois1y_bp",
            "market_training_n", "event_residual_training_n",
            *(f"actual_{horizon}_pct" for horizon in HORIZONS),
            *(f"{model}_{horizon}_pct" for model in MODELS for horizon in HORIZONS),
        ])
        for i in evaluation:
            shocks = samples.shocks[i] if samples.event[i] else ("", "")
            writer.writerow([
                str(samples.forecast_dates[i]), str(samples.target_dates[i]), int(samples.event[i]),
                *shocks, i, event_counts[i], *samples.targets[i], *predictions[i].ravel(),
            ])
    with (output / "comparison.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    metadata = {
        "market_features": MARKET_FEATURES,
        "event_features": ("mp1_bp", "ois1y_bp"),
        "market_alpha": MARKET_ALPHA,
        "event_alpha": EVENT_ALPHA,
        "residual_start_target_date": RESIDUAL_START,
        "evaluation_start_target_date": EVALUATION_START,
        "first_evaluation_target_date": str(samples.target_dates[evaluation[0]]),
        "last_evaluation_target_date": str(samples.target_dates[evaluation[-1]]),
        "n_evaluation": len(evaluation),
        "n_fomc_evaluation": int(samples.event[evaluation].sum()),
        "units": "100 * log(price ratio)",
        "regression": "Daily expanding Ridge with past-only normalization and realized labels.",
        "event_correction": "Ridge on past walk-forward errors, applied on FOMC forecast dates.",
    }
    with (output / "experiment.json").open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or ROOT / "runs" / f"fomc-ridge-{timestamp}"

    samples = load_samples(args.data_dir)
    print(f"Generating past-only forecasts for {len(samples.targets)} eligible trading days.")
    evaluation, predictions, event_counts = walk_forward(samples)
    scores = summarize(samples, evaluation, predictions)
    export(output, samples, evaluation, predictions, event_counts, scores)
    for row in scores:
        if row["period"] in ("walk_forward", "prior_test") and row["subset"] == "fomc":
            print(
                f"{row['period']} {row['horizon']} {row['model']} (n={row['n']}) "
                f"MAE {row['mae_pct']:.4f}%p RMSE {row['rmse_pct']:.4f}%p "
                f"MAE delta {row['mae_delta_vs_market_pct']:+.4f}%p"
            )
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
