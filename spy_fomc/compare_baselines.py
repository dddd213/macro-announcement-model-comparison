"""Compare the completed neural runs with linear and zero-return forecasts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tgns_data import VARIANTS, MarketData, load_data, prepare_inputs
from train_tgns import metrics, save_predictions


VALIDATION_AND_TEST = ("validation", "test")
FOMC_WEIGHT = 2.0


def read_saved_forecasts(folder: Path, data: MarketData) -> tuple[dict, dict[str, np.ndarray]]:
    with (folder / "metrics.json").open(encoding="utf-8") as file:
        saved = json.load(file)
    by_split = {split: [] for split in VALIDATION_AND_TEST}
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            by_split[row["split"]].append(row)

    forecasts = {}
    for split, rows in by_split.items():
        anchors = data.anchors[data.splits[split]]
        observed = [(r["forecast_date"], r["target_date"], int(r["regular_fomc"])) for r in rows]
        expected = [(str(data.dates[t]), str(data.dates[t + 1]), int(data.event[t])) for t in anchors]
        if observed != expected:
            raise ValueError(f"{folder.name} has different dates or FOMC flags in {split}.")

        actual = np.array([float(r["actual_log_return_pct"]) for r in rows])
        np.testing.assert_allclose(actual, data.returns[anchors], rtol=0, atol=1e-12)
        predictions = np.array([float(r["predicted_log_return_pct"]) for r in rows])
        if not np.isfinite(predictions).all():
            raise ValueError(f"{folder.name} contains non-finite predictions.")
        forecasts[split] = predictions
    return saved, forecasts


def fit_linear(data: MarketData, design: np.ndarray, event_weight: float) -> dict[str, np.ndarray]:
    train = data.splits["train"]
    train_anchors = data.anchors[train]
    weights = np.sqrt(np.where(data.event[train_anchors], event_weight, 1.0))
    coefficients, *_ = np.linalg.lstsq(
        design[train] * weights[:, None], data.returns[train_anchors] * weights, rcond=None
    )
    return {split: design[data.splits[split]] @ coefficients for split in VALIDATION_AND_TEST}


def score_forecasts(
    data: MarketData,
    predictions: dict[str, np.ndarray],
    model: str,
    variant: str,
    input_days: int,
    best_epoch: int | None = None,
    event_weight: float | None = None,
) -> list[dict]:
    rows = []
    for split, forecasts in predictions.items():
        anchors = data.anchors[data.splits[split]]
        scores = metrics(data.returns[anchors], forecasts, data.event[anchors])
        for subset, result in scores.items():
            rows.append({
                "model": model,
                "features": variant,
                "input_days": input_days,
                "fomc_training_weight": event_weight,
                "best_epoch": best_epoch,
                "split": split,
                "subset": subset,
                **result,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Completed TGNS run directory.")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--temporal-run", type=Path, required=True, help="Run containing all three temporal variants.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (args.reference / "metrics.json").open(encoding="utf-8") as file:
        reference = json.load(file)
    if reference["model"] != "tgns":
        raise ValueError("The comparison requires a TGNS reference run.")
    lookback = reference["model_config"]["lookback"]
    data = load_data(args.data, lookback, reference["train_end"], reference["validation_end"], False)

    table = []
    zero = {split: np.zeros(len(data.splits[split])) for split in VALIDATION_AND_TEST}
    save_predictions(output / "zero_predictions.csv", data, zero)
    table.extend(score_forecasts(data, zero, "zero", "none", 0))

    for variant in VARIANTS:
        dataset, _, _ = prepare_inputs(data, "temporal", variant, lookback)
        # Use the prediction-date row. Keep the same date splits as the 60-day models.
        features = np.stack([dataset[index][0][0, -1].numpy() for index in range(len(dataset))])
        design = np.column_stack((np.ones(len(features)), features))
        for model, weight in (("ols", 1.0), ("wls", FOMC_WEIGHT)):
            forecasts = fit_linear(data, design, weight)
            save_predictions(output / f"{model}-{variant}_predictions.csv", data, forecasts)
            table.extend(score_forecasts(data, forecasts, model, variant, 1, event_weight=weight))

    temporal = sorted(args.temporal_run.glob("temporal-*/metrics.json"))
    if sorted(path.parent.name for path in temporal) != sorted(f"temporal-{v}" for v in VARIANTS):
        raise ValueError("Expected one completed temporal run for each feature variant.")
    for folder in [*(path.parent for path in temporal), args.reference]:
        saved, forecasts = read_saved_forecasts(folder, data)
        if saved["model_config"]["lookback"] != lookback:
            raise ValueError(f"{folder.name} has a different lookback.")
        table.extend(score_forecasts(
            data, forecasts, saved["model"], saved["variant"], lookback,
            best_epoch=saved["best_epoch"], event_weight=saved["fomc_weight"],
        ))

    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for r in table:
        if r["split"] == "test" and r["subset"] in ("all", "fomc"):
            print(
                f"{r['model']}/{r['features']} {r['subset']} (n={r['n']}) "
                f"MAE {r['mae_pct']:.4f}%p RMSE {r['rmse_pct']:.4f}%p"
            )


if __name__ == "__main__":
    main()
