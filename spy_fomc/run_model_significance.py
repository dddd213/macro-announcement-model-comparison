"""Recover two-sided percentile bootstrap p-values from the saved SPY predictions."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


BOOTSTRAPS = 20_000
BLOCK = 4
SEED = 2026
PAIRS = (("lightgbm", "ols"), ("attention", "ols"), ("attention", "lightgbm"))
EARLY_MODELS = {
    "ols": ("market_only", "ols_market"),
    "lightgbm": ("fomc_schedule", "lightgbm_schedule"),
    "attention": ("fomc_actual_rate_change", "mha_decision_query"),
}


def comparison_settings(common_run, subset_run):
    common = json.loads((common_run / "experiment.json").read_text(encoding="utf-8"))
    subset = json.loads((subset_run / "experiment.json").read_text(encoding="utf-8"))
    if common["source_sha256"] != subset["source_sha256"]["spy_macro_event_panel.csv"]:
        raise ValueError("The two runs used different macro event panel files.")
    if (common["lookback"], common["train_end"], common["validation_end"], common["release_blocks"]) != (
        subset["lookback"], subset["training_end"], subset["validation_end"], subset["bit_order"],
    ):
        raise ValueError("The two runs used different lookbacks, date cutoffs, or release groups.")
    common_seeds = {str(fit["seed"]) for fit in common["attention"]["fits"]
                    if fit["feature_set"] == "all_releases"}
    subset_seeds = {str(seed) for seed in subset["refine_seeds"]}
    if not common_seeds or common_seeds != subset_seeds:
        raise ValueError("The two runs used different attention seeds.")
    return str(subset["selected_subset_mask"]), common_seeds


def read_forecasts(path, field, groups, attention_seeds):
    matched = defaultdict(dict)
    actuals = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("split", "test") != "test" or row["is_release"] != "1" or row[field] not in groups:
                continue
            key = (row[field], row["model"], row["seed"])
            dates = row["target_date"], row["forecast_date"]
            actual = float(row["actual_log_return_pct"])
            if dates in matched[key] or actual != actuals.setdefault(dates, actual):
                raise ValueError(f"Duplicate forecast or inconsistent actual for {key} on {dates}.")
            matched[key][dates] = float(row["prediction_pct"])

    expected = {(group, model, seed) for group in groups for model in ("ols", "lightgbm", "attention")
                for seed in (attention_seeds if model == "attention" else ("",))}
    if matched.keys() != expected:
        missing = sorted(expected - matched.keys())
        unexpected = sorted(matched.keys() - expected)
        raise ValueError(f"Unexpected model or seed coverage in {path}. Missing {missing}, unexpected {unexpected}.")
    dates = sorted(actuals)
    if not dates or len({target for target, _ in dates}) != len(dates):
        raise ValueError(f"No unique test announcement dates in {path}.")
    actual = np.array([actuals[date] for date in dates])
    forecasts = defaultdict(list)
    for (group, model, _), series in sorted(matched.items()):
        if series.keys() != actuals.keys():
            raise ValueError(f"Test dates differ for {group}, {model} in {path}.")
        forecasts[group, model].append([series[date] for date in dates])
    return dates, actual, forecasts


def rmse_samples(actual, forecasts):
    n = len(actual)
    random = np.random.default_rng(SEED)
    starts = random.integers(n, size=(BOOTSTRAPS, (n + BLOCK - 1) // BLOCK))
    # Use identical index blocks for every model and seed.
    indices = ((starts[..., None] + np.arange(BLOCK)) % n).reshape(BOOTSTRAPS, -1)[:, :n]
    results = {}
    for key, values in forecasts.items():
        errors = (np.array(values) - actual) ** 2
        if not np.isfinite(errors).all():
            raise ValueError(f"Non-finite errors for {key}.")
        results[key] = (np.sqrt(errors.mean(axis=1)).mean(),
                        np.sqrt(errors[:, indices].mean(axis=2)).mean(axis=0))
    return results


def estimate(condition, samples, first, second, dates, comparisons):
    left, left_samples = samples[first]
    right, right_samples = samples[second]
    difference = left_samples - right_samples
    low, high = np.quantile(difference, [0.025 / comparisons, 1 - 0.025 / comparisons])
    # Invert the two-sided percentile interval at zero. Keep zero in both tails.
    count = min(np.count_nonzero(difference <= 0), np.count_nonzero(difference >= 0))
    p_value = min(1.0, 2 * count / BOOTSTRAPS)
    return {
        "condition": condition,
        "first_model": first[1],
        "second_model": second[1],
        "first_input": first[0],
        "second_input": second[0],
        "n_release_days": len(dates),
        "delta_rmse_pct": float(left - right),
        "ci95_low_pct": float(low),
        "ci95_high_pct": float(high),
        "p_raw": p_value,
        "p_adjusted": min(1.0, comparisons * p_value),
        "bonferroni_comparisons": comparisons,
    }


def early_fomc_comparisons(path):
    # This archive contains forecasts from each early model on the same row.
    with path.open(encoding="utf-8-sig", newline="") as handle:
        release = [row for row in csv.DictReader(handle) if row["regular_fomc"] == "1"]
    release.sort(key=lambda row: row["target_date"])
    dates = [row["target_date"] for row in release]
    if not dates or len(set(dates)) != len(dates):
        raise ValueError(f"No unique early FOMC test dates in {path}.")
    actual = np.array([float(row["actual_log_return_pct"]) for row in release])
    forecasts = {(group, model): [[float(row[column]) for row in release]]
                 for model, (group, column) in EARLY_MODELS.items()}
    samples = rmse_samples(actual, forecasts)
    return [
        estimate("early_fomc", samples, (EARLY_MODELS[a][0], a), (EARLY_MODELS[b][0], b), dates, len(PAIRS))
        for a, b in PAIRS
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("common_run", type=Path)
    parser.add_argument("subset_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--early-predictions", type=Path, help="Optional fixed test archive for the initial FOMC comparison.")
    args = parser.parse_args()

    selected, attention_seeds = comparison_settings(args.common_run, args.subset_run)
    dates, actual, common = read_forecasts(
        args.common_run / "predictions.csv", "feature_set", {"all_releases"}, attention_seeds,
    )
    subset_dates, subset_actual, subset = read_forecasts(
        args.subset_run / "test_predictions.csv", "mask", {selected, "0"}, attention_seeds,
    )
    if dates != subset_dates or not np.array_equal(actual, subset_actual):
        raise ValueError("The two runs did not use the same test dates and actual returns.")
    common_samples, subset_samples = (rmse_samples(actual, forecasts) for forecasts in (common, subset))
    rows = []
    for condition, group, samples in (
        ("all_releases", "all_releases", common_samples),
        ("selected_subset", selected, subset_samples),
    ):
        rows.extend(estimate(condition, samples, (group, a), (group, b), dates, len(PAIRS)) for a, b in PAIRS)
    rows.append(estimate("selected_vs_market", subset_samples, (selected, "attention"), ("0", "attention"), dates, 1))
    if args.early_predictions:
        rows.extend(early_fomc_comparisons(args.early_predictions))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
