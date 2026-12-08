"""Search macro-release feature subsets on past data and evaluate frozen candidates."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from forecast_metrics import scoring
from lightgbm_experiment import PARAMETERS, ROUNDS, tree_forecast
from macro_experiment import MARKET_ALPHA, ROOT, linear_prediction, rank_ic
from run_macro_event_comparison import EXCLUDED, paired_interval, read_designs


MODELS = ("ols", "lightgbm")
MODEL_CHOICES = (*MODELS, "wls", "ridge")
VALIDATION_YEARS = tuple(range(2020, 2025))
TEST_START = np.datetime64("2025-01-01")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def folds_for_years(dates: np.ndarray) -> list[tuple[int, np.ndarray]]:
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    folds = []
    for year in VALIDATION_YEARS:
        indices = np.flatnonzero(years == year)
        if not len(indices) or not indices[0]:
            raise ValueError(f"There is no past training or validation data for {year}.")
        folds.append((int(indices[0]), indices))
    return folds


def subset_design(market: np.ndarray, releases: list, mask: int) -> tuple[np.ndarray, dict]:
    included = [release for i, release in enumerate(releases) if mask & (1 << i)]
    groups = set()
    inputs = [market]
    for release in included:
        if release.group not in groups:
            inputs.append(release.event[:, None])
            groups.add(release.group)
        inputs.append(release.values[:, market.shape[1] + 1:])
    removed = [release.name for i, release in enumerate(releases) if not mask & (1 << i)]
    return np.column_stack(inputs), {
        "mask": mask, "n_indicators": len(included), "n_removed": len(removed),
        "included": " | ".join(release.name for release in included),
        "removed": " | ".join(removed),
    }


def fit_forecasts(
    values: np.ndarray, actual: np.ndarray, folds: list, models: tuple,
    fomc: np.ndarray,
) -> dict[str, np.ndarray]:
    linear = np.column_stack((np.ones(len(values)), values))
    forecasts = {name: [] for name in models}
    for stop, indices in folds:
        for model in forecasts:
            if model == "lightgbm":
                prediction = tree_forecast(values, actual, stop, indices)
            else:
                design = values if model == "ridge" else linear
                prediction = linear_prediction(design, actual, fomc, stop, indices, model)
            forecasts[model].append(prediction)
    result = {name: np.concatenate(batches) for name, batches in forecasts.items()}
    if not all(np.isfinite(prediction).all() for prediction in result.values()):
        raise FloatingPointError("The fitted models produced a non-finite prediction.")
    return result


def evaluate(actual: np.ndarray, prediction: np.ndarray, mean: np.ndarray) -> dict:
    errors = prediction - actual
    reference_sse = float(np.sum((mean - actual) ** 2))
    metrics = scoring(errors)
    metrics["historical_mean_mae_pct"] = float(np.mean(np.abs(mean - actual)))
    metrics["oos_r2_vs_mean"] = (1 - float(np.sum(errors ** 2)) / reference_sse) if reference_sse else None
    metrics["rank_ic"] = rank_ic(actual, prediction)
    return metrics


def find_candidates(table: list[dict], full: int, models: tuple) -> tuple[dict, dict]:
    def by_mae(row):
        return row["release_mae_pct"], row["n_indicators"], row["mask"]

    def by_r2(row):
        return -row["release_oos_r2_vs_mean"], row["n_indicators"], row["mask"]

    selected = {}
    for model in models:
        rows = [row for row in table if row["model"] == model]
        selected[model] = {
            "best_release_mae": min(rows, key=by_mae)["mask"],
            "best_release_oos_r2": min(rows, key=by_r2)["mask"],
            "drop_one": min((row for row in rows if row["n_removed"] == 1), key=by_mae)["mask"],
            "drop_two": min((row for row in rows if row["n_removed"] == 2), key=by_mae)["mask"],
        }
    roles = {0: ["market_only"], full: ["all_indicators"]}
    for model, candidates in selected.items():
        for criterion, mask in candidates.items():
            roles.setdefault(mask, []).append(f"{model}:{criterion}")
    return selected, roles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODEL_CHOICES, default=MODELS)
    args = parser.parse_args()
    models = tuple(args.models)
    if len(set(models)) != len(models):
        parser.error("--models must contain distinct names.")
    output = args.output_dir or ROOT / "runs" / datetime.now(timezone.utc).strftime(
        "macro-subsets-%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(file.name != "training.log" for file in output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")

    source, dates, target_dates, actual, release_count, _, designs = read_designs(args.data_dir)
    market = designs[0].values
    releases = [design for design in designs if design.event is not None]
    if len(releases) != 8:
        raise ValueError(f"Expected eight release indicators, got {len(releases)}.")
    fomc = next(release.event for release in releases if release.group == "fomc")
    masks = (1 << len(releases)) - 1
    validation_folds = folds_for_years(target_dates)
    test = np.flatnonzero(target_dates >= TEST_START)
    if not len(test):
        raise ValueError("No target dates in the held-out test period.")
    test_folds = [(int(test[0]), test)]
    for stop, indices in [*validation_folds, *test_folds]:
        if target_dates[stop - 1] > dates[indices[0]]:
            raise ValueError("A training label would not be known at the start of a fold.")

    validation = np.concatenate([indices for _, indices in validation_folds])
    event = release_count[validation] > 0
    y = actual[validation]
    mean = np.concatenate([np.full(len(indices), actual[:stop].mean())
                           for stop, indices in validation_folds])
    print(f"Validation {len(validation)} dates, {event.sum()} release dates, {masks + 1} subsets per model", flush=True)
    table, specs = [], {}
    for mask in range(masks + 1):
        values, spec = subset_design(market, releases, mask)
        specs[mask] = spec
        for model, prediction in fit_forecasts(values, actual, validation_folds, models, fomc).items():
            table.append({
                "model": model, **spec,
                **{f"all_{key}": value for key, value in evaluate(y, prediction, mean).items()},
                **{f"release_{key}": value for key, value in evaluate(y[event], prediction[event], mean[event]).items()},
            })
        if (mask + 1) % 32 == 0:
            print(f"Validated {mask + 1}/{masks + 1} subsets", flush=True)

    table.sort(key=lambda row: (row["model"], row["release_mae_pct"], row["n_indicators"], row["mask"]))
    write_csv(output / "validation_combinations.csv", table)
    all_mae = {row["model"]: row["release_mae_pct"] for row in table if row["mask"] == masks}
    ablation = [{**row, "delta_release_mae_vs_all_pct": row["release_mae_pct"] - all_mae[row["model"]]}
                for row in table if row["n_removed"] in (1, 2)]
    ablation.sort(key=lambda row: (row["model"], row["n_removed"], row["release_mae_pct"], row["mask"]))
    write_csv(output / "ablations.csv", ablation)
    selected, roles = find_candidates(table, masks, models)

    # Selection is complete before any test scores are calculated.
    test_predictions = {}
    for mask, reasons in roles.items():
        print(f"Testing mask {mask} ({', '.join(reasons)})", flush=True)
        values, _ = subset_design(market, releases, mask)
        test_predictions[mask] = fit_forecasts(values, actual, test_folds, models, fomc)
    mean_test = np.full(len(test), actual[:test[0]].mean())
    test_event = release_count[test] > 0
    test_subsets = {"all": np.ones(len(test), dtype=bool), "release": test_event}
    for release in releases:
        test_subsets.setdefault(release.group, release.event[test])
    test_table = []
    for mask, predictions in test_predictions.items():
        for model, prediction in predictions.items():
            baseline = test_predictions[0][model]
            for subset, selector in test_subsets.items():
                if not selector.any():
                    continue
                observed = actual[test][selector]
                reference = baseline[selector]
                values = prediction[selector]
                delta = np.abs(values - observed) - np.abs(reference - observed)
                low, high = paired_interval(delta, 20 if subset == "all" else 4) if mask else (None, None)
                test_table.append({
                    "model": model, **specs[mask], "role": " | ".join(roles[mask]), "subset": subset,
                    **evaluate(observed, values, mean_test[selector]),
                    "market_only_mae_pct": scoring(reference - observed)["mae_pct"],
                    "delta_mae_vs_market_pct": float(delta.mean()), "delta_ci95_low_pct": low, "delta_ci95_high_pct": high,
                })
    write_csv(output / "test_comparison.csv", test_table)
    write_csv(output / "test_predictions.csv", [
        {"mask": mask, "forecast_date": str(dates[i]), "target_date": str(target_dates[i]),
         "release_count": int(release_count[i]), "actual_log_return_pct": float(actual[i]),
         "historical_mean": float(mean_test[j]), **{model: float(p[j]) for model, p in predictions.items()}}
        for mask, predictions in test_predictions.items() for j, i in enumerate(test)
    ])
    metadata = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "excluded_features": EXCLUDED,
        "bit_order": [release.name for release in releases], "n_combinations_per_model": masks + 1,
        "evaluation": "pooled forecasts on identical dates with any of the eight releases",
        "validation": [{"year": year, "training_n": stop, "n": len(indices),
                        "release_n": int((release_count[indices] > 0).sum())}
                       for year, (stop, indices) in zip(VALIDATION_YEARS, validation_folds, strict=True)],
        "test": {"target_first": str(target_dates[test[0]]), "target_last": str(target_dates[test[-1]]),
                 "training_n": int(test[0]), "n": len(test), "release_n": int(test_event.sum())},
        "selected": selected, "models": models,
        "ridge_alpha": MARKET_ALPHA, "wls_fomc_weight": 2.0,
        "tree_parameters": PARAMETERS if "lightgbm" in models else None,
        "tree_rounds": ROUNDS if "lightgbm" in models else None,
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output.resolve() / 'test_comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
