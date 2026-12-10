"""Average matched Optuna LightGBM and Conv1D–Transformer return forecasts."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from build_macro_event_data import write_csv
from forecast_metrics import scoring
from run_model_significance import BLOCK, BOOTSTRAPS, estimate, rmse_samples


LIGHTGBM = "lightgbm_optuna"
ATTENTION = "attention_seed_mean"
ENSEMBLE = "equal_weight_ensemble"


def read_model(path, model, seeds):
    forecasts = defaultdict(dict)
    metadata = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != model:
                continue
            key = row["feature_set"], row["seed"]
            day = row["split"], row["target_date"], row["forecast_date"]
            if day in forecasts[key]:
                raise ValueError(f"Duplicate {model} forecast for {key} on {day} in {path}.")
            details = (
                int(row["is_release"]), row["release_types"],
                float(row["actual_log_return_pct"]), float(row["historical_mean_pct"]),
            )
            prediction = float(row["prediction_pct"])
            if (day[0] not in ("validation", "test") or day[2] >= day[1]
                    or details[0] not in (0, 1) or not np.isfinite([prediction, *details[2:]]).all()
                    or metadata.setdefault(day, details) != details):
                raise ValueError(f"Invalid or inconsistent {model} forecast on {day} in {path}.")
            forecasts[key][day] = prediction

    expected = {(group, seed) for group, group_seeds in seeds.items() for seed in group_seeds}
    if (forecasts.keys() != expected or not metadata
            or len({day[1] for day in metadata}) != len(metadata)
            or len({day[2] for day in metadata}) != len(metadata)):
        raise ValueError(f"Unexpected {model} input, seed, or date coverage in {path}.")
    if any(series.keys() != metadata.keys() for series in forecasts.values()):
        raise ValueError(f"Incomplete {model} forecasts in {path}.")
    return forecasts, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("common_run", type=Path, help="Run of run_model_comparison.py.")
    parser.add_argument("optuna_run", type=Path, help="Run of run_optuna_lightgbm.py.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")

    common = json.loads((args.common_run / "experiment.json").read_text(encoding="utf-8"))
    tuned = json.loads((args.optuna_run / "experiment.json").read_text(encoding="utf-8"))
    panel_hash = tuned["source_sha256"]["spy_macro_event_panel.csv"]
    shared_settings = ("lookback", "train_end", "validation_end")
    if common["source_sha256"] != panel_hash or any(common[key] != tuned[key] for key in shared_settings):
        raise ValueError("The runs used different input panels, lookbacks, or date cutoffs.")
    groups = list(tuned["best"])
    attention_seeds = defaultdict(set)
    for fit in common["attention"]["fits"]:
        attention_seeds[fit["feature_set"]].add(str(fit["seed"]))
    if attention_seeds.keys() != set(groups):
        raise ValueError("The runs used different input conditions.")

    attention_path = args.common_run / "predictions.csv"
    lightgbm_path = args.optuna_run / "predictions.csv"
    attention, metadata = read_model(attention_path, "attention", attention_seeds)
    lightgbm, tuned_metadata = read_model(lightgbm_path, LIGHTGBM, dict.fromkeys(groups, ("",)))
    if metadata != tuned_metadata:
        raise ValueError("The forecasts differ in dates, announcement flags, actual returns, or the historical mean.")

    days = sorted(metadata, key=lambda day: day[1])
    release, release_types, actual, historical_mean = zip(*(metadata[day] for day in days), strict=True)
    release = np.array(release, dtype=bool)
    actual = np.array(actual)
    historical_mean = np.array(historical_mean)
    split = np.array([day[0] for day in days])
    test_release = (split == "test") & release
    if not test_release.any() or not ((split == "validation") & release).any():
        raise ValueError("The comparison requires announcement forecasts in validation and test.")
    test_dates = [day[1] for day, selected in zip(days, test_release, strict=True) if selected]

    prediction_rows, scores, paired = [], [], []
    for group in groups:
        tree = np.array([lightgbm[group, ""][day] for day in days])
        neural = np.mean([[attention[group, seed][day] for day in days]
                          for seed in sorted(attention_seeds[group])], axis=0)
        forecasts = {LIGHTGBM: tree, ATTENTION: neural, ENSEMBLE: (tree + neural) / 2}
        for i, (partition, target_date, forecast_date) in enumerate(days):
            prediction_rows.append({
                "feature_set": group, "split": partition, "forecast_date": forecast_date,
                "target_date": target_date, "is_release": int(release[i]),
                "release_types": release_types[i], "actual_log_return_pct": actual[i],
                "historical_mean_pct": historical_mean[i],
                **{f"{model}_pct": values[i] for model, values in forecasts.items()},
            })

        for partition in ("validation", "test"):
            for subset, mask in (("all", np.ones(len(days), dtype=bool)), ("release", release),
                                 ("non_release", ~release)):
                selected = (split == partition) & mask
                for model, values in {**forecasts, "historical_mean": historical_mean}.items():
                    scores.append({"feature_set": group, "split": partition, "subset": subset,
                                   "model": model, **scoring(values[selected] - actual[selected])})

        samples = rmse_samples(actual[test_release],
                               {(group, model): [values[test_release]] for model, values in forecasts.items()})
        paired.extend(estimate(group, samples, (group, ENSEMBLE), (group, model), test_dates, 2 * len(groups))
                      for model in (LIGHTGBM, ATTENTION))

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "predictions.csv", tuple(prediction_rows[0]), prediction_rows)
    write_csv(output / "comparison.csv", tuple(scores[0]), scores)
    write_csv(output / "paired_rmse.csv", tuple(paired[0]), paired)
    config = {
        "source_sha256": panel_hash,
        **{key: tuned[key] for key in shared_settings},
        "test_dates_previously_examined": (common["test_dates_previously_examined"]
                                           or tuned["test_dates_previously_examined"]),
        "prediction_sha256": {model: hashlib.sha256(path.read_bytes()).hexdigest()
                              for model, path in (("attention", attention_path), (LIGHTGBM, lightgbm_path))},
        "attention_seeds": {group: sorted(seeds) for group, seeds in attention_seeds.items()},
        "ensemble_weights": {LIGHTGBM: 0.5, ATTENTION: 0.5},
        "paired_bootstrap": {"replicates": BOOTSTRAPS, "block_release_sessions": BLOCK},
    }
    (output / "experiment.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved comparisons for {test_release.sum()} test announcement dates to {output.resolve()}")


if __name__ == "__main__":
    main()
