"""Compare fixed and Optuna-tuned LightGBM on the matched SPY inputs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna

from build_macro_event_data import write_csv
from lightgbm_experiment import PARAMETERS, ROUNDS, tree_forecast
from macro_experiment import ROOT, TRAIN_END, VALIDATION_END
from macro_release_panel import read_release_panel
from run_model_comparison import LOOKBACK, feature_windows, save_results, tabular_designs
from run_model_significance import BLOCK, BOOTSTRAPS, estimate, rmse_samples


FOLDS = 5
TRIALS = 60
SEED = 2026
OBJECTIVE = "regression_l2"
BASELINE = {
    **{key: PARAMETERS[key] for key in ("learning_rate", "max_depth", "num_leaves", "min_data_in_leaf")},
    "feature_fraction": 1.0,
    "lambda_l2": 0.0,
    "rounds": ROUNDS,
}


def prepare_folds(data, market, blocks, train, release):
    forecast_dates = data.dates[data.anchors]
    target_dates = data.dates[data.anchors + 1]
    validation_blocks = np.array_split(train[len(train) // 2:], FOLDS)
    folds, records = [], []
    for validation in validation_blocks:
        if not len(validation):
            raise ValueError("The training period is too short for expanding folds.")
        # Exclude labels that resolve at or after the first validation forecast close.
        first_forecast = forecast_dates[validation[0]]
        stop = np.searchsorted(target_dates[train], first_forecast, side="left")
        release_rows = validation[release[validation]]
        if not stop or not len(release_rows):
            raise ValueError(f"The fold starting {first_forecast} needs training data and release days.")
        history = train[:stop]
        windows, _, _ = feature_windows(data, market, blocks, train=history)
        designs = tabular_designs(windows, history)
        folds.append((
            {name: matrix[:len(train)] for name, matrix in designs.items()},
            len(history),
            release_rows,
        ))
        records.append({
            "train_n": len(history),
            "train_target_end": str(target_dates[history[-1]]),
            "validation_forecast_start": str(first_forecast),
            "validation_target_start": str(target_dates[validation[0]]),
            "validation_target_end": str(target_dates[validation[-1]]),
            "validation_release_n": len(release_rows),
        })
    return folds, records


def suggest_settings(trial):
    depth = trial.suggest_int("max_depth", 2, 5)
    return {
        "max_depth": depth,
        "num_leaves": trial.suggest_int("num_leaves", 2, min(16, 2**depth)),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 120),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 0.0, 5.0),
        "rounds": trial.suggest_int("rounds", 20, 300, log=True),
    }


def tuned_forecast(design, target, train_stop, evaluation, settings):
    overrides = settings.copy()
    rounds = overrides.pop("rounds")
    return tree_forecast(design, target, train_stop, evaluation, objective=OBJECTIVE,
                         overrides=overrides, rounds=rounds)


def tune(name, folds, target, trials):
    def objective(trial):
        settings = suggest_settings(trial)
        total_sse, total_n, fold_rmses = 0.0, 0, []
        for designs, stop, evaluation in folds:
            predictions = tuned_forecast(designs[name], target, stop, evaluation, settings)
            sse = np.square(predictions - target[evaluation]).sum()
            fold_rmses.append(float(np.sqrt(sse / len(evaluation))))
            total_sse += sse
            total_n += len(evaluation)
        trial.set_user_attr("fold_release_rmse_pct", fold_rmses)
        return float(np.sqrt(total_sse / total_n))

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(BASELINE)
    study.optimize(objective, n_trials=trials)
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--trials", type=int, default=TRIALS, help="Optuna trials per input condition.")
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials must allow the baseline and at least one search trial.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%fZ")
    output = args.output_dir or ROOT / "runs" / f"optuna-lightgbm-{stamp}"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")

    data, market, blocks = read_release_panel(args.data_dir, LOOKBACK, TRAIN_END, VALIDATION_END)
    if len(blocks) != 8:
        raise ValueError("The comparison expects eight macro input blocks.")
    events = {block.group: block.event[data.anchors] for block in blocks}
    release = np.logical_or.reduce(list(events.values()))
    train, validation, test = (data.splits[name] for name in ("train", "validation", "test"))
    evaluation = np.concatenate((validation, test))
    target = data.returns[data.anchors]
    test_release = release[test]
    if not test_release.any():
        raise ValueError("The test period has no macro-release forecasts.")
    folds, fold_records = prepare_folds(data, market, blocks, train, release)
    windows, _, _ = feature_windows(data, market, blocks)
    designs = tabular_designs(windows, train)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Tuning {len(designs)} input conditions with {args.trials} trials and {FOLDS} folds each.",
          flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    studies = {}
    for name in designs:
        study = tune(name, folds, target[:len(train)], args.trials)
        studies[name] = study
        print(f"{name}: CV release RMSE {study.trials[0].value:.5f} → {study.best_value:.5f}",
              flush=True)

    predictions = {"lightgbm": {}, "lightgbm_optuna": {}}
    trial_rows, paired_rows, best = [], [], {}
    for name, design in designs.items():
        study = studies[name]
        fixed = tree_forecast(design, target, len(train), evaluation, objective=OBJECTIVE)
        tuned = tuned_forecast(design, target, len(train), evaluation, study.best_params)
        predictions["lightgbm"][name] = {None: fixed}
        predictions["lightgbm_optuna"][name] = {None: tuned}
        best[name] = {
            "trial": study.best_trial.number,
            "cv_fixed_rmse_pct": study.trials[0].value,
            "cv_tuned_rmse_pct": study.best_value,
            "parameters": study.best_params,
        }
        for trial in study.trials:
            fold_scores = trial.user_attrs["fold_release_rmse_pct"]
            trial_rows.append({
                "feature_set": name, "trial": trial.number, "cv_release_rmse_pct": trial.value,
                **trial.params,
                **{f"fold_{i}_rmse_pct": value for i, value in enumerate(fold_scores, 1)},
            })
        first, second = (name, "lightgbm_optuna"), (name, "lightgbm")
        selected = np.isin(evaluation, test[test_release])
        samples = rmse_samples(target[evaluation[selected]], {first: [tuned[selected]], second: [fixed[selected]]})
        dates = data.dates[data.anchors[test[test_release]] + 1]
        paired_rows.append(estimate(name, samples, first, second, dates, len(designs)))

    save_results(output, data, target, evaluation, events, predictions, float(target[train].mean()))
    write_csv(output / "trials.csv", tuple(trial_rows[0]), trial_rows)
    write_csv(output / "paired_rmse.csv", tuple(paired_rows[0]), paired_rows)
    config = {
        "source_sha256": {
            name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
            for name in ("spy_macro_event_panel.csv", "spy_daily_complete.csv", "fomc_daily_surprises.csv")
        },
        "lightgbm_version": lgb.__version__,
        "optuna_version": optuna.__version__,
        "lookback": LOOKBACK,
        "train_end": TRAIN_END,
        "validation_end": VALIDATION_END,
        "test_dates_previously_examined": True,
        "fixed_model_parameters": {**PARAMETERS, "objective": OBJECTIVE, "rounds": ROUNDS},
        "sampler": "TPE",
        "seed": SEED,
        "trials_per_feature_set": args.trials,
        "first_trial": BASELINE,
        "selection": "pooled out-of-fold RMSE on release forecasts within the original training period",
        "folds": fold_records,
        "paired_bootstrap": {"replicates": BOOTSTRAPS, "block_release_sessions": BLOCK},
        "best": best,
    }
    (output / "experiment.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output.resolve() / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
