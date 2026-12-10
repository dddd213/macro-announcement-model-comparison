"""Compare OLS, LightGBM and temporal attention on identical SPY forecast inputs."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from build_macro_event_data import MARKET_FEATURES, write_csv
from forecast_metrics import scoring
from macro_experiment import ROOT, TRAIN_END, VALIDATION_END, linear_prediction, rank_ic
from macro_release_panel import read_release_panel, release_matrix
from market_data import standardize


LOOKBACK = 20
MOVEMENT_CUTOFF = 1.0
SEEDS = (2026, 2027, 2028)
ATTENTION = {"width": 16, "heads": 4, "embedding": 16, "dropout": 0.1}


def feature_windows(data, market, blocks, *, train=None):
    macros, names = release_matrix(blocks, (1 << len(blocks)) - 1, keep_dimensions=False)
    if train is None:
        train = data.splits["train"]
    train_stop = int(data.anchors[train[-1]]) + 1
    scaled, scaling = standardize(np.column_stack((market, macros)), train_stop)
    windows = np.lib.stride_tricks.sliding_window_view(scaled, LOOKBACK, axis=0).swapaxes(1, 2)
    full = windows[data.anchors - LOOKBACK + 1].astype(np.float32)
    market_end = market.shape[1]
    report_values = [market_end + i for i, name in enumerate(names) if not name.endswith("_flag")]
    # A fixed standardized value removes a channel's information while preserving initialization.
    market_only, flags_only, current_release = (full.copy() for _ in range(3))
    market_only[:, :, market_end:] = 0
    flags_only[:, :, report_values] = 0
    current_release[:, :-1, market_end:] = 0
    return {
        "market_only": market_only,
        "release_flags": flags_only,
        "current_release": current_release,
        "all_releases": full,
    }, (*MARKET_FEATURES, *names), scaling


def tabular_designs(windows, train):
    designs = {name: values.reshape(len(values), -1) for name, values in windows.items()}
    return {name: matrix[:, np.ptp(matrix[train], axis=0) > 0] for name, matrix in designs.items()}


def fit_trees_in_worker(directory: Path) -> None:
    from lightgbm_experiment import tree_forecast

    with np.load(directory / "inputs.npz") as batch:
        predictions = {
            name: tree_forecast(batch[name], batch["target"], int(batch["train_count"].item()),
                                batch["evaluation"], objective="regression_l2")
            for name in batch.files if name not in {"target", "train_count", "evaluation"}
        }
    np.savez(directory / "predictions.npz", **predictions)


def fit_trees(designs, target, train_count, evaluation):
    # Keep LightGBM's OpenMP runtime in a separate process from PyTorch on macOS.
    env = os.environ.copy()
    runtime = Path(sys.executable).parent.parent / "lightgbm-runtime"
    if sys.platform == "darwin" and runtime.is_dir():
        paths = (str(runtime), env.get("DYLD_LIBRARY_PATH", ""))
        env["DYLD_LIBRARY_PATH"] = os.pathsep.join(filter(None, paths))
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        np.savez(directory / "inputs.npz", target=target, train_count=train_count,
                 evaluation=evaluation, **designs)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--tree-worker", temp],
                       env=env, check=True)
        with np.load(directory / "predictions.npz") as forecasts:
            return {name: {None: forecasts[name]} for name in designs}


def fit_attention(windows, target, train, validation_release, evaluation, args, *, seeds=SEEDS, verbose=True):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset, TensorDataset

    from tgns_model import TemporalSPY
    from train_tgns import predict, train_epoch

    torch.set_num_threads(args.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    target_tensor = torch.tensor(target, dtype=torch.float32)
    observed = torch.ones((len(target), 1, LOOKBACK), dtype=torch.bool)
    events = torch.zeros(len(target), dtype=torch.bool)
    config = dict(ATTENTION, lookback=LOOKBACK, channels=next(iter(windows.values())).shape[-1])
    predictions, fits = {}, []
    for name, values in windows.items():
        dataset = TensorDataset(torch.from_numpy(values[:, None]), observed, target_tensor, events)
        validation = DataLoader(Subset(dataset, validation_release.tolist()), batch_size=128)
        evaluate = DataLoader(Subset(dataset, evaluation.tolist()), batch_size=128)
        predictions[name] = {}
        for seed in seeds:
            torch.manual_seed(seed)
            model = TemporalSPY(**config)
            training = DataLoader(Subset(dataset, train.tolist()), batch_size=128, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
            criterion = nn.MSELoss(reduction="none")
            best_rmse, best_epoch = np.inf, 0
            for epoch in range(1, args.epochs + 1):
                train_epoch(model, training, optimizer, criterion, fomc_weight=1.0)
                errors = predict(model, validation) - target[validation_release]
                rmse = scoring(errors)["rmse_pct"]
                if not np.isfinite(rmse):
                    raise FloatingPointError(f"Non-finite validation RMSE for {name}, seed {seed}.")
                if verbose:
                    print(f"Attention {name} seed {seed} epoch {epoch:02d} validation release RMSE {rmse:.5f}",
                          flush=True)
                if rmse < best_rmse:
                    best_rmse, best_epoch = rmse, epoch
                    best_weights = copy.deepcopy(model.state_dict())
                if epoch - best_epoch >= args.patience:
                    break
            model.load_state_dict(best_weights)
            predictions[name][seed] = predict(model, evaluate).astype(float)
            fits.append({"feature_set": name, "seed": seed, "best_epoch": best_epoch,
                         "validation_release_rmse_pct": best_rmse})
    return predictions, {"architecture": config, "fits": fits}


def summarize(actual, forecasts, mean):
    errors = forecasts - actual
    metrics = [scoring(error) for error in errors]
    rmses = [m["rmse_pct"] for m in metrics]
    ranks = [rank_ic(actual, values) for values in forecasts]
    ranks = [rank for rank in ranks if rank is not None]
    reference_sse = np.square(actual - mean).sum()
    return {
        "n": len(actual),
        "mae_pct": float(np.mean([m["mae_pct"] for m in metrics])),
        "rmse_pct": float(np.mean(rmses)),
        "rank_ic": float(np.mean(ranks)) if ranks else None,
        "oos_r2_vs_mean": float(1 - np.square(errors).sum(axis=1).mean() / reference_sse)
        if reference_sse else None,
        "rmse_seed_min_pct": min(rmses),
        "rmse_seed_max_pct": max(rmses),
    }


def save_results(output, data, target, evaluation, events, predictions, mean):
    rows, report = [], []
    actual = target[evaluation]
    release = np.logical_or.reduce(list(events.values()))[evaluation]
    forecast_date = data.dates[data.anchors[evaluation]].astype(str)
    target_date = data.dates[data.anchors[evaluation] + 1].astype(str)
    subsets = {
        "all": np.ones(len(evaluation), dtype=bool), "release": release, "non_release": ~release,
        "release_small_move": release & (np.abs(actual) < MOVEMENT_CUTOFF),
        "release_large_move": release & (np.abs(actual) >= MOVEMENT_CUTOFF),
        **{f"release_{group}": flags[evaluation] for group, flags in events.items()},
    }
    for split in ("validation", "test"):
        in_split = np.isin(evaluation, data.splits[split])
        for model, variants in predictions.items():
            market = np.stack(list(variants["market_only"].values()))
            for variant, fits in variants.items():
                for seed, forecast in fits.items():
                    for i in np.flatnonzero(in_split):
                        rows.append({"model": model, "feature_set": variant, "seed": seed,
                                     "split": split, "forecast_date": forecast_date[i],
                                     "target_date": target_date[i], "is_release": int(release[i]),
                                     "release_types": "|".join(group for group, flags in events.items()
                                                               if flags[evaluation[i]]),
                                     "actual_log_return_pct": actual[i], "prediction_pct": forecast[i],
                                     "historical_mean_pct": mean})
                forecasts = np.stack(list(fits.values()))
                for subset, subset_mask in subsets.items():
                    selected = in_split & subset_mask
                    if not selected.any():
                        continue
                    y = actual[selected]
                    metrics = summarize(y, forecasts[:, selected], mean)
                    baseline = summarize(y, market[:, selected], mean)
                    report.append({"model": model, "feature_set": variant, "split": split,
                                   "subset": subset, **metrics,
                                   "delta_rmse_vs_market_pct": metrics["rmse_pct"] - baseline["rmse_pct"],
                                   "historical_mean_rmse_pct": scoring(y - mean)["rmse_pct"]})
    write_csv(output / "predictions.csv", tuple(rows[0]), rows)
    write_csv(output / "comparison.csv", tuple(report[0]), report)
    for row in report:
        if row["split"] == "test" and row["subset"] == "release":
            print(f"{row['model']:>9} {row['feature_set']:<16} n={row['n']} "
                  f"RMSE={row['rmse_pct']:.5f} MAE={row['mae_pct']:.5f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tree-worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tree_worker:
        fit_trees_in_worker(args.tree_worker)
        return
    if min(args.epochs, args.patience, args.threads) < 1:
        parser.error("Epochs, patience and threads must be positive.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or ROOT / "runs" / f"model-comparison-{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    if any(path.name != "training.log" for path in output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")

    data, market, blocks = read_release_panel(args.data_dir, LOOKBACK, TRAIN_END, VALIDATION_END)
    if len(blocks) != 8:
        raise ValueError("The comparison expects eight macro input blocks.")
    windows, names, scaling = feature_windows(data, market, blocks)
    events = {block.group: block.event[data.anchors] for block in blocks}
    release = np.logical_or.reduce(list(events.values()))
    train, validation, test = (data.splits[name] for name in ("train", "validation", "test"))
    evaluation = np.concatenate((validation, test))
    validation_release = validation[release[validation]]
    if not len(validation_release):
        raise ValueError("The validation period has no macro-release forecasts.")
    target = data.returns[data.anchors]
    designs = tabular_designs(windows, train)
    print(f"Output {output.resolve()}\nTrain {len(train)}, validation {len(validation)}, test {len(test)}",
          flush=True)
    ols = {name: {None: linear_prediction(np.column_stack((np.ones(len(target)), design)),
                                          target, release, len(train), evaluation, "ols")}
           for name, design in designs.items()}
    trees = fit_trees(designs, target, len(train), evaluation)
    print("OLS and LightGBM complete", flush=True)
    attention, attention_config = fit_attention(windows, target, train, validation_release, evaluation, args)
    predictions = {"ols": ols, "lightgbm": trees, "attention": attention}
    mean = float(target[train].mean())
    save_results(output, data, target, evaluation, events, predictions, mean)
    config = {
        "source_sha256": hashlib.sha256((args.data_dir / "spy_macro_event_panel.csv").read_bytes()).hexdigest(),
        "target": "next trading day close-to-close SPY log return, percent",
        "lookback": LOOKBACK, "train_end": TRAIN_END, "validation_end": VALIDATION_END,
        "test_dates_previously_examined": True, "training_loss": "squared_error",
        "primary_metric": "test_release_rmse_pct", "movement_cutoff_pct": MOVEMENT_CUTOFF,
        "market_features": MARKET_FEATURES, "release_blocks": [block.name for block in blocks],
        "daily_channels": names, "standardization": scaling,
        "active_tabular_features": {name: matrix.shape[1] for name, matrix in designs.items()},
        "attention": {**attention_config, "max_epochs": args.epochs, "patience": args.patience,
                      "threads": args.threads, "metrics_aggregated_as": "mean_across_seeds"},
    }
    (output / "experiment.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output.resolve() / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
