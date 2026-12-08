"""Compare time-varying SPY regression coefficients with static baselines."""

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dynamic_linear_model import DynamicLinearSPY
from forecast_metrics import scoring
from macro_data import MACRO_NAMES, macro_inputs
from macro_experiment import (
    MARKET_FEATURES, ROOT, TRAIN_END, VALIDATION_END, linear_prediction, save_results,
)
from market_data import DATE_COLUMN, MarketData, load_data, numeric_columns, read_rows, standardize


HISTORY_DAYS = 59
REGIME_FEATURES = ("huh_tbl", *MACRO_NAMES)
MODES = ("market", "dense_regime", "graph_regime")
EVALUATION_SPLITS = ("validation", "test")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Epochs, patience and threads must be positive and seeds must be unique.")
    return args


def regime_inputs(data: MarketData, directory: Path) -> np.ndarray:
    dates, rows = read_rows(directory / "spy_daily_complete.csv", DATE_COLUMN)
    if not np.array_equal(dates, data.dates):
        raise ValueError("The regime and market dates differ.")
    rate = numeric_columns(rows, ("huh_tbl",))
    if not np.isfinite(rate).all():
        raise ValueError("The dated short-rate series must be fully observed.")
    archive = macro_inputs(directory / "macro_alfred", dates, download=False)
    return np.column_stack((rate, archive.values))


@torch.inference_mode()
def predict(model: DynamicLinearSPY, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    forecasts, coefficients = [], []
    for market, history, regime, _ in loader:
        values, beta = model(market, history, regime)
        forecasts.append(values.numpy())
        coefficients.append(beta.numpy())
    return np.concatenate(forecasts), np.concatenate(coefficients)


def fit(
    args, datasets, actual: np.ndarray, seed: int, mode: str, base: np.ndarray, output: Path,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    torch.manual_seed(seed)
    model = DynamicLinearSPY(
        torch.tensor(base, dtype=torch.float32), HISTORY_DAYS, len(REGIME_FEATURES), mode
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    criterion = nn.HuberLoss()
    loaders = {
        split: DataLoader(dataset, batch_size=128, shuffle=split == "train",
                          generator=torch.Generator().manual_seed(seed))
        for split, dataset in datasets.items()
    }
    best_mae, best_epoch = np.inf, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for market, history, regime, target in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            prediction, beta = model(market, history, regime)
            loss = criterion(prediction, target) + 0.5 * (beta - model.base_beta).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        validation, _ = predict(model, loaders["validation"])
        if not np.isfinite(validation).all():
            raise FloatingPointError(f"{mode} produced non-finite validation forecasts.")
        mae = scoring(validation - actual)["mae_pct"]
        print(f"{mode} seed={seed} epoch={epoch:02d} validation MAE={mae:.5f}", flush=True)
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_weights)
    info = {"mode": mode, "seed": seed, "best_epoch": best_epoch, "validation_mae_pct": best_mae,
            "history_days": HISTORY_DAYS, "regime_features": REGIME_FEATURES, "market_features": MARKET_FEATURES}
    torch.save({"state_dict": best_weights, **info}, output / f"{mode}-{seed}.pt")
    print(f"Completed {mode} seed={seed}, selected epoch {best_epoch}", flush=True)
    return {split: predict(model, loaders[split]) for split in EVALUATION_SPLITS}, info


def write_coefficients(
    output: Path, data: MarketData, beta: dict, regime: np.ndarray, intercept: float,
) -> None:
    with (output / "coefficients.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "forecast_date", "target_date", "last_history_date", "regular_fomc",
                         "intercept_pct", *(f"beta_{name}" for name in MARKET_FEATURES), *REGIME_FEATURES))
        for name, slopes in beta.items():
            for anchor, row in zip(data.anchors[data.splits["test"]], slopes, strict=True):
                writer.writerow((name, data.dates[anchor], data.dates[anchor + 1], data.dates[anchor - 1],
                                 int(data.event[anchor]), intercept, *row, *regime[anchor]))


def main() -> None:
    args = arguments()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    output = args.output_dir or ROOT / "runs" / datetime.now(timezone.utc).strftime(
        "dynamic-linear-%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(path.name != "training.log" for path in output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")
    data = load_data(args.data_dir, HISTORY_DAYS + 1, TRAIN_END, VALIDATION_END, with_graph=False)
    anchors = data.anchors
    train = data.splits["train"]
    actual = data.returns[anchors]
    event = data.event[anchors]
    training_stop = int(anchors[train[-1]] + 1)
    raw_market = np.column_stack((data.spy, data.market))
    raw_regime = regime_inputs(data, args.data_dir)
    market, market_stats = standardize(raw_market, training_stop)
    regime, regime_stats = standardize(raw_regime, training_stop)
    current = market[anchors]
    history = np.lib.stride_tricks.sliding_window_view(market, HISTORY_DAYS, axis=0)
    history = history[anchors - HISTORY_DAYS].swapaxes(1, 2)
    design = np.column_stack((np.ones(len(anchors)), current))
    base, *_ = np.linalg.lstsq(design[train], actual[train], rcond=None)
    interactions = (current[:, :, None] * regime[anchors, None, :]).reshape(len(anchors), -1)
    economic_linear_design = np.column_stack((current, interactions))

    datasets = {
        split: TensorDataset(*(torch.as_tensor(values[idx], dtype=torch.float32)
                               for values in (current, history, regime[anchors], actual)))
        for split, idx in data.splits.items()
    }
    results = {}
    for split in EVALUATION_SPLITS:
        idx = data.splits[split]
        results[f"fixed_{split}", "ols", "market"] = design[idx] @ base
        results[f"fixed_{split}", "ridge", "market"] = linear_prediction(
            raw_market[anchors], actual, event, len(train), idx, "ridge"
        )
        results[f"fixed_{split}", "ridge", "regime_interaction"] = linear_prediction(
            economic_linear_design, actual, event, len(train), idx, "ridge"
        )
        results[f"fixed_{split}", "historical_mean", "all_history"] = np.full(len(idx), actual[train].mean())

    slopes = {"ols_market": np.repeat(base[None, 1:], len(data.splits["test"]), axis=0)}
    fits = []
    pooled_errors = {}
    v_actual = actual[data.splits["validation"]]
    for mode in MODES:
        forecasts = []
        for seed in args.seeds:
            forecast, info = fit(args, datasets, v_actual, seed, mode, base, output)
            forecasts.append(forecast)
            fits.append(info)
        for split in EVALUATION_SPLITS:
            results[f"fixed_{split}", "dynamic_linear", mode] = np.mean(
                [trial[split][0] for trial in forecasts], axis=0, dtype=np.float64
            )
        slopes[mode] = np.mean([trial["test"][1] for trial in forecasts], axis=0, dtype=np.float64)
        test = data.splits["test"]
        np.testing.assert_allclose(
            float(np.float32(base[0])) + (current[test] * slopes[mode]).sum(axis=1),
            results["fixed_test", "dynamic_linear", mode], rtol=0, atol=2e-7,
        )
        pooled_errors[mode] = np.abs(slopes[mode] - base[1:]).mean(axis=0).tolist()
    save_results(data, results, output, "dynamic")
    write_coefficients(output, data, slopes, raw_regime, float(base[0]))
    metadata = {
        "target": "SPY 100 * log(adjusted_close[t+1] / adjusted_close[t])",
        "train_end": TRAIN_END, "validation_end": VALIDATION_END, "history_days_through_t_minus_1": HISTORY_DAYS,
        "market_features": MARKET_FEATURES, "regime_features": REGIME_FEATURES,
        "market_scaling": market_stats, "regime_scaling": regime_stats,
        "ols_coefficients": base.tolist(), "seeds": args.seeds, "epochs_cap": args.epochs,
        "regime_market_ridge_alpha": 10.0, "max_dynamic_slope_adjustment": 0.1,
        "mean_absolute_slope_change_from_ols": pooled_errors, "fits": fits,
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output.resolve() / 'dynamic_comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
