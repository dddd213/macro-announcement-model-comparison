"""Train and compare FOMC-conditioned SPY return forecasts."""

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fomc_attention_model import FOMCAttention
from fomc_residual_experiment import MARKET_ALPHA, ridge_predict
from forecast_metrics import metrics
from market_data import (
    EVENT_FEATURES, MARKET_COLUMNS, SPY_FEATURES, MarketData, load_data, numeric_columns,
    read_rows, standardize,
)
from train_tgns import format_mae, predict, train_epoch


ROOT = Path(__file__).resolve().parent
LOOKBACK = 60
TRAIN_END = "2022-12-31"
VALIDATION_END = "2024-12-31"
FIRST_ANNUAL_YEAR = 2020
EVENT_FEATURE_NAMES = (EVENT_FEATURES[0], "target_midpoint_change_bp", *EVENT_FEATURES[1:])
INPUT_MASKS = {
    "mha_market": (0, 0, 0, 0),
    "mha_schedule": (1, 0, 0, 0),
    "mha_decision_query": (1, 1, 0, 0),
    "mha_surprises_query": (1, 0, 1, 1),
    "mha_combined_query": (1, 1, 1, 1),
    "mha_combined_readout": (1, 1, 1, 1),
}
FIXED_REFERENCES = ("ols_market", "temporal_surprises", "tgns_surprises", "lightgbm_schedule")
ANNUAL_REFERENCES = ("market_ridge", "fomc_surprises", "lightgbm_market")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-dir", type=Path, help="Earlier LightGBM comparison folder.")
    parser.add_argument("--protocol", choices=("fixed", "annual", "both"), default="fixed")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Epochs, patience and threads must be positive and seeds must be distinct.")
    return args


def policy_changes(directory: Path, data: MarketData) -> np.ndarray:
    dates, rows = read_rows(directory / "fomc_event_rates.csv", "event_date")
    in_sample = (dates >= data.dates[0]) & (dates <= data.dates[-1])
    if not np.array_equal(dates[in_sample], data.dates[data.event]):
        raise ValueError("Policy release dates must match the market panel's FOMC dates.")
    change = numeric_columns(rows, (EVENT_FEATURE_NAMES[1],))[in_sample, 0]
    if not np.isfinite(change).all():
        raise ValueError("The actual target-rate change is required on every FOMC date.")
    result = np.full(len(data.dates), np.nan)
    result[data.event] = change
    return result


def annual_splits(data: MarketData):
    years = data.dates[data.anchors + 1].astype("datetime64[Y]")
    for year in np.unique(years):
        if year >= np.datetime64(str(FIRST_ANNUAL_YEAR), "Y"):
            yield str(year), {
                "train": np.flatnonzero(years < year - 1),
                "validation": np.flatnonzero(years == year - 1),
                "test": np.flatnonzero(years == year),
            }


def prepare(
    data: MarketData, policy: np.ndarray, splits: dict[str, np.ndarray],
    extra_market: np.ndarray | None = None,
) -> tuple[dict[str, tuple[torch.Tensor, ...]], dict]:
    train_stop = data.anchors[splits["train"][-1]] + 1
    blocks = (data.spy, data.market) if extra_market is None else (data.spy, data.market, extra_market)
    market, market_stats = standardize(np.column_stack(blocks), train_stop)
    windows = torch.from_numpy(market.astype(np.float32)).unfold(0, LOOKBACK, 1).transpose(1, 2)
    announcement = np.column_stack((policy, data.shocks))
    training_events = announcement[:train_stop][data.event[:train_stop]]
    if not len(training_events):
        raise ValueError("An attention fold needs historical FOMC events.")
    scale = np.std(training_events, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    # Keep physical zero as zero and use a separate release flag to identify it.
    values = np.where(data.event[:, None], announcement / scale, 0.0)
    conditions = np.column_stack((data.event, values)).astype(np.float32)
    tensors = {}
    for split, indices in splits.items():
        anchors = data.anchors[indices]
        tensors[split] = (
            windows[anchors - LOOKBACK + 1],
            torch.from_numpy(conditions[anchors]),
            torch.from_numpy(data.returns[anchors].astype(np.float32)),
            torch.from_numpy(data.event[anchors]),
        )
    return tensors, {"market": market_stats, "event_scale_bp": scale.tolist(),
                     "last_training_input_date": str(data.dates[train_stop - 1])}


def train(
    args: argparse.Namespace, data: MarketData, splits: dict[str, np.ndarray],
    tensors: dict[str, tuple[torch.Tensor, ...]], name: str, seed: int, label: str,
) -> tuple[FOMCAttention, np.ndarray, dict]:
    torch.manual_seed(seed)
    mask = torch.tensor(INPUT_MASKS[name], dtype=torch.float32)
    loaders = {
        split: DataLoader(
            TensorDataset(market, condition * mask, target, event),
            batch_size=64, shuffle=split == "train", generator=torch.Generator().manual_seed(seed),
        )
        for split, (market, condition, target, event) in tensors.items()
    }
    model = FOMCAttention(6, LOOKBACK, 32, 4, event_in_readout=name.endswith("_readout"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    criterion = nn.HuberLoss(delta=1.0, reduction="none")
    v = data.anchors[splits["validation"]]
    best_epoch, best_mae = 0, math.inf
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, loaders["train"], optimizer, criterion, fomc_weight=2.0)
        scores = metrics(data.returns[v], predict(model, loaders["validation"]), data.event[v])
        mae = scores["all"]["mae_pct"]
        if mae < best_mae:
            best_epoch, best_mae = epoch, mae
            best_weights = copy.deepcopy(model.state_dict())
        if label == "fixed":
            print(f"{label} {name} seed={seed} epoch={epoch:02d} "
                  f"val MAE={mae:.4f}, FOMC MAE={format_mae(scores['fomc'])}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_weights)
    print(f"{label} {name} seed={seed} epochs={epoch} best={best_epoch} "
          f"val MAE={best_mae:.4f}", flush=True)
    return model, predict(model, loaders["test"]), {
        "seed": seed, "epochs": epoch, "best_epoch": best_epoch, "validation_mae_pct": best_mae,
    }


def evaluate_fold(args, data, policy, splits, label, output):
    tensors, scaling = prepare(data, policy, splits)
    anchors = data.anchors[splits["test"]]
    sizes = {split: {"n": len(indices), "fomc_n": int(data.event[data.anchors[indices]].sum())}
             for split, indices in splits.items()}
    print(f"{label} {sizes}", flush=True)
    results, fits = {}, {}
    for name in INPUT_MASKS:
        predictions = []
        fits[name] = []
        for seed in args.seeds:
            model, values, fit = train(args, data, splits, tensors, name, seed, label)
            predictions.append(values)
            fits[name].append({**fit, "test": metrics(data.returns[anchors], values, data.event[anchors])})
            if label == "fixed":
                checkpoint = output / f"{name}-{seed}.pt"
                torch.save({"model": name, "seed": seed, "state_dict": model.state_dict(),
                            "input_mask": INPUT_MASKS[name], "scaling": scaling}, checkpoint)
        results[name] = np.mean(predictions, axis=0, dtype=np.float64)
    return anchors, results, {"sizes": sizes, "scaling": scaling, "fits": fits}


def add_references(path, names, data, anchors, predictions):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    dates = [(row["forecast_date"], row["target_date"], int(row["regular_fomc"])) for row in rows]
    expected = [(str(data.dates[i]), str(data.dates[i + 1]), int(data.event[i])) for i in anchors]
    if dates != expected:
        raise ValueError(f"Forecast dates or FOMC flags differ from {path}.")
    np.testing.assert_allclose(
        [float(row["actual_close_to_close_pct"]) for row in rows],
        data.returns[anchors], rtol=0, atol=1e-12,
    )
    predictions.update({name: np.array([float(row[f"{name}_pct"]) for row in rows]) for name in names})


def fixed_ridge(data: MarketData, anchors: np.ndarray) -> np.ndarray:
    train = data.anchors[data.splits["train"]]
    market = np.column_stack((data.spy, data.market))
    return np.array([
        ridge_predict(market[train], data.returns[train], market[anchor], MARKET_ALPHA)
        for anchor in anchors
    ])


def export(output, protocol, data, policy, anchors, values):
    fields = ("forecast_date", "target_date", *EVENT_FEATURE_NAMES, "actual_log_return_pct", *values)
    with (output / f"{protocol}_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for j, i in enumerate(anchors):
            event = (policy[i], *data.shocks[i]) if data.event[i] else ("", "", "")
            writer.writerow((data.dates[i], data.dates[i + 1], int(data.event[i]), *event,
                             data.returns[i], *(predictions[j] for predictions in values.values())))
    comparisons = []
    for model, predictions in values.items():
        scores = metrics(data.returns[anchors], predictions, data.event[anchors])
        for subset, score in scores.items():
            comparisons.append({"protocol": protocol, "subset": subset, "model": model, **score})
        event_score = scores["fomc"]
        print(f"{protocol} {model} FOMC n={event_score['n']} "
              f"MAE={event_score['mae_pct']:.4f} RMSE={event_score['rmse_pct']:.4f}", flush=True)
    return comparisons


def write_summary(args, output, summary, details):
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    config = {"lookback": LOOKBACK, "width": 32, "heads": 4, "batch_size": 64,
              "fixed_train_end": TRAIN_END, "fixed_validation_end": VALIDATION_END,
              "first_annual_year": FIRST_ANNUAL_YEAR, "fomc_weight": 2.0,
              "optimizer": "AdamW", "learning_rate": 5e-4, "weight_decay": 1e-3,
              "epochs": args.epochs, "patience": args.patience, "seeds": args.seeds,
              "market_features": SPY_FEATURES + MARKET_COLUMNS, "event_features": EVENT_FEATURE_NAMES,
              "mask_by_model": INPUT_MASKS, "torch_version": str(torch.__version__),
              "reference_dir": str(args.reference_dir) if args.reference_dir else None,
              "target": "100 * log(adjusted_close[t+1] / adjusted_close[t])"}
    (output / "experiment.json").write_text(
        json.dumps({"config": config, "folds": details}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {output.resolve()}", flush=True)


def main() -> None:
    args = arguments()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    output = args.output_dir or ROOT / "runs" / datetime.now(timezone.utc).strftime(
        "fomc-attention-%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(path.name != "training.log" for path in output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")
    data = load_data(args.data_dir, LOOKBACK, TRAIN_END, VALIDATION_END, with_graph=False)
    policy = policy_changes(args.data_dir, data)
    summary, details = [], {}
    if args.protocol in ("fixed", "both"):
        anchors, values, details["fixed"] = evaluate_fold(
            args, data, policy, data.splits, "fixed", output
        )
        values["fixed_market_ridge"] = fixed_ridge(data, anchors)
        values["zero"] = np.zeros(len(anchors))
        if args.reference_dir:
            add_references(args.reference_dir / "fixed_predictions.csv", FIXED_REFERENCES,
                           data, anchors, values)
        summary.extend(export(output, "fixed", data, policy, anchors, values))
    if args.protocol in ("annual", "both"):
        folds = []
        details["annual"] = {}
        for year, split in annual_splits(data):
            anchors, values, details["annual"][year] = evaluate_fold(
                args, data, policy, split, year, output
            )
            folds.append((anchors, values))
        anchors = np.concatenate([fold_anchors for fold_anchors, _ in folds])
        values = {name: np.concatenate([values[name] for _, values in folds]) for name in INPUT_MASKS}
        values["zero"] = np.zeros(len(anchors))
        if args.reference_dir:
            add_references(args.reference_dir / "walk_forward_predictions.csv", ANNUAL_REFERENCES,
                           data, anchors, values)
        summary.extend(export(output, "annual", data, policy, anchors, values))
    write_summary(args, output, summary, details)


if __name__ == "__main__":
    main()
