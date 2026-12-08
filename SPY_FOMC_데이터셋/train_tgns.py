"""Train and compare SPY forecasts after market close."""

import argparse
import copy
import csv
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from forecast_metrics import metrics, scoring
from tgns_data import ASSETS, CONCEPTS, VARIANTS, MarketData, load_data, prepare_inputs
from tgns_model import TGNS, TemporalSPY


ROOT = Path(__file__).resolve().parent


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--model", choices=("tgns", "temporal", "both"), default="tgns")
    parser.add_argument("--features", choices=(*VARIANTS, "all"), default="surprises")
    parser.add_argument("--train-end", type=date.fromisoformat, default=date(2022, 12, 31))
    parser.add_argument("--validation-end", type=date.fromisoformat, default=date(2024, 12, 31))
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--width", type=int, default=64, help="Conv1D and Transformer width.")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fomc-weight", type=float, default=1.0, help="Loss multiplier on event anchors.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    positive = (args.lookback, args.width, args.heads, args.epochs, args.patience,
                args.batch_size, args.threads)
    if min(positive) < 1:
        parser.error("Lookback, width, heads, epochs, patience, batch size and threads must be positive.")
    if args.width % args.heads or 64 % args.heads:
        parser.error("--heads must divide both --width and the 64-dimensional graph embedding.")
    if not all(math.isfinite(value) and value > 0 for value in (args.lr, args.fomc_weight)):
        parser.error("--lr and --fomc-weight must be finite and positive.")
    if args.train_end >= args.validation_end:
        parser.error("--train-end must precede --validation-end.")
    return args


def train_epoch(model, loader, optimizer, criterion, fomc_weight: float) -> None:
    model.train()
    for values, observed, targets, events in loader:
        optimizer.zero_grad(set_to_none=True)
        error = criterion(model(values, observed), targets)
        weights = 1.0 + (fomc_weight - 1.0) * events.float()
        (error * weights).mean().backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


@torch.inference_mode()
def predict(model, loader) -> np.ndarray:
    model.eval()
    predictions = np.concatenate([
        model(values, observed).numpy() for values, observed, _, _ in loader
    ])
    if not np.isfinite(predictions).all():
        raise FloatingPointError("The model produced a non-finite prediction.")
    return predictions


def format_mae(result: dict) -> str:
    mae = result["mae_pct"]
    return f"{mae:.4f} percentage points (n={result['n']})" if mae is not None else "n=0"


def save_predictions(path: Path, data: MarketData, predictions: dict[str, np.ndarray]) -> None:
    fields = (
        "split", "forecast_date", "target_date", "regular_fomc", "mp1_bp", "ois1y_bp",
        "actual_log_return_pct", "predicted_log_return_pct", "absolute_error_pct",
    )
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for split, values in predictions.items():
            anchors = data.anchors[data.splits[split]]
            for anchor, prediction in zip(anchors, values, strict=True):
                actual = data.returns[anchor]
                event = data.event[anchor]
                shocks = data.shocks[anchor] if event else ("", "")
                writer.writerow((
                    split, str(data.dates[anchor]), str(data.dates[anchor + 1]), int(event),
                    *shocks, actual, float(prediction), abs(actual - prediction),
                ))


def run(
    args: argparse.Namespace, data: MarketData, model_name: str, variant: str, folder: Path
) -> None:
    torch.manual_seed(args.seed)
    dataset, feature_names, scaling = prepare_inputs(data, model_name, variant, args.lookback)
    loaders = {
        split: DataLoader(
            Subset(dataset, indices.tolist()),
            batch_size=args.batch_size,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(args.seed),
        )
        for split, indices in data.splits.items()
    }
    model_config = {
        "channels": len(feature_names),
        "lookback": args.lookback,
        "width": args.width,
        "embedding": 64,
        "heads": args.heads,
        "dropout": 0.1,
    }
    if model_name == "tgns":
        model_config["groups"] = CONCEPTS
        model = TGNS(**model_config)
    else:
        model = TemporalSPY(**model_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    huber = nn.HuberLoss(delta=1.0, reduction="none")
    validation_anchors = data.anchors[data.splits["validation"]]
    validation_actual = data.returns[validation_anchors]
    validation_fomc = data.event[validation_anchors]
    best_mae = math.inf
    best_epoch = 0
    best_weights = None
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, loaders["train"], optimizer, huber, args.fomc_weight)
        validation_predictions = predict(model, loaders["validation"])
        scores = metrics(validation_actual, validation_predictions, validation_fomc)
        print(f"{model_name}/{variant} epoch {epoch:02d}  "
              f"validation MAE {format_mae(scores['all'])}  "
              f"FOMC MAE {format_mae(scores['fomc'])}", flush=True)
        if scores["all"]["mae_pct"] < best_mae:
            best_mae = scores["all"]["mae_pct"]
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_weights)
    predictions = {split: predict(model, loaders[split]) for split in ("validation", "test")}
    summary = {}
    for split, values in predictions.items():
        anchors = data.anchors[data.splits[split]]
        summary[split] = metrics(data.returns[anchors], values, data.event[anchors])
    test_anchors = data.anchors[data.splits["test"]]
    summary["zero_return_baseline"] = metrics(
        data.returns[test_anchors], np.zeros(len(test_anchors)), data.event[test_anchors]
    )
    metadata = {
        "model": model_name,
        "variant": variant,
        "model_config": model_config,
        "assets": ASSETS if model_name == "tgns" else ("SPY",),
        "features": feature_names,
        "scaling": scaling,
        "seed": args.seed,
        "train_end": args.train_end.isoformat(),
        "validation_end": args.validation_end.isoformat(),
        "best_epoch": best_epoch,
        "fomc_weight": args.fomc_weight,
        "target": "100 * log(adjusted_close[t+1] / adjusted_close[t])",
    }
    folder.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": model.state_dict(), **metadata}, folder / "checkpoint.pt")
    save_predictions(folder / "predictions.csv", data, predictions)
    with (folder / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump({**metadata, **summary}, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Test {model_name}/{variant}  MAE {format_mae(summary['test']['all'])}  "
          f"FOMC MAE {format_mae(summary['test']['fomc'])}\nSaved {folder}", flush=True)


def main() -> None:
    args = arguments()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    models = ("temporal", "tgns") if args.model == "both" else (args.model,)
    variants = VARIANTS if args.features == "all" else (args.features,)
    data = load_data(
        args.data_dir, args.lookback, args.train_end.isoformat(), args.validation_end.isoformat(),
        with_graph="tgns" in models,
    )
    for split, samples in data.splits.items():
        anchors = data.anchors[samples]
        print(f"{split:<10} {data.dates[anchors[0] + 1]} through {data.dates[anchors[-1] + 1]}  "
              f"n={len(anchors)}, FOMC n={data.event[anchors].sum()}", flush=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for model_name in models:
        for variant in variants:
            run(args, data, model_name, variant, args.output_dir / timestamp / f"{model_name}-{variant}")


if __name__ == "__main__":
    main()
