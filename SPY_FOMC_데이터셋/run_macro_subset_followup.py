"""Compare shortlisted macro subsets across the earlier linear, tree and attention models."""

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from build_macro_event_data import MARKET_FEATURES
from forecast_metrics import scoring
from macro_experiment import ROOT, TRAIN_END, VALIDATION_END, rank_ic
from macro_release_panel import read_release_panel, release_matrix
from market_data import CONCEPTS, MarketData, standardize


TABULAR = ("ols", "wls", "ridge", "lightgbm")
NEURAL = ("temporal", "tgns", "multihead_attention", "dynamic_graph")
SPLITS = ("validation", "test")
PREDICTION_FIELDS = ("model", "mask", "split", "forecast_date", "target_date",
                     "is_release", "actual_log_return_pct", "prediction_pct")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--reference-run", type=Path, default=ROOT / "runs/macro-subsets.fVcjP3")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage", choices=("all", "tabular", "neural", "report"), default="all")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1 or not 2 <= args.lookback <= 60:
        parser.error("Epochs, patience and threads must be positive and lookback between 2 and 60.")
    return args


def read_inputs(args) -> tuple:
    source = args.data_dir / "spy_macro_event_panel.csv"
    reference = json.loads((args.reference_run / "experiment.json").read_text(encoding="utf-8"))
    if hashlib.sha256(source.read_bytes()).hexdigest() != reference["source_sha256"]:
        raise ValueError("The current panel differs from the feature search source.")
    data, market, blocks = read_release_panel(
        args.data_dir, 60, TRAIN_END, VALIDATION_END, with_graph=args.stage == "neural",
    )
    if [block.name for block in blocks] != reference["bit_order"]:
        raise ValueError("The feature mask order differs from the original experiment.")
    chosen = reference["selected"]
    roles = {
        0: "market_only", (1 << len(blocks)) - 1: "all_indicators",
        chosen["ols"]["best_release_mae"]: "ols_mae_winner",
        chosen["lightgbm"]["best_release_mae"]: "lightgbm_mae_winner",
        chosen["lightgbm"]["best_release_oos_r2"]: "lightgbm_r2_winner",
    }
    is_release = np.logical_or.reduce([block.event for block in blocks])[data.anchors]
    return data, market, blocks, roles, is_release


def forecast_rows(data: MarketData, is_release: np.ndarray, model: str, mask: int, forecasts: dict):
    for split in SPLITS:
        for i, prediction in zip(data.splits[split], forecasts[split], strict=True):
            anchor = data.anchors[i]
            yield {
                "model": model, "mask": mask, "split": split, "forecast_date": data.dates[anchor],
                "target_date": data.dates[anchor + 1], "is_release": int(is_release[i]),
                "actual_log_return_pct": float(data.returns[anchor]), "prediction_pct": float(prediction),
            }


def tabular_stage(data, market, blocks, roles, is_release, output) -> None:
    from run_macro_subset_search import fit_forecasts

    folds = [(len(data.splits["train"]), data.splits[split]) for split in SPLITS]
    with (output / "tabular_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for mask in roles:
            releases, _ = release_matrix(blocks, mask, keep_dimensions=False)
            design = np.column_stack((market, releases))[data.anchors]
            predictions = fit_forecasts(design, data.returns[data.anchors], folds, TABULAR, data.event[data.anchors])
            stop = len(data.splits["validation"])
            for model, values in predictions.items():
                writer.writerows(forecast_rows(data, is_release, model, mask,
                                              {"validation": values[:stop], "test": values[stop:]}))
            print(f"Tabular fits completed for mask {mask}", flush=True)


def neural_stage(args, data, market, blocks, roles, is_release, output) -> None:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset, TensorDataset

    from dynamic_linear_model import DynamicLinearSPY
    from fomc_attention_model import FOMCAttention
    from tgns_data import prepare_inputs
    from tgns_model import TGNS, TemporalSPY

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    anchors = data.anchors
    train = data.splits["train"]
    last_training_input = int(anchors[train[-1]]) + 1
    market, market_stats = standardize(market, last_training_input)
    current = market[anchors]
    target = torch.tensor(data.returns[anchors], dtype=torch.float32)
    market_window = np.lib.stride_tricks.sliding_window_view(market, args.lookback, axis=0)
    market_window = market_window[anchors - args.lookback + 1].swapaxes(1, 2)
    market_history = np.lib.stride_tricks.sliding_window_view(market, args.lookback - 1, axis=0)
    market_history = market_history[anchors - args.lookback + 1].swapaxes(1, 2)
    market_window, market_history, current_tensor = (
        torch.tensor(values, dtype=torch.float32) for values in (market_window, market_history, current)
    )
    design = np.column_stack((np.ones(len(current)), current))
    base, *_ = np.linalg.lstsq(design[train], data.returns[anchors[train]], rcond=None)
    base = torch.tensor(base, dtype=torch.float32)
    fit_records = []

    def batch_prediction(result, model):
        if isinstance(result, tuple):
            prediction, beta = result
            return prediction, 0.5 * (beta - model.base_beta).square().mean()
        return result, 0.0

    @torch.inference_mode()
    def predict(model, loader):
        model.eval()
        return np.concatenate([batch_prediction(model(*inputs), model)[0].numpy()
                               for *inputs, _ in loader]).astype(np.float64)

    with (output / "neural_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for name in NEURAL:
            for mask in roles:
                torch.manual_seed(args.seed)
                values, fields = release_matrix(blocks, mask, keep_dimensions=True)
                config = {"lookback": args.lookback, "width": 16, "heads": 4}
                if name in ("temporal", "tgns"):
                    prepared, features, scaling = prepare_inputs(data, name, "market", args.lookback, (values, fields))
                    config.update(channels=len(features), embedding=16, dropout=0.1)
                    if name == "tgns":
                        config["groups"] = CONCEPTS
                        model = TGNS(**config)
                    else:
                        model = TemporalSPY(**config)
                    # Drop the legacy event label from each sample. It is only needed for WLS.
                    dataset = TensorDataset(*[torch.stack(columns) for columns in
                                            zip(*(prepared[i][:3] for i in range(len(prepared))), strict=True)])
                else:
                    _, scales = standardize(values, last_training_input)
                    event = torch.tensor(values[anchors] / scales["scale"], dtype=torch.float32)
                    scaling = {"market": market_stats, "release_scale": scales["scale"]}
                    if name == "multihead_attention":
                        config.update(channels=len(MARKET_FEATURES), event_channels=len(fields))
                        model = FOMCAttention(**config)
                        dataset = TensorDataset(market_window, event, target)
                    else:
                        config = {"history_days": args.lookback - 1, "regime_features": len(fields),
                                  "mode": "graph_regime", "width": 16, "heads": 4}
                        model = DynamicLinearSPY(base, **config)
                        dataset = TensorDataset(current_tensor, market_history, event, target)
                loaders = {
                    split: DataLoader(Subset(dataset, idx.tolist()), batch_size=128, shuffle=split == "train",
                                      generator=torch.Generator().manual_seed(args.seed))
                    for split, idx in data.splits.items()
                }
                optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
                criterion = nn.HuberLoss()
                v_actual = data.returns[anchors[data.splits["validation"]]]
                best_mae, best_epoch = np.inf, 0
                for epoch in range(1, args.epochs + 1):
                    model.train()
                    for *inputs, y in loaders["train"]:
                        optimizer.zero_grad(set_to_none=True)
                        prediction, penalty = batch_prediction(model(*inputs), model)
                        (criterion(prediction, y) + penalty).backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                        optimizer.step()
                    score = scoring(predict(model, loaders["validation"]) - v_actual)["mae_pct"]
                    print(f"{name} mask {mask} epoch {epoch:02d} validation MAE {score:.5f}", flush=True)
                    if not np.isfinite(score):
                        raise FloatingPointError(f"{name}/{mask} produced invalid validation forecasts")
                    if score < best_mae:
                        best_mae, best_epoch = score, epoch
                        best_weights = copy.deepcopy(model.state_dict())
                    if epoch - best_epoch >= args.patience:
                        break
                model.load_state_dict(best_weights)
                forecasts = {split: predict(model, loaders[split]) for split in SPLITS}
                record = {"model": name, "mask": mask, "best_epoch": best_epoch, "config": config,
                          "seed": args.seed, "validation_mae_pct": best_mae, "release_fields": fields}
                torch.save({**record, "scaling": scaling, "state_dict": best_weights}, output / f"{name}-{mask}.pt")
                fit_records.append(record)
                writer.writerows(forecast_rows(data, is_release, name, mask, forecasts))
                file.flush()
                print(f"Completed {name} mask {mask} at selected epoch {best_epoch}", flush=True)
    (output / "neural_fits.json").write_text(json.dumps(fit_records, indent=2) + "\n", encoding="utf-8")


def report_stage(data, blocks, roles, is_release, output) -> None:
    predictions = {}
    for stage in ("tabular", "neural"):
        with (output / f"{stage}_predictions.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                predictions.setdefault((row["model"], int(row["mask"]), row["split"]), []).append(row)
    expected = {(model, mask, split) for model in (*TABULAR, *NEURAL) for mask in roles for split in SPLITS}
    if set(predictions) != expected:
        raise ValueError("Expected one complete validation and test set per model and candidate.")
    mean = data.returns[data.anchors[data.splits["train"]]].mean()
    report = []
    for (model, mask, split), rows in predictions.items():
        samples = data.splits[split]
        anchors = data.anchors[samples]
        dates = [row["target_date"] for row in rows]
        if dates != list(data.dates[anchors + 1].astype(str)):
            raise ValueError(f"Forecast dates mismatch for {model}/{mask}/{split}.")
        actual = data.returns[anchors]
        values = np.array([float(row["prediction_pct"]) for row in rows])
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Invalid predictions for {model}/{mask}/{split}.")
        base = np.array([float(row["prediction_pct"]) for row in predictions[model, 0, split]])
        for subset, selected in (("all", np.ones(len(samples), dtype=bool)), ("release", is_release[samples])):
            y, p = actual[selected], values[selected]
            reference_sse = np.sum((y - mean) ** 2)
            metric = scoring(p - y)["mae_pct"]
            report.append({
                "model": model, "mask": mask, "role": roles[mask], "split": split,
                "subset": subset, "features": " | ".join(block.name for bit, block in enumerate(blocks) if mask & (1 << bit)),
                **scoring(p - y), "rank_ic": rank_ic(y, p),
                "oos_r2_vs_mean": float(1 - np.sum((y - p) ** 2) / reference_sse) if reference_sse else None,
                "delta_mae_vs_market_pct": metric - scoring(base[selected] - y)["mae_pct"],
                "historical_mean_mae_pct": scoring(mean - y)["mae_pct"],
            })
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(f"Saved {output.resolve() / 'comparison.csv'}", flush=True)


def main() -> None:
    args = arguments()
    output = args.output_dir or ROOT / "runs" / datetime.now(timezone.utc).strftime(
        "macro-subset-followup-%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        if any(file.name != "training.log" for file in output.iterdir()):
            raise FileExistsError(f"Use a fresh output directory: {output}")
        runtime = Path(sys.executable).parent.parent / "lightgbm-runtime"
        for stage in ("tabular", "neural", "report"):
            env = os.environ.copy()
            if stage == "tabular" and runtime.is_dir():
                current = env.get("DYLD_LIBRARY_PATH", "")
                env["DYLD_LIBRARY_PATH"] = f"{runtime}:{current}" if current else str(runtime)
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--stage", stage,
                       "--output-dir", str(output), "--data-dir", str(args.data_dir),
                       "--reference-run", str(args.reference_run), "--epochs", str(args.epochs),
                       "--patience", str(args.patience), "--lookback", str(args.lookback),
                       "--threads", str(args.threads), "--seed", str(args.seed)]
            subprocess.run(command, env=env, check=True)
        return
    data, market, blocks, roles, is_release = read_inputs(args)
    if args.stage == "tabular":
        tabular_stage(data, market, blocks, roles, is_release, output)
    elif args.stage == "neural":
        neural_stage(args, data, market, blocks, roles, is_release, output)
    else:
        report_stage(data, blocks, roles, is_release, output)


if __name__ == "__main__":
    main()
