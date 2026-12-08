"""Matched neural forecasts with and without macro history."""

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from fomc_attention_model import FOMCAttention
from forecast_metrics import scoring
from macro_data import MACRO_NAMES
from market_data import CONCEPTS, MarketData
from tgns_data import prepare_inputs
from tgns_model import TGNS, TemporalSPY
from train_fomc_attention import policy_changes, prepare
from train_tgns import predict, train_epoch


def neural_forecasts(
    args, data: MarketData, macro: np.ndarray, output: Path,
) -> dict[tuple[str, str, str], np.ndarray]:
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    policy = policy_changes(args.data_dir, data)
    results = {}
    for name in ("temporal", "multihead_attention", "tgns"):
        for variant in ("fomc", "fomc_macro"):
            block = macro if variant == "fomc_macro" else np.zeros_like(macro)
            torch.manual_seed(args.seed)
            if name == "multihead_attention":
                tensors, scaling = prepare(data, policy, data.splits, extra_market=block)
                datasets = {split: TensorDataset(*values) for split, values in tensors.items()}
                config = {"channels": 6 + len(MACRO_NAMES), "lookback": 60, "width": 32, "heads": 4}
                model = FOMCAttention(**config)
                weight, learning_rate = 2.0, 5e-4
                optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
            else:
                dataset, features, scaling = prepare_inputs(
                    data, name, "surprises", 60, additional_features=(block, MACRO_NAMES)
                )
                datasets = {split: Subset(dataset, indices.tolist()) for split, indices in data.splits.items()}
                config = {
                    "channels": len(features), "lookback": 60, "width": args.neural_width,
                    "embedding": args.neural_width, "heads": 4, "dropout": 0.1,
                }
                if name == "tgns":
                    config["groups"] = CONCEPTS
                    model = TGNS(**config)
                else:
                    model = TemporalSPY(**config)
                weight, learning_rate = 1.0, 3e-4
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            loaders = {
                split: DataLoader(dataset, batch_size=64, shuffle=split == "train",
                                  generator=torch.Generator().manual_seed(args.seed))
                for split, dataset in datasets.items()
            }
            criterion = nn.HuberLoss(delta=1.0, reduction="none")
            validation = data.anchors[data.splits["validation"]]
            actual = data.returns[validation]
            event = data.event[validation]
            best_mae, best_epoch = np.inf, 0
            for epoch in range(1, args.neural_epochs + 1):
                train_epoch(model, loaders["train"], optimizer, criterion, weight)
                errors = actual - predict(model, loaders["validation"])
                mae = scoring(errors)["mae_pct"]
                event_mae = scoring(errors[event])["mae_pct"]
                print(f"{name}/{variant} epoch {epoch:02d} val MAE {mae:.4f} FOMC MAE {event_mae:.4f}",
                      flush=True)
                if mae < best_mae:
                    best_mae, best_epoch = mae, epoch
                    best_weights = copy.deepcopy(model.state_dict())
                if epoch - best_epoch >= args.patience:
                    break
            model.load_state_dict(best_weights)
            for split in ("validation", "test"):
                results[f"fixed_{split}", name, variant] = predict(model, loaders[split])
            torch.save({
                "state_dict": best_weights, "config": config, "scaling": scaling,
                "model": name, "variant": variant, "seed": args.seed, "epochs": epoch,
                "best_epoch": best_epoch, "validation_mae_pct": best_mae, "fomc_weight": weight,
                "learning_rate": learning_rate, "macro_features": MACRO_NAMES,
            }, output / f"{name}-{variant}.pt")
            print(f"Completed {name}/{variant} (selected epoch {best_epoch})", flush=True)
    return results
