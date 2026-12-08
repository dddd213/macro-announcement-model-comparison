"""Refit the three matched models on shortlisted macro subsets and their single omissions."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from build_macro_event_data import MARKET_FEATURES, write_csv
from macro_release_panel import read_release_panel, release_matrix
from run_model_comparison import (
    ROOT, LOOKBACK, TRAIN_END, VALIDATION_END, feature_windows, fit_attention,
    fit_trees, linear_prediction, summarize,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if any(file.name != "training.log" for file in output.iterdir()):
        raise FileExistsError(f"Use a fresh result directory: {output}")
    data, market, blocks = read_release_panel(args.data_dir, LOOKBACK, TRAIN_END, VALIDATION_END)
    full_windows, names, _ = feature_windows(data, market, blocks)
    full = full_windows["all_releases"]
    del full_windows
    block_index = {block.name: i for i, block in enumerate(blocks)}
    selections = {
        "fomc_retail": ["fomc_mp1_ois", "retail_sales_mom_pct"],
        "pce_payroll_production": ["core_pce_mom_pct", "nonfarm_payroll_change_thousands",
                                   "industrial_production_mom_pct"],
        "ppi_pce_unemployment_retail": ["ppi_final_demand_mom_pct", "core_pce_mom_pct",
                                        "unemployment_rate_pct", "retail_sales_mom_pct"],
    }
    four = selections["ppi_pce_unemployment_retail"]
    for omitted in four:
        selections[f"without_{omitted}"] = [name for name in four if name != omitted]
    windows = {}
    for label, selected in selections.items():
        mask = sum(1 << block_index[name] for name in selected)
        _, fields = release_matrix(blocks, mask, keep_dimensions=False)
        use = set((*MARKET_FEATURES, *fields))
        windows[label] = full.copy()
        windows[label][:, :, [i for i, name in enumerate(names) if name not in use]] = 0
    y = data.returns[data.anchors]
    release = np.logical_or.reduce([block.event[data.anchors] for block in blocks])
    train, validation, test = (data.splits[name] for name in ("train", "validation", "test"))
    evaluation = np.concatenate((validation, test))
    designs = {}
    for label, values in windows.items():
        matrix = values.reshape(len(y), -1)
        designs[label] = matrix[:, np.ptp(matrix[train], axis=0) > 0]
    ols = {label: {None: linear_prediction(np.column_stack((np.ones(len(y)), design)), y,
                                          release, len(train), evaluation, "ols")}
           for label, design in designs.items()}
    trees = fit_trees(designs, y, len(train), evaluation)
    settings = SimpleNamespace(epochs=15, patience=4, threads=2)
    attention, fits = fit_attention(windows, y, train, validation[release[validation]],
                                    evaluation, settings)
    actual = y[evaluation]
    records, scores = [], []
    for model, variants in (("ols", ols), ("lightgbm", trees), ("attention", attention)):
        for label, predictions in variants.items():
            forecasts = np.stack(list(predictions.values()))
            for split in ("validation", "test"):
                in_split = np.isin(evaluation, data.splits[split])
                mask = in_split & release[evaluation]
                metrics = summarize(actual[mask], forecasts[:, mask], y[train].mean())
                scores.append(dict(split=split, subset=label, model=model, **metrics))
                for seed, pred in predictions.items():
                    for i in np.flatnonzero(in_split):
                        anchor = data.anchors[evaluation[i]]
                        records.append(dict(split=split, subset=label, model=model, seed=seed,
                                            forecast_date=data.dates[anchor], target_date=data.dates[anchor+1],
                                            is_release=int(release[evaluation[i]]), actual=actual[i],
                                            prediction=pred[i]))
    write_csv(output / "predictions.csv", tuple(records[0]), records)
    write_csv(output / "scores.csv", tuple(scores[0]), scores)
    (output / "fits.json").write_text(json.dumps({"subsets": selections, **fits}, indent=2))


if __name__ == "__main__":
    main()
