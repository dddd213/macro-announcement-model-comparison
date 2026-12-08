"""Compare SPY forecasts with and without point-in-time economic releases."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from forecast_metrics import scoring
from fomc_residual_experiment import EVALUATION_START, MARKET_ALPHA, MARKET_FEATURES
from macro_data import MACRO_NAMES, SERIES, MacroInputs, macro_inputs, source_url
from market_data import EVENT_FEATURES, MarketData, load_data, standardize


ROOT = Path(__file__).resolve().parent
TRAIN_END = "2022-12-31"
VALIDATION_END = "2024-12-31"
ENGINES = ("linear", "lightgbm", "neural")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch any missing ALFRED archives.")
    parser.add_argument("--engine", choices=("all", *ENGINES, "baselines", "report"), default="all")
    parser.add_argument("--lightgbm-reference", type=Path, help="Reuse matched walk-forward LightGBM controls.")
    parser.add_argument("--neural-epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--neural-width", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.neural_epochs, args.patience, args.neural_width, args.threads) < 1 or args.neural_width % 4:
        parser.error("Training settings must be positive and neural width must be divisible by four.")
    return args


def evaluation_periods(data: MarketData) -> dict[str, np.ndarray]:
    target_dates = data.dates[data.anchors + 1]
    return {
        "fixed_validation": data.splits["validation"],
        "fixed_test": data.splits["test"],
        "walk_forward": np.flatnonzero(target_dates >= np.datetime64(EVALUATION_START)),
    }


def make_designs(data: MarketData, macro: np.ndarray, tree: bool) -> dict[str, np.ndarray]:
    anchors = data.anchors
    market = np.column_stack((data.spy[anchors], data.market[anchors]))
    factors = macro[anchors]
    fomc = data.event[anchors, None]
    shocks = data.shocks[anchors] if tree else np.where(fomc, data.shocks[anchors], 0.0)
    event = np.column_stack((market, fomc, shocks))
    return {
        "market": market,
        **{name: np.column_stack((market, factor))
           for name, factor in zip(("unemployment", "payroll", "cpi", "industrial_production"),
                                   factors.T, strict=True)},
        "market_macro": np.column_stack((market, factors)),
        "fomc": event,
        "fomc_macro": np.column_stack((event, factors)),
        "fomc_macro_interaction": np.column_stack((event, factors, factors * fomc)),
    }


def linear_prediction(
    design: np.ndarray, actual: np.ndarray, event: np.ndarray, training_n: int,
    indices: np.ndarray, family: str,
) -> np.ndarray:
    if family == "ridge":
        standardized, _ = standardize(
            np.concatenate((design[:training_n], design[indices])), training_n
        )
        matrix = np.column_stack((np.ones(len(standardized)), standardized))
        train = matrix[:training_n]
        penalty = np.diag([0.0, *([MARKET_ALPHA] * design.shape[1])])
        coef = np.linalg.solve(train.T @ train + penalty, train.T @ actual[:training_n])
        return matrix[training_n:] @ coef
    train = design[:training_n]
    target = actual[:training_n]
    if family == "wls":
        root_weight = np.sqrt(np.where(event[:training_n], 2.0, 1.0))
        train = train * root_weight[:, None]
        target = target * root_weight
    coef, *_ = np.linalg.lstsq(train, target, rcond=None)
    return design[indices] @ coef


def lightgbm_controls(
    directory: Path, data: MarketData, indices: np.ndarray, designs: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    from lightgbm_experiment import PARAMETERS, ROUNDS, tree_forecast

    config = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    if (config["parameters"] != PARAMETERS or config["boosting_rounds"] != ROUNDS
            or tuple(config["market_features"]) != MARKET_FEATURES):
        raise ValueError("Stored LightGBM controls have a different configuration.")
    anchors = data.anchors[indices]
    with (directory / "walk_forward_predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    dates = [(r["forecast_date"], r["target_date"], int(r["regular_fomc"]), int(r["market_training_n"]))
             for r in rows]
    expected = [(str(data.dates[a]), str(data.dates[a + 1]), int(data.event[a]), int(i))
                for a, i in zip(anchors, indices, strict=True)]
    if dates != expected:
        raise ValueError("Stored LightGBM controls have different forecast dates, flags or training windows.")
    target = data.returns[data.anchors]
    np.testing.assert_allclose([float(r["actual_close_to_close_pct"]) for r in rows],
                               target[indices], rtol=0, atol=1e-12)
    results = {}
    for variant, column in (("market", "lightgbm_market_pct"), ("fomc", "lightgbm_surprises_pct")):
        predictions = np.array([float(r[column]) for r in rows])
        for j in (0, len(indices) // 2, len(indices) - 1):
            i = indices[j]
            prediction = tree_forecast(designs[variant], target, i, [i])[0]
            np.testing.assert_allclose(prediction, predictions[j], rtol=0, atol=1e-10)
        results[variant] = predictions
    print(f"Verified stored LightGBM walk-forward controls from {directory}", flush=True)
    return results


def constant_and_mean_forecasts(
    actual: np.ndarray, event: np.ndarray, periods: dict[str, np.ndarray], training_n: int
) -> dict[tuple[str, str, str], np.ndarray]:
    totals = np.r_[0.0, np.cumsum(actual)]
    event_totals = np.r_[0.0, np.cumsum(np.where(event, actual, 0.0))]
    event_counts = np.r_[0, np.cumsum(event)]
    results = {}
    for period, indices in periods.items():
        # Row i forecasts the return after its origin close. Outcomes through i-1 are realized.
        stops = indices if period == "walk_forward" else np.full(len(indices), training_n)
        mean = totals[stops] / stops
        event_mean = np.divide(
            event_totals[stops], event_counts[stops], out=mean.copy(), where=event_counts[stops] > 0
        )
        results[period, "zero", "none"] = np.zeros(len(indices))
        results[period, "historical_mean", "all_history"] = mean
        results[period, "fomc_historical_mean", "fomc_history"] = np.where(event[indices], event_mean, mean)
    return results


def tabular_forecasts(data: MarketData, macro: np.ndarray | None, args) -> dict:
    tree = args.engine == "lightgbm"
    if tree:
        # LightGBM and PyTorch need separate OpenMP runtimes on some macOS systems.
        from lightgbm_experiment import tree_forecast

    periods = evaluation_periods(data)
    actual = data.returns[data.anchors]
    event = data.event[data.anchors]
    training_n = len(data.splits["train"])
    main_variants = ("market", "market_macro", "fomc", "fomc_macro")
    if args.engine == "baselines":
        families = ("ols",)
        designs = {"market": np.column_stack((data.spy[data.anchors], data.market[data.anchors]))}
    else:
        if macro is None:
            raise ValueError("Macro inputs are required for the linear and LightGBM engines.")
        families = ("lightgbm",) if tree else ("ols", "wls", "ridge")
        designs = make_designs(data, macro, tree)
    cached = (lightgbm_controls(args.lightgbm_reference, data, periods["walk_forward"], designs)
              if tree and args.lightgbm_reference else {})
    results = {}
    for family in families:
        for variant, design in designs.items():
            if family != "ols" and variant not in main_variants:
                continue
            if family in ("ols", "wls"):
                design = np.column_stack((np.ones(len(design)), design))
            for period, indices in periods.items():
                if period == "walk_forward" and variant in cached:
                    results[period, family, variant] = cached[variant]
                    continue
                if period.startswith("fixed"):
                    stops = (training_n,)
                    selections = (indices,)
                else:
                    stops = indices
                    selections = np.split(indices, len(indices))
                if tree:
                    forecasts = []
                    for j, (stop, selection) in enumerate(zip(stops, selections, strict=True), start=1):
                        forecasts.append(tree_forecast(design, actual, stop, selection))
                        if period == "walk_forward" and (j % 400 == 0 or j == len(stops)):
                            print(f"LightGBM {variant} walk-forward {j}/{len(stops)}", flush=True)
                else:
                    forecasts = [linear_prediction(design, actual, event, stop, selection, family)
                                 for stop, selection in zip(stops, selections, strict=True)]
                results[period, family, variant] = np.concatenate(forecasts)
            print(f"Completed {family}/{variant} on fixed and walk-forward dates", flush=True)
    if not tree:
        results.update(constant_and_mean_forecasts(actual, event, periods, training_n))
    return results


def rank_ic(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    ranks = []
    for values in (actual, predicted):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        if len(counts) < 2:
            return None
        ranks.append((np.cumsum(counts) - (counts - 1) / 2)[inverse])
    return float(np.corrcoef(*ranks)[0, 1])


def paired_interval(deltas: np.ndarray) -> tuple[float | None, float | None]:
    if len(deltas) < 4:
        return None, None
    rng = np.random.default_rng(2026)
    n = len(deltas)
    starts = rng.integers(0, n, size=(20000, (n + 3) // 4, 1))
    blocks = ((starts + np.arange(4)) % n).reshape(20000, -1)[:, :n]
    lo, hi = np.quantile(deltas[blocks].mean(axis=1), (0.025, 0.975))
    return float(lo), float(hi)


def save_results(data: MarketData, results: dict, output: Path, engine: str) -> None:
    periods = evaluation_periods(data)
    summary = []
    with (output / f"{engine}_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("period", "model", "features", "forecast_date", "target_date",
                         "regular_fomc", "actual_log_return_pct", "predicted_log_return_pct"))
        for key, predictions in results.items():
            period, family, variant = key
            anchors = data.anchors[periods[period]]
            actual, event = data.returns[anchors], data.event[anchors]
            if predictions.shape != actual.shape or not np.isfinite(predictions).all():
                raise ValueError(f"Invalid predictions for {period}/{family}/{variant}.")
            writer.writerows(
                (period, family, variant, data.dates[i], data.dates[i + 1],
                 int(is_event), float(realized), float(predicted))
                for i, is_event, realized, predicted in zip(anchors, event, actual, predictions, strict=True)
            )
            reference_name = "fomc" if variant.startswith("fomc") else "market"
            reference_key = (period, family, reference_name)
            if engine == "baselines":
                reference_name = "ols_market"
                reference_key = (period, "ols", "market")
            reference = results.get(reference_key)
            errors = predictions - actual
            for subset, selected in (("all", np.ones(len(event), dtype=bool)), ("fomc", event),
                                     ("non_fomc", ~event)):
                scores = scoring(errors[selected])
                diff = (np.abs(errors[selected]) - np.abs(reference[selected] - actual[selected])
                        if reference is not None else None)
                lo, hi = None, None
                if subset == "fomc" and period != "fixed_validation" and reference_key != key and diff is not None:
                    lo, hi = paired_interval(diff)
                summary.append({
                    "period": period, "subset": subset, "model": family, "features": variant,
                    **scores, "rank_ic": rank_ic(actual[selected], predictions[selected]),
                    "reference": reference_name if reference is not None else None,
                    "mae_delta_pct": float(diff.mean()) if diff is not None and len(diff) else None,
                    "mae_delta_ci95_low_pct": lo, "mae_delta_ci95_high_pct": hi,
                })
                if subset == "fomc" and period != "fixed_validation" and scores["n"]:
                    print(f"{period} {family}/{variant} n={scores['n']} "
                          f"MAE={scores['mae_pct']:.4f} RMSE={scores['rmse_pct']:.4f}", flush=True)
    write_comparison(output / f"{engine}_comparison.csv", summary)


def write_comparison(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_inputs(output: Path, data: MarketData, macro: MacroInputs, args) -> None:
    with (output / "macro_inputs.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("forecast_date", *MACRO_NAMES,
                         *(f"{s}_vintage_date" for s in SERIES), *(f"{s}_observation_month" for s in SERIES)))
        writer.writerows((day, *values, *vintages, *months) for day, values, vintages, months in zip(
            data.dates, macro.values, macro.vintage_dates, macro.observation_months, strict=True
        ))
    metadata = {
        "target": "100 * log(adjusted_close[t+1] / adjusted_close[t])",
        "train_end": TRAIN_END, "validation_end": VALIDATION_END, "walk_forward_start": EVALUATION_START,
        "market_features": MARKET_FEATURES, "event_features": EVENT_FEATURES,
        "macro_cutoff": "ALFRED vintage date strictly before forecast date",
        "rank_ic": "Spearman correlation of date-level SPY return forecasts and actuals",
        "fomc_interval": "20000 paired circular four-release block resamples, percentile 95%",
        "archives": {
            series: {"url": source_url(series), "feature": feature, "growth_months": lag,
                     "sha256": hashlib.sha256((args.data_dir / "macro_alfred" / f"{series}.zip").read_bytes()).hexdigest()}
            for series, (feature, lag) in SERIES.items()
        },
        "ridge_alpha": MARKET_ALPHA, "wls_event_weight": 2, "neural_epochs_cap": args.neural_epochs,
        "neural_patience": args.patience, "temporal_tgns_width": args.neural_width, "neural_seed": args.seed,
        "lightgbm_walk_reference": str(args.lightgbm_reference) if args.lightgbm_reference else None,
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def collect_reports(output: Path) -> None:
    summary = []
    for engine in ENGINES:
        with (output / f"{engine}_comparison.csv").open(encoding="utf-8", newline="") as file:
            summary.extend(csv.DictReader(file))
    write_comparison(output / "comparison.csv", summary)
    print(f"Saved {output.resolve() / 'comparison.csv'}", flush=True)


def main() -> None:
    args = arguments()
    prefix = "historical-mean" if args.engine == "baselines" else "macro"
    output = args.output_dir or ROOT / "runs" / datetime.now(timezone.utc).strftime(
        f"{prefix}-%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    if args.engine == "report":
        collect_reports(output)
        return
    data = load_data(args.data_dir, 60, TRAIN_END, VALIDATION_END, with_graph=args.engine == "neural")
    if args.engine == "baselines":
        results = tabular_forecasts(data, None, args)
        save_results(data, results, output, args.engine)
        print(f"Saved {output.resolve() / 'baselines_comparison.csv'}", flush=True)
        return
    macro = macro_inputs(args.data_dir / "macro_alfred", data.dates, args.download)
    print(f"Aligned {len(data.dates)} dates and macro series {', '.join(SERIES)}", flush=True)
    if args.engine == "all":
        write_inputs(output, data, macro, args)
        for engine in ENGINES:
            env = os.environ.copy()
            runtime = Path(sys.executable).parent.parent / "lightgbm-runtime"
            if engine == "lightgbm" and runtime.is_dir():
                inherited = env.get("DYLD_LIBRARY_PATH", "")
                env["DYLD_LIBRARY_PATH"] = f"{runtime}:{inherited}" if inherited else str(runtime)
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--engine", engine,
                       "--output-dir", str(output), "--data-dir", str(args.data_dir),
                       "--neural-epochs", str(args.neural_epochs), "--patience", str(args.patience),
                       "--neural-width", str(args.neural_width), "--threads", str(args.threads),
                       "--seed", str(args.seed)]
            if engine == "lightgbm" and args.lightgbm_reference:
                command.extend(("--lightgbm-reference", str(args.lightgbm_reference)))
            subprocess.run(command, env=env, check=True)
        collect_reports(output)
        return
    if not (output / "experiment.json").exists():
        write_inputs(output, data, macro, args)
    if args.engine == "neural":
        from macro_neural_experiment import neural_forecasts
        results = neural_forecasts(args, data, macro.values, output)
    else:
        results = tabular_forecasts(data, macro.values, args)
    save_results(data, results, output, args.engine)
    if args.engine == "lightgbm" and args.lightgbm_reference:
        path = output / "experiment.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["lightgbm_walk_reference"] = str(args.lightgbm_reference)
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
