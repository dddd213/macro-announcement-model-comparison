"""Screen all 256 announcement subsets with the final 20-day attention model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np

from build_macro_event_data import MARKET_FEATURES, write_csv
from macro_release_panel import read_release_panel, release_matrix
from run_model_comparison import (
    ATTENTION, LOOKBACK, ROOT, SEEDS, TRAIN_END, VALIDATION_END, feature_windows,
    fit_attention, fit_trees, linear_prediction, summarize,
)


FULL_MASK = 255
SCREEN_SEED = SEEDS[0]
PRIOR_FEATURES = (
    "ppi_final_demand_mom_pct", "core_pce_mom_pct", "unemployment_rate_pct", "retail_sales_mom_pct",
)
CURRENT = None


def read_inputs(data_dir):
    data, market, blocks = read_release_panel(data_dir, LOOKBACK, TRAIN_END, VALIDATION_END)
    if len(blocks) != 8:
        raise ValueError(f"Expected eight event groups, found {len(blocks)}.")
    windows, names, _ = feature_windows(data, market, blocks)
    release = np.logical_or.reduce([block.event[data.anchors] for block in blocks])
    return SimpleNamespace(
        data=data, names=names, blocks=blocks, window=windows["all_releases"],
        target=data.returns[data.anchors], release=release,
        train=data.splits["train"], validation=data.splits["validation"], test=data.splits["test"],
    )


def start_worker(data_dir):
    global CURRENT
    CURRENT = read_inputs(data_dir)


def masked_window(inputs, mask):
    _, fields = release_matrix(inputs.blocks, mask, keep_dimensions=False)
    included = set((*MARKET_FEATURES, *fields))
    result = inputs.window.copy()
    result[:, :, [i for i, name in enumerate(inputs.names) if name not in included]] = 0
    return result


def valid_cache(path, mask, seeds, evaluation_size, epochs):
    try:
        with np.load(path) as saved:
            forecasts = saved["forecasts"]
            best_epochs = saved["best_epochs"]
            return (saved["mask"].item() == mask and np.array_equal(saved["seeds"], seeds)
                    and forecasts.shape == (len(seeds), evaluation_size) and np.isfinite(forecasts).all()
                    and best_epochs.shape == (len(seeds),) and np.issubdtype(best_epochs.dtype, np.integer)
                    and ((best_epochs >= 1) & (best_epochs <= epochs)).all())
    except (OSError, ValueError, TypeError, EOFError, KeyError, BadZipFile):
        return False


def fit_mask(job):
    stage, mask, output, epochs, threads = job
    destination = output / "cache" / f"{stage}-{mask:03d}.npz"
    inputs = CURRENT
    release_validation = inputs.validation[inputs.release[inputs.validation]]
    evaluation = (inputs.validation if stage == "screen" else
                  np.concatenate((inputs.validation, inputs.test)))
    seeds = (SCREEN_SEED,) if stage == "screen" else SEEDS
    if destination.is_file() and valid_cache(destination, mask, seeds, len(evaluation), epochs):
        return mask, True

    settings = SimpleNamespace(epochs=epochs, patience=epochs if stage == "screen" else 4, threads=threads)
    name = str(mask)
    predictions, fits = fit_attention(
        {name: masked_window(inputs, mask)}, inputs.target, inputs.train, release_validation,
        evaluation, settings, seeds=seeds, verbose=False,
    )
    values = np.stack([predictions[name][seed] for seed in seeds])
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite predictions for mask {mask}.")
    pending = NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False)
    temporary_path = Path(pending.name)
    try:
        with pending:
            np.savez(pending, mask=mask, seeds=seeds, forecasts=values,
                     best_epochs=[record["best_epoch"] for record in fits["fits"]])
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return mask, False


def run_stage(pool, stage, masks, output, epochs, threads):
    from concurrent.futures import as_completed

    started = time.monotonic()
    jobs = [pool.submit(fit_mask, (stage, mask, output, epochs, threads)) for mask in masks]
    for i, job in enumerate(as_completed(jobs), 1):
        mask, reused = job.result()
        if len(jobs) <= 10 or i % 8 == 0 or i == len(jobs):
            print(f"{stage} {i}/{len(jobs)} mask={mask} cached={reused} "
                  f"elapsed={time.monotonic() - started:.0f}s", flush=True)


def read_fit(output, stage, mask):
    with np.load(output / "cache" / f"{stage}-{mask:03d}.npz") as result:
        if result["mask"].item() != mask:
            raise ValueError("Cached subset key does not match its filename.")
        return result["forecasts"], result["best_epochs"].tolist()


def names_for_mask(inputs, mask):
    return " | ".join(block.name for i, block in enumerate(inputs.blocks) if mask & (1 << i))


def validation_table(inputs, output, stage, masks):
    selected = inputs.release[inputs.validation]
    y = inputs.target[inputs.validation][selected]
    rows = []
    for mask in masks:
        forecasts, epochs = read_fit(output, stage, mask)
        validation = forecasts[:, :len(selected)][:, selected]
        rows.append({"mask": mask, "n_groups": mask.bit_count(), "included": names_for_mask(inputs, mask),
                     "best_epochs": " | ".join(map(str, epochs)),
                     **summarize(y, validation, inputs.target[inputs.train].mean())})
    rows.sort(key=lambda row: (row["rmse_pct"], row["n_groups"], row["mask"]))
    return rows


def save_table(path, rows):
    write_csv(path, tuple(rows[0]), rows)


def paired_rows(forecasts, actual, masks, winner):
    rng = np.random.default_rng(2026)
    n = len(actual)
    starts = rng.integers(n, size=(20000, (n + 3) // 4))
    indices = ((starts[..., None] + np.arange(4)) % n).reshape(len(starts), -1)[:, :n]

    def rmse_stats(values):
        square = (values - actual) ** 2
        return np.sqrt(square.mean(axis=1)).mean(), np.sqrt(square[:, indices].mean(axis=2)).mean(axis=0)

    stats = {key: rmse_stats(values) for key, values in forecasts.items()}

    def row(a, b, family, count):
        lhs, left = stats[a]
        rhs, right = stats[b]
        tail = 0.025 / count
        low, high = np.quantile(left - right, [tail, 1 - tail])
        return {"comparison": family, "first_model": a[0], "first_mask": a[1], "second_model": b[0],
                "second_mask": b[1], "n": n, "delta_rmse_pct": float(lhs - rhs),
                "ci95_low_pct": float(low), "ci95_high_pct": float(high), "comparisons_adjusted": count}

    return [row(("attention", mask), ("attention", 0), "attention_vs_market", 1) for mask in masks if mask] + [
        row((first, winner), (second, winner), "same_mask_model_comparison", 3)
        for first, second in (("attention", "lightgbm"), ("attention", "ols"), ("lightgbm", "ols"))
    ]


def test_candidates(inputs, output, masks, winner):
    matrices = {}
    for mask in masks:
        matrix = masked_window(inputs, mask).reshape(len(inputs.target), -1)
        matrices[str(mask)] = matrix[:, np.ptp(matrix[inputs.train], axis=0) > 0]
    trees = fit_trees(matrices, inputs.target, len(inputs.train), inputs.test)
    actual = inputs.target[inputs.test]
    release = inputs.release[inputs.test]
    columns, records, scores = {}, [], []
    for mask in masks:
        attended, _ = read_fit(output, "refine", mask)
        design = np.column_stack((np.ones(len(inputs.target)), matrices[str(mask)]))
        linear = linear_prediction(design, inputs.target, inputs.release, len(inputs.train), inputs.test, "ols")
        by_model = {"attention": (SEEDS, attended[:, -len(actual):]),
                    "ols": ((None,), linear[None]), "lightgbm": ((None,), trees[str(mask)][None][None])}
        for model, (seeds, forecasts) in by_model.items():
            columns[model, mask] = forecasts[:, release]
            for label, selected in (("release", release), ("all", np.ones(len(release), dtype=bool))):
                scores.append({"model": model, "mask": mask, "included": names_for_mask(inputs, mask), "subset": label,
                               **summarize(actual[selected], forecasts[:, selected], inputs.target[inputs.train].mean())})
            for seed, prediction in zip(seeds, forecasts, strict=True):
                for i, value in enumerate(prediction):
                    anchor = inputs.data.anchors[inputs.test[i]]
                    records.append({"model": model, "mask": mask, "seed": seed,
                                    "forecast_date": str(inputs.data.dates[anchor]),
                                    "target_date": str(inputs.data.dates[anchor + 1]), "is_release": int(release[i]),
                                    "actual_log_return_pct": float(actual[i]), "prediction_pct": float(value)})
    save_table(output / "test_comparison.csv", scores)
    save_table(output / "test_predictions.csv", records)
    save_table(output / "test_paired_rmse.csv", paired_rows(columns, actual[release], masks, winner))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--screen-epochs", type=int, default=3)
    parser.add_argument("--refine-epochs", type=int, default=15)
    parser.add_argument("--shortlist", type=int, default=6)
    args = parser.parse_args()
    if min(args.workers, args.threads, args.screen_epochs, args.refine_epochs, args.shortlist) < 1:
        parser.error("Worker, thread, epoch and shortlist counts must all be positive.")
    if args.shortlist >= FULL_MASK:
        parser.error("Shortlist must be smaller than the full set of masks.")
    for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = str(args.threads)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "cache").mkdir(exist_ok=True)
    data_dir = args.data_dir.resolve()
    inputs = read_inputs(data_dir)
    prior = sum(1 << i for i, block in enumerate(inputs.blocks) if block.name in PRIOR_FEATURES)
    config = {
        "source_sha256": {filename: hashlib.sha256((data_dir / filename).read_bytes()).hexdigest() for filename in
                          ("spy_macro_event_panel.csv", "spy_daily_complete.csv", "fomc_daily_surprises.csv")},
        "bit_order": [b.name for b in inputs.blocks], "combinations": FULL_MASK + 1, "lookback": LOOKBACK,
        "architecture": dict(ATTENTION, channels=len(inputs.names)), "training_end": TRAIN_END,
        "validation_end": VALIDATION_END, "validation_release_n": int(inputs.release[inputs.validation].sum()),
        "test_release_n": int(inputs.release[inputs.test].sum()), "screen_seed": SCREEN_SEED,
        "screen_epochs": args.screen_epochs, "refine_seeds": list(SEEDS), "refine_epochs": args.refine_epochs,
        "shortlist": args.shortlist, "threads_per_worker": args.threads, "prior_mask": prior,
        "selection": "validation release RMSE; ties prefer fewer groups, then smaller mask",
        "test_dates_previously_examined": True,
    }
    marker = output / "configuration.json"
    if marker.is_file() and json.loads(marker.read_text()) != config:
        raise ValueError("Run settings or input data differ from the existing output directory.")
    if not marker.exists() and any((output / "cache").iterdir()):
        raise ValueError("Cached fits do not have matching run settings.")
    marker.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Searching {FULL_MASK + 1} attention subsets in {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=start_worker, initargs=(data_dir,)) as pool:
        run_stage(pool, "screen", range(FULL_MASK + 1), output, args.screen_epochs, args.threads)
        screen = validation_table(inputs, output, "screen", range(FULL_MASK + 1))
        save_table(output / "validation_combinations.csv", screen)
        top = [row["mask"] for row in screen if row["mask"] not in (0, FULL_MASK)][:args.shortlist]
        candidates = list(dict.fromkeys((0, FULL_MASK, prior, *top)))
        run_stage(pool, "refine", candidates, output, args.refine_epochs, args.threads)

    refined = validation_table(inputs, output, "refine", candidates)
    save_table(output / "validation_finalists.csv", refined)
    winner = next(row["mask"] for row in refined if row["mask"] not in (0, FULL_MASK))
    masks = list(dict.fromkeys((0, FULL_MASK, prior, winner)))
    config.update(refined_masks=candidates, best_screen_mask=screen[0]["mask"], best_refined_mask=refined[0]["mask"],
                  selected_subset_mask=winner, test_masks=masks)
    print(f"Validation finalized. Testing frozen masks {masks} on the same dates", flush=True)
    test_candidates(inputs, output, masks, winner)
    (output / "experiment.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {output / 'experiment.json'}", flush=True)


if __name__ == "__main__":
    main()
