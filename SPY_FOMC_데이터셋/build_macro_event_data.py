"""Align U.S. economic releases and Treasury yields to the existing SPY trading panel."""

import argparse
import csv
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode

import numpy as np

from macro_data import download_archive, read_vintages, source_url
from market_data import (
    DATE_COLUMN, EVENT_COLUMN, EVENT_FEATURES, MARKET_COLUMNS, SPY_FEATURES, numeric_columns, read_rows,
)


ROOT = Path(__file__).resolve().parent
MARKET_FEATURES = SPY_FEATURES + MARKET_COLUMNS
TREASURY_DIR = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates"
G17 = "https://www.federalreserve.gov/releases/g17/default.htm"
TREASURY_SOURCE_FIELDS = ("date", "yield_3m_pct", "yield_2y_pct", "yield_10y_pct")
TREASURY_FEATURES = (
    "treasury_observation_date", "treasury_age_calendar_days",
    "treasury_3m_pct", "treasury_2y_pct", "treasury_10y_pct",
    "treasury_10y_minus_2y_bp", "treasury_10y_minus_3m_bp",
    "treasury_2y_change_bp", "treasury_10y_change_bp",
)
RELEASE_SOURCES = {
    "cpi": "https://www.bls.gov/bls/news-release/cpi.htm",
    "ppi": "https://www.bls.gov/bls/news-release/ppi.htm",
    "pce": "https://www.bea.gov/news/schedule/full",
    "employment": "https://www.bls.gov/bls/news-release/empsit.htm",
    "industrial_production": G17,
    "retail_sales": "https://www.census.gov/retail/release_schedule.html",
}


@dataclass(frozen=True)
class Indicator:
    group: str
    series: str
    column: str
    transform: str
    months: int
    unit: str


INDICATORS = (
    Indicator("cpi", "CPIAUCSL", "headline_cpi_mom_pct", "growth", 1, "percent"),
    Indicator("cpi", "CPILFESL", "core_cpi_mom_pct", "growth", 1, "percent"),
    Indicator("cpi", "CPIAUCNS", "headline_cpi_yoy_pct", "growth", 12, "percent"),
    Indicator("ppi", "PPIFIS", "ppi_final_demand_mom_pct", "growth", 1, "percent"),
    Indicator("pce", "PCEPILFE", "core_pce_mom_pct", "growth", 1, "percent"),
    Indicator("employment", "PAYEMS", "nonfarm_payroll_change_thousands", "difference", 1, "thousand persons"),
    Indicator("employment", "UNRATE", "unemployment_rate_pct", "level", 0, "percent"),
    Indicator("industrial_production", "INDPRO", "industrial_production_mom_pct", "growth", 1, "percent"),
    Indicator("retail_sales", "RSAFS", "retail_sales_mom_pct", "growth", 1, "percent"),
)


def write_csv(path: Path, fields, rows) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8-sig", newline="",
                            delete=False) as pending:
        writer = csv.DictWriter(pending, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(pending.name).replace(path)


def download_text(url: str) -> str:
    return subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "45", url]).decode("utf-8-sig")


def treasury_url(year: int) -> str:
    query = urlencode({"type": "daily_treasury_yield_curve", "field_tdr_date_value": year, "_format": "csv"})
    return f"{TREASURY_DIR}/daily-treasury-rates.csv/{year}/all?{query}"


def download_treasury_year(year: int) -> list[dict]:
    text = download_text(treasury_url(year))
    rows = []
    for row in csv.DictReader(StringIO(text)):
        day = datetime.strptime(row["Date"], "%m/%d/%Y").date()
        if day.year != year:
            raise ValueError(f"Treasury source sent an observation outside {year}.")
        values = (day.isoformat(), row["3 Mo"], row["2 Yr"], row["10 Yr"])
        rows.append(dict(zip(TREASURY_SOURCE_FIELDS, values, strict=True)))
    if not rows:
        raise ValueError(f"No Treasury rows for {year}.")
    return rows


def treasury_inputs(raw_dir: Path, dates: np.ndarray) -> list[dict]:
    raw_path = raw_dir / "treasury_cmt_observations.csv"
    if not raw_path.is_file():
        first = date.fromisoformat(str(dates[0])) - timedelta(days=31)
        last = date.fromisoformat(str(dates[-1]))
        with ThreadPoolExecutor(max_workers=4) as pool:
            tables = list(pool.map(download_treasury_year, range(first.year, last.year + 1)))
        collected = [r for table in tables for r in table
                     if first.isoformat() <= r["date"] <= last.isoformat()]
        collected.sort(key=lambda r: r["date"])
        write_csv(raw_path, TREASURY_SOURCE_FIELDS, collected)
        print(f"Downloaded {len(collected)} Treasury observations", flush=True)
    bond_dates, rows = read_rows(raw_path, "date")
    values = numeric_columns(rows, TREASURY_SOURCE_FIELDS[1:])
    if not np.isfinite(values).all():
        raise ValueError("The three Treasury maturities must have a common observed value.")
    # Treasury quotes from prior dates only. Changes compare consecutive source observations.
    indices = np.searchsorted(bond_dates, dates, side="left") - 1
    if (indices < 1).any() or np.any((dates - bond_dates[indices]).astype(int) > 7):
        raise ValueError("The Treasury source cache does not cover the SPY date range.")
    result = []
    for day, i in zip(dates, indices, strict=True):
        short, medium, long = values[i]
        difference = 100 * (values[i] - values[i - 1])
        result.append(dict(zip(TREASURY_FEATURES, (
            str(bond_dates[i]), int((day - bond_dates[i]).astype(int)),
            short, medium, long, round(100 * (long - medium), 8), round(100 * (long - short), 8),
            round(difference[1], 8), round(difference[2], 8),
        ), strict=True)))
    return result


def g17_dates(raw_dir: Path) -> set[str]:
    raw_path = raw_dir / "g17_release_dates.csv"
    if not raw_path.is_file():
        page = download_text(G17)
        days = sorted(set(re.findall(r'href="((?:19|20)\d{6})(?:/default\.htm|/?)"', page, re.I)))
        if not days:
            raise ValueError("No monthly G.17 links were found in the source release archive.")
        write_csv(raw_path, ("date",), (
            {"date": datetime.strptime(day, "%Y%m%d").date().isoformat()} for day in days
        ))
    dates, _ = read_rows(raw_path, "date")
    return set(dates.astype(str))


def first_releases(
    indicator: Indicator, directory: Path, start: np.datetime64, end: np.datetime64,
    trading_targets: dict[str, str], official_g17_dates: set[str],
) -> list[dict]:
    archive = directory / "macro_alfred" / f"{indicator.series}.zip"
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        download_archive(indicator.series, archive, str(start), str(end + 1))
    vintages, months, values = read_vintages(archive, indicator.series)
    month_indices = {month: i for i, month in enumerate(months)}
    releases = []
    for i, month in enumerate(months):
        published = np.flatnonzero(np.isfinite(values[i]))
        if not len(published):
            continue
        j = published[0]
        day = vintages[j]
        if day < start or day > end:
            continue
        if month >= day.astype("datetime64[M]"):
            raise ValueError(f"Unexpected early observation for {indicator.series}/{month}.")
        amount = float(values[i, j])
        previous = month_indices.get(month - indicator.months)
        prior = None if previous is None or indicator.transform == "level" else float(values[previous, j])
        if indicator.transform == "level":
            value = amount
        elif prior is None or not np.isfinite(prior) or (indicator.transform == "growth" and prior <= 0):
            value = None
        elif indicator.transform == "difference":
            value = amount - prior
        else:
            value = 100 * (amount / prior - 1)
        stamp = str(day)
        releases.append({
            "release_date": stamp, "reference_month": str(month), "release_group": indicator.group,
            "series_id": indicator.series, "feature": indicator.column, "unit": indicator.unit,
            "first_vintage_observation": amount,
            "comparison_observation_in_same_vintage": prior if prior is not None and np.isfinite(prior) else None,
            "first_release_value": value,
            "forecast_date": stamp if stamp in trading_targets else "",
            "target_date": trading_targets.get(stamp, ""),
            "date_check": ("g17_archive_match" if stamp in official_g17_dates else "g17_archive_unmatched")
            if indicator.group == "industrial_production" else "alfred_first_vintage",
        })
    if not releases:
        raise ValueError(f"No in-sample events for {indicator.series}.")
    return releases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    directory = args.data_dir
    raw_dir = directory / "macro_event_sources"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dates, market = read_rows(directory / "spy_daily_complete.csv", DATE_COLUMN)
    shock_dates, shocks = read_rows(directory / "fomc_daily_surprises.csv", "date")
    if not np.array_equal(dates, shock_dates):
        raise ValueError("SPY market and FOMC dates differ.")
    close, event, *_ = numeric_columns(shocks, ("adjusted_close", *EVENT_FEATURES)).T
    if (not np.isfinite(close).all() or (close <= 0).any()
            or not np.array_equal(event, numeric_columns(market, (EVENT_COLUMN,))[:, 0])):
        raise ValueError("Invalid SPY price or FOMC flag.")
    next_dates = [*dates[1:].astype(str), ""]
    targets = dict(zip(dates.astype(str), next_dates, strict=True))
    treasury = treasury_inputs(raw_dir, dates)
    official_dates = g17_dates(raw_dir)
    releases = sorted(
        (row for spec in INDICATORS
         for row in first_releases(spec, directory, dates[0], dates[-1], targets, official_dates)),
        key=lambda r: (r["release_date"], r["reference_month"], r["feature"]),
    )
    write_csv(directory / "macro_release_events.csv", releases[0].keys(), releases)
    event_columns = tuple(f"{name}_release" for name in RELEASE_SOURCES)
    feature_columns = tuple(spec.column for spec in INDICATORS)
    releases_by_day = {}
    for row in releases:
        if not row["forecast_date"]:
            continue
        day = releases_by_day.setdefault(row["forecast_date"], {})
        day[f"{row['release_group']}_release"] = 1
        # If a report released multiple months together, the wide panel keeps the latest month.
        day[row["feature"]] = row["first_release_value"]
    base_fields = ("forecast_date", "target_date", "target_spy_logret_pct", *MARKET_FEATURES, *EVENT_FEATURES)
    fields = (*base_fields, *event_columns, "macro_release_count", *feature_columns, *TREASURY_FEATURES)
    returns = [*(100 * np.diff(np.log(close))), ""]
    rows = []
    for stamp, price_day, shock_day, y, bond in zip(dates, market, shocks, returns, treasury, strict=True):
        forecast = str(stamp)
        macro = releases_by_day.get(forecast, {})
        flags = {key: macro.get(key, 0) for key in event_columns}
        rows.append({
            "forecast_date": forecast, "target_date": targets[forecast], "target_spy_logret_pct": y,
            **{name: price_day[name] for name in MARKET_FEATURES},
            **{name: shock_day[name] for name in EVENT_FEATURES},
            **flags, "macro_release_count": sum(flags.values()),
            **{key: macro.get(key) for key in feature_columns}, **bond,
        })
    write_csv(directory / "spy_macro_event_panel.csv", fields, rows)
    coverage = {
        name: {
            "release_days_in_date_range": len({r["release_date"] for r in releases if r["release_group"] == name}),
            "release_sessions_with_target": sum(bool(row["target_date"]) and row[f"{name}_release"] for row in rows),
            "walk_forward_2020_onward": sum(
                row["target_date"] >= "2020-01-01" and row[f"{name}_release"] for row in rows
            ),
        } for name in RELEASE_SOURCES
    }
    metadata = {
        "date_range": [str(dates[0]), str(dates[-1])], "market_features": MARKET_FEATURES,
        "target": "100 * log(adjusted_close[t+1] / adjusted_close[t])",
        "macro_date_definition": "first ALFRED vintage with a finite observation; date, not intraday timestamp",
        "nontrading_release_rule": "retain in event ledger and leave forecast_date and target_date blank",
        "bond_availability": "latest Treasury quote whose observation date is strictly before forecast_date",
        "bond_history_revision_policy": "downloaded public historical Treasury curve, not vintage archives",
        "bond_source": TREASURY_DIR, "release_sources": RELEASE_SOURCES,
        "series": {
            spec.series: {
                **vars(spec), "archive": source_url(spec.series),
                "sha256": hashlib.sha256((directory / "macro_alfred" / f"{spec.series}.zip").read_bytes()).hexdigest(),
            } for spec in INDICATORS
        },
        "treasury_csv_sha256": hashlib.sha256((raw_dir / "treasury_cmt_observations.csv").read_bytes()).hexdigest(),
        "coverage": coverage,
    }
    (directory / "macro_event_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} SPY dates and {len(releases)} first-release observations", flush=True)
    for name, counts in coverage.items():
        print(name, counts, flush=True)


if __name__ == "__main__":
    main()
