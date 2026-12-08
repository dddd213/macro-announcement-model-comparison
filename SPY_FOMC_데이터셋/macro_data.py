"""Download frozen ALFRED vintage archives and align macro values to SPY forecast dates."""

import csv
from dataclasses import dataclass
from datetime import date
from io import BytesIO, StringIO
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from zipfile import ZipFile, is_zipfile

import numpy as np


# None keeps the level. A month lag computes a percent change within the same vintage.
SERIES = {
    "UNRATE": ("unemployment_pct", None),
    "PAYEMS": ("payroll_mom_pct", 1),
    "CPIAUCNS": ("cpi_yoy_pct", 12),
    "INDPRO": ("industrial_production_yoy_pct", 12),
}
MACRO_NAMES = tuple(name for name, _ in SERIES.values())
ALFRED = "https://alfred.stlouisfed.org/series/downloaddata"


@dataclass(frozen=True)
class MacroInputs:
    values: np.ndarray
    vintage_dates: np.ndarray
    observation_months: np.ndarray


def source_url(series: str) -> str:
    return f"{ALFRED}?{urlencode({'seid': series})}"


def download_archive(series: str, destination: Path, first_day: str, last_day: str) -> None:
    first_month = np.datetime64(first_day, "M")
    url = source_url(series)
    curl = ["curl", "--fail", "--silent", "--show-error", "--location",
            "--retry", "2", "--max-time", "45"]
    html = subprocess.check_output([*curl, url]).decode()
    picker = re.search(r'<select id="form_selected_vintage_dates".*?</select>', html, re.S)
    if picker is None:
        raise ValueError(f"ALFRED did not list vintage dates for {series}.")
    vintage_start = f"{first_month - 4}-01"
    dates = [
        value for value in re.findall(r'<option value="(\d{4}-\d{2}-\d{2})"', picker[0])
        if vintage_start <= value < last_day
    ]
    if not dates or dates[0] >= first_day:
        raise ValueError(f"ALFRED vintage coverage is too short for {series}.")
    fields = [
        ("form[units]", "lin"),
        ("form[obs_start_date]", f"{first_month - 18}-01"),
        ("form[obs_end_date]", last_day),
        ("form[file_type]", "2"),
        ("form[file_format]", "csv"),
        ("form[download_data]", ""),
        *(("form[selected_vintage_dates][]", value) for value in dates),
    ]
    body = subprocess.check_output([*curl, "--data", urlencode(fields), url])
    if not is_zipfile(BytesIO(body)):
        raise ValueError(f"ALFRED returned no valid CSV archive for {series}.")
    with NamedTemporaryFile(dir=destination.parent, delete=False) as pending:
        pending.write(body)
    Path(pending.name).replace(destination)
    print(f"Downloaded {series}: {len(dates)} vintages from {dates[0]} to {dates[-1]}", flush=True)


def read_vintages(archive: Path, series: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with ZipFile(archive) as source:
        tables = sorted(name for name in source.namelist() if name.endswith(".csv"))
        if len(tables) != 1:
            raise ValueError(f"Expected one ALFRED CSV in {archive.name}.")
        reader = csv.reader(StringIO(source.read(tables[0]).decode("utf-8-sig")))
        first, *headings = next(reader)
        if first != "observation_date" or not headings:
            raise ValueError(f"Missing ALFRED dates in {archive.name}.")
        vintages = []
        for heading in headings:
            match = re.fullmatch(rf"{series}_(\d{{4}})(\d{{2}})(\d{{2}})", heading)
            if match is None:
                raise ValueError(f"Unexpected ALFRED vintage column {heading}.")
            vintages.append(date(*(int(part) for part in match.groups())).isoformat())
        rows = list(reader)
    release_dates = np.asarray(vintages, dtype="datetime64[D]")
    months = np.array([row[0] for row in rows], dtype="datetime64[M]")
    values = np.array([[np.nan if x.strip() in ("", ".") else float(x) for x in row[1:]]
                       for row in rows])
    if (values.shape != (len(months), len(release_dates)) or np.isinf(values).any()
            or np.any(np.diff(release_dates).astype(int) <= 0) or np.any(np.diff(months).astype(int) <= 0)):
        raise ValueError(f"Invalid vintage data in {archive.name}.")
    return release_dates, months, values


def align_series(
    archive: Path, series: str, lag: int | None, forecast_dates: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vintages, months, history = read_vintages(archive, series)
    # The archive labels days, so only dates strictly before the forecast day are used.
    selected = np.searchsorted(vintages, forecast_dates, side="left") - 1
    if np.any(selected < 0):
        raise ValueError(f"{series} is missing a vintage before the first forecast.")
    rows_by_month = {month: row for row, month in enumerate(months)}
    values = np.full(len(vintages), np.nan)
    observations = np.full(len(vintages), np.datetime64("NaT", "M"))
    for vintage in np.unique(selected):
        snapshot = history[:, vintage]
        available = np.flatnonzero(np.isfinite(snapshot) & (months <= vintages[vintage]))
        for row in available[::-1]:
            if lag is None:
                feature = snapshot[row]
            else:
                earlier = rows_by_month.get(months[row] - lag)
                if earlier is None or not 0 < snapshot[earlier] or not 0 < snapshot[row]:
                    continue
                feature = 100 * (snapshot[row] / snapshot[earlier] - 1)
            values[vintage] = feature
            observations[vintage] = months[row]
            break
    if not np.isfinite(values[selected]).all():
        raise ValueError(f"{series} has no usable observation in one or more assigned vintages.")
    return values[selected], vintages[selected], observations[selected]


def macro_inputs(directory: Path, forecast_dates: np.ndarray, download: bool) -> MacroInputs:
    aligned = []
    for series, (_, lag) in SERIES.items():
        archive = directory / f"{series}.zip"
        if not archive.is_file():
            if not download:
                raise FileNotFoundError(f"{archive} is missing. Run again with --download.")
            directory.mkdir(parents=True, exist_ok=True)
            download_archive(series, archive, str(forecast_dates[0]), str(forecast_dates[-1]))
        aligned.append(align_series(archive, series, lag, forecast_dates))
    return MacroInputs(*(np.column_stack(columns) for columns in zip(*aligned, strict=True)))
