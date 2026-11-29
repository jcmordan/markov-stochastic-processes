"""Load, refresh and organize the BLS labor force data (via FRED).

Source chain: BLS Current Population Survey -> FRED -> data/fred_snapshot.csv.
See docs/data.md for the full explanation.

Main ideas:
- A *flow* is the number of people (thousands) who were in state i last month and are in
  state j this month. Nine flow series fill a 3 x 3 table.
- A *stock* is the number of people in a state in one month.
- Months with empty values are skipped, never filled with guesses.
"""
from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from markov_labor import STATES

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
SNAPSHOT_PATH: Path = PROJECT_ROOT / "data" / "fred_snapshot.csv"
SNAPSHOT_START: str = "1990-01-01"  # one month before the first flow month
DATE_COLUMN: str = "date"
FRED_DATE_COLUMN: str = "observation_date"
FRED_CSV_URL: str = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
DOWNLOAD_TIMEOUT_SECONDS: int = 30

# Flow series: (from state, to state) -> FRED series ID. Units: thousands of persons.
FLOW_SERIES: dict[tuple[str, str], str] = {
    ("E", "E"): "LNS17000000",
    ("U", "E"): "LNS17100000",
    ("N", "E"): "LNS17200000",
    ("E", "U"): "LNS17400000",
    ("U", "U"): "LNS17500000",
    ("N", "U"): "LNS17600000",
    ("E", "N"): "LNS17800000",
    ("U", "N"): "LNS17900000",
    ("N", "N"): "LNS18000000",
}
# Stock series: state -> FRED series ID. Units: thousands of persons.
STOCK_SERIES: dict[str, str] = {
    "E": "CE16OV",  # Employment Level (BLS LNS12000000)
    "U": "UNEMPLOY",  # Unemployment Level (BLS LNS13000000)
    "N": "LNS15000000",  # Not in Labor Force
}
UNEMPLOYMENT_RATE_SERIES: str = "UNRATE"  # percent
MEAN_WEEKS_UNEMPLOYED_SERIES: str = "UEMPMEAN"  # weeks

ALL_SERIES: tuple[str, ...] = (
    *FLOW_SERIES.values(),
    *STOCK_SERIES.values(),
    UNEMPLOYMENT_RATE_SERIES,
    MEAN_WEEKS_UNEMPLOYED_SERIES,
)


@dataclass(frozen=True)
class Period:
    """A named range of flow months (both ends included). `end=None` means latest data."""

    key: str
    label: str
    start: pd.Timestamp
    end: pd.Timestamp | None


# A flow month t measures the move from month t-1 to month t.
PERIODS: dict[str, Period] = {
    "normal": Period("normal", "Normal years (1990-2019)",
                     pd.Timestamp("1990-02-01"), pd.Timestamp("2019-12-01")),
    "covid": Period("covid", "COVID shock (2020-2021)",
                    pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-01")),
    "recovery": Period("recovery", "Recovery (2022-latest)",
                       pd.Timestamp("2022-01-01"), None),
}


@dataclass(frozen=True)
class FlowSummary:
    """Summed 3 x 3 flow counts for one period, plus how many months were used or skipped."""

    period: Period
    counts: np.ndarray  # shape (3, 3), rows = from state, columns = to state
    months_used: int
    months_skipped: int
    first_month: pd.Timestamp
    last_month: pd.Timestamp


# ---------------------------------------------------------------------------
# Snapshot: load, validate, download, refresh
# ---------------------------------------------------------------------------

def validate_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Check that the table has every series, monthly dates and no negative values.

    Returns the same table. Raises ValueError with a clear message if a check fails.
    """
    missing = [sid for sid in ALL_SERIES if sid not in df.columns]
    if missing:
        raise ValueError(f"Snapshot is missing these series: {', '.join(missing)}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Snapshot index must be dates.")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("Snapshot dates must be sorted and unique.")
    if (df[list(ALL_SERIES)] < 0).any().any():
        raise ValueError("Snapshot has negative values; people counts cannot be negative.")
    return df


def load_snapshot(path: Path = SNAPSHOT_PATH) -> pd.DataFrame:
    """Load the saved FRED snapshot (one row per month, one column per series)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"FRED snapshot not found at {path}. Run refresh_snapshot().")
    df = pd.read_csv(path, parse_dates=[DATE_COLUMN], index_col=DATE_COLUMN)
    return validate_snapshot(df)[list(ALL_SERIES)].astype(float)


def _fetch_from_fred(series_id: str) -> str:
    """Download one FRED series as CSV text (needs internet, no API key)."""
    url = FRED_CSV_URL.format(series_id=series_id)
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        return response.read().decode("utf-8")


def _parse_fred_csv(text: str, series_id: str) -> pd.Series:
    """Turn FRED CSV text into a float series indexed by month. '.' or '' means missing."""
    df = pd.read_csv(io.StringIO(text), parse_dates=[FRED_DATE_COLUMN], na_values=["."])
    if series_id not in df.columns:
        raise ValueError(f"FRED answer for {series_id} has no column with that name.")
    return df.set_index(FRED_DATE_COLUMN)[series_id].astype(float)


def download_from_fred(
    series_ids: tuple[str, ...] = ALL_SERIES,
    fetch_csv: Callable[[str], str] = _fetch_from_fred,
) -> pd.DataFrame:
    """Download every series from FRED and join them in one monthly table.

    `fetch_csv` can be replaced in tests so no internet is needed.
    Raises RuntimeError if any series cannot be downloaded or read.
    """
    columns = []
    for series_id in series_ids:
        try:
            columns.append(_parse_fred_csv(fetch_csv(series_id), series_id))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Could not download {series_id} from FRED: {exc}") from exc
    table = pd.concat(columns, axis=1).loc[SNAPSHOT_START:]
    table.index.name = DATE_COLUMN
    return validate_snapshot(table)


def refresh_snapshot(
    path: Path = SNAPSHOT_PATH,
    fetch_csv: Callable[[str], str] = _fetch_from_fred,
) -> pd.DataFrame:
    """Download fresh data and replace the snapshot. The old file stays if anything fails."""
    table = download_from_fred(fetch_csv=fetch_csv)
    path = Path(path)
    tmp_path = path.with_suffix(".tmp")
    table.to_csv(tmp_path, date_format="%Y-%m-%d")
    tmp_path.replace(path)
    return table


# ---------------------------------------------------------------------------
# Flows
# ---------------------------------------------------------------------------

def monthly_flows(df: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Return the months with complete flows and one 3 x 3 count matrix per month.

    Output shape: (number of months, 3, 3). Rows = from state, columns = to state,
    in the order of STATES. Months with any empty flow are skipped.
    """
    flow_ids = [FLOW_SERIES[(a, b)] for a in STATES for b in STATES]
    complete = df[flow_ids].dropna()
    size = len(STATES)
    matrices = complete.to_numpy(float).reshape(len(complete), size, size)
    return pd.DatetimeIndex(complete.index), matrices


def _period_mask(months: pd.DatetimeIndex, period: Period) -> np.ndarray:
    after_start = months >= period.start
    before_end = np.ones(len(months), bool) if period.end is None else months <= period.end
    return after_start & before_end


def period_flow_counts(df: pd.DataFrame, period: Period) -> FlowSummary:
    """Add up the monthly flow counts inside a period (empty months are skipped)."""
    months, flows = monthly_flows(df)
    inside = _period_mask(months, period)
    if not inside.any():
        raise ValueError(f"No flow data inside period '{period.label}'.")
    all_months = pd.DatetimeIndex(df.index)
    total_months = int(_period_mask(all_months, period).sum())
    used = months[inside]
    return FlowSummary(
        period=period,
        counts=flows[inside].sum(axis=0),
        months_used=int(inside.sum()),
        months_skipped=total_months - int(inside.sum()),
        first_month=used[0],
        last_month=used[-1],
    )


def period_slice(df: pd.DataFrame, period: Period) -> pd.DataFrame:
    """Return a copy of the rows that fall inside a period."""
    mask = _period_mask(pd.DatetimeIndex(df.index), period)
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# Stocks
# ---------------------------------------------------------------------------

def stock_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Share of people in E, U and N each month (each row adds up to 1).

    Months with any empty stock value are skipped.
    """
    levels = df[list(STOCK_SERIES.values())].dropna()
    levels.columns = list(STATES)
    return levels.div(levels.sum(axis=1), axis=0)


def stock_distribution_at(df: pd.DataFrame, month: pd.Timestamp) -> np.ndarray:
    """Real distribution [share E, share U, share N] in one month, as a row vector."""
    shares = stock_distribution(df)
    month = pd.Timestamp(month)
    if month not in shares.index:
        raise KeyError(f"No stock data for {month:%Y-%m}.")
    return shares.loc[month].to_numpy(float)


def flow_stock_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Relative gap between flows leaving each state and last month's stock in that state.

    gap = (sum of flows out of i in month t) / (stock of i in month t-1) - 1.
    Flows only cover people matched in both months, so the gap is not zero (see docs/data.md).
    """
    months, flows = monthly_flows(df)
    out_of_state = pd.DataFrame(flows.sum(axis=2), index=months, columns=list(STATES))
    stocks = df[list(STOCK_SERIES.values())].copy()
    stocks.columns = list(STATES)
    previous = stocks.shift(1).reindex(months)
    return (out_of_state / previous - 1.0).dropna()
