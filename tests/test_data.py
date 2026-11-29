"""Tests for markov_labor.data: snapshot loading, flow matrices, periods, refresh."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from markov_labor import PROB_TOL, STATES
from markov_labor import data

# Known facts about the saved snapshot (see docs/data.md).
SNAPSHOT_FIRST_MONTH = pd.Timestamp("1990-01-01")
SNAPSHOT_LAST_MONTH = pd.Timestamp("2026-10-01")
MISSING_FLOW_MONTHS = {
    pd.Timestamp("1990-01-01"),
    pd.Timestamp("2025-10-01"),
    pd.Timestamp("2025-11-01"),
}
NORMAL_MONTHS = 11 + 29 * 12  # Feb 1990 .. Dec 2019
COVID_MONTHS = 24  # Jan 2020 .. Dec 2021


@pytest.fixture(scope="module")
def snapshot() -> pd.DataFrame:
    return data.load_snapshot()


# ---------- series catalog ----------

def test_flow_series_cover_every_pair_of_states_once():
    pairs = set(data.FLOW_SERIES)
    assert pairs == {(a, b) for a in STATES for b in STATES}
    assert len(set(data.FLOW_SERIES.values())) == len(STATES) ** 2


def test_all_series_has_flows_stocks_and_extras_without_duplicates():
    assert len(data.ALL_SERIES) == 14
    assert len(set(data.ALL_SERIES)) == 14


# ---------- snapshot ----------

def test_snapshot_has_all_series_and_monthly_dates(snapshot):
    assert list(snapshot.columns) == list(data.ALL_SERIES)
    assert snapshot.index[0] == SNAPSHOT_FIRST_MONTH
    assert snapshot.index[-1] == SNAPSHOT_LAST_MONTH
    assert snapshot.index.is_monotonic_increasing
    assert (snapshot.index.day == 1).all()


def test_load_snapshot_rejects_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="snapshot"):
        data.load_snapshot(tmp_path / "nope.csv")


def test_validate_snapshot_rejects_missing_column(snapshot):
    broken = snapshot.drop(columns=["LNS17400000"])
    with pytest.raises(ValueError, match="LNS17400000"):
        data.validate_snapshot(broken)


def test_validate_snapshot_rejects_negative_values(snapshot):
    broken = snapshot.copy()
    broken.iloc[5, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        data.validate_snapshot(broken)


# ---------- flows ----------

def test_monthly_flows_skip_empty_months(snapshot):
    months, flows = data.monthly_flows(snapshot)
    assert flows.shape == (len(months), 3, 3)
    assert MISSING_FLOW_MONTHS.isdisjoint(set(months))
    assert len(months) == len(snapshot) - len(MISSING_FLOW_MONTHS)
    assert np.all(flows >= 0)


def test_monthly_flows_put_each_series_in_the_right_cell(snapshot):
    months, flows = data.monthly_flows(snapshot)
    first = months[0]
    e_to_u = snapshot.loc[first, data.FLOW_SERIES[("E", "U")]]
    assert flows[0, STATES.index("E"), STATES.index("U")] == e_to_u


def test_period_counts_normal_years(snapshot):
    summary = data.period_flow_counts(snapshot, data.PERIODS["normal"])
    assert summary.months_used == NORMAL_MONTHS
    assert summary.months_skipped == 0
    assert summary.counts.shape == (3, 3)


def test_period_counts_equal_sum_of_monthly_matrices(snapshot):
    period = data.PERIODS["covid"]
    summary = data.period_flow_counts(snapshot, period)
    months, flows = data.monthly_flows(snapshot)
    inside = (months >= period.start) & (months <= period.end)
    np.testing.assert_allclose(summary.counts, flows[inside].sum(axis=0))
    assert summary.months_used == COVID_MONTHS


def test_period_counts_recovery_reports_skipped_months(snapshot):
    summary = data.period_flow_counts(snapshot, data.PERIODS["recovery"])
    assert summary.months_skipped == 2  # Oct and Nov 2025
    assert summary.last_month == SNAPSHOT_LAST_MONTH


def test_periods_do_not_overlap_and_are_in_order():
    ordered = [data.PERIODS[k] for k in ("normal", "covid", "recovery")]
    for before, after in zip(ordered, ordered[1:]):
        assert before.end < after.start


# ---------- stocks ----------

def test_stock_distribution_rows_are_probability_vectors(snapshot):
    shares = data.stock_distribution(snapshot)
    assert list(shares.columns) == list(STATES)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, atol=PROB_TOL)
    assert (shares.to_numpy() >= 0).all()
    assert pd.Timestamp("2025-10-01") not in shares.index


def test_stock_distribution_at_month_matches_levels(snapshot):
    month = pd.Timestamp("2020-02-01")
    pi0 = data.stock_distribution_at(snapshot, month)
    levels = snapshot.loc[month, list(data.STOCK_SERIES.values())].to_numpy(float)
    np.testing.assert_allclose(pi0, levels / levels.sum())


def test_flows_out_of_a_state_are_close_to_last_month_stock(snapshot):
    gap = data.flow_stock_gap(snapshot)
    assert list(gap.columns) == list(STATES)
    # Flows cover the matched sample only, so they are smaller, but close.
    assert gap.abs().median().max() < 0.10


# ---------- refresh from FRED (no network in tests) ----------

def _fake_fetch_from(snapshot: pd.DataFrame):
    def fetch(series_id: str) -> str:
        col = snapshot[series_id]
        lines = ["observation_date," + series_id]
        lines += [f"{d:%Y-%m-%d},{'' if pd.isna(v) else v}" for d, v in col.items()]
        return "\n".join(lines)
    return fetch


def test_download_from_fred_rebuilds_the_same_table(snapshot):
    rebuilt = data.download_from_fred(fetch_csv=_fake_fetch_from(snapshot))
    pd.testing.assert_frame_equal(rebuilt, snapshot, check_freq=False)


def test_refresh_keeps_old_snapshot_when_download_fails(tmp_path: Path, snapshot):
    path = tmp_path / "snap.csv"
    snapshot.to_csv(path, date_format="%Y-%m-%d")
    before = path.read_text()

    def broken_fetch(series_id: str) -> str:
        raise OSError("no internet")

    with pytest.raises(RuntimeError, match="FRED"):
        data.refresh_snapshot(path, fetch_csv=broken_fetch)
    assert path.read_text() == before


def test_refresh_writes_a_loadable_snapshot(tmp_path: Path, snapshot):
    path = tmp_path / "snap.csv"
    data.refresh_snapshot(path, fetch_csv=_fake_fetch_from(snapshot))
    pd.testing.assert_frame_equal(data.load_snapshot(path), snapshot, check_freq=False)
