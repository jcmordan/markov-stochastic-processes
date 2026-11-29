"""Tests for markov_labor.simulation: RNG, inverse transform, paths, LLN, CLT, Monte Carlo error."""
import numpy as np
import pytest

from markov_labor import SEED, STATES
from markov_labor import markov
from markov_labor import simulation as sim

P_EXAMPLE = np.array([
    [0.95, 0.02, 0.03],
    [0.25, 0.55, 0.20],
    [0.05, 0.02, 0.93],
])
PI = markov.stationary_by_eigenvector(P_EXAMPLE)
U = STATES.index("U")


# ---------- Topic 13: randomness ----------

def test_rng_uses_pcg64_and_same_seed_gives_same_numbers():
    a, b = sim.make_rng(SEED), sim.make_rng(SEED)
    assert isinstance(a.bit_generator, np.random.PCG64)
    np.testing.assert_array_equal(a.random(5), b.random(5))
    assert not np.array_equal(sim.make_rng(SEED).random(5), sim.make_rng(SEED + 1).random(5))


@pytest.mark.parametrize("u, expected", [(0.0, 0), (0.949, 0), (0.95, 1), (0.969, 1), (0.97, 2), (0.999, 2)])
def test_inverse_transform_uses_cumulative_row(u, expected):
    assert sim.inverse_transform(np.array([u]), P_EXAMPLE[[0]])[0] == expected


def test_inverse_transform_never_returns_an_index_out_of_range():
    rows = np.repeat(P_EXAMPLE[[0]], 3, axis=0)
    out = sim.inverse_transform(np.array([0.0, 1.0 - 1e-16, 1.0]), rows)
    assert out.max() <= 2


def test_sampled_states_follow_the_probabilities():
    states = sim.sample_states(PI, 200_000, sim.make_rng(SEED))
    shares = np.bincount(states, minlength=3) / states.size
    np.testing.assert_allclose(shares, PI, atol=0.005)


def test_simulation_is_reproducible_with_the_same_seed():
    a = sim.simulate_paths(P_EXAMPLE, PI, 50, 12, sim.make_rng(SEED))
    b = sim.simulate_paths(P_EXAMPLE, PI, 50, 12, sim.make_rng(SEED))
    np.testing.assert_array_equal(a, b)


# ---------- paths ----------

def test_paths_shape_and_empirical_transitions_match_p():
    paths = sim.simulate_paths(P_EXAMPLE, PI, 20_000, 24, sim.make_rng(SEED))
    assert paths.shape == (20_000, 25)
    counts = sim.count_transitions(paths, n_states=3)
    np.testing.assert_allclose(counts / counts.sum(axis=1, keepdims=True), P_EXAMPLE, atol=0.01)


def test_simulated_share_matches_matrix_forecast():
    pi0 = np.array([1.0, 0.0, 0.0])
    paths = sim.simulate_paths(P_EXAMPLE, pi0, 50_000, 6, sim.make_rng(SEED))
    shares = np.bincount(paths[:, -1], minlength=3) / paths.shape[0]
    exact = markov.distribution_path(pi0, P_EXAMPLE, 6)[-1]
    np.testing.assert_allclose(shares, exact, atol=0.01)


# ---------- Topic 12: LLN and no compensation ----------

def test_running_average_converges_to_stationary_share():
    path = sim.simulate_paths(P_EXAMPLE, PI, 1, 200_000, sim.make_rng(SEED))[0]
    running = sim.running_share(path, U)
    assert running.shape == path.shape
    assert running[-1] == pytest.approx(PI[U], abs=0.005)
    assert abs(running[-1] - PI[U]) < abs(running[99] - PI[U]) + 0.01


def test_long_streaks_do_not_change_the_next_month_probability():
    path = sim.simulate_paths(P_EXAMPLE, PI, 1, 300_000, sim.make_rng(SEED))[0]
    for streak in (1, 3, 5):
        share, cases = sim.stay_probability_after_streak(path, U, streak)
        assert cases > 100
        assert share == pytest.approx(P_EXAMPLE[U, U], abs=0.03)


# ---------- Topic 11: CLT ----------

def test_clt_sample_means_center_on_truth_and_shrink_like_one_over_sqrt_n():
    rng = sim.make_rng(SEED)
    small = sim.clt_sample_means(P_EXAMPLE, PI, n_people=10, months=12, repeats=2000, rng=rng)
    large = sim.clt_sample_means(P_EXAMPLE, PI, n_people=160, months=12, repeats=2000, rng=rng)
    assert large.mean() == pytest.approx(PI[U], abs=0.003)
    ratio = small.std() / large.std()
    assert ratio == pytest.approx(4.0, rel=0.15)  # sqrt(160 / 10) = 4


def test_clt_means_become_less_skewed_with_more_people():
    from scipy import stats
    rng = sim.make_rng(SEED)
    small = sim.clt_sample_means(P_EXAMPLE, PI, n_people=5, months=12, repeats=3000, rng=rng)
    large = sim.clt_sample_means(P_EXAMPLE, PI, n_people=200, months=12, repeats=3000, rng=rng)
    assert abs(stats.skew(large)) < abs(stats.skew(small))


# ---------- Topic 8 by simulation ----------

def test_simulated_unemployment_durations_have_mean_one_over_p():
    durations = sim.simulate_unemployment_durations(P_EXAMPLE, 50_000, sim.make_rng(SEED))
    assert durations.min() >= 1
    assert durations.mean() == pytest.approx(1 / (1 - P_EXAMPLE[U, U]), rel=0.02)


# ---------- Monte Carlo convergence ----------

def test_monte_carlo_error_falls_like_one_over_sqrt_n():
    table = sim.monte_carlo_error(P_EXAMPLE, PI, run_sizes=[100, 1600], months=12, repeats=200,
                                  rng=sim.make_rng(SEED))
    assert list(table.columns) == ["n", "estimate_mean", "rmse", "theory_se"]
    rmse_small, rmse_large = table["rmse"]
    assert rmse_small / rmse_large == pytest.approx(4.0, rel=0.25)
    np.testing.assert_allclose(table["rmse"], table["theory_se"], rtol=0.25)
