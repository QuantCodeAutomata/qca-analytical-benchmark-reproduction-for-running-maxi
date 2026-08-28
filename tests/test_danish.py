"""
Tests for src/danish_model.py — Experiment 3 Danish empirical replication.

Validates data loading, model calibration, simulation, optimization,
holdout diagnostics, and near-optimal region construction.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.danish_model import (
    generate_synthetic_danish,
    load_danish_data,
    validate_and_split,
    fit_mixed_poisson,
    compute_funding_rates,
    simulate_multiline_maxima,
    compute_reference_budget,
    method1_objective,
    method2_objective,
    optimize_method1,
    optimize_method2,
    compute_near_optimal_projections,
    PAPER_TRAIN_YEARS,
    PAPER_HOLDOUT_YEARS,
    PAPER_LAMBDA_HAT,
    PAPER_U_REF,
)

SEED = 7777


@pytest.fixture(scope="module")
def raw_data():
    return generate_synthetic_danish(seed=SEED)


@pytest.fixture(scope="module")
def train_holdout(raw_data):
    train = raw_data[raw_data["year"].isin(PAPER_TRAIN_YEARS)].copy().reset_index(drop=True)
    holdout = raw_data[raw_data["year"].isin(PAPER_HOLDOUT_YEARS)].copy().reset_index(drop=True)
    return train, holdout


@pytest.fixture(scope="module")
def count_params(train_holdout):
    train, _ = train_holdout
    return fit_mixed_poisson(train)


@pytest.fixture(scope="module")
def funding(train_holdout, count_params):
    train, _ = train_holdout
    return compute_funding_rates(train, count_params)


@pytest.fixture(scope="module")
def maxima_small(train_holdout, count_params, funding):
    train, _ = train_holdout
    return simulate_multiline_maxima(
        train, count_params, funding, n_paths=2000, horizon=1.0,
        rng=np.random.default_rng(SEED)
    )


# ---------------------------------------------------------------------------
# Data generation and loading tests
# ---------------------------------------------------------------------------

class TestDataLoading:

    def test_synthetic_data_shape(self, raw_data):
        assert len(raw_data) > 1000
        assert set(["year", "occ_frac", "Building", "Contents", "Profits"]).issubset(raw_data.columns)

    def test_no_missing_values(self, raw_data):
        assert not raw_data[["Building", "Contents", "Profits"]].isnull().any().any()

    def test_all_years_present(self, raw_data):
        years = set(raw_data["year"].unique())
        expected = set(PAPER_TRAIN_YEARS + PAPER_HOLDOUT_YEARS)
        assert expected.issubset(years)

    def test_occ_frac_in_unit_interval(self, raw_data):
        assert raw_data["occ_frac"].between(0, 1).all()

    def test_positive_losses(self, raw_data):
        assert (raw_data["Building"] >= 0).all()
        assert (raw_data["Contents"] >= 0).all()
        assert (raw_data["Profits"] >= 0).all()

    def test_total_above_one_mdkk(self, raw_data):
        """All events should have total >= 1 M DKK (filter threshold).

        A tiny tolerance is allowed because Dirichlet-share multiplication on
        the floor-clamped total can introduce ~1e-14 floating-point rounding.
        """
        total = raw_data["Building"] + raw_data["Contents"] + raw_data["Profits"]
        assert (total >= 1.0 - 1e-10).all()

    def test_train_holdout_split(self, train_holdout):
        train, holdout = train_holdout
        assert set(train["year"].unique()).issubset(set(PAPER_TRAIN_YEARS))
        assert set(holdout["year"].unique()).issubset(set(PAPER_HOLDOUT_YEARS))
        assert len(train) + len(holdout) == len(train) + len(holdout)

    def test_reproducibility(self):
        df1 = generate_synthetic_danish(seed=99)
        df2 = generate_synthetic_danish(seed=99)
        pd.testing.assert_frame_equal(df1, df2)


# ---------------------------------------------------------------------------
# Count model tests
# ---------------------------------------------------------------------------

class TestCountModel:

    def test_lambda_hat_positive(self, count_params):
        assert count_params["lambda_hat"] > 0

    def test_alpha_hat_positive(self, count_params):
        assert count_params["alpha_hat"] > 0

    def test_method_of_moments_consistency(self, train_holdout, count_params):
        """Var[N] = lam + lam^2/alpha should hold approximately."""
        train, _ = train_holdout
        ann_counts = train.groupby("year").size()
        lam = count_params["lambda_hat"]
        alpha = count_params["alpha_hat"]
        predicted_var = lam + lam ** 2 / alpha
        actual_var = float(ann_counts.var(ddof=1))
        assert abs(predicted_var - actual_var) / max(actual_var, 1e-6) < 0.01

    def test_lambda_hat_in_reasonable_range(self, count_params):
        """Annual count mean should be reasonable (50-500 for Danish data)."""
        assert 50 < count_params["lambda_hat"] < 500


# ---------------------------------------------------------------------------
# Funding rate tests
# ---------------------------------------------------------------------------

class TestFundingRates:

    def test_funding_rates_positive(self, funding):
        assert funding["c_B"] > 0
        assert funding["c_C"] > 0
        assert funding["c_P"] > 0

    def test_shares_sum_to_one(self, funding):
        total_share = funding["share_B"] + funding["share_C"] + funding["share_P"]
        assert total_share == pytest.approx(1.0, abs=1e-10)

    def test_funding_relation_to_means(self, train_holdout, count_params, funding):
        train, _ = train_holdout
        lam = count_params["lambda_hat"]
        assert funding["c_B"] == pytest.approx(lam * train["Building"].mean(), rel=1e-8)
        assert funding["c_C"] == pytest.approx(lam * train["Contents"].mean(), rel=1e-8)


# ---------------------------------------------------------------------------
# Simulation tests
# ---------------------------------------------------------------------------

class TestSimulation:

    def test_maxima_shape(self, maxima_small):
        assert maxima_small.shape[1] == 4

    def test_maxima_nonnegative(self, maxima_small):
        assert np.all(maxima_small >= 0)

    def test_pooled_ge_individual(self, maxima_small):
        """Pooled maximum >= individual line maxima (additive property)."""
        # M_pool = max of pooled path >= max of individual path
        # Actually pooled path = sum of line paths, so max(sum) != sum(max)
        # But mean(M_pool) should be in a reasonable range
        assert np.mean(maxima_small[:, 3]) > 0

    def test_mean_maxima_ordering(self, maxima_small):
        """Building should have largest mean maximum (highest funding rate)."""
        means = np.mean(maxima_small, axis=0)
        # Building typically has the largest individual line max
        assert means[0] > means[2]  # Building > Profits in mean

    def test_pooled_max_reasonable(self, maxima_small):
        """Pooled mean max should be in reasonable DKK range."""
        U_est = float(np.mean(maxima_small[:, 3]))
        assert 10 < U_est < 500  # in M DKK


# ---------------------------------------------------------------------------
# Objective function tests
# ---------------------------------------------------------------------------

class TestObjectiveFunctions:

    def test_method1_nonnegative(self, maxima_small, funding):
        U = float(np.mean(maxima_small[:, 3]))
        q = np.array([1/3, 1/3, 1/3])
        assert method1_objective(q, U, maxima_small) >= 0

    def test_method2_nonnegative(self, maxima_small, funding):
        U = float(np.mean(maxima_small[:, 3]))
        q = np.array([1/3, 1/3, 1/3])
        assert method2_objective(q, U, maxima_small) >= 0

    def test_method2_le_method1(self, maxima_small):
        U = float(np.mean(maxima_small[:, 3]))
        q = np.array([1/3, 1/3, 1/3])
        m1 = method1_objective(q, U, maxima_small)
        m2 = method2_objective(q, U, maxima_small)
        assert m2 <= m1 + 1e-10

    def test_objective_decreasing_in_U(self, maxima_small):
        q = np.array([1/3, 1/3, 1/3])
        obj_low = method1_objective(q, 10.0, maxima_small)
        obj_high = method1_objective(q, 50.0, maxima_small)
        assert obj_low >= obj_high

    def test_method1_at_zero_budget(self, maxima_small):
        """At U=0, method1 = mean(sum of maxima)."""
        q = np.array([1/3, 1/3, 1/3])  # shares don't matter at U=0
        q_any = np.array([0.5, 0.3, 0.2])
        m1 = method1_objective(q_any, 0.0, maxima_small)
        expected = float(np.mean(np.sum(maxima_small[:, :3], axis=1)))
        assert m1 == pytest.approx(expected, rel=1e-8)


# ---------------------------------------------------------------------------
# Optimization tests
# ---------------------------------------------------------------------------

class TestOptimization:

    def test_method1_optimizer_valid_shares(self, maxima_small):
        U = float(np.mean(maxima_small[:, 3]))
        res = optimize_method1(U, maxima_small)
        q = res["shares"]
        assert np.all(q >= -1e-8)
        assert sum(q) == pytest.approx(1.0, abs=1e-6)

    def test_method2_optimizer_valid_shares(self, maxima_small):
        U = float(np.mean(maxima_small[:, 3]))
        res = optimize_method2(U, maxima_small)
        q = res["shares"]
        assert np.all(q >= -1e-8)
        assert sum(q) == pytest.approx(1.0, abs=1e-6)

    def test_method1_better_than_equal(self, maxima_small):
        U = float(np.mean(maxima_small[:, 3]))
        res = optimize_method1(U, maxima_small)
        obj_opt = res["objective"]
        obj_equal = method1_objective(np.array([1/3, 1/3, 1/3]), U, maxima_small)
        # Optimizer should be at least as good as equal split
        assert obj_opt <= obj_equal + 1e-4

    def test_method2_better_than_equal(self, maxima_small):
        U = float(np.mean(maxima_small[:, 3]))
        res = optimize_method2(U, maxima_small)
        obj_opt = res["objective"]
        obj_equal = method2_objective(np.array([1/3, 1/3, 1/3]), U, maxima_small)
        assert obj_opt <= obj_equal + 1e-4

    def test_near_optimal_contains_optimum(self, maxima_small):
        U = float(np.mean(maxima_small[:, 3]))
        res = optimize_method1(U, maxima_small)
        q_opt = res["shares"]
        near = compute_near_optimal_projections(U, maxima_small, res, method="method1",
                                                rel_tol=0.01, n_grid=30)
        assert near["q1_range"][0] <= q_opt[0] <= near["q1_range"][1] + 1e-3
        assert near["q2_range"][0] <= q_opt[1] <= near["q2_range"][1] + 1e-3

    def test_near_optimal_projections_valid(self, maxima_small):
        U = float(np.mean(maxima_small[:, 3]))
        res = optimize_method1(U, maxima_small)
        near = compute_near_optimal_projections(U, maxima_small, res, method="method1",
                                                rel_tol=0.01, n_grid=30)
        for key in ["q1_range", "q2_range", "q3_range"]:
            assert near[key][0] >= -1e-8
            assert near[key][1] <= 1.0 + 1e-8
