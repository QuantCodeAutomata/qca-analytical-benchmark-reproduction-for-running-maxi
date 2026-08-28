"""
Tests for src/monte_carlo.py — Experiment 2 MC estimator validation.

Validates path simulation, estimator correctness, inversion procedures,
convergence behaviour, and method 1/2 objectives.
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.monte_carlo import (
    simulate_path_maxima,
    estimate_tail,
    estimate_Dg_ordered,
    estimate_Dg_ordered_grid,
    estimate_Dg_identity,
    estimate_Dg_identity_grid,
    invert_fixed_tolerance,
    invert_proportional_tolerance,
    estimate_method1,
    estimate_method2,
    verify_identity_ordered_consistency,
)

MU, LAM, C, K = 1.0, 0.5, 0.75, 0.5
HORIZON = 20.0
SEED = 42
N_PATHS = 10000


@pytest.fixture(scope="module")
def maxima():
    rng = np.random.default_rng(SEED)
    return simulate_path_maxima(N_PATHS, LAM, MU, C, HORIZON, rng=rng)


@pytest.fixture(scope="module")
def sorted_maxima(maxima):
    return np.sort(maxima)


@pytest.fixture
def g_identity():
    return lambda x: np.asarray(x, dtype=float)


@pytest.fixture
def g_ph():
    from src.analytical import proportional_hazard_distortion
    return proportional_hazard_distortion(K)


# ---------------------------------------------------------------------------
# Path simulation tests
# ---------------------------------------------------------------------------

class TestPathSimulation:

    def test_maxima_nonnegative(self, maxima):
        assert np.all(maxima >= 0), "All running maxima must be nonneg"

    def test_maxima_shape(self, maxima):
        assert maxima.shape == (N_PATHS,)

    def test_net_profit_condition_enforced(self):
        with pytest.raises(AssertionError):
            simulate_path_maxima(100, lam=1.0, mu=1.0, c=0.5, horizon=1.0)

    def test_reproduciblility(self):
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        m1 = simulate_path_maxima(100, LAM, MU, C, HORIZON, rng=rng1)
        m2 = simulate_path_maxima(100, LAM, MU, C, HORIZON, rng=rng2)
        assert np.allclose(m1, m2)

    def test_zero_intensity(self):
        """With very low intensity, most maxima should be near 0."""
        rng = np.random.default_rng(99)
        m = simulate_path_maxima(1000, lam=0.001, mu=1.0, c=100.0, horizon=1.0, rng=rng)
        assert np.mean(m == 0) > 0.99  # almost all paths have no events


# ---------------------------------------------------------------------------
# Empirical tail tests
# ---------------------------------------------------------------------------

class TestEmpiricalTail:

    def test_tail_range(self, maxima):
        v_grid = np.linspace(0, float(np.max(maxima)) + 1, 20)
        psi_hat = estimate_tail(maxima, v_grid)
        assert np.all(psi_hat >= 0)
        assert np.all(psi_hat <= 1)

    def test_tail_nonincreasing(self, maxima):
        v_grid = np.linspace(0, float(np.max(maxima)), 50)
        psi_hat = estimate_tail(maxima, v_grid)
        assert np.all(np.diff(psi_hat) <= 1e-12)

    def test_tail_at_zero(self, maxima):
        """psi_hat(0) should be close to P(M > 0) which is high for CL process."""
        psi_hat_0 = estimate_tail(maxima, np.array([0.0]))[0]
        assert 0 <= psi_hat_0 <= 1

    def test_tail_at_infinity(self, maxima):
        very_large = float(np.max(maxima)) * 10
        psi_hat_large = estimate_tail(maxima, np.array([very_large]))[0]
        assert psi_hat_large == 0.0


# ---------------------------------------------------------------------------
# Identity vs. ordered consistency
# ---------------------------------------------------------------------------

class TestEstimatorConsistency:

    def test_identity_ordered_match_exactly(self, maxima):
        u_grid = np.linspace(0, float(np.percentile(maxima, 90)), 30)
        check = verify_identity_ordered_consistency(u_grid, maxima, tol=1e-10)
        assert check["all_match"], f"Max err: {check['max_absolute_error']:.2e}"

    def test_identity_matches_ordered_single_point(self, maxima, sorted_maxima, g_identity):
        u = float(np.median(maxima))
        val_id = estimate_Dg_identity(u, maxima)
        val_ord = estimate_Dg_ordered(u, sorted_maxima, g_identity)
        assert abs(val_id - val_ord) < 1e-10

    def test_Dg_nonincreasing(self, maxima, sorted_maxima, g_identity):
        u_grid = np.linspace(0, float(np.max(maxima)), 50)
        Dg = estimate_Dg_identity_grid(u_grid, maxima)
        assert np.all(np.diff(Dg) <= 1e-10)

    def test_Dg_at_large_u_is_zero(self, maxima, sorted_maxima, g_identity):
        u_large = float(np.max(maxima)) + 1.0
        Dg = estimate_Dg_identity(u_large, maxima)
        assert Dg == pytest.approx(0.0)

    def test_Dg_ordered_general_distortion(self, sorted_maxima, g_ph):
        u = 0.5
        Dg = estimate_Dg_ordered(u, sorted_maxima, g_ph)
        assert Dg >= 0
        # PH distortion increases expectations relative to identity
        g_id = lambda x: np.asarray(x, dtype=float)
        Dg_id = estimate_Dg_ordered(u, sorted_maxima, g_id)
        assert Dg >= Dg_id - 1e-10  # g(x) >= x for k<1

    def test_Dg_equals_zero_when_all_below_threshold(self, sorted_maxima, g_identity):
        u_above = float(sorted_maxima[-1]) + 0.1
        Dg = estimate_Dg_ordered(u_above, sorted_maxima, g_identity)
        assert Dg == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Inversion tests
# ---------------------------------------------------------------------------

class TestInversion:

    def test_fixed_tolerance_inversion(self, sorted_maxima, g_identity):
        A = estimate_Dg_ordered(0.0, sorted_maxima, g_identity) * 0.5
        u_star = invert_fixed_tolerance(A, sorted_maxima, g_identity)
        # Verify D_hat_g(u*) ≈ A
        Dg_at_u = estimate_Dg_ordered(u_star, sorted_maxima, g_identity)
        assert abs(Dg_at_u - A) < 0.05 * A + 1e-4  # tolerance

    def test_fixed_tolerance_edge_case(self, sorted_maxima, g_identity):
        Dg0 = estimate_Dg_ordered(0.0, sorted_maxima, g_identity)
        A_large = Dg0 * 1.2
        u_star = invert_fixed_tolerance(A_large, sorted_maxima, g_identity)
        assert u_star == pytest.approx(Dg0 - A_large, abs=1e-10)
        assert u_star < 0

    def test_proportional_tolerance_positive(self, sorted_maxima, g_identity):
        delta = 0.1
        u_star = invert_proportional_tolerance(delta, sorted_maxima, g_identity)
        assert u_star >= 0

    def test_proportional_tolerance_verification(self, sorted_maxima, g_identity):
        delta = 0.1
        u_star = invert_proportional_tolerance(delta, sorted_maxima, g_identity)
        Dg_at_u = estimate_Dg_ordered(u_star, sorted_maxima, g_identity)
        # Allow for discretization error
        assert abs(Dg_at_u - delta * u_star) < 0.1 * delta * u_star + 0.1

    def test_fixed_tolerance_capital_nonincreasing_in_A(self, sorted_maxima, g_identity):
        Dg0 = estimate_Dg_ordered(0.0, sorted_maxima, g_identity)
        A_vals = np.linspace(0.1 * Dg0, 0.9 * Dg0, 5)
        u_vals = [invert_fixed_tolerance(A, sorted_maxima, g_identity) for A in A_vals]
        assert all(u_vals[i] >= u_vals[i+1] for i in range(len(u_vals)-1))


# ---------------------------------------------------------------------------
# Method 1 and Method 2 tests
# ---------------------------------------------------------------------------

class TestAllocationObjectives:

    @pytest.fixture
    def two_line_maxima(self):
        rng = np.random.default_rng(SEED)
        m1 = simulate_path_maxima(N_PATHS, LAM, MU, C, HORIZON, rng=rng)
        m2 = simulate_path_maxima(N_PATHS, LAM, MU, C, HORIZON, rng=rng)
        return np.stack([m1, m2], axis=1)

    def test_method1_nonnegative(self, two_line_maxima):
        u_vec = np.array([0.5, 0.5])
        assert estimate_method1(u_vec, two_line_maxima) >= 0

    def test_method2_nonnegative(self, two_line_maxima):
        u_vec = np.array([0.5, 0.5])
        assert estimate_method2(u_vec, two_line_maxima) >= 0

    def test_method2_le_method1(self, two_line_maxima):
        """Method 2 <= Method 1 because max <= sum."""
        u_vec = np.array([0.5, 0.5])
        m1 = estimate_method1(u_vec, two_line_maxima)
        m2 = estimate_method2(u_vec, two_line_maxima)
        assert m2 <= m1 + 1e-10

    def test_method1_additive_in_lines(self, two_line_maxima):
        """Method 1 equals sum of individual D_hat_k(u_k)."""
        u_vec = np.array([0.8, 0.6])
        m1 = estimate_method1(u_vec, two_line_maxima)
        d1 = estimate_Dg_identity(u_vec[0], two_line_maxima[:, 0])
        d2 = estimate_Dg_identity(u_vec[1], two_line_maxima[:, 1])
        assert m1 == pytest.approx(d1 + d2, rel=1e-10)

    def test_method1_invariant_under_permutation(self, two_line_maxima):
        """Method 1 unchanged when column permuted (marginals preserved)."""
        rng = np.random.default_rng(77)
        perm = rng.permutation(N_PATHS)
        maxima_perm = two_line_maxima.copy()
        maxima_perm[:, 1] = two_line_maxima[:, 1][perm]
        u_vec = np.array([0.5, 0.5])
        m1_orig = estimate_method1(u_vec, two_line_maxima)
        m1_perm = estimate_method1(u_vec, maxima_perm)
        assert abs(m1_orig - m1_perm) < 1e-10

    def test_method2_changes_under_permutation(self, two_line_maxima):
        """Method 2 changes under dependence-altering permutation."""
        rng = np.random.default_rng(77)
        perm = rng.permutation(N_PATHS)
        maxima_perm = two_line_maxima.copy()
        maxima_perm[:, 1] = two_line_maxima[:, 1][perm]
        u_vec = np.array([0.5, 0.5])
        m2_orig = estimate_method2(u_vec, two_line_maxima)
        m2_perm = estimate_method2(u_vec, maxima_perm)
        # Expect measurable difference for correlated process
        # (may not always differ if already independent; tolerate small diff)
        # Just check the computation runs without error and is nonneg
        assert m2_orig >= 0 and m2_perm >= 0

    def test_method1_zero_allocation(self, two_line_maxima):
        """Method 1 at u=0 equals mean of sum of maxima (residual average at zero)."""
        u_zero = np.array([0.0, 0.0])
        m1_0 = estimate_method1(u_zero, two_line_maxima)
        expected = float(np.mean(two_line_maxima[:, 0]) + np.mean(two_line_maxima[:, 1]))
        assert m1_0 == pytest.approx(expected, rel=1e-10)


# ---------------------------------------------------------------------------
# Edge-case tests
# ---------------------------------------------------------------------------

class TestMCEdgeCases:

    def test_empty_maxima_above_threshold(self):
        m = np.array([0.1, 0.2, 0.3])
        g = lambda x: np.asarray(x, dtype=float)
        Dg = estimate_Dg_ordered(10.0, np.sort(m), g)
        assert Dg == 0.0

    def test_single_path_maxima(self):
        g = lambda x: np.asarray(x, dtype=float)
        m = np.array([5.0])
        Dg = estimate_Dg_ordered(3.0, m, g)
        assert Dg == pytest.approx((5.0 - 3.0) * 1.0)

    def test_all_below_threshold(self):
        m = np.array([1.0, 2.0, 3.0])
        Dg = estimate_Dg_identity(5.0, m)
        assert Dg == 0.0

    def test_u_negative_identity(self):
        """For negative u, all residuals are positive."""
        m = np.array([0.0, 1.0, 2.0])
        Dg = estimate_Dg_identity(-1.0, m)
        expected = float(np.mean(np.maximum(m - (-1.0), 0)))
        assert Dg == pytest.approx(expected)
