"""
Tests for src/analytical.py — Experiment 1 analytical benchmarks.

Validates mathematical properties, closed-form formulas, inversions, and
structural properties of the distorted expected maximum deficit.
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.analytical import (
    proportional_hazard_distortion,
    identity_distortion,
    cramerlundberg_ruin_tail,
    Dg_from_tail,
    Dg_inf_exp_closed_form,
    zero_reserve_risk_measure,
    fixed_tolerance_capital_closed_form,
    fixed_tolerance_capital_numerical,
    proportional_tolerance_capital_lambert,
    proportional_tolerance_capital_numerical,
    validate_structural_properties,
    method1_twoline_optimizer,
    method1_twoline_objective,
    method1_near_optimal_interval,
    construct_bivariate_scenario,
)

# ---------------------------------------------------------------------------
# Default parameter set
# ---------------------------------------------------------------------------
MU, LAM, C, K = 1.0, 0.5, 0.75, 0.5

@pytest.fixture
def params():
    return dict(mu=MU, lam=LAM, c=C, k=K)

@pytest.fixture
def psi(params):
    return cramerlundberg_ruin_tail(**{k: v for k, v in params.items() if k != 'k'})

@pytest.fixture
def g(params):
    return proportional_hazard_distortion(params['k'])


# ---------------------------------------------------------------------------
# Distortion function tests
# ---------------------------------------------------------------------------

class TestDistortionFunctions:

    def test_ph_distortion_boundary_values(self):
        g = proportional_hazard_distortion(0.5)
        assert g(np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-12)
        assert g(np.array([1.0]))[0] == pytest.approx(1.0, abs=1e-12)

    def test_ph_distortion_increasing(self):
        g = proportional_hazard_distortion(0.5)
        x = np.linspace(0, 1, 100)
        vals = g(x)
        assert np.all(np.diff(vals) >= 0), "PH distortion must be nondecreasing"

    def test_ph_distortion_concave(self):
        """g(x) = x^k with k<1 should be concave."""
        g = proportional_hazard_distortion(0.5)
        x = np.linspace(0.01, 0.99, 100)
        d2 = np.diff(np.diff(g(x)))
        assert np.all(d2 <= 1e-10), "PH distortion with k<1 should be concave"

    def test_ph_distortion_dominates_identity_for_k_lt_1(self):
        g = proportional_hazard_distortion(0.5)
        x = np.linspace(0.01, 0.99, 50)
        assert np.all(g(x) >= x), "g(x)=x^k >= x for k<1, x in [0,1]"

    def test_identity_distortion(self):
        x = np.array([0.0, 0.3, 0.7, 1.0])
        assert np.allclose(identity_distortion(x), x)

    def test_ph_distortion_invalid_k(self):
        with pytest.raises(AssertionError):
            proportional_hazard_distortion(1.5)
        with pytest.raises(AssertionError):
            proportional_hazard_distortion(0.0)


# ---------------------------------------------------------------------------
# Cramér-Lundberg ruin tail tests
# ---------------------------------------------------------------------------

class TestCramerLundbergTail:

    def test_ruin_tail_positive(self):
        psi = cramerlundberg_ruin_tail(MU, LAM, C)
        u_pos = np.array([0.0, 1.0, 5.0])
        assert np.all(psi(u_pos) >= 0)

    def test_ruin_tail_at_zero(self):
        psi = cramerlundberg_ruin_tail(MU, LAM, C)
        # psi(0) = 1 - mu*R = lam*mu/c
        expected_p0 = LAM * MU / C
        assert psi(np.array([0.0]))[0] == pytest.approx(expected_p0, rel=1e-8)

    def test_ruin_tail_negative_u(self):
        psi = cramerlundberg_ruin_tail(MU, LAM, C)
        assert psi(np.array([-1.0]))[0] == pytest.approx(1.0)

    def test_ruin_tail_decreasing(self):
        psi = cramerlundberg_ruin_tail(MU, LAM, C)
        u = np.linspace(0, 10, 100)
        vals = psi(u)
        assert np.all(np.diff(vals) <= 1e-12), "Ruin tail must be nonincreasing"

    def test_adjustment_coefficient_positive(self):
        psi = cramerlundberg_ruin_tail(MU, LAM, C)
        assert psi.R > 0

    def test_net_profit_condition_enforced(self):
        with pytest.raises(AssertionError):
            cramerlundberg_ruin_tail(mu=1.0, lam=1.0, c=0.5)  # c < lam*mu

    def test_ruin_tail_exponential_decay(self):
        psi = cramerlundberg_ruin_tail(MU, LAM, C)
        R = psi.R
        p0 = psi.p0
        u = np.array([1.0, 2.0, 3.0])
        expected = p0 * np.exp(-R * u)
        assert np.allclose(psi(u), expected, rtol=1e-10)


# ---------------------------------------------------------------------------
# Closed-form benchmark tests
# ---------------------------------------------------------------------------

class TestClosedFormBenchmark:

    def test_Dg_closed_form_at_zero(self, params):
        C_val = zero_reserve_risk_measure(**params)
        Dg0 = Dg_inf_exp_closed_form(np.array([0.0]), **params)[0]
        assert Dg0 == pytest.approx(C_val, rel=1e-10)

    def test_Dg_closed_form_continuity_at_zero(self, params):
        """D_g is continuous at u=0 from both sides."""
        eps = 1e-6
        Dg_left = Dg_inf_exp_closed_form(np.array([-eps]), **params)[0]
        Dg_right = Dg_inf_exp_closed_form(np.array([eps]), **params)[0]
        assert abs(Dg_left - Dg_right) < 1e-4

    def test_Dg_identity_for_negative_u(self, params):
        """D_g(u) = D_g(0) - u for u <= 0."""
        C_val = zero_reserve_risk_measure(**params)
        u_neg = np.array([-1.0, -0.5, -2.0])
        Dg = Dg_inf_exp_closed_form(u_neg, **params)
        expected = C_val - u_neg
        assert np.allclose(Dg, expected, rtol=1e-10)

    def test_Dg_closed_form_nonincreasing(self, params):
        u_grid = np.linspace(-1, 5, 200)
        Dg = Dg_inf_exp_closed_form(u_grid, **params)
        assert np.all(np.diff(Dg) <= 1e-12)

    def test_Dg_closed_form_positive(self, params):
        u_grid = np.linspace(0, 10, 100)
        Dg = Dg_inf_exp_closed_form(u_grid, **params)
        assert np.all(Dg >= 0)

    def test_Dg_numerical_vs_closed_form(self, params, psi, g):
        u_grid = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
        Dg_cf = Dg_inf_exp_closed_form(u_grid, **params)
        Dg_num = np.array([Dg_from_tail(u, psi, g, upper_bound=300.0) for u in u_grid])
        assert np.allclose(Dg_cf, Dg_num, atol=1e-6), f"Max error: {np.max(np.abs(Dg_cf - Dg_num)):.2e}"

    def test_rho_zero_reserve(self, params, psi, g):
        rho_cf = zero_reserve_risk_measure(**params)
        rho_num = Dg_from_tail(0.0, psi, g, upper_bound=300.0)
        assert abs(rho_cf - rho_num) < 1e-6

    def test_rho_positive(self, params):
        rho = zero_reserve_risk_measure(**params)
        assert rho > 0


# ---------------------------------------------------------------------------
# Fixed-tolerance capital tests
# ---------------------------------------------------------------------------

class TestFixedToleranceCapital:

    def test_closed_form_vs_numerical(self, params, psi, g):
        rho = zero_reserve_risk_measure(**params)
        for A in [0.1 * rho, 0.5 * rho, 0.9 * rho]:
            u_cf = fixed_tolerance_capital_closed_form(A, **params)
            u_num = fixed_tolerance_capital_numerical(A, psi, g, upper_bound=300.0)
            assert abs(u_cf - u_num) < 1e-5, f"A={A:.4f}: u_cf={u_cf:.6f}, u_num={u_num:.6f}"

    def test_edge_case_A_ge_rho(self, params, psi, g):
        """When A >= D_g(0), result should be D_g(0) - A (possibly negative)."""
        rho = zero_reserve_risk_measure(**params)
        A_large = 1.2 * rho
        u_cf = fixed_tolerance_capital_closed_form(A_large, **params)
        assert u_cf == pytest.approx(rho - A_large, rel=1e-10)
        assert u_cf < 0

    def test_capital_nonincreasing_in_A(self, params):
        rho = zero_reserve_risk_measure(**params)
        A_vals = np.linspace(0.1 * rho, 0.9 * rho, 10)
        u_vals = [fixed_tolerance_capital_closed_form(A, **params) for A in A_vals]
        assert all(u_vals[i] >= u_vals[i+1] for i in range(len(u_vals)-1))

    def test_capital_verification(self, params, psi, g):
        """D_g(u*) should equal A when A < D_g(0)."""
        rho = zero_reserve_risk_measure(**params)
        A = 0.4 * rho
        u_star = fixed_tolerance_capital_closed_form(A, **params)
        Dg_at_u_star = Dg_from_tail(u_star, psi, g, upper_bound=300.0)
        assert abs(Dg_at_u_star - A) < 1e-6


# ---------------------------------------------------------------------------
# Proportional-tolerance capital tests
# ---------------------------------------------------------------------------

class TestProportionalToleranceCapital:

    def test_lambert_vs_numerical(self, params, psi, g):
        for delta in [0.01, 0.05, 0.1, 0.5]:
            u_lamb = proportional_tolerance_capital_lambert(delta, **params)
            u_num = proportional_tolerance_capital_numerical(delta, psi, g, upper_bound=300.0)
            assert abs(u_lamb - u_num) < 1e-4, f"delta={delta}: lamb={u_lamb:.6f}, num={u_num:.6f}"

    def test_proportional_verification(self, params, psi, g):
        """D_g(u*) = delta * u* at the optimal point."""
        delta = 0.1
        u_star = proportional_tolerance_capital_lambert(delta, **params)
        Dg_u = Dg_from_tail(u_star, psi, g, upper_bound=300.0)
        assert abs(Dg_u - delta * u_star) < 1e-5

    def test_capital_nonnegative(self, params):
        for delta in [0.01, 0.1, 1.0, 2.0]:
            u_star = proportional_tolerance_capital_lambert(delta, **params)
            assert u_star >= 0

    def test_capital_decreasing_in_delta(self, params):
        """Higher proportional tolerance => lower required capital."""
        deltas = [0.05, 0.1, 0.2, 0.5]
        caps = [proportional_tolerance_capital_lambert(d, **params) for d in deltas]
        assert all(caps[i] >= caps[i+1] for i in range(len(caps)-1))


# ---------------------------------------------------------------------------
# Structural property tests
# ---------------------------------------------------------------------------

class TestStructuralProperties:

    def test_all_structural_properties(self, psi, g):
        u_grid = np.linspace(-1, 8, 300)
        props = validate_structural_properties(u_grid, psi, g, upper_bound=300.0, tol=1e-6)
        assert props["monotone_ok"], f"Monotonicity failed: max_viol={props['monotone_max_violation']}"
        assert props["convex_ok"], f"Convexity failed: max_viol={props['convex_max_violation']}"
        assert props["continuity_ok"], "Continuity check failed"
        assert props["lipschitz_ok"], f"Lipschitz failed: max_ratio={props['lipschitz_max_ratio']}"
        assert props["identity_u_le_0_ok"], f"Identity for u<=0 failed: max_err={props['identity_max_err']}"
        assert props["derivative_ok"], f"Derivative identity failed: median_err={props['derivative_median_err']}"

    def test_dg_decreasing_to_zero(self, psi, g):
        # With R=1/3, k=0.5, C≈4.9: D_g(100)≈C*exp(-kR*100)≈2.8e-7
        Dg_large = Dg_from_tail(100.0, psi, g, upper_bound=500.0)
        assert Dg_large < 1e-5


# ---------------------------------------------------------------------------
# Method 1 two-line allocation tests
# ---------------------------------------------------------------------------

class TestMethod1TwoLine:

    def test_optimizer_satisfies_foc(self):
        a1, a2, b, U = 2.0, 1.0, 1.0, 5.0
        result = method1_twoline_optimizer(a1, a2, b, U)
        assert result["foc_error"] < 1e-12

    def test_optimizer_interior_solution(self):
        a1, a2, b, U = 2.0, 1.0, 1.0, 5.0
        result = method1_twoline_optimizer(a1, a2, b, U)
        assert result["interior"]
        assert 0 <= result["x_star"] <= U

    def test_optimizer_is_minimum(self):
        a1, a2, b, U = 2.0, 1.0, 1.0, 5.0
        result = method1_twoline_optimizer(a1, a2, b, U)
        x_star = result["x_star"]
        obj_star = result["obj_star"]
        # Test a few nearby points
        for x_test in [x_star - 0.5, x_star + 0.5, 0.0, U]:
            if 0 <= x_test <= U:
                assert method1_twoline_objective(x_test, a1, a2, b, U) >= obj_star - 1e-10

    def test_near_optimal_interval_contains_optimizer(self):
        a1, a2, b, U = 2.0, 1.0, 1.0, 5.0
        result = method1_twoline_optimizer(a1, a2, b, U)
        x_lo, x_hi = method1_near_optimal_interval(a1, a2, b, U, rel_tol=0.005)
        assert x_lo <= result["x_star"] <= x_hi

    def test_equal_shares_at_equal_a(self):
        """When a1 = a2, optimizer gives equal split."""
        a, b, U = 1.5, 1.0, 4.0
        result = method1_twoline_optimizer(a, a, b, U)
        assert result["x_star"] == pytest.approx(U / 2, abs=1e-10)

    def test_objective_symmetry(self):
        a1, a2, b, U = 2.0, 1.0, 1.0, 5.0
        x_star = method1_twoline_optimizer(a1, a2, b, U)["x_star"]
        assert method1_twoline_objective(x_star, a1, a2, b, U) == \
               pytest.approx(method1_twoline_objective(U - x_star, a2, a1, b, U), rel=1e-10)


# ---------------------------------------------------------------------------
# Dependence sensitivity tests
# ---------------------------------------------------------------------------

class TestDependenceSensitivity:

    def test_method1_invariant_under_dependence_change(self):
        p, q, m1, m2 = 0.3, 0.25, 0.15, 0.05
        s1 = construct_bivariate_scenario(p, q, m1, 1.0, 1.0)
        s2 = construct_bivariate_scenario(p, q, m2, 1.0, 1.0)
        assert s1["method1"] == pytest.approx(s2["method1"], abs=1e-12)

    def test_method2_changes_under_dependence(self):
        p_val, q_val = 0.3, 0.25
        m_dep = 0.15           # positive dependence: P(M1>u1, M2>u2) > p*q
        m_ind = p_val * q_val  # independence coupling
        s_dep = construct_bivariate_scenario(p_val, q_val, m_dep, 1.0, 1.0)
        s_ind = construct_bivariate_scenario(p_val, q_val, m_ind, 1.0, 1.0)
        # method2 = p + q - joint; higher joint => lower method2
        # Under positive dependence (m_dep > m_ind), method2 is LOWER
        assert s_dep["method2_model_B"] < s_ind["method2_model_A"]
        # Confirm method2 values differ (dependence sensitivity)
        assert s_dep["method2_changes"]

    def test_method1_equals_sum_of_marginals(self):
        p, q, m = 0.3, 0.25, 0.15
        s = construct_bivariate_scenario(p, q, m, 1.0, 1.0)
        assert s["method1"] == pytest.approx(p + q, abs=1e-12)

    def test_method2_bounded_by_method1(self):
        """E[max(X1,X2)] <= E[X1] + E[X2] for nonneg random variables."""
        p, q, m = 0.3, 0.25, 0.10
        s = construct_bivariate_scenario(p, q, m, 1.0, 1.0)
        assert s["method2_model_B"] <= s["method1"] + 1e-10


# ---------------------------------------------------------------------------
# Edge-case and regression tests
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_dg_zero_when_u_very_large(self, psi, g):
        Dg = Dg_from_tail(100.0, psi, g, upper_bound=300.0)
        assert Dg < 1e-6

    def test_ph_distortion_clips_at_boundaries(self):
        g = proportional_hazard_distortion(0.3)
        assert g(np.array([-0.5]))[0] == 0.0
        assert g(np.array([1.5]))[0] == 1.0

    def test_fixed_tolerance_with_zero_A(self, params, psi, g):
        """A=0 implies capital is infinite; numerical may return a large value."""
        rho = zero_reserve_risk_measure(**params)
        # As A -> 0, u* -> infty; not testing exact value, just that it's large
        u_cf = fixed_tolerance_capital_closed_form(1e-8, **params)
        assert u_cf > 10.0  # should be large

    def test_different_k_values(self):
        for k in [0.1, 0.3, 0.5, 0.7, 1.0]:
            rho = zero_reserve_risk_measure(MU, LAM, C, k)
            assert rho > 0, f"rho should be positive for k={k}"

    def test_identity_distortion_is_special_case_k1(self, psi):
        g_id = identity_distortion
        g_k1 = proportional_hazard_distortion(1.0)
        u = np.array([0.0, 0.5, 1.0, 2.0])
        assert np.allclose(g_id(psi(u)), g_k1(psi(u)), atol=1e-12)
