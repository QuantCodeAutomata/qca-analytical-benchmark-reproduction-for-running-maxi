"""
Experiment 2: Monte Carlo estimator validation for distorted EMD and
reserve allocation objectives.

Validates simulation-based plug-in estimators against known analytical benchmarks.

Run: python exp/exp2_monte_carlo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.analytical import (
    cramerlundberg_ruin_tail,
    proportional_hazard_distortion,
    Dg_inf_exp_closed_form,
    zero_reserve_risk_measure,
    fixed_tolerance_capital_closed_form,
    proportional_tolerance_capital_lambert,
)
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
    convergence_study,
    verify_identity_ordered_consistency,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MU, LAM, C, K = 1.0, 0.5, 0.75, 0.5
HORIZON = np.inf  # Use large horizon to approximate infinite-horizon
FINITE_T = 20.0  # Large but finite horizon for simulation

B_SIZES = [1000, 5000, 10000, 50000, 100000]
N_REPS_CONVERGENCE = 50
BASE_B = 50000
SEED = 2025


def run_exp2() -> dict:
    rng = np.random.default_rng(SEED)
    results = {}

    psi_fn = cramerlundberg_ruin_tail(MU, LAM, C)
    g = proportional_hazard_distortion(K)

    # Analytical targets (infinite-horizon)
    R = psi_fn.R
    rho_target = zero_reserve_risk_measure(MU, LAM, C, K)
    A_tol = 0.3 * rho_target
    delta_prop = 0.1
    u_A_target = fixed_tolerance_capital_closed_form(A_tol, MU, LAM, C, K)
    u_delta_target = proportional_tolerance_capital_lambert(delta_prop, MU, LAM, C, K)

    print(f"Analytical targets: rho={rho_target:.4f}, u_A={u_A_target:.4f}, u_delta={u_delta_target:.4f}")

    # -----------------------------------------------------------------------
    # Objective 1: Verify running maximum simulation
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 1: Running maximum simulation correctness")
    print("="*60)
    maxima_large = simulate_path_maxima(BASE_B, LAM, MU, C, FINITE_T, rng=np.random.default_rng(SEED))
    sim_rho = float(np.mean(maxima_large))  # approx D(0) = rho under identity distortion
    print(f"Simulated mean running max (approx rho via horizon={FINITE_T}): {sim_rho:.4f}")
    print(f"Analytical rho (infinite-horizon): {rho_target:.4f}")
    print(f"Difference: {abs(sim_rho - rho_target):.4f}")
    results["obj1_sim_rho"] = sim_rho
    results["obj1_analytical_rho"] = rho_target

    # -----------------------------------------------------------------------
    # Objective 2: Empirical exceedance tail
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 2: Empirical exceedance tail vs. analytical")
    print("="*60)
    v_grid = np.linspace(0, 5 * rho_target, 50)
    psi_hat = estimate_tail(maxima_large, v_grid)
    # Analytical ruin tail (large-T approximation)
    psi_exact = psi_fn(v_grid)
    tail_errs = np.abs(psi_hat - psi_exact)
    print(f"Max tail estimation error: {float(np.max(tail_errs)):.4f}")
    results["obj2_tail_max_err"] = float(np.max(tail_errs))

    # -----------------------------------------------------------------------
    # Objective 3 & 4: Ordered-sample vs. identity estimator consistency
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 3-4: Identity vs. ordered-sample consistency")
    print("="*60)
    u_test_grid = np.linspace(0, 3.0, 40)
    check = verify_identity_ordered_consistency(u_test_grid, maxima_large)
    print(f"Max absolute error (identity vs. ordered, g=x): {check['max_absolute_error']:.2e}")
    print(f"All match: {check['all_match']}")
    results["obj4_identity_ordered_max_err"] = check["max_absolute_error"]
    results["obj4_all_match"] = check["all_match"]

    # -----------------------------------------------------------------------
    # Objective 5: Numerical inversion (fixed & proportional tolerance)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 5: Numerical inversion of reserve measures")
    print("="*60)
    sorted_m = np.sort(maxima_large)

    # Fixed tolerance
    u_A_sim = invert_fixed_tolerance(A_tol, sorted_m, g)
    print(f"Fixed-tol capital: sim={u_A_sim:.4f}, analytical={u_A_target:.4f}, err={abs(u_A_sim - u_A_target):.4f}")
    results["obj5_u_A_sim"] = u_A_sim
    results["obj5_u_A_target"] = u_A_target
    results["obj5_u_A_err"] = abs(u_A_sim - u_A_target)

    # Proportional tolerance
    u_delta_sim = invert_proportional_tolerance(delta_prop, sorted_m, g)
    print(f"Prop-tol capital:  sim={u_delta_sim:.4f}, analytical={u_delta_target:.4f}, err={abs(u_delta_sim - u_delta_target):.4f}")
    results["obj5_u_delta_sim"] = u_delta_sim
    results["obj5_u_delta_target"] = u_delta_target
    results["obj5_u_delta_err"] = abs(u_delta_sim - u_delta_target)

    # Edge case: A >= D_hat_g(0)
    Dg0 = estimate_Dg_ordered(0.0, sorted_m, g)
    A_large = Dg0 * 1.2
    u_large = invert_fixed_tolerance(A_large, sorted_m, g)
    expected_large = Dg0 - A_large  # should be negative
    print(f"Edge case A >= D_hat(0): u={u_large:.4f}, expected={expected_large:.4f}")
    results["obj5_edge_case_ok"] = abs(u_large - expected_large) < 1e-6

    # -----------------------------------------------------------------------
    # Objective 6: Convergence study
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 6: Convergence study")
    print("="*60)
    u_conv = 1.0
    target_Dg = float(Dg_inf_exp_closed_form(np.array([u_conv]), MU, LAM, C, K)[0])
    print(f"Target D_g({u_conv}) = {target_Dg:.6f}")

    conv_results = convergence_study(
        B_sizes=B_SIZES,
        n_reps=N_REPS_CONVERGENCE,
        u_test=u_conv,
        lam=LAM, mu=MU, c=C, k=K,
        horizon=FINITE_T,
        seed=SEED,
        target_Dg=target_Dg,
    )
    print(f"\n{'B':>8} {'mean':>10} {'std':>10} {'bias':>10} {'rmse':>10}")
    for B, r in conv_results.items():
        print(f"{B:>8d} {r['mean']:>10.4f} {r['std']:>10.4f} "
              f"{r['bias']:>10.4f} {r['rmse']:>10.4f}")
    results["obj6_convergence"] = conv_results
    _plot_convergence(conv_results)

    # -----------------------------------------------------------------------
    # Objective 7-8: Method 1 and Method 2 in multi-line settings
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 7-8: Method 1 and Method 2 objectives")
    print("="*60)
    rng2 = np.random.default_rng(SEED + 1)
    # Simulate two-line maxima with independent exponential claims
    maxima_2line_A = _simulate_two_line_independent(n_paths=BASE_B, rng=rng2)

    u_vec_test = np.array([rho_target * 0.6, rho_target * 0.6])
    m1_id = estimate_method1(u_vec_test, maxima_2line_A)
    m2_id = estimate_method2(u_vec_test, maxima_2line_A)
    m1_g = estimate_method1(u_vec_test, maxima_2line_A, g=g)
    m2_g = estimate_method2(u_vec_test, maxima_2line_A, g=g)
    print(f"Method 1 (identity): {m1_id:.4f}, (g=x^0.5): {m1_g:.4f}")
    print(f"Method 2 (identity): {m2_id:.4f}, (g=x^0.5): {m2_g:.4f}")
    results["obj7_m1_identity"] = m1_id
    results["obj7_m2_identity"] = m2_id

    # -----------------------------------------------------------------------
    # Objective 9: Dependence validation
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 9: Dependence validation (Method 1 invariant, Method 2 changes)")
    print("="*60)
    maxima_2line_dep = _simulate_two_line_dependent(n_paths=BASE_B, rng=np.random.default_rng(SEED + 2))

    m1_ind = estimate_method1(u_vec_test, maxima_2line_A)
    m2_ind = estimate_method2(u_vec_test, maxima_2line_A)

    # Permute second line to create independence-stressed version with same marginals
    maxima_2line_A_perm = maxima_2line_A.copy()
    maxima_2line_A_perm[:, 1] = np.random.default_rng(SEED + 3).permutation(maxima_2line_A[:, 1])

    m1_perm = estimate_method1(u_vec_test, maxima_2line_A_perm)
    m2_perm = estimate_method2(u_vec_test, maxima_2line_A_perm)

    print(f"Method 1 (original): {m1_ind:.6f}")
    print(f"Method 1 (permuted): {m1_perm:.6f}")
    print(f"Method 1 diff: {abs(m1_ind - m1_perm):.2e}  (should be ~0 by marginal invariance)")
    print(f"Method 2 (original): {m2_ind:.6f}")
    print(f"Method 2 (permuted): {m2_perm:.6f}")
    print(f"Method 2 diff: {abs(m2_ind - m2_perm):.4f}  (should differ)")

    results["obj9_m1_invariance_ok"] = abs(m1_ind - m1_perm) < 0.01
    results["obj9_m2_changes"] = abs(m2_ind - m2_perm) > 0.001

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_tail_comparison(v_grid, psi_hat, psi_fn)
    _plot_dg_vs_threshold(maxima_large, g)

    return results


def _simulate_two_line_independent(n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate two-line maxima with independent Exp(1) claims, rate=0.5, c=0.75."""
    m1 = simulate_path_maxima(n_paths, LAM, MU, C, FINITE_T, rng=rng)
    m2 = simulate_path_maxima(n_paths, LAM, MU, C, FINITE_T, rng=rng)
    return np.stack([m1, m2], axis=1)


def _simulate_two_line_dependent(n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate two-line maxima with positive dependence (common Poisson events)."""
    maxima = np.zeros((n_paths, 2))
    lam_total = LAM * 2  # higher intensity for common events
    for b in range(n_paths):
        N = rng.poisson(lam_total * FINITE_T)
        if N == 0:
            continue
        times = np.sort(rng.uniform(0, FINITE_T, N))
        Y1 = rng.exponential(MU, N)
        # Line 2 positively correlated: mix of independent and shared claims
        Y2 = 0.7 * Y1 + 0.3 * rng.exponential(MU, N)
        path1 = np.cumsum(Y1) - C * times
        path2 = np.cumsum(Y2) - C * times
        maxima[b, 0] = max(0.0, float(np.max(path1)))
        maxima[b, 1] = max(0.0, float(np.max(path2)))
    return maxima


def _plot_convergence(conv_results):
    Bs = list(conv_results.keys())
    rmses = [conv_results[B]["rmse"] for B in Bs]
    stds = [conv_results[B]["std"] for B in Bs]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(Bs, rmses, "bo-", lw=2, label="RMSE")
    ax.loglog(Bs, stds, "rs--", lw=2, label="Std Dev")
    # Reference O(1/sqrt(B)) line
    B0 = Bs[0]
    ref = rmses[0] * np.sqrt(B0 / np.array(Bs))
    ax.loglog(Bs, ref, "k:", lw=1.5, label=r"$O(B^{-1/2})$")
    ax.set_xlabel("Number of paths B")
    ax.set_ylabel(r"RMSE / Std of $\hat{\mathcal{D}}_g(u)$")
    ax.set_title(r"MC Convergence of $\hat{\mathcal{D}}_g(u)$ Estimator")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_convergence.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp2_convergence.png'}")


def _plot_tail_comparison(v_grid, psi_hat, psi_fn):
    psi_exact = psi_fn(v_grid)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(v_grid, psi_exact, "b-", lw=2, label="Analytical ruin tail")
    ax.semilogy(v_grid, np.maximum(psi_hat, 1e-12), "r--", lw=2, label="Empirical tail (MC)")
    ax.set_xlabel("v (threshold)")
    ax.set_ylabel(r"$\hat{\psi}(v) = P(M > v)$")
    ax.set_title("Empirical vs. Analytical Exceedance Tail")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_tail_comparison.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp2_tail_comparison.png'}")


def _plot_dg_vs_threshold(maxima, g):
    u_grid = np.linspace(0, float(np.percentile(maxima, 95)), 60)
    g_id = lambda x: np.asarray(x, dtype=float)
    sorted_m = np.sort(maxima)
    Dg_id = estimate_Dg_identity_grid(u_grid, maxima)
    Dg_g = estimate_Dg_ordered_grid(u_grid, sorted_m, g)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(u_grid, Dg_id, "b-", lw=2, label="Identity distortion $g(x)=x$")
    ax.plot(u_grid, Dg_g, "r--", lw=2, label=r"PH distortion $g(x)=x^{0.5}$")
    ax.set_xlabel("u (reserve level)")
    ax.set_ylabel(r"$\hat{\mathcal{D}}_g(u)$")
    ax.set_title(r"Estimated $\hat{\mathcal{D}}_g(u)$ vs. Threshold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_dg_vs_threshold.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp2_dg_vs_threshold.png'}")


if __name__ == "__main__":
    results = run_exp2()
    print("\n" + "="*60)
    print("Experiment 2 complete.")
    print("="*60)
