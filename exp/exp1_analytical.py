"""
Experiment 1: Analytical benchmark reproduction for running-maximum reserve measures.

Reproduces closed-form results, verifies numerical integration, tests inversion
formulas, validates Lambert W proportional-tolerance capital, Method 1 two-line
allocation, and dependence sensitivity benchmark.

Run: python exp/exp1_analytical.py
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
    identity_distortion,
    Dg_inf_exp_closed_form,
    Dg_from_tail,
    Dg_grid,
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
    benchmark_table_exp,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Benchmark parameter sets
# ---------------------------------------------------------------------------
PARAMS = {
    "mu": 1.0,    # mean claim size
    "lam": 0.5,   # arrival intensity
    "c": 0.75,    # funding rate (satisfies net-profit: 0.75 > 0.5)
    "k": 0.5,     # proportional-hazard exponent
}
# Adjustment coefficient: R = (1/mu)*(1 - lam*mu/c)
R = (1.0 / PARAMS["mu"]) * (1.0 - PARAMS["lam"] * PARAMS["mu"] / PARAMS["c"])
print(f"Parameters: mu={PARAMS['mu']}, lam={PARAMS['lam']}, c={PARAMS['c']}, k={PARAMS['k']}")
print(f"Adjustment coefficient R = {R:.6f}")
print(f"p0 = 1 - mu*R = {1 - PARAMS['mu']*R:.6f}")


def run_exp1() -> dict:
    mu, lam, c, k = PARAMS["mu"], PARAMS["lam"], PARAMS["c"], PARAMS["k"]
    results = {}

    # -----------------------------------------------------------------------
    # Objective 1: Verify D_g^(infty)(u) closed form vs. numerical
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 1: Closed-form D_g^(infty)(u) vs. numerical integration")
    print("="*60)
    u_grid_fine = np.linspace(-2, 10, 300)
    psi = cramerlundberg_ruin_tail(mu, lam, c)
    g = proportional_hazard_distortion(k)

    Dg_cf = Dg_inf_exp_closed_form(u_grid_fine, mu, lam, c, k)
    Dg_num = Dg_grid(u_grid_fine, psi, g, upper_bound=300.0)
    max_err = float(np.max(np.abs(Dg_cf - Dg_num)))
    print(f"Max absolute error (closed form vs. numerical): {max_err:.2e}")
    results["obj1_max_abs_error"] = max_err

    # -----------------------------------------------------------------------
    # Objective 2: Zero-reserve risk measure
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 2: Zero-reserve risk measure rho_g^(infty)")
    print("="*60)
    rho_cf = zero_reserve_risk_measure(mu, lam, c, k)
    rho_num = Dg_from_tail(0.0, psi, g, upper_bound=300.0)
    print(f"Closed form rho = {rho_cf:.8f}")
    print(f"Numerical rho   = {rho_num:.8f}")
    print(f"Absolute error  = {abs(rho_cf - rho_num):.2e}")
    results["obj2_rho_cf"] = rho_cf
    results["obj2_rho_num"] = rho_num
    results["obj2_abs_error"] = abs(rho_cf - rho_num)

    # -----------------------------------------------------------------------
    # Objective 3: Fixed-tolerance capital inversion
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 3: Fixed-tolerance capital inversion")
    print("="*60)
    A_values = [0.2 * rho_cf, 0.5 * rho_cf, rho_cf, 1.2 * rho_cf]
    obj3_rows = []
    for A in A_values:
        u_cf = fixed_tolerance_capital_closed_form(A, mu, lam, c, k)
        u_num = fixed_tolerance_capital_numerical(A, psi, g, upper_bound=300.0)
        err = abs(u_cf - u_num)
        obj3_rows.append({"A": A, "u_cf": u_cf, "u_num": u_num, "error": err})
        print(f"A={A:.4f}: u_cf={u_cf:.6f}, u_num={u_num:.6f}, err={err:.2e}")
    results["obj3_table"] = obj3_rows

    # -----------------------------------------------------------------------
    # Objective 4: Proportional-tolerance capital (Lambert W)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 4: Proportional-tolerance capital (Lambert W)")
    print("="*60)
    delta_values = [0.01, 0.05, 0.1, 0.5, 1.0]
    obj4_rows = []
    for delta in delta_values:
        u_lambert = proportional_tolerance_capital_lambert(delta, mu, lam, c, k)
        u_num = proportional_tolerance_capital_numerical(delta, psi, g, upper_bound=300.0)
        err = abs(u_lambert - u_num)
        obj4_rows.append({"delta": delta, "u_lambert": u_lambert, "u_num": u_num, "error": err})
        print(f"delta={delta}: u_lambert={u_lambert:.6f}, u_num={u_num:.6f}, err={err:.2e}")
    results["obj4_table"] = obj4_rows

    # -----------------------------------------------------------------------
    # Objective 5: Structural property validation
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 5: Structural property validation")
    print("="*60)
    u_grid_struct = np.linspace(-1, 8, 500)
    props = validate_structural_properties(u_grid_struct, psi, g, upper_bound=300.0)
    for key, val in props.items():
        print(f"  {key}: {val}")
    results["obj5_structural"] = props

    # -----------------------------------------------------------------------
    # Objective 6: Method 1 two-line allocation (Example 4.6)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 6: Method 1 two-line allocation (Example 4.6)")
    print("="*60)
    a1, a2, b_param, U_twoline = 2.0, 1.0, 1.0, 5.0
    opt = method1_twoline_optimizer(a1, a2, b_param, U_twoline)
    print(f"x* = {opt['x_star']:.6f}, u2* = {opt['u2_star']:.6f}")
    print(f"Objective at optimum: {opt['obj_star']:.8f}")
    print(f"Interior solution: {opt['interior']}")
    print(f"First-order condition error: {opt['foc_error']:.2e}")

    # Near-optimal interval
    x_lo, x_hi = method1_near_optimal_interval(a1, a2, b_param, U_twoline, rel_tol=0.005)
    print(f"0.5%-optimal interval: [{x_lo:.4f}, {x_hi:.4f}]")

    # Verify: evaluated at non-optimal point
    u1_equal = U_twoline / 2.0
    obj_equal = method1_twoline_objective(u1_equal, a1, a2, b_param, U_twoline)
    rel_increase = (obj_equal - opt["obj_star"]) / opt["obj_star"]
    print(f"Equal split objective: {obj_equal:.8f}, relative increase: {rel_increase:.4f}")

    results["obj6_x_star"] = opt["x_star"]
    results["obj6_obj_star"] = opt["obj_star"]
    results["obj6_foc_error"] = opt["foc_error"]
    results["obj6_near_opt_interval"] = [x_lo, x_hi]
    results["obj6_equal_split_increase"] = rel_increase

    # -----------------------------------------------------------------------
    # Objective 7: Dependence sensitivity (Example 4.7)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Objective 7: Dependence sensitivity (Example 4.7)")
    print("="*60)
    p, q, m_dep, u1_ex, u2_ex = 0.3, 0.25, 0.15, 1.0, 1.0
    scen = construct_bivariate_scenario(p, q, m_dep, u1_ex, u2_ex)
    print(f"Method 1 (both models): {scen['method1']:.6f}")
    print(f"Method 2, Model A (independent):  {scen['method2_model_A']:.6f}")
    print(f"Method 2, Model B (dependent):    {scen['method2_model_B']:.6f}")
    print(f"Method 1 invariant: {scen['method1_invariant']}")
    print(f"Method 2 changes:   {scen['method2_changes']}")
    results["obj7"] = scen

    # -----------------------------------------------------------------------
    # Full benchmark table
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Full benchmark table")
    print("="*60)
    u_grid_bench = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
    bench = benchmark_table_exp(
        mu=mu, lam=lam, c=c, k=k,
        u_grid=u_grid_bench,
        A_tolerance=0.3 * rho_cf,
        delta_proportional=0.1,
        upper_bound=300.0,
    )
    print(f"R = {bench['R']:.6f}, p0 = {bench['p0']:.6f}, C = {bench['C']:.6f}")
    print(f"D_g max abs error:   {bench['Dg_max_abs_error']:.2e}")
    print(f"rho_g abs error:     {bench['rho_abs_error']:.2e}")
    print(f"u_A abs error:       {bench['u_A_abs_error']:.2e}")
    print(f"u_delta abs error:   {bench['u_delta_abs_error']:.2e}")
    results["benchmark"] = {k2: (float(v) if isinstance(v, (float, np.floating)) else v)
                             for k2, v in bench.items()
                             if not isinstance(v, np.ndarray)}

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_dg_comparison(u_grid_fine, Dg_cf, Dg_num)
    _plot_structural_properties(u_grid_struct, psi, g)
    _plot_method1_twoline(a1, a2, b_param, U_twoline, opt)

    return results


def _plot_dg_comparison(u_grid, Dg_cf, Dg_num):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(u_grid, Dg_cf, "b-", lw=2, label="Closed form")
    ax1.plot(u_grid, Dg_num, "r--", lw=1.5, label="Numerical integration")
    ax1.set_xlabel("u (reserve level)")
    ax1.set_ylabel(r"$\mathcal{D}_g^{(\infty)}(u)$")
    ax1.set_title("Distorted EMD: Closed Form vs. Numerical")
    ax1.legend()
    ax1.set_xlim(-2, 8)
    ax1.set_ylim(0, None)
    ax1.grid(alpha=0.3)

    ax2.semilogy(u_grid[u_grid >= 0], np.abs(Dg_cf[u_grid >= 0] - Dg_num[u_grid >= 0]) + 1e-16)
    ax2.set_xlabel("u")
    ax2.set_ylabel("Absolute error")
    ax2.set_title("Numerical Integration Error (u >= 0)")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_dg_comparison.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp1_dg_comparison.png'}")


def _plot_structural_properties(u_grid, psi, g):
    Dg = Dg_grid(u_grid, psi, g, upper_bound=300.0)
    # Numerical derivative
    du = np.diff(u_grid)
    fd_deriv = np.diff(Dg) / du
    analytic_deriv = -g(psi(u_grid[:-1]))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(u_grid, Dg, "b-", lw=2)
    axes[0].set_title(r"$\mathcal{D}_g(u)$ — Nonincreasing & Convex")
    axes[0].set_xlabel("u"); axes[0].set_ylabel(r"$\mathcal{D}_g(u)$")
    axes[0].grid(alpha=0.3)

    axes[1].plot(u_grid[:-1], fd_deriv, "b-", lw=2, label="Finite difference")
    axes[1].plot(u_grid[:-1], analytic_deriv, "r--", lw=2, label=r"$-g(\psi(u))$")
    axes[1].set_title("Derivative: FD vs. Analytic")
    axes[1].set_xlabel("u"); axes[1].legend(); axes[1].grid(alpha=0.3)

    # Second differences (should be >= 0 for convexity)
    d2 = np.diff(fd_deriv)
    axes[2].plot(u_grid[1:-1], d2, "g-", lw=1.5)
    axes[2].axhline(0, color="k", lw=0.8, ls="--")
    axes[2].set_title("Second Differences (Convexity Check)")
    axes[2].set_xlabel("u"); axes[2].set_ylabel(r"$\Delta^2 \mathcal{D}_g$")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_structural_properties.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp1_structural_properties.png'}")


def _plot_method1_twoline(a1, a2, b_param, U, opt):
    u1_vals = np.linspace(0, U, 300)
    obj_vals = np.array([method1_twoline_objective(u1, a1, a2, b_param, U) for u1 in u1_vals])
    x_star = opt["x_star"]
    obj_star = opt["obj_star"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(u1_vals, obj_vals, "b-", lw=2, label=r"$J_{marg}(u_1, U-u_1)$")
    ax.axvline(x_star, color="r", ls="--", lw=1.5, label=f"$x^*={x_star:.3f}$")
    ax.axhline((1.005) * obj_star, color="orange", ls=":", lw=1.5, label="0.5%-optimal threshold")
    ax.scatter([x_star], [obj_star], color="r", s=80, zorder=5)
    ax.set_xlabel(r"$u_1$")
    ax.set_ylabel("Objective")
    ax.set_title("Method 1 Two-Line Objective (Example 4.6)")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_method1_twoline.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp1_method1_twoline.png'}")


if __name__ == "__main__":
    results = run_exp1()
    print("\n" + "="*60)
    print("Experiment 1 complete.")
    print("="*60)
