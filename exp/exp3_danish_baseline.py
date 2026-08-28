"""
Experiment 3: Danish empirical baseline replication.

Replicates the paper's main empirical illustration using a synthetic proxy for
the Danish multi-line fire insurance data (Building, Contents, Profits).

Produces: allocation optimization, 0.5%-optimal regions, comparator analysis,
holdout diagnostics, and simplex visualizations.

Run: python exp/exp3_danish_baseline.py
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

from src.danish_model import (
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
    holdout_diagnostics,
    PAPER_U_REF,
    PAPER_C_BUILD,
    PAPER_C_CONT,
    PAPER_C_PROF,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_PATHS = 50000
SEED = 3000


def run_exp3() -> dict:
    rng = np.random.default_rng(SEED)
    results = {}

    # -----------------------------------------------------------------------
    # Step 1-2: Load and validate data
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Step 1-2: Load and validate data")
    print("="*60)
    df = load_danish_data(csv_path=None, seed=2024)
    train, holdout = validate_and_split(df)

    results["n_total"] = len(df)
    results["n_train"] = len(train)
    results["n_holdout"] = len(holdout)

    # -----------------------------------------------------------------------
    # Step 3: Fit mixed-Poisson count model
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Step 3: Fit mixed-Poisson count model")
    print("="*60)
    count_params = fit_mixed_poisson(train)
    results["count_params"] = count_params

    # -----------------------------------------------------------------------
    # Steps 4-5: Compute funding rates
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Steps 4-5: Funding rates")
    print("="*60)
    funding = compute_funding_rates(train, count_params)
    results["funding"] = funding

    # -----------------------------------------------------------------------
    # Steps 6-7: Simulate one-year paths and compute maxima
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Steps 6-7: Simulate {N_PATHS} predictive paths")
    print("="*60)
    maxima = simulate_multiline_maxima(
        train, count_params, funding, n_paths=N_PATHS, horizon=1.0, rng=rng
    )
    print(f"Maxima matrix shape: {maxima.shape}")
    print(f"Mean M_Build: {np.mean(maxima[:,0]):.2f}")
    print(f"Mean M_Cont:  {np.mean(maxima[:,1]):.2f}")
    print(f"Mean M_Prof:  {np.mean(maxima[:,2]):.2f}")
    print(f"Mean M_Pool:  {np.mean(maxima[:,3]):.2f}")

    # -----------------------------------------------------------------------
    # Step 8: Reference budget
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Step 8: Reference reserve budget")
    print("="*60)
    U_ref, U_ref_se = compute_reference_budget(maxima)
    results["U_ref"] = U_ref
    results["U_ref_se"] = U_ref_se

    # -----------------------------------------------------------------------
    # Step 9: Method 1 optimization
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Step 9: Method 1 optimization")
    print("="*60)
    res_m1 = optimize_method1(U_ref, maxima)
    q_m1 = res_m1["shares"]
    obj_m1 = res_m1["objective"]
    print(f"Method 1 optimal shares: B={100*q_m1[0]:.1f}%, C={100*q_m1[1]:.1f}%, P={100*q_m1[2]:.1f}%")
    print(f"  [targets: ~41.4% / ~47.3% / ~11.3%]")
    print(f"Method 1 objective: {obj_m1:.4f}")
    results["method1"] = res_m1

    # -----------------------------------------------------------------------
    # Step 10: Method 2 optimization
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Step 10: Method 2 optimization")
    print("="*60)
    res_m2 = optimize_method2(U_ref, maxima)
    q_m2 = res_m2["shares"]
    obj_m2 = res_m2["objective"]
    print(f"Method 2 optimal shares: B={100*q_m2[0]:.1f}%, C={100*q_m2[1]:.1f}%, P={100*q_m2[2]:.1f}%")
    print(f"  [targets: ~44.7% / ~47.5% / ~7.8%]")
    print(f"Method 2 objective: {obj_m2:.4f}")
    results["method2"] = res_m2

    # -----------------------------------------------------------------------
    # Step 11: Comparator allocations
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Step 11: Comparator allocations")
    print("="*60)
    q_equal = np.array([1/3, 1/3, 1/3])
    ec_shares = np.array([funding["share_B"], funding["share_C"], funding["share_P"]])

    # Method 1 comparators
    obj_m1_equal = method1_objective(q_equal, U_ref, maxima)
    obj_m1_ec = method1_objective(ec_shares, U_ref, maxima)
    m1_equal_pct = 100 * (obj_m1_equal - obj_m1) / obj_m1
    m1_ec_pct = 100 * (obj_m1_ec - obj_m1) / obj_m1
    print(f"Method 1 comparators:")
    print(f"  Equal split increase:   {m1_equal_pct:.1f}%  [target: ~7.1%]")
    print(f"  Exp-cost split increase:{m1_ec_pct:.1f}%   [target: ~1.7%]")

    # Method 2 comparators
    obj_m2_equal = method2_objective(q_equal, U_ref, maxima)
    obj_m2_ec = method2_objective(ec_shares, U_ref, maxima)
    m2_equal_pct = 100 * (obj_m2_equal - obj_m2) / obj_m2
    m2_ec_pct = 100 * (obj_m2_ec - obj_m2) / obj_m2
    print(f"Method 2 comparators:")
    print(f"  Equal split increase:   {m2_equal_pct:.1f}%  [target: ~14.7%]")
    print(f"  Exp-cost split increase:{m2_ec_pct:.1f}%   [target: ~1.9%]")

    results["comparators"] = {
        "m1_equal_pct": m1_equal_pct,
        "m1_ec_pct": m1_ec_pct,
        "m2_equal_pct": m2_equal_pct,
        "m2_ec_pct": m2_ec_pct,
    }

    # -----------------------------------------------------------------------
    # Step 12: Near-optimal regions
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Step 12: 0.5%-optimal coordinate projections")
    print("="*60)
    near_m1 = compute_near_optimal_projections(U_ref, maxima, res_m1, method="method1", rel_tol=0.005, n_grid=80)
    near_m2 = compute_near_optimal_projections(U_ref, maxima, res_m2, method="method2", rel_tol=0.005, n_grid=80)

    print(f"Method 1 near-optimal projections (%):")
    print(f"  Building: [{100*near_m1['q1_range'][0]:.1f}, {100*near_m1['q1_range'][1]:.1f}]  [target: ~33.8-49.0]")
    print(f"  Contents: [{100*near_m1['q2_range'][0]:.1f}, {100*near_m1['q2_range'][1]:.1f}]  [target: ~39.9-54.9]")
    print(f"  Profits:  [{100*near_m1['q3_range'][0]:.1f}, {100*near_m1['q3_range'][1]:.1f}]  [target: ~7.2-16.5]")

    print(f"Method 2 near-optimal projections (%):")
    print(f"  Building: [{100*near_m2['q1_range'][0]:.1f}, {100*near_m2['q1_range'][1]:.1f}]  [target: ~39.6-50.2]")
    print(f"  Contents: [{100*near_m2['q2_range'][0]:.1f}, {100*near_m2['q2_range'][1]:.1f}]  [target: ~42.5-52.6]")
    print(f"  Profits:  [{100*near_m2['q3_range'][0]:.1f}, {100*near_m2['q3_range'][1]:.1f}]  [target: ~4.0-10.9]")

    results["near_opt_m1"] = near_m1
    results["near_opt_m2"] = near_m2

    # -----------------------------------------------------------------------
    # Step 13: Holdout diagnostics
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Step 13: Holdout diagnostics")
    print("="*60)
    diag = holdout_diagnostics(holdout, count_params, funding, maxima[:, 3])
    results["holdout_diagnostics"] = diag

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_simplex(maxima, U_ref, res_m1, res_m2, q_equal, ec_shares)
    _plot_running_maxima_distribution(maxima)

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    _print_summary_table(results)

    return results


def _print_summary_table(results):
    rows = [
        ["Training events", results["n_train"], PAPER_C_BUILD],
        ["Count mean", f"{results['count_params']['lambda_hat']:.1f}", "190.4"],
        ["Count variance", f"{results['count_params']['var_hat']:.1f}", "930.3"],
        ["Alpha (shape)", f"{results['count_params']['alpha_hat']:.1f}", "49.0"],
        ["U_ref (M DKK)", f"{results['U_ref']:.2f}", "81.12"],
        ["U_ref SE", f"{results['U_ref_se']:.2f}", "0.47"],
        ["Method 1 Build%", f"{100*results['method1']['shares'][0]:.1f}", "41.4"],
        ["Method 1 Cont%", f"{100*results['method1']['shares'][1]:.1f}", "47.3"],
        ["Method 1 Prof%", f"{100*results['method1']['shares'][2]:.1f}", "11.3"],
        ["Method 2 Build%", f"{100*results['method2']['shares'][0]:.1f}", "44.7"],
        ["Method 2 Cont%", f"{100*results['method2']['shares'][1]:.1f}", "47.5"],
        ["Method 2 Prof%", f"{100*results['method2']['shares'][2]:.1f}", "7.8"],
        ["M1 equal incr%", f"{results['comparators']['m1_equal_pct']:.1f}", "7.1"],
        ["M1 EC incr%", f"{results['comparators']['m1_ec_pct']:.1f}", "1.7"],
        ["M2 equal incr%", f"{results['comparators']['m2_equal_pct']:.1f}", "14.7"],
        ["M2 EC incr%", f"{results['comparators']['m2_ec_pct']:.1f}", "1.9"],
    ]
    df_summary = pd.DataFrame(rows, columns=["Metric", "Replicated", "Target"])
    print(df_summary.to_string(index=False))
    df_summary.to_csv(RESULTS_DIR / "exp3_summary.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'exp3_summary.csv'}")


def _plot_simplex(maxima, U_ref, res_m1, res_m2, q_equal, ec_shares):
    """Plot simplex heatmaps for Method 1 and Method 2."""
    n_grid = 60
    q1_vals = np.linspace(0, 1, n_grid)
    q2_vals = np.linspace(0, 1, n_grid)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    titles = ["Method 1", "Method 2"]
    opt_shares = [res_m1["shares"], res_m2["shares"]]

    for ax, title, opt_q in zip(axes, titles, opt_shares):
        Z = np.full((n_grid, n_grid), np.nan)
        for i, q1 in enumerate(q1_vals):
            for j, q2 in enumerate(q2_vals):
                q3 = 1.0 - q1 - q2
                if q3 >= -1e-8:
                    q = np.array([q1, q2, max(0, q3)])
                    if title == "Method 1":
                        Z[j, i] = method1_objective(q, U_ref, maxima)
                    else:
                        Z[j, i] = method2_objective(q, U_ref, maxima)

        im = ax.contourf(q1_vals, q2_vals, Z, levels=20, cmap="viridis_r")
        plt.colorbar(im, ax=ax, label="Objective value")
        ax.scatter(*opt_q[:2], color="red", s=100, marker="*", zorder=5, label="Optimum")
        ax.scatter(*q_equal[:2], color="white", s=60, marker="o", zorder=5, label="Equal")
        ax.scatter(*ec_shares[:2], color="yellow", s=60, marker="^", zorder=5, label="Exp-cost")
        ax.set_xlabel("Building share $q_B$")
        ax.set_ylabel("Contents share $q_C$")
        ax.set_title(f"{title} Objective on 2-Simplex")
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_simplex_heatmaps.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp3_simplex_heatmaps.png'}")


def _plot_running_maxima_distribution(maxima):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    labels = ["Building", "Contents", "Profits", "Pooled"]
    for i, (ax, lbl) in enumerate(zip(axes, labels)):
        ax.hist(maxima[:, i], bins=60, density=True, alpha=0.7, color=f"C{i}")
        ax.axvline(np.mean(maxima[:, i]), color="red", ls="--", lw=1.5, label=f"Mean={np.mean(maxima[:,i]):.1f}")
        ax.set_title(f"{lbl} Running Maximum")
        ax.set_xlabel("M (M DKK)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_maxima_distributions.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp3_maxima_distributions.png'}")


if __name__ == "__main__":
    results = run_exp3()
    print("\n" + "="*60)
    print("Experiment 3 complete.")
    print("="*60)
