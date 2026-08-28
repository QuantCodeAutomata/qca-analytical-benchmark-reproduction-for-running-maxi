"""
Experiment 4: Sensitivity analysis for Danish reserve allocation.

Runs six sensitivity scenarios (A-F) and compares allocation results to the
baseline at the fixed reserve budget U_ref.

Run: python exp/exp4_sensitivity.py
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
    PAPER_U_REF,
)
from src.sensitivity import (
    simulate_scenario_poisson,
    simulate_scenario_uniform_timing,
    prepare_scenario_c_data,
    simulate_scenario_increased_funding,
    apply_independence_stress,
    apply_reverse_rank_profits,
    run_sensitivity_scenario,
    verify_marginal_invariance,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_PATHS = 50000
SEED = 4000


def run_exp4() -> dict:
    rng = np.random.default_rng(SEED)
    results = {}

    # -----------------------------------------------------------------------
    # Load baseline data (same as Exp3)
    # -----------------------------------------------------------------------
    print("Loading and preparing baseline data...")
    df = load_danish_data(csv_path=None, seed=2024)
    train, holdout = validate_and_split(df)
    count_params = fit_mixed_poisson(train)
    funding = compute_funding_rates(train, count_params)

    # Baseline simulation (same seed as exp3 for comparability)
    print(f"\nSimulating {N_PATHS} baseline paths...")
    maxima_baseline = simulate_multiline_maxima(
        train, count_params, funding, n_paths=N_PATHS, horizon=1.0,
        rng=np.random.default_rng(3000)
    )
    U_ref, _ = compute_reference_budget(maxima_baseline)

    # Use paper's reference budget for split comparisons (or reproduced estimate)
    U_split = U_ref
    print(f"\nFixed split budget U_ref = {U_split:.2f} M DKK")

    # Baseline allocation for comparison
    baseline = run_sensitivity_scenario("Baseline", maxima_baseline, U_split)
    results["baseline"] = baseline

    # -----------------------------------------------------------------------
    # Scenario A: Simple Poisson count model
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Scenario A: Poisson count model")
    print("="*60)
    maxima_A = simulate_scenario_poisson(train, count_params, funding, N_PATHS,
                                          rng=np.random.default_rng(SEED + 1))
    res_A = run_sensitivity_scenario("A: Poisson", maxima_A, U_split)
    results["scenario_A"] = res_A

    # -----------------------------------------------------------------------
    # Scenario B: Uniform within-year timing
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Scenario B: Uniform timing")
    print("="*60)
    maxima_B = simulate_scenario_uniform_timing(train, count_params, funding, N_PATHS,
                                                 rng=np.random.default_rng(SEED + 2))
    res_B = run_sensitivity_scenario("B: Uniform Timing", maxima_B, U_split)
    results["scenario_B"] = res_B

    # -----------------------------------------------------------------------
    # Scenario C: Omit largest training event
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Scenario C: Omit largest training event")
    print("="*60)
    train_reduced, omitted = prepare_scenario_c_data(train)
    count_C = fit_mixed_poisson(train_reduced)
    funding_C = compute_funding_rates(train_reduced, count_C)
    maxima_C = simulate_multiline_maxima(
        train_reduced, count_C, funding_C, n_paths=N_PATHS, horizon=1.0,
        rng=np.random.default_rng(SEED + 3)
    )
    U_ref_C, _ = compute_reference_budget(maxima_C)
    print(f"Pooled EMD after omission: {U_ref_C:.2f}  [baseline: {U_ref:.2f}; target: ~69.0]")
    # Split comparison at fixed baseline budget
    res_C = run_sensitivity_scenario("C: Omit Largest", maxima_C, U_split)
    results["scenario_C"] = res_C
    results["U_ref_C"] = U_ref_C

    # -----------------------------------------------------------------------
    # Scenario D: 5% funding rate increase
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Scenario D: +5% funding rates")
    print("="*60)
    maxima_D = simulate_scenario_increased_funding(
        train, count_params, funding, funding_multiplier=1.05,
        n_paths=N_PATHS, rng=np.random.default_rng(SEED + 4)
    )
    res_D = run_sensitivity_scenario("D: +5% Funding", maxima_D, U_split)
    results["scenario_D"] = res_D

    # -----------------------------------------------------------------------
    # Scenario E: Independence stress (marginal-preserving)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Scenario E: Independence stress")
    print("="*60)
    maxima_E = apply_independence_stress(maxima_baseline, rng=np.random.default_rng(SEED + 5))
    res_E = run_sensitivity_scenario("E: Independence", maxima_E, U_split)
    results["scenario_E"] = res_E

    # Verify Method 1 invariance
    print("\nVerifying marginal invariance (Method 1 should be unchanged):")
    inv_check = verify_marginal_invariance(maxima_baseline, maxima_E, U_split)
    results["invariance_check_E"] = inv_check

    # -----------------------------------------------------------------------
    # Scenario F: Reverse-rank Profits coupling
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Scenario F: Reverse-rank Profits coupling")
    print("="*60)
    maxima_F = apply_reverse_rank_profits(maxima_baseline, rng=np.random.default_rng(SEED + 6))
    res_F = run_sensitivity_scenario("F: Reverse Profits", maxima_F, U_split)
    results["scenario_F"] = res_F

    # Verify marginal invariance for Profits under Scenario F
    print("\nVerifying marginal invariance under Scenario F:")
    inv_check_F = verify_marginal_invariance(maxima_baseline, maxima_F, U_split)
    results["invariance_check_F"] = inv_check_F

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("SENSITIVITY SUMMARY TABLE")
    print("="*60)
    _print_sensitivity_table(results)
    _plot_sensitivity(results)

    return results


def _print_sensitivity_table(results):
    scenarios = ["baseline", "scenario_A", "scenario_B", "scenario_C",
                 "scenario_D", "scenario_E", "scenario_F"]
    labels = ["Baseline", "A: Poisson", "B: Unif Timing", "C: Omit Largest",
              "D: +5% Funding", "E: Independence", "F: Rev-Rank Prof"]

    rows = []
    for label, key in zip(labels, scenarios):
        r = results[key]
        m1 = r["method1_shares"]
        m2 = r["method2_shares"]
        rows.append({
            "Scenario": label,
            "M1 Build%": f"{100*m1[0]:.1f}",
            "M1 Cont%": f"{100*m1[1]:.1f}",
            "M1 Prof%": f"{100*m1[2]:.1f}",
            "M2 Build%": f"{100*m2[0]:.1f}",
            "M2 Cont%": f"{100*m2[1]:.1f}",
            "M2 Prof%": f"{100*m2[2]:.1f}",
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(RESULTS_DIR / "exp4_sensitivity_table.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'exp4_sensitivity_table.csv'}")

    # Target comparison notes
    print("\nTarget comparison notes:")
    print("  D: +5% funding -> Method 2 target: ~40.7/49.9/9.4")
    print("  E: Independence -> Method 2 target: ~43.9/48.4/7.8 (Method 1 unchanged)")
    print("  F: Rev-rank Prof -> Method 2 target: ~37.0/40.4/22.6")


def _plot_sensitivity(results):
    scenarios = ["Baseline", "A", "B", "C", "D", "E", "F"]
    keys = ["baseline", "scenario_A", "scenario_B", "scenario_C",
            "scenario_D", "scenario_E", "scenario_F"]

    m1_B = [100 * results[k]["method1_shares"][0] for k in keys]
    m1_C = [100 * results[k]["method1_shares"][1] for k in keys]
    m1_P = [100 * results[k]["method1_shares"][2] for k in keys]
    m2_B = [100 * results[k]["method2_shares"][0] for k in keys]
    m2_C = [100 * results[k]["method2_shares"][1] for k in keys]
    m2_P = [100 * results[k]["method2_shares"][2] for k in keys]

    x = np.arange(len(scenarios))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, (B_data, C_data, P_data), title in zip(
        axes,
        [(m1_B, m1_C, m1_P), (m2_B, m2_C, m2_P)],
        ["Method 1 Allocation Shares", "Method 2 Allocation Shares"]
    ):
        ax.bar(x - width, B_data, width, label="Building", color="steelblue")
        ax.bar(x, C_data, width, label="Contents", color="darkorange")
        ax.bar(x + width, P_data, width, label="Profits", color="green")
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=15, ha="right")
        ax.set_ylabel("Allocation Share (%)")
        ax.set_title(title)
        ax.legend()
        ax.set_ylim(0, 70)
        ax.axhline(33.33, color="gray", ls=":", lw=1, label="Equal (33.3%)")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_sensitivity_allocations.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp4_sensitivity_allocations.png'}")

    # Method 1 vs Method 2 Profits share comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(scenarios, m1_P, "bo-", lw=2, ms=8, label="Method 1 Profits%")
    ax.plot(scenarios, m2_P, "rs--", lw=2, ms=8, label="Method 2 Profits%")
    ax.axhline(7.2, color="blue", ls=":", lw=1, alpha=0.5, label="M1 baseline target")
    ax.axhline(7.8, color="red", ls=":", lw=1, alpha=0.5, label="M2 baseline target")
    ax.set_ylabel("Profits Allocation Share (%)")
    ax.set_title("Profits Share: Method 1 vs Method 2 Across Scenarios")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_profits_share_sensitivity.png", dpi=120)
    plt.close()
    print(f"Saved: {RESULTS_DIR / 'exp4_profits_share_sensitivity.png'}")


if __name__ == "__main__":
    results = run_exp4()
    print("\n" + "="*60)
    print("Experiment 4 complete.")
    print("="*60)
