"""
Sensitivity analysis for Danish reserve allocation.

Implements the six sensitivity scenarios:
  A: Poisson (vs. mixed-Poisson) count model
  B: Uniform within-year timing (vs. empirical)
  C: Largest-event omission
  D: 5% funding rate increase
  E: Marginal-preserving independence stress
  F: Reverse-rank Profits coupling stress

For each scenario, Method 1 and Method 2 allocations are computed at the
fixed baseline budget U_ref = 81.12 M DKK.

Custom — Context7 found no library equivalent; custom actuarial sensitivity code.
"""

from typing import Optional, Tuple, Dict
import numpy as np
import pandas as pd

from src.danish_model import (
    simulate_multiline_maxima,
    method1_objective,
    method2_objective,
    optimize_method1,
    optimize_method2,
    PAPER_U_REF,
)


# ---------------------------------------------------------------------------
# Scenario-specific simulation helpers
# ---------------------------------------------------------------------------

def simulate_scenario_poisson(
    train_df: pd.DataFrame,
    count_params: dict,
    funding: dict,
    n_paths: int = 50000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Scenario A: Replace mixed-Poisson with simple Poisson(lambda_hat).

    All other model components (severity, timing, funding) unchanged.
    """
    if rng is None:
        rng = np.random.default_rng(2024)

    lam = count_params["lambda_hat"]
    c_B, c_C, c_P = funding["c_B"], funding["c_C"], funding["c_P"]
    c_pool = c_B + c_C + c_P
    events_arr = train_df[["occ_frac", "Building", "Contents", "Profits"]].values
    N_train = len(events_arr)

    maxima = np.zeros((n_paths, 4))
    for b in range(n_paths):
        N_b = int(rng.poisson(lam))
        if N_b == 0:
            continue
        idx = rng.integers(0, N_train, size=N_b)
        ev = events_arr[idx]
        times = ev[:, 0]
        Y_B, Y_C, Y_P = ev[:, 1], ev[:, 2], ev[:, 3]

        order = np.argsort(times)
        times_s = times[order]
        cum_B = np.cumsum(Y_B[order]); cum_C = np.cumsum(Y_C[order]); cum_P = np.cumsum(Y_P[order])
        cum_pool = cum_B + cum_C + cum_P

        maxima[b, 0] = max(0.0, float(np.max(cum_B - c_B * times_s)))
        maxima[b, 1] = max(0.0, float(np.max(cum_C - c_C * times_s)))
        maxima[b, 2] = max(0.0, float(np.max(cum_P - c_P * times_s)))
        maxima[b, 3] = max(0.0, float(np.max(cum_pool - c_pool * times_s)))

    return maxima


def simulate_scenario_uniform_timing(
    train_df: pd.DataFrame,
    count_params: dict,
    funding: dict,
    n_paths: int = 50000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Scenario B: Replace empirical within-year times with Uniform(0,1) draws.

    Event severities (Building, Contents, Profits) are still resampled from
    training data, preserving cross-coverage dependence per event.
    Only the timing is replaced.
    """
    if rng is None:
        rng = np.random.default_rng(2024)

    alpha = count_params["alpha_hat"]
    lam = count_params["lambda_hat"]
    theta = count_params["theta_hat"]
    c_B, c_C, c_P = funding["c_B"], funding["c_C"], funding["c_P"]
    c_pool = c_B + c_C + c_P
    # Use only severity columns (drop timing)
    sev_arr = train_df[["Building", "Contents", "Profits"]].values
    N_train = len(sev_arr)

    maxima = np.zeros((n_paths, 4))
    for b in range(n_paths):
        lam_b = rng.gamma(shape=alpha, scale=theta)
        N_b = int(rng.poisson(lam_b))
        if N_b == 0:
            continue
        idx = rng.integers(0, N_train, size=N_b)
        ev = sev_arr[idx]
        # Uniform times (ignoring training occurrence times)
        times = np.sort(rng.uniform(0.0, 1.0, N_b))
        Y_B, Y_C, Y_P = ev[:, 0], ev[:, 1], ev[:, 2]

        cum_B = np.cumsum(Y_B); cum_C = np.cumsum(Y_C); cum_P = np.cumsum(Y_P)
        cum_pool = cum_B + cum_C + cum_P

        maxima[b, 0] = max(0.0, float(np.max(cum_B - c_B * times)))
        maxima[b, 1] = max(0.0, float(np.max(cum_C - c_C * times)))
        maxima[b, 2] = max(0.0, float(np.max(cum_P - c_P * times)))
        maxima[b, 3] = max(0.0, float(np.max(cum_pool - c_pool * times)))

    return maxima


def prepare_scenario_c_data(train_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Scenario C: Omit single largest training event (by total loss).

    Returns modified training data and the omitted event info.
    """
    total = train_df["Building"] + train_df["Contents"] + train_df["Profits"]
    idx_max = int(total.idxmax())
    largest_event = train_df.loc[idx_max]
    train_reduced = train_df.drop(index=idx_max).reset_index(drop=True)
    print(f"Scenario C: Omitting event at index {idx_max}, total={total[idx_max]:.2f} M DKK")
    print(f"  Year: {largest_event['year']}, B={largest_event['Building']:.1f}, "
          f"C={largest_event['Contents']:.1f}, P={largest_event['Profits']:.1f}")
    return train_reduced, largest_event.to_dict()


def simulate_scenario_increased_funding(
    train_df: pd.DataFrame,
    count_params: dict,
    funding: dict,
    funding_multiplier: float = 1.05,
    n_paths: int = 50000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Scenario D: Increase all funding rates by a factor (default 5%).
    """
    modified_funding = {
        k: v * funding_multiplier if k.startswith("c_") else v
        for k, v in funding.items()
    }
    # Recompute total and shares
    modified_funding["c_total"] = (modified_funding["c_B"] + modified_funding["c_C"] +
                                   modified_funding["c_P"])
    modified_funding["share_B"] = modified_funding["c_B"] / modified_funding["c_total"]
    modified_funding["share_C"] = modified_funding["c_C"] / modified_funding["c_total"]
    modified_funding["share_P"] = modified_funding["c_P"] / modified_funding["c_total"]

    return simulate_multiline_maxima(
        train_df, count_params, modified_funding, n_paths=n_paths, rng=rng
    )


def apply_independence_stress(maxima: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Scenario E: Marginal-preserving independence stress.

    Independently permute each line's maxima across scenarios, breaking
    cross-line dependence while exactly preserving each line's marginal
    distribution.

    This satisfies: marginal distribution of M_k is unchanged for each k.
    Method 1 (which uses only marginals) should remain identical.
    Method 2 (which uses joint) should change.

    Parameters
    ----------
    maxima : np.ndarray (B, 4)  Original maxima [B, C, P, Pool].
    rng    : Generator

    Returns
    -------
    maxima_ind : np.ndarray (B, 4)  Independence-stressed maxima.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    B = maxima.shape[0]
    maxima_ind = maxima.copy()
    for k in range(3):  # Permute B, C, P independently
        perm = rng.permutation(B)
        maxima_ind[:, k] = maxima[:, k][perm]
    # Recompute pooled max as sum of permuted lines (preserving additive structure)
    # Note: this is not exactly the same as pooling permuted paths,
    # but is the standard marginal-preserving recombination in this context.
    maxima_ind[:, 3] = maxima_ind[:, 0] + maxima_ind[:, 1] + maxima_ind[:, 2]
    return maxima_ind


def apply_reverse_rank_profits(
    maxima: np.ndarray, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """
    Scenario F: Severe reverse-rank coupling of Profits.

    Sort scenarios by Building + Contents (descending), then assign
    Profits maxima in reverse order (ascending by Profits severity).
    This creates an anti-monotone dependence: high B+C scenarios get
    low P maxima and vice versa.

    The marginal distribution of Profits is preserved exactly.

    Parameters
    ----------
    maxima : np.ndarray (B, 4)
    """
    maxima_rev = maxima.copy()
    # Sort Profits in ascending order, assign to scenarios sorted by B+C descending
    bc_score = maxima[:, 0] + maxima[:, 1]
    bc_rank = np.argsort(-bc_score)  # descending B+C
    p_sorted_asc = np.sort(maxima[:, 2])  # Profits ascending
    # Assign: scenario with rank i in B+C gets Profits[i] (ascending)
    maxima_rev[bc_rank, 2] = p_sorted_asc
    # Recompute pool
    maxima_rev[:, 3] = maxima_rev[:, 0] + maxima_rev[:, 1] + maxima_rev[:, 2]
    return maxima_rev


# ---------------------------------------------------------------------------
# Sensitivity scenario runner
# ---------------------------------------------------------------------------

def run_sensitivity_scenario(
    scenario_name: str,
    maxima: np.ndarray,
    U_ref: float,
) -> dict:
    """
    Optimize Method 1 and Method 2 for a given scenario's maxima at fixed U_ref.

    Parameters
    ----------
    scenario_name : str
    maxima        : np.ndarray (B, 4)
    U_ref         : float  Fixed baseline reserve budget.

    Returns
    -------
    dict with Method 1 and Method 2 results.
    """
    res_m1 = optimize_method1(U_ref, maxima)
    res_m2 = optimize_method2(U_ref, maxima)

    print(f"\nScenario: {scenario_name}")
    print(f"  Method 1: {100*res_m1['shares'][0]:.1f}% / {100*res_m1['shares'][1]:.1f}% / {100*res_m1['shares'][2]:.1f}%  obj={res_m1['objective']:.4f}")
    print(f"  Method 2: {100*res_m2['shares'][0]:.1f}% / {100*res_m2['shares'][1]:.1f}% / {100*res_m2['shares'][2]:.1f}%  obj={res_m2['objective']:.4f}")

    return {
        "scenario": scenario_name,
        "method1_shares": res_m1["shares"].tolist(),
        "method1_objective": res_m1["objective"],
        "method2_shares": res_m2["shares"].tolist(),
        "method2_objective": res_m2["objective"],
    }


def verify_marginal_invariance(
    maxima_orig: np.ndarray,
    maxima_stressed: np.ndarray,
    U_ref: float,
    tol: float = 0.01,
) -> dict:
    """
    Verify that Method 1 is invariant under marginal-preserving dependence change,
    while Method 2 changes.

    Method 1 depends only on marginal maxima distributions.
    Under marginal-preserving permutation, the marginal distributions are identical,
    so Method 1 objective at any fixed allocation should be identical.

    Parameters
    ----------
    maxima_orig     : np.ndarray (B, 4)
    maxima_stressed : np.ndarray (B, 4)  Marginal-preserving rearrangement.
    U_ref           : float
    tol             : float  Tolerance for "unchanged" check.
    """
    # Test at equal split (1/3, 1/3, 1/3)
    q_test = np.array([1/3, 1/3, 1/3])
    m1_orig = method1_objective(q_test, U_ref, maxima_orig)
    m1_stressed = method1_objective(q_test, U_ref, maxima_stressed)
    m2_orig = method2_objective(q_test, U_ref, maxima_orig)
    m2_stressed = method2_objective(q_test, U_ref, maxima_stressed)

    m1_diff = abs(m1_orig - m1_stressed)
    m2_diff = abs(m2_orig - m2_stressed)

    print(f"Method 1 at equal split: orig={m1_orig:.6f}, stressed={m1_stressed:.6f}, diff={m1_diff:.2e}")
    print(f"Method 2 at equal split: orig={m2_orig:.6f}, stressed={m2_stressed:.6f}, diff={m2_diff:.4f}")

    return {
        "method1_orig": m1_orig,
        "method1_stressed": m1_stressed,
        "method1_diff": m1_diff,
        "method1_invariant": m1_diff < tol,
        "method2_orig": m2_orig,
        "method2_stressed": m2_stressed,
        "method2_diff": m2_diff,
        "method2_changes": m2_diff > tol,
    }
