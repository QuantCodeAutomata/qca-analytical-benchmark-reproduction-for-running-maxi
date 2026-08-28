"""
Monte Carlo estimators for distorted expected maximum deficit (D_g) and
reserve allocation objectives.

Implements:
 - Path simulation for compound Poisson / Cramer-Lundberg net-loss process
 - Running maximum computation via event-driven approach
 - Empirical exceedance tail estimator
 - General distorted EMD estimator (ordered-sample and numerical routes)
 - Identity-distortion shortcut (exact residual average)
 - Numerical inversion for fixed- and proportional-tolerance reserve measures
 - Method 1 and Method 2 objective estimators

Custom — Context7 found no library equivalent; custom actuarial simulation code.
"""

from typing import Callable, Optional, Tuple
import numpy as np
from scipy import optimize


# ---------------------------------------------------------------------------
# Path simulation
# ---------------------------------------------------------------------------

def simulate_path_maxima(
    n_paths: int,
    lam: float,
    mu: float,
    c: float,
    horizon: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate running maxima of the Cramer-Lundberg net-loss process.

    Process: L_s = sum_{j=1}^{N_s} Y_j - c*s
    where N is Poisson(lambda*horizon), Y_j ~ Exp(1/mu) i.i.d.

    Because the drift between jumps is linear and negative (c > 0),
    the running maximum is attained at time 0 or immediately after a jump.

    Parameters
    ----------
    n_paths : int    Number of Monte Carlo paths.
    lam     : float  Poisson arrival intensity (events per unit time).
    mu      : float  Mean claim size.
    c       : float  Funding/premium rate (must exceed lam*mu).
    horizon : float  Time horizon.
    rng     : Generator  Optional numpy random generator for reproducibility.

    Returns
    -------
    maxima : np.ndarray, shape (n_paths,)  Running maxima M_t^(b).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    assert c > lam * mu, "Net-profit condition c > lambda*mu required."

    maxima = np.empty(n_paths)
    expected_n = lam * horizon

    for b in range(n_paths):
        N = rng.poisson(expected_n)
        if N == 0:
            # No events: loss path is -c*s <= 0; maximum is 0
            maxima[b] = 0.0
            continue
        # Event times uniform on [0, horizon], sorted
        times = np.sort(rng.uniform(0.0, horizon, N))
        # Claim sizes
        claims = rng.exponential(mu, N)
        # Cumulative claims at each event time
        cum_claims = np.cumsum(claims)
        # Path value immediately after each jump
        path_post_jump = cum_claims - c * times
        # Running maximum is max(0, max of post-jump values)
        maxima[b] = max(0.0, float(np.max(path_post_jump)))

    return maxima


def simulate_path_maxima_mixed_poisson(
    n_paths: int,
    lam: float,
    mu: float,
    c: float,
    alpha: float,
    horizon: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate running maxima under a mixed-Poisson count model.

    N | Lambda ~ Poisson(Lambda), Lambda ~ Gamma(alpha, lam/alpha).
    This gives NegBin marginal with mean lam and variance lam + lam^2/alpha.

    Parameters
    ----------
    n_paths : int    Number of Monte Carlo paths.
    lam     : float  Expected annual count.
    mu      : float  Mean claim size.
    c       : float  Funding rate.
    alpha   : float  Gamma shape parameter.
    horizon : float  Time horizon.
    rng     : Generator
    """
    if rng is None:
        rng = np.random.default_rng(42)
    theta = lam / alpha  # Gamma scale
    maxima = np.empty(n_paths)

    for b in range(n_paths):
        lam_b = rng.gamma(shape=alpha, scale=theta)
        N = rng.poisson(lam_b * horizon)
        if N == 0:
            maxima[b] = 0.0
            continue
        times = np.sort(rng.uniform(0.0, horizon, N))
        claims = rng.exponential(mu, N)
        cum_claims = np.cumsum(claims)
        path_post_jump = cum_claims - c * times
        maxima[b] = max(0.0, float(np.max(path_post_jump)))

    return maxima


# ---------------------------------------------------------------------------
# Empirical exceedance tail
# ---------------------------------------------------------------------------

def estimate_tail(maxima: np.ndarray, v_grid: np.ndarray) -> np.ndarray:
    """
    Empirical exceedance tail: psi_hat(v) = B^{-1} * sum_b 1{m_b > v}.

    Parameters
    ----------
    maxima : np.ndarray  Simulated running maxima, shape (B,).
    v_grid : np.ndarray  Threshold levels.

    Returns
    -------
    psi_hat : np.ndarray, shape len(v_grid).
    """
    B = len(maxima)
    return np.array([np.mean(maxima > v) for v in v_grid])


# ---------------------------------------------------------------------------
# Distorted EMD estimator — ordered-sample route
# ---------------------------------------------------------------------------

def _precompute_ordered_components(
    sorted_maxima: np.ndarray,
    g: Callable,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute per-order-statistic weights and reversed suffix sums so that
    estimate_Dg_ordered_grid is O(B + n_grid) rather than O(B * n_grid).

    Returns
    -------
    w              : shape (B,)    w[j] = g((B-j)/B)
    rev_cumsum_ext : shape (B,)    rev_cumsum_ext[r] = sum_{k=r}^{B-2} inner_terms[k]
                                   = sum_{j=r+1}^{B-1} (m[j]-m[j-1])*w[j]
                                   i.e. the "tail" contribution beyond index r.
    """
    B = len(sorted_maxima)
    # weights w[j] = g((B-j)/B), j=0..B-1  (0-indexed)
    j_idx = np.arange(B, dtype=float)
    w = g((B - j_idx) / B)  # shape (B,)

    # inner_terms[k] = (m[k+1]-m[k])*w[k+1], k=0..B-2
    inner_terms = np.diff(sorted_maxima) * w[1:]  # shape (B-1,)

    # rev_cumsum[k] = sum_{j=k}^{B-2} inner_terms[j], with rev_cumsum[B-1]=0
    rev_cs = np.cumsum(inner_terms[::-1])[::-1]
    rev_cumsum_ext = np.append(rev_cs, 0.0)  # shape (B,)

    return w, rev_cumsum_ext


def estimate_Dg_ordered(
    u: float,
    sorted_maxima: np.ndarray,
    g: Callable,
) -> float:
    """
    Ordered-sample estimator for D_g(u).

    Given sorted maxima m_(1) <= m_(2) <= ... <= m_(B) and
    r = min{j : m_(j) > u}, compute:

      D_hat_g(u) = sum_{j=r}^{B} (m_(j) - m*_(j-1)) * g((B-j+1)/B)

    where m*_(j-1) = max(u, m_(j-1)) (i.e. the lower limit of the j-th gap).

    For j=r (first exceedance), m*_(r-1) = u (since m_(r-1) <= u < m_(r)).
    For j>r, m*_(j-1) = m_(j-1).

    Returns 0 if u >= m_(B) (all maxima below threshold).

    Parameters
    ----------
    u            : float  Reserve level.
    sorted_maxima: np.ndarray  Pre-sorted maxima (ascending), shape (B,).
    g            : callable  Distortion function.
    """
    B = len(sorted_maxima)
    r = int(np.searchsorted(sorted_maxima, u, side="right"))
    if r >= B:
        return 0.0
    w, rev_cumsum_ext = _precompute_ordered_components(sorted_maxima, g)
    return float((sorted_maxima[r] - u) * w[r] + rev_cumsum_ext[r])


def estimate_Dg_ordered_grid(
    u_grid: np.ndarray,
    sorted_maxima: np.ndarray,
    g: Callable,
) -> np.ndarray:
    """
    Vectorised ordered estimator over a grid — O(B + n_grid).

    Precomputes suffix sums once, then evaluates all grid points via array ops.
    """
    B = len(sorted_maxima)
    w, rev_cumsum_ext = _precompute_ordered_components(sorted_maxima, g)

    r = np.searchsorted(sorted_maxima, u_grid, side="right")  # shape (n,)
    valid = r < B
    D = np.zeros(len(u_grid))
    rv = r[valid]
    D[valid] = (sorted_maxima[rv] - u_grid[valid]) * w[rv] + rev_cumsum_ext[rv]
    return D


# ---------------------------------------------------------------------------
# Distorted EMD — identity distortion shortcut
# ---------------------------------------------------------------------------

def estimate_Dg_identity(u: float, maxima: np.ndarray) -> float:
    """
    Exact estimator under identity distortion g(x) = x:
      D_hat(u) = B^{-1} * sum_b (m_b - u)_+

    Parameters
    ----------
    u      : float     Reserve level.
    maxima : np.ndarray  Simulated running maxima.
    """
    return float(np.mean(np.maximum(maxima - u, 0.0)))


def estimate_Dg_identity_grid(u_grid: np.ndarray, maxima: np.ndarray) -> np.ndarray:
    """Vectorised identity estimator over a grid."""
    return np.array([estimate_Dg_identity(u, maxima) for u in u_grid])


# ---------------------------------------------------------------------------
# Numerical inversion of reserve measures
# ---------------------------------------------------------------------------

def invert_fixed_tolerance(
    A: float,
    sorted_maxima: np.ndarray,
    g: Callable,
    tol: float = 1e-8,
) -> float:
    """
    Estimate rho_tilde_{A,g} = inf{u : D_hat_g(u) <= A}.

    If A >= D_hat_g(0), return D_hat_g(0) - A (possibly negative).
    Uses the monotonicity of D_hat_g for bisection.

    Parameters
    ----------
    A             : float  Tolerance level.
    sorted_maxima : np.ndarray  Pre-sorted maxima.
    g             : callable  Distortion function.
    """
    Dg0 = estimate_Dg_ordered(0.0, sorted_maxima, g)
    if A >= Dg0:
        return Dg0 - A
    # Binary search: D_hat_g is nonincreasing
    lo, hi = 0.0, sorted_maxima[-1] * 1.1
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if estimate_Dg_ordered(mid, sorted_maxima, g) > A:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(0.5 * (lo + hi))


def invert_proportional_tolerance(
    delta: float,
    sorted_maxima: np.ndarray,
    g: Callable,
    tol: float = 1e-8,
) -> float:
    """
    Estimate rho_{delta,g} = inf{u >= 0 : D_hat_g(u) <= delta*u}.

    If D_hat_g(0) = 0, return 0. Otherwise use Brent's method.

    Parameters
    ----------
    delta         : float  Proportional tolerance coefficient (delta > 0).
    sorted_maxima : np.ndarray
    g             : callable
    """
    Dg0 = estimate_Dg_ordered(0.0, sorted_maxima, g)
    if Dg0 <= 0:
        return 0.0
    f = lambda u: estimate_Dg_ordered(u, sorted_maxima, g) - delta * u
    # At u=0, f > 0; at large u, f < 0 (Dg -> 0, delta*u -> infty)
    u_hi = sorted_maxima[-1] * 2.0
    if f(u_hi) >= 0:
        # Extend bracket
        u_hi = sorted_maxima[-1] * 10.0
    try:
        root = optimize.brentq(f, 0.0, u_hi, xtol=tol)
    except ValueError:
        root = 0.0
    return float(root)


# ---------------------------------------------------------------------------
# Method 1 objective estimator
# ---------------------------------------------------------------------------

def estimate_method1(
    u_vec: np.ndarray,
    maxima_matrix: np.ndarray,
    g: Optional[Callable] = None,
) -> float:
    """
    Estimate Method 1 objective J_marg(u_1,...,u_K).

    Under identity distortion:
      J_marg = B^{-1} * sum_b sum_k (m_{k,b} - u_k)_+

    Under general g:
      J_marg = sum_k D_hat_{g,k}(u_k)  (marginal ordered-sample estimators)

    Parameters
    ----------
    u_vec         : np.ndarray shape (K,)  Reserve allocation vector.
    maxima_matrix : np.ndarray shape (B, K)  Simulated maxima per line and path.
    g             : callable or None  Distortion function; None => identity.
    """
    if g is None:
        # Identity distortion — exact formula
        residuals = np.maximum(maxima_matrix - u_vec[np.newaxis, :], 0.0)
        return float(np.mean(np.sum(residuals, axis=1)))
    else:
        total = 0.0
        for k, uk in enumerate(u_vec):
            sorted_k = np.sort(maxima_matrix[:, k])
            total += estimate_Dg_ordered(uk, sorted_k, g)
        return total


def estimate_method2(
    u_vec: np.ndarray,
    maxima_matrix: np.ndarray,
    g: Optional[Callable] = None,
) -> float:
    """
    Estimate Method 2 objective J_worst(u_1,...,u_K).

    Under identity distortion:
      J_worst = B^{-1} * sum_b max_k (m_{k,b} - u_k)_+

    Under general g:
      Form Z_b = max_k (m_{k,b} - u_k)_+, then apply ordered-sample estimator.

    Parameters
    ----------
    u_vec         : np.ndarray shape (K,)
    maxima_matrix : np.ndarray shape (B, K)
    g             : callable or None
    """
    residuals = np.maximum(maxima_matrix - u_vec[np.newaxis, :], 0.0)
    Z = np.max(residuals, axis=1)  # shape (B,)
    if g is None:
        return float(np.mean(Z))
    else:
        sorted_Z = np.sort(Z)
        return estimate_Dg_ordered(0.0, sorted_Z, g)


# ---------------------------------------------------------------------------
# Convergence study helpers
# ---------------------------------------------------------------------------

def convergence_study(
    B_sizes: list,
    n_reps: int,
    u_test: float,
    lam: float,
    mu: float,
    c: float,
    k: float,
    horizon: float = 1.0,
    seed: int = 0,
    target_Dg: Optional[float] = None,
) -> dict:
    """
    Assess Monte Carlo convergence of D_hat_g(u) estimator as B grows.

    For each B in B_sizes, run n_reps independent replications and compute
    mean estimate, bias (if target known), RMSE, and std.

    Parameters
    ----------
    B_sizes    : list of int  Sample sizes to test.
    n_reps     : int          Number of replications per B.
    u_test     : float        Reserve level to evaluate D_g at.
    lam, mu, c : floats       Cramer-Lundberg parameters.
    k          : float        Distortion exponent.
    horizon    : float        Time horizon.
    seed       : int          Base random seed.
    target_Dg  : float or None  Known analytical target for bias computation.
    """
    from src.analytical import proportional_hazard_distortion

    g = proportional_hazard_distortion(k)
    results = {}

    for B in B_sizes:
        estimates = np.empty(n_reps)
        for r in range(n_reps):
            rng = np.random.default_rng(seed * 10000 + r)
            m = simulate_path_maxima(B, lam, mu, c, horizon, rng)
            sorted_m = np.sort(m)
            estimates[r] = estimate_Dg_ordered(u_test, sorted_m, g)

        mean_est = float(np.mean(estimates))
        std_est = float(np.std(estimates))
        bias = float(mean_est - target_Dg) if target_Dg is not None else None
        rmse = float(np.sqrt(np.mean((estimates - target_Dg) ** 2))) if target_Dg is not None else None
        results[B] = {
            "mean": mean_est,
            "std": std_est,
            "bias": bias,
            "rmse": rmse,
        }

    return results


# ---------------------------------------------------------------------------
# Identity-vs-ordered consistency check
# ---------------------------------------------------------------------------

def verify_identity_ordered_consistency(
    u_grid: np.ndarray,
    maxima: np.ndarray,
    tol: float = 1e-12,
) -> dict:
    """
    Verify that under identity distortion, the ordered-sample estimator
    exactly matches the residual-average estimator.

    Parameters
    ----------
    u_grid : np.ndarray  Reserve levels to test at.
    maxima : np.ndarray  Simulated maxima.
    tol    : float       Floating-point tolerance.
    """
    g_id = lambda x: np.asarray(x, dtype=float)
    sorted_m = np.sort(maxima)
    errors = []
    for u in u_grid:
        val_ordered = estimate_Dg_ordered(u, sorted_m, g_id)
        val_identity = estimate_Dg_identity(u, maxima)
        errors.append(abs(val_ordered - val_identity))
    max_err = float(np.max(errors))
    return {
        "max_absolute_error": max_err,
        "all_match": max_err <= tol,
    }
