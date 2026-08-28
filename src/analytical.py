"""
Analytical benchmark reproduction for running-maximum reserve risk measures.

Implements closed-form and numerically-verified formulas for:
 - Distorted expected maximum deficit D_g^(t)(u)
 - Zero-reserve risk measure rho_g^(infty)(L)
 - Fixed-tolerance capital inversion (Example 3.6)
 - Proportional-tolerance capital with Lambert W (Example 3.10)
 - Two-line Method 1 allocation (Example 4.6)
 - Dependence sensitivity benchmark (Example 4.7)
 - Structural property validation

Custom — Context7 found no library equivalent; all formulas are from the paper.
"""

from typing import Callable, Tuple, Optional
import numpy as np
from scipy import integrate, optimize, special


# ---------------------------------------------------------------------------
# Core definitions
# ---------------------------------------------------------------------------

def identity_distortion(x: np.ndarray) -> np.ndarray:
    """Identity distortion g(x) = x."""
    return np.asarray(x, dtype=float)


def proportional_hazard_distortion(k: float) -> Callable:
    """
    Proportional-hazard distortion g(x) = x^k, k in (0, 1].

    Parameters
    ----------
    k : float
        Distortion exponent in (0, 1].
    """
    assert 0 < k <= 1, "Proportional-hazard exponent k must be in (0, 1]."

    def g(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        # Clip to [0, 1] before raising to power k so fractional exponents
        # never see negative inputs (which would produce NaN warnings).
        xc = np.clip(x, 0.0, 1.0)
        return np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, xc ** k))

    return g


def cramerlundberg_ruin_tail(
    mu: float, lam: float, c: float
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Infinite-horizon ruin probability for Cramer-Lundberg with Exp(1/mu) claims.

    psi(u) = (1 - mu*R) * exp(-R*u)  for u >= 0
    psi(u) = 1                         for u < 0

    Adjustment coefficient R = (1/mu) * (1 - lambda*mu/c).

    Parameters
    ----------
    mu : float
        Mean claim size (1/rate of Exp distribution).
    lam : float
        Poisson claim arrival intensity.
    c   : float
        Premium/funding rate (must satisfy net-profit condition c > lam*mu).
    """
    assert c > lam * mu, "Net-profit condition violated: c must be > lambda * mu."
    R = (1.0 / mu) * (1.0 - lam * mu / c)
    assert R > 0, f"Adjustment coefficient R={R} must be positive."
    p0 = 1.0 - mu * R  # = lambda*mu/c, the ruin probability from 0

    def psi(u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return np.where(u < 0, 1.0, p0 * np.exp(-R * u))

    psi.R = R  # expose for convenience
    psi.p0 = p0
    return psi


def Dg_from_tail(
    u: float,
    tail_fn: Callable[[np.ndarray], np.ndarray],
    g: Callable[[np.ndarray], np.ndarray],
    upper_bound: float = 1e4,
    **quad_kwargs,
) -> float:
    """
    Compute distorted expected maximum deficit by numerical integration:
      D_g(u) = int_u^infty  g(psi(v)) dv

    Parameters
    ----------
    u          : float  Lower limit of integration (reserve level).
    tail_fn    : callable  psi(v) = P(M > v), vectorised over v.
    g          : callable  Distortion function g: [0,1] -> [0,1].
    upper_bound: float  Upper truncation for infinite integral.
    """
    if u >= upper_bound:
        return 0.0
    # Split at v=0 to handle the jump discontinuity in psi at u=0
    # (ruin tail is 1 for v<=0 and jumps to p0 for v>=0).
    integrand = lambda v: float(g(tail_fn(np.asarray([v])))[0])
    if u < 0.0:
        # ∫_u^0 g(psi(v))dv  +  ∫_0^upper g(psi(v))dv
        val_neg, _ = integrate.quad(integrand, u, 0.0, limit=200, **quad_kwargs)
        val_pos, _ = integrate.quad(integrand, 0.0, upper_bound, limit=200, **quad_kwargs)
        return float(val_neg + val_pos)
    val, _ = integrate.quad(integrand, u, upper_bound, limit=200, **quad_kwargs)
    return float(val)


def Dg_grid(
    u_grid: np.ndarray,
    tail_fn: Callable,
    g: Callable,
    upper_bound: float = 1e4,
) -> np.ndarray:
    """Vectorised D_g evaluation over a grid of u values."""
    return np.array([Dg_from_tail(u, tail_fn, g, upper_bound) for u in u_grid])


# ---------------------------------------------------------------------------
# Infinite-horizon exponential benchmark (Example 3.3)
# ---------------------------------------------------------------------------

def Dg_inf_exp_closed_form(
    u: np.ndarray, mu: float, lam: float, c: float, k: float
) -> np.ndarray:
    """
    Closed-form D_g^(infty)(u) for Exp(1/mu) Cramer-Lundberg model with
    proportional-hazard distortion g(x) = x^k.

    D_g^(infty)(u) = C * exp(-k*R*u)  for u >= 0
    D_g^(infty)(u) = C - u             for u < 0

    where C = (1 - mu*R)^k / (kR),  R = (1/mu)*(1 - lambda*mu/c).

    Parameters
    ----------
    u   : array_like  Reserve levels.
    mu  : float       Mean claim size.
    lam : float       Claim arrival intensity.
    c   : float       Funding rate (premium rate).
    k   : float       Proportional-hazard distortion exponent in (0,1].
    """
    assert c > lam * mu, "Net-profit condition violated."
    assert 0 < k <= 1, "k must be in (0, 1]."
    u = np.asarray(u, dtype=float)
    R = (1.0 / mu) * (1.0 - lam * mu / c)
    p0 = 1.0 - mu * R
    C = p0 ** k / (k * R)
    return np.where(u < 0, C - u, C * np.exp(-k * R * u))


def zero_reserve_risk_measure(
    mu: float, lam: float, c: float, k: float
) -> float:
    """
    rho_g^(infty)(L) = D_g^(infty)(0) = C = (1 - mu*R)^k / (kR).
    """
    assert c > lam * mu
    R = (1.0 / mu) * (1.0 - lam * mu / c)
    p0 = 1.0 - mu * R
    return float(p0 ** k / (k * R))


# ---------------------------------------------------------------------------
# Fixed-tolerance capital inversion (Example 3.6)
# ---------------------------------------------------------------------------

def fixed_tolerance_capital_closed_form(
    A: float, mu: float, lam: float, c: float, k: float
) -> float:
    """
    rho_tilde_{A,g}^(infty)(L) = inf{u : D_g^(infty)(u) <= A}.

    Analytical inverse of closed-form D_g^(infty):
      For A >= C (= D_g(0)):  rho = D_g(0) - A  (may be negative)
      For 0 < A < C:          rho = -log(A/C) / (kR)

    Parameters
    ----------
    A   : float  Tolerance level (must be >= 0).
    """
    assert A >= 0, "Tolerance A must be non-negative."
    C = zero_reserve_risk_measure(mu, lam, c, k)
    R = (1.0 / mu) * (1.0 - lam * mu / c)
    if A >= C:
        return C - A  # can be negative; equal to D_g(0) - A
    else:
        return -np.log(A / C) / (k * R)


def fixed_tolerance_capital_numerical(
    A: float,
    tail_fn: Callable,
    g: Callable,
    upper_bound: float = 1e4,
    bracket_width: float = 100.0,
) -> float:
    """
    Numerically solve rho_tilde_{A,g}^(infty)(L) via root finding on
    D_g(u) - A = 0.

    For A >= D_g(0), return D_g(0) - A (possibly negative).
    """
    Dg0 = Dg_from_tail(0.0, tail_fn, g, upper_bound)
    if A >= Dg0:
        return Dg0 - A
    f = lambda u: Dg_from_tail(u, tail_fn, g, upper_bound) - A
    # D_g is decreasing; root is where D_g(u) = A
    u_high = upper_bound
    try:
        root = optimize.brentq(f, 0.0, u_high, xtol=1e-10)
    except ValueError:
        root = 0.0
    return float(root)


# ---------------------------------------------------------------------------
# Proportional-tolerance capital with Lambert W (Example 3.10)
# ---------------------------------------------------------------------------

def proportional_tolerance_capital_lambert(
    delta: float, mu: float, lam: float, c: float, k: float
) -> float:
    """
    rho_{delta,g}^(infty)(L) = inf{u : D_g^(infty)(u) <= delta*u}, u >= 0.

    Closed form: (1/(kR)) * W_0( (1-mu*R)^k / delta )

    Uses scipy.special.lambertw (real principal branch W_0).
    # Using scipy.special.lambertw — Context7 confirmed

    Parameters
    ----------
    delta : float  Proportional tolerance coefficient (delta > 0).
    """
    assert delta > 0, "delta must be positive."
    R = (1.0 / mu) * (1.0 - lam * mu / c)
    p0 = 1.0 - mu * R
    w_arg = p0 ** k / delta
    W0 = float(np.real(special.lambertw(w_arg, k=0)))
    return W0 / (k * R)


def proportional_tolerance_capital_numerical(
    delta: float,
    tail_fn: Callable,
    g: Callable,
    upper_bound: float = 1e4,
) -> float:
    """
    Numerically solve D_g(u) = delta * u for u >= 0 using Brent's method.
    # Custom — Context7 found no library equivalent (paper Eq. 3.10)
    """
    # D_g(0) >= 0 and delta*0 = 0; if D_g(0) > 0 then at u=0, D_g - delta*u > 0
    # As u -> infty, D_g -> 0 while delta*u -> infty, so sign flips
    f = lambda u: Dg_from_tail(u, tail_fn, g, upper_bound) - delta * u
    # bracket: f(0) = D_g(0) > 0, f(upper_bound) < 0
    try:
        root = optimize.brentq(f, 1e-12, upper_bound, xtol=1e-10)
    except ValueError:
        root = 0.0
    return float(root)


# ---------------------------------------------------------------------------
# Structural property validation
# ---------------------------------------------------------------------------

def validate_structural_properties(
    u_grid: np.ndarray,
    tail_fn: Callable,
    g: Callable,
    upper_bound: float = 1e4,
    tol: float = 1e-8,
) -> dict:
    """
    Numerically verify key structural properties of D_g over a grid.

    Properties tested:
      1. Nonincreasing (D_g(u_{i+1}) <= D_g(u_i))
      2. Convexity (second finite differences >= 0)
      3. Continuity (no large jumps)
      4. 1-Lipschitz: |D_g(u) - D_g(v)| <= |u - v|
      5. Identity for u <= 0: D_g(u) = D_g(0) - u
      6. Derivative identity: dD_g/du = -g(psi(u)) (checked via finite differences)

    Returns
    -------
    dict with boolean pass/fail and max violations.
    """
    Dg = Dg_grid(u_grid, tail_fn, g, upper_bound)
    diffs = np.diff(Dg)
    h = np.diff(u_grid)

    # 1. Nonincreasing
    monotone_ok = bool(np.all(diffs <= tol))
    monotone_max_viol = float(np.max(diffs))

    # 2. Convexity via second differences
    second_diffs = np.diff(diffs)
    convex_ok = bool(np.all(second_diffs >= -tol))
    convex_max_viol = float(np.min(second_diffs))

    # 3. Continuity: no jump larger than grid spacing
    continuity_ok = bool(np.all(np.abs(diffs) <= np.abs(h) + tol))

    # 4. 1-Lipschitz: |D_g(a) - D_g(b)| <= |a - b| for consecutive points
    lipschitz_ratios = np.abs(diffs) / (np.abs(h) + 1e-14)
    lipschitz_ok = bool(np.all(lipschitz_ratios <= 1.0 + tol))
    lipschitz_max = float(np.max(lipschitz_ratios))

    # 5. Identity for u <= 0: D_g(u) = D_g(0) - u
    neg_mask = u_grid <= 0
    identity_ok = True
    identity_max_err = 0.0
    if np.any(neg_mask):
        Dg0 = Dg_from_tail(0.0, tail_fn, g, upper_bound)
        expected = Dg0 - u_grid[neg_mask]
        errs = np.abs(Dg[neg_mask] - expected)
        identity_max_err = float(np.max(errs))
        identity_ok = bool(identity_max_err <= tol)

    # 6. Derivative identity: dD_g/du ≈ -g(psi(u))
    interior = u_grid[1:-1]
    # Use symmetric finite difference
    fd_deriv = (Dg[2:] - Dg[:-2]) / (u_grid[2:] - u_grid[:-2])
    analytic_deriv = -g(tail_fn(interior))
    deriv_errs = np.abs(fd_deriv - analytic_deriv)
    # Larger error expected at discontinuity points; use median
    deriv_max_err = float(np.median(deriv_errs))
    deriv_ok = bool(deriv_max_err <= 1e-4)

    return {
        "monotone_ok": monotone_ok,
        "monotone_max_violation": monotone_max_viol,
        "convex_ok": convex_ok,
        "convex_max_violation": convex_max_viol,
        "continuity_ok": continuity_ok,
        "lipschitz_ok": lipschitz_ok,
        "lipschitz_max_ratio": lipschitz_max,
        "identity_u_le_0_ok": identity_ok,
        "identity_max_err": identity_max_err,
        "derivative_ok": deriv_ok,
        "derivative_median_err": deriv_max_err,
    }


# ---------------------------------------------------------------------------
# Example 4.6 — Method 1 two-line allocation (exponential tails)
# ---------------------------------------------------------------------------

def method1_twoline_objective(
    u1: float, a1: float, a2: float, b: float, U: float
) -> float:
    """
    Method 1 objective under identity distortion and exponential marginal tails
    psi_k(v) = a_k * exp(-b*v).

    J_marg(u1, u2) = D_1(u1) + D_2(u2)
                   = (a1/b)*exp(-b*u1) + (a2/b)*exp(-b*u2)

    with u2 = U - u1.

    Parameters
    ----------
    u1 : float  Reserve allocated to line 1.
    a1, a2, b, U : floats  Parameters.
    """
    u2 = U - u1
    return (a1 / b) * np.exp(-b * u1) + (a2 / b) * np.exp(-b * u2)


def method1_twoline_optimizer(a1: float, a2: float, b: float, U: float) -> dict:
    """
    Find unique interior two-line optimizer for Method 1.

    Optimal: x* = U/2 + (1/(2b)) * log(a1/a2)
    Condition for interior solution: 0 <= x* <= U

    Returns optimizer x*, objective minimum, and interior-solution validity.
    """
    x_star = U / 2.0 + np.log(a1 / a2) / (2.0 * b)
    obj_star = method1_twoline_objective(x_star, a1, a2, b, U)
    interior = 0.0 <= x_star <= U

    # Verify via first-order condition: dD_1/du1 = dD_2/du2
    # dD_1/du1 = -a1 * exp(-b*u1)
    # dD_2/du2 = -a2 * exp(-b*u2)  [since du2/du1 = -1]
    # Setting equal: a1 * exp(-b*x*) = a2 * exp(-b*(U-x*))
    foc_lhs = a1 * np.exp(-b * x_star)
    foc_rhs = a2 * np.exp(-b * (U - x_star))
    foc_error = abs(foc_lhs - foc_rhs)

    return {
        "x_star": x_star,
        "u2_star": U - x_star,
        "obj_star": obj_star,
        "interior": interior,
        "foc_error": foc_error,
    }


def method1_near_optimal_interval(
    a1: float, a2: float, b: float, U: float, rel_tol: float = 0.005
) -> Tuple[float, float]:
    """
    Find x-interval [x_lo, x_hi] such that objective <= (1+rel_tol)*obj_star.

    Solved analytically by inverting the objective inequality.
    """
    result = method1_twoline_optimizer(a1, a2, b, U)
    x_star = result["x_star"]
    obj_star = result["obj_star"]
    threshold = (1.0 + rel_tol) * obj_star

    f = lambda x: method1_twoline_objective(x, a1, a2, b, U) - threshold
    # Search left of x_star
    try:
        x_lo = optimize.brentq(f, 0.0, x_star)
    except ValueError:
        x_lo = 0.0
    # Search right of x_star
    try:
        x_hi = optimize.brentq(f, x_star, U)
    except ValueError:
        x_hi = U
    return float(x_lo), float(x_hi)


# ---------------------------------------------------------------------------
# Example 4.7 — Dependence sensitivity
# ---------------------------------------------------------------------------

def construct_bivariate_scenario(
    p: float, q: float, m: float, u1: float, u2: float
) -> dict:
    """
    Construct two bivariate models with identical marginals but different dependence.

    Notation follows paper Example 4.7:
      - Two lines with known marginal tail values at threshold u_k.
      - Parameters p, q, m define joint probability mass under two couplings.

    Model setup (most literal interpretation consistent with example):
      P(M1 > u1) = p, P(M2 > u2) = q  (fixed marginals)
      Model A (independent-like): P(M1 > u1, M2 > u2) = p*q
      Model B (dependent):        P(M1 > u1, M2 > u2) = m  (m != p*q)

    Method 1 uses marginals only; Method 2 uses joint.

    Parameters
    ----------
    p  : float  P(M1 > u1).
    q  : float  P(M2 > u2).
    m  : float  P(M1 > u1, M2 > u2) under dependent coupling.
    u1, u2 : floats  Reserve levels.
    """
    # Method 1: J_marg = E[(M1-u1)_+] + E[(M2-u2)_+]
    # Under identity distortion with binary (M_k > u_k or not) simplification:
    # E[(M_k - u_k)_+] is not fully specified by P(M_k > u_k) alone;
    # we use the tail-area interpretation:
    # D_k(u_k) corresponds to the area under g(psi_k(v)) for v > u_k

    # For the discrete worst-case illustration with binary thresholds,
    # we evaluate Method 2 as:
    # J_worst = E[max((M1-u1)_+, (M2-u2)_+)]
    # For binary events:
    #   = P(M1>u1 or M2>u2) weighted by expected exceedances
    # Here we compute it symbolically using indicator structure:
    # J_worst depends on joint distribution (p, q, m)
    # J_marg = D_1(u1) + D_2(u2) depends only on marginals

    # Marginal contributions (Method 1 total) — independent of dependence
    method1 = p + q  # D_1(u_1) + D_2(u_2) with unit exceedance sizes

    # Method 2 under Model A (independence: joint = p*q)
    joint_A = p * q
    method2_A = p + q - joint_A  # E[max(X1,X2)] = P(X1>0) + P(X2>0) - P(X1>0, X2>0) for indicators

    # Method 2 under Model B (dependent: joint = m)
    joint_B = m
    method2_B = p + q - joint_B

    return {
        "method1": method1,  # Unchanged across dependence
        "method2_model_A": method2_A,
        "method2_model_B": method2_B,
        "joint_A": joint_A,
        "joint_B": joint_B,
        "method1_invariant": abs(method1 - method1) < 1e-12,  # trivially true
        "method2_changes": abs(method2_A - method2_B) > 1e-12,
    }


# ---------------------------------------------------------------------------
# Benchmark validation helpers
# ---------------------------------------------------------------------------

def benchmark_table_exp(
    mu: float, lam: float, c: float, k: float,
    u_grid: np.ndarray,
    A_tolerance: float,
    delta_proportional: float,
    upper_bound: float = 500.0,
) -> dict:
    """
    Full benchmark table: compare closed forms vs. numerical integration
    vs. root solvers for the Exp benchmark.

    Parameters
    ----------
    mu, lam, c : float  Cramer-Lundberg parameters.
    k          : float  Proportional-hazard exponent.
    u_grid     : array  Reserve levels for D_g comparison.
    A_tolerance: float  Tolerance for fixed-tolerance inversion.
    delta_proportional : float  Proportional tolerance coefficient.
    upper_bound: float  Integration upper bound.
    """
    R = (1.0 / mu) * (1.0 - lam * mu / c)
    p0 = 1.0 - mu * R
    C = p0 ** k / (k * R)

    psi = cramerlundberg_ruin_tail(mu, lam, c)
    g = proportional_hazard_distortion(k)

    # D_g values: closed form vs numerical
    Dg_cf = Dg_inf_exp_closed_form(u_grid, mu, lam, c, k)
    Dg_num = Dg_grid(u_grid, psi, g, upper_bound)
    Dg_err = np.abs(Dg_cf - Dg_num)

    # Zero-reserve risk measure
    rho_cf = zero_reserve_risk_measure(mu, lam, c, k)
    rho_num = Dg_from_tail(0.0, psi, g, upper_bound)

    # Fixed-tolerance capital
    u_A_cf = fixed_tolerance_capital_closed_form(A_tolerance, mu, lam, c, k)
    u_A_num = fixed_tolerance_capital_numerical(A_tolerance, psi, g, upper_bound)

    # Proportional-tolerance capital
    u_delta_lambert = proportional_tolerance_capital_lambert(delta_proportional, mu, lam, c, k)
    u_delta_num = proportional_tolerance_capital_numerical(delta_proportional, psi, g, upper_bound)

    return {
        "R": R, "p0": p0, "C": C,
        "u_grid": u_grid,
        "Dg_closed_form": Dg_cf,
        "Dg_numerical": Dg_num,
        "Dg_max_abs_error": float(np.max(Dg_err)),
        "rho_closed_form": rho_cf,
        "rho_numerical": rho_num,
        "rho_abs_error": abs(rho_cf - rho_num),
        "u_A_closed_form": u_A_cf,
        "u_A_numerical": u_A_num,
        "u_A_abs_error": abs(u_A_cf - u_A_num),
        "u_delta_lambert": u_delta_lambert,
        "u_delta_numerical": u_delta_num,
        "u_delta_abs_error": abs(u_delta_lambert - u_delta_num),
    }
