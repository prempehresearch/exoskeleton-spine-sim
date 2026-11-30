"""
optimization.py
---------------
Distributes the net L4-L5 moment across the lumbar muscle group
using static optimization (minimize sum of squared muscle stresses).

2D mode (backward compatible):
  minimize:   Σ (f_i / F_max_i)²
  subject to: Σ (f_i × r_i) = M_required
              min_force_i ≤ f_i ≤ max_force_i

3D mode (NEW):
  minimize:   Σ (f_i / F_max_i)²
  subject to: Σ (f_i × r_sag_i)   = M_req_sagittal
              Σ (f_i × r_fro_i)   = M_req_frontal
              Σ (f_i × r_trans_i) = M_req_transverse
              min_force_i ≤ f_i ≤ max_force_i

With 23 muscles and 3 constraints, the system is well-overdetermined.
The optimizer picks the minimum-stress solution — matching the
physiological principle of minimum fatigue (Crowninshield & Brand 1981).

References:
  Anderson & Pandy (2001) – static optimization review
  Crowninshield & Brand (1981) – optimal muscular coordination
  McGill et al. (1996) – muscle force estimation validation
"""

import numpy as np
from scipy.optimize import minimize, lsq_linear
from model.body_params import (
    MOMENT_ARMS, MAX_MUSCLE_FORCES,
    MUSCLE_3D_NAMES, MOMENT_ARMS_3D, MAX_FORCES_3D, N_MUSCLES_3D,
)

# ══════════════════════════════════════════════════════════════════════════════
# Legacy 2D optimization (backward compatible)
# ══════════════════════════════════════════════════════════════════════════════

MUSCLES = list(MOMENT_ARMS.keys())
N_MUSCLES = len(MUSCLES)

def run_optimization(M_net_sagittal: float,
                     M_net_frontal: float = 0.0,
                     moment_arms: dict = None,
                     muscle_bounds: dict = None) -> dict:
    """
    Solve the muscle force distribution problem (legacy 2D interface).
    
    Parameters
    ----------
    M_net_sagittal : float
        Net sagittal (extension) moment required [Nm]
    M_net_frontal : float
        Net frontal (lateral bend) moment required [Nm]
    moment_arms : dict, optional
        Custom moment arms for each muscle (e.g. angle-dependent).
        If None, uses static MOMENT_ARMS from body_params.
    muscle_bounds : dict, optional
        Custom bounds for each muscle (e.g. from Hill model).
        Format: {muscle_name: (min_force, max_force)}.
        If None, uses (0, MAX_MUSCLE_FORCES).
        
    Returns
    -------
    dict: {'muscle_name': force_N, ...}
    """
    _r = np.array([moment_arms[m] if moment_arms else MOMENT_ARMS[m] for m in MUSCLES])
    _f_max_ref = np.array([MAX_MUSCLE_FORCES[m] for m in MUSCLES]) # For cost function scaling
    
    _f_min = np.zeros(N_MUSCLES)
    _f_max = _f_max_ref.copy()
    
    if muscle_bounds:
        for i, m in enumerate(MUSCLES):
            _f_min[i], _f_max[i] = muscle_bounds[m]
            
    # Feasibility check: maximum producible moment
    M_max = np.dot(_f_max, _r)

    # Resultant required moment magnitude
    M_resultant = np.sqrt(M_net_sagittal**2 + M_net_frontal**2)

    if M_resultant <= 1e-6:
        # Minimum possible forces
        return {m: float(_f_min[i]) for i, m in enumerate(MUSCLES)}

    if M_resultant > M_max:
        # Muscles at maximum — scale proportionally? 
        # Actually if we exceed max, just return max
        scale = M_resultant / M_max if M_max > 0 else 1.0
        return {m: float(np.clip(_f_max[i] * scale, _f_min[i], _f_max[i]))
                for i, m in enumerate(MUSCLES)}

    # Cost: minimize sum of squared muscle stresses
    # We normalize by the static max capacity so the cost function shape remains consistent
    def cost(f):
        return float(np.sum((f / _f_max_ref) ** 2))

    def grad(f):
        return 2.0 * f / (_f_max_ref ** 2)

    # Constraint: M_resultant = sum(f * r)
    constraints = [{
        'type': 'eq',
        'fun':  lambda f: np.dot(f, _r) - M_resultant,
        'jac':  lambda f: _r,
    }]

    bounds = [(float(_f_min[i]), float(_f_max[i])) for i in range(N_MUSCLES)]

    # Initial guess: minimum force + uniform distribution of remaining required moment
    M_min = np.dot(_f_min, _r)
    M_remaining = max(0.0, M_resultant - M_min)
    f0 = _f_min + np.ones(N_MUSCLES) * (M_remaining / (N_MUSCLES * np.mean(_r)))
    f0 = np.clip(f0, _f_min, _f_max)

    result = minimize(cost, f0, jac=grad, method='SLSQP',
                      bounds=bounds, constraints=constraints,
                      options={'ftol': 1e-10, 'maxiter': 1000})

    if not result.success:
        # Robust fallback
        weights = _r * _f_max
        denom = np.dot(weights, _r / _f_max_ref)
        scale = M_resultant / denom if denom > 0 else 0
        forces = np.clip(weights * scale, _f_min, _f_max)
    else:
        forces = np.clip(result.x, _f_min, _f_max)

    return {m: float(forces[i]) for i, m in enumerate(MUSCLES)}


def run_static_optimization(M_net_sagittal: float,
                            M_net_frontal: float = 0.0) -> dict:
    """Wrapper for backward compatibility with static analysis scripts."""
    return run_optimization(M_net_sagittal, M_net_frontal)


# ══════════════════════════════════════════════════════════════════════════════
# Full 3D optimization (NEW — 3 independent moment equilibrium constraints)
# ══════════════════════════════════════════════════════════════════════════════

def run_optimization_3d(
    M_req_sagittal: float,
    M_req_frontal: float = 0.0,
    M_req_transverse: float = 0.0,
    muscle_bounds: dict = None,
    exponent: float = 2.0,
) -> dict:
    """
    Solve the full 3D muscle force distribution problem.

    Minimizes sum of squared normalized muscle stresses (Crowninshield
    & Brand 1981) subject to three independent moment equilibrium
    constraints — one per anatomical plane.

    With 23 muscles and 3 constraints, the system is well-overdetermined
    (20 degrees of freedom), resolved by the minimum-stress criterion.

    Parameters
    ----------
    M_req_sagittal : float
        Net sagittal (flexion/extension) moment muscles must produce [Nm].
        Positive = extension demand.
    M_req_frontal : float
        Net frontal (lateral bend) moment [Nm].
        Positive = left lateral bend demand.
    M_req_transverse : float
        Net transverse (axial rotation) moment [Nm].
        Positive = left rotation demand.
    muscle_bounds : dict, optional
        Custom (min, max) force bounds per muscle.
        Format: {muscle_name: (min_force_N, max_force_N)}.
        If None, uses (0, MAX_FORCES_3D[m]).
    exponent : float, optional
        Cost function exponent n in Σ (f_i / F_max_i)^n. Default 2.0
        matches the original/validated model exactly (do not change the
        default — it is load-bearing for regression testing). Used by
        the recruitment-strategy nuisance layer (nested_monte_carlo_spec.md
        Section 1a) to represent inter-subject variability in muscle
        coordination strategy; literature (cost-function tuning studies)
        supports n in roughly [2, 5] as physiologically plausible.

    Returns
    -------
    dict : {muscle_name: force_N, ...} for all 23 muscles.
    """
    n = N_MUSCLES_3D
    names = MUSCLE_3D_NAMES

    # Build moment arm arrays (n × 3)
    r_sag   = np.array([MOMENT_ARMS_3D[m][0] for m in names])
    r_fro   = np.array([MOMENT_ARMS_3D[m][1] for m in names])
    r_trans = np.array([MOMENT_ARMS_3D[m][2] for m in names])

    # Force capacity
    f_max_ref = np.array([MAX_FORCES_3D[m] for m in names])
    f_min = np.zeros(n)
    f_max = f_max_ref.copy()

    if muscle_bounds:
        for i, m in enumerate(names):
            if m in muscle_bounds:
                f_min[i], f_max[i] = muscle_bounds[m]

    # Trivial case
    M_total = np.sqrt(M_req_sagittal**2 + M_req_frontal**2 + M_req_transverse**2)
    if M_total <= 1e-6:
        return {m: float(f_min[i]) for i, m in enumerate(names)}

    # ── Cost function: minimize Σ (f_i / F_max_i)^n ──────────────────────────
    inv_fmax_n = 1.0 / (f_max_ref ** exponent)

    def cost(f):
        return float(np.sum((f / f_max_ref) ** exponent))

    def grad(f):
        return exponent * (f ** (exponent - 1)) / (f_max_ref ** exponent)

    # ── Three independent equilibrium constraints ────────────────────────────
    constraints = [
        {
            'type': 'eq',
            'fun':  lambda f: np.dot(f, r_sag) - M_req_sagittal,
            'jac':  lambda f: r_sag,
        },
        {
            'type': 'eq',
            'fun':  lambda f: np.dot(f, r_fro) - M_req_frontal,
            'jac':  lambda f: r_fro,
        },
        {
            'type': 'eq',
            'fun':  lambda f: np.dot(f, r_trans) - M_req_transverse,
            'jac':  lambda f: r_trans,
        },
    ]

    bounds = [(float(f_min[i]), float(f_max[i])) for i in range(n)]

    # ── Smart initial guess ──────────────────────────────────────────────────
    # Distribute required moments proportional to muscle capacity × moment arm
    # in each plane, then take the element-wise max across planes.
    f0 = np.zeros(n)

    for r_vec, M_req in [(r_sag, M_req_sagittal),
                          (r_fro, M_req_frontal),
                          (r_trans, M_req_transverse)]:
        if abs(M_req) < 1e-6:
            continue
        # Identify muscles that contribute in the correct direction
        sign = np.sign(M_req)
        contributing = (r_vec * sign) > 0
        if not np.any(contributing):
            continue
        capacity = f_max * np.abs(r_vec)
        capacity[~contributing] = 0.0
        total_capacity = np.sum(capacity)
        if total_capacity > 0:
            f_plane = np.abs(M_req) * capacity / total_capacity
            f0 = np.maximum(f0, f_plane)

    f0 = np.clip(f0, f_min, f_max)

    # ── Solve ────────────────────────────────────────────────────────────────
    # Moment matrix (3 x n) and target vector, used both to VALIDATE any
    # candidate solution and to build a physically-meaningful fallback.
    A = np.vstack([r_sag, r_fro, r_trans])
    M_vec = np.array([M_req_sagittal, M_req_frontal, M_req_transverse])
    # Per-plane acceptance tolerance: 1 Nm or 2% of demand, whichever larger.
    _res_tol = np.maximum(1.0, 0.02 * np.abs(M_vec))

    def _accept(res):
        """Return clipped forces IFF the solver succeeded AND the (bound-
        clipped) solution actually satisfies the moment equilibrium. SLSQP
        can report success=True at a constraint-violating point, and the
        post-solve bound clip can itself break equilibrium — both are caught
        here, so we never accept a non-physical solution."""
        if res is None or not getattr(res, 'success', False):
            return None
        x = np.clip(res.x, f_min, f_max)
        if np.all(np.abs(A @ x - M_vec) <= _res_tol):
            return x
        return None

    # Feasible, well-conditioned problems converge in well under 500 SLSQP
    # iterations (the regression case and the vast majority of timesteps),
    # so this preserves the minimum-stress solution there. Genuinely hard /
    # infeasible problems (near-maximal flexed+asymmetric postures) fail
    # quickly and drop to the physical lsq best-effort below, rather than
    # thrashing for thousands of iterations.
    forces = _accept(minimize(cost, f0, jac=grad, method='SLSQP',
                              bounds=bounds, constraints=constraints,
                              options={'ftol': 1e-12, 'maxiter': 500}))
    if forces is None:
        # Physical best-effort fallback (NEVER the crude initial guess f0):
        # minimize the moment-balance violation ||A f - M|| subject to the
        # physiological force bounds. When the demanded moments are feasible
        # this recovers a constraint-satisfying solution; when they exceed
        # muscle capacity (near-maximal flexed/asymmetric postures) it
        # saturates the muscles toward the demand — which is the correct
        # physical outcome, rather than returning a spuriously low-force
        # solution that corrupts the downstream compression/dose.
        lsq = lsq_linear(A, M_vec, bounds=(f_min, f_max), max_iter=200)
        forces = np.clip(lsq.x, f_min, f_max)

    return {m: float(forces[i]) for i, m in enumerate(names)}


def get_muscle_summary_3d(forces: dict) -> dict:
    """
    Summarize 3D muscle forces by role and side.

    Parameters
    ----------
    forces : dict
        {muscle_name: force_N} from run_optimization_3d

    Returns
    -------
    dict with:
        'total_force_N' : total force across all muscles
        'extensor_force_N' : total extensor force
        'flexor_force_N' : total flexor/oblique force
        'left_force_N' : total left-side force
        'right_force_N' : total right-side force
        'asymmetry_ratio' : |L - R| / (L + R), 0 = symmetric
    """
    from model.body_params import MUSCLE_ROLES_3D

    total = sum(forces.values())
    ext = sum(f for m, f in forces.items() if MUSCLE_ROLES_3D.get(m) == 'extensor')
    flex = sum(f for m, f in forces.items() if MUSCLE_ROLES_3D.get(m) in ('flexor', 'oblique'))
    left = sum(f for m, f in forces.items() if m.endswith('_L'))
    right = sum(f for m, f in forces.items() if m.endswith('_R'))

    lr_sum = left + right
    asymmetry = abs(left - right) / lr_sum if lr_sum > 0 else 0.0

    return {
        'total_force_N':    total,
        'extensor_force_N': ext,
        'flexor_force_N':   flex,
        'left_force_N':     left,
        'right_force_N':    right,
        'asymmetry_ratio':  asymmetry,
    }
