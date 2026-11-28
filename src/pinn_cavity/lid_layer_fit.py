"""Least-squares fit of the analytic lid-layer family of the audit (F1) to a velocity field.

The family is :class:`pinn_cavity.diagnostics.LidLayer`, unchanged:

    u(x, y) = U g(x) exp(-(L/2 - y) / delta),   v = p = 0,
    g(x)    = (1 - exp(-(L/2 - x) / eps)) (1 - exp(-(L/2 + x) / eps)),

on the cavity [-L/2, L/2]^2. ``lid_layer_u`` evaluates it with NumPy on a tensor-product
grid, and the tests check it against the PyTorch module.

Fitting objective. For a target horizontal velocity ``u_t`` on the nodes kept by a mask
``M`` (all nodes by default),

    R(delta, eps) = || u_LL - u_t ||_M / || u_t ||_M,

the relative L2 residual with equal node weights. The lid-layer field has ``v = 0``, so
the distance of the velocity vector, ``sqrt(||u_LL - u_t||^2 + ||v_t||^2)``, is minimised
by the same parameters; the fit of ``u`` is also the fit of the vector.

The parameters are fitted as ``theta = ln(delta / L), ln(eps / L)`` within box bounds, by
``scipy.optimize.least_squares`` (trust-region reflective) with the analytic Jacobian,
from a grid of starting points. Identifiability is judged by the profile of ``R`` over each
parameter, the other one re-optimised: the set of values whose profile stays within a
factor ``1 + PROFILE_TOLERANCE`` of the minimum. Values below the grid spacing cannot be
resolved by the nodes and are reported as upper bounds only.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

# bounds in units of the cavity width L
DELTA_BOUNDS = (1e-4, 10.0)
EPS_BOUNDS = (1e-4, 1.0)
# starting points, log10 of the value in units of L
START_LOG10_DELTA = (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0)
START_LOG10_EPS = (-3.0, -2.0, -1.0, -0.5)
# convergence tolerances passed to least_squares
TOLERANCES = {"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12, "max_nfev": 2000}
# two minima are the same when log10 of both parameters agree to this
SAME_MINIMUM_LOG10 = 1e-3
# profile interval: parameter values whose profiled residual is within this factor above the minimum
PROFILE_TOLERANCE = 0.01
PROFILE_POINTS = 161
# a parameter within this distance of a bound (in log10) is reported as at the bound
AT_BOUND_LOG10 = 1e-3


def _g(x: np.ndarray, half: float, eps: float) -> np.ndarray:
    return (1 - np.exp(-(half - x) / eps)) * (1 - np.exp(-(half + x) / eps))


def _e(y: np.ndarray, half: float, delta: float) -> np.ndarray:
    return np.exp(-(half - y) / delta)


def lid_layer_u(x: np.ndarray, y: np.ndarray, width: float, lid: float, delta: float, eps: float) -> np.ndarray:
    """``u[i, j]`` of the lid-layer field at ``(x_i, y_j)``; ``delta`` and ``eps`` in length units."""
    half = width / 2
    return lid * np.outer(_g(x, half, eps), _e(y, half, delta))


class LidLayerFit:
    """Residual, Jacobian and profiles of ``R`` for one target field on one grid."""

    def __init__(self, x: np.ndarray, y: np.ndarray, u_target: np.ndarray, width: float, lid: float, mask: np.ndarray | None = None):
        self.x, self.y, self.width, self.lid, self.half = x, y, width, lid, width / 2
        self.u = u_target
        self.mask = np.ones_like(u_target, dtype=bool) if mask is None else mask
        self.norm = float(np.sqrt(np.sum(u_target[self.mask] ** 2)))
        if not self.norm > 0:
            raise ValueError("The target u is zero on the fitted nodes; the relative residual is undefined.")
        self.lower = np.log([DELTA_BOUNDS[0], EPS_BOUNDS[0]])
        self.upper = np.log([DELTA_BOUNDS[1], EPS_BOUNDS[1]])

    def _parts(self, theta):
        delta, eps = np.exp(theta) * self.width
        a = np.exp(-(self.half - self.x) / eps)
        b = np.exp(-(self.half + self.x) / eps)
        g = (1 - a) * (1 - b)
        e = _e(self.y, self.half, delta)
        # derivatives with respect to ln(eps) and ln(delta)
        dg = -(a * (self.half - self.x) / eps) * (1 - b) - (1 - a) * (b * (self.half + self.x) / eps)
        de = e * (self.half - self.y) / delta
        return g, e, dg, de

    def residual(self, theta) -> np.ndarray:
        g, e, _, _ = self._parts(theta)
        return ((self.lid * np.outer(g, e) - self.u)[self.mask]) / self.norm

    def jacobian(self, theta) -> np.ndarray:
        g, e, dg, de = self._parts(theta)
        d_delta = (self.lid * np.outer(g, de))[self.mask]
        d_eps = (self.lid * np.outer(dg, e))[self.mask]
        return np.stack([d_delta, d_eps], axis=1) / self.norm

    def relative_residual(self, theta) -> float:
        return float(np.sqrt(np.sum(self.residual(theta) ** 2)))

    def solve(self, theta0) -> dict:
        theta0 = np.clip(np.asarray(theta0, dtype=float), self.lower, self.upper)
        sol = least_squares(self.residual, theta0, jac=self.jacobian, bounds=(self.lower, self.upper), method="trf", x_scale=1.0, **TOLERANCES)
        return {
            "theta": sol.x,
            "relative_residual": float(np.sqrt(2 * sol.cost)),
            "status": int(sol.status),
            "success": bool(sol.success),
            "nfev": int(sol.nfev),
            "optimality": float(sol.optimality),
        }

    def profile(self, index: int, best_theta) -> dict:
        """Profile of ``R`` over parameter ``index`` (0: delta, 1: eps), the other re-optimised."""
        other = 1 - index

        def profiled(t: float) -> float:
            def f(s):
                theta = np.empty(2)
                theta[index], theta[other] = t, s
                return self.relative_residual(theta)

            r = minimize_scalar(f, bounds=(self.lower[other], self.upper[other]), method="bounded", options={"xatol": 1e-8})
            return min(float(r.fun), f(best_theta[other]))

        grid = np.linspace(self.lower[index], self.upper[index], PROFILE_POINTS)
        values = np.array([profiled(t) for t in grid])
        best = self.relative_residual(best_theta)
        level = best * (1 + PROFILE_TOLERANCE)
        inside = values <= level
        # the connected set around the optimum where the profile stays below the level; its ends are
        # located by bisection between the grid point inside it and the next one outside
        t0 = float(best_theta[index])
        below = grid[grid < t0][::-1]
        above = grid[grid > t0]

        def edge(candidates, inner):
            for t in candidates:
                if profiled(t) > level:
                    a, b = inner, t
                    for _ in range(40):
                        mid = 0.5 * (a + b)
                        a, b = (mid, b) if profiled(mid) <= level else (a, mid)
                    return a, t
                inner = t
            return inner, None

        lo_t, first_out_below = edge(below, t0)
        hi_t, first_out_above = edge(above, t0)
        outside = (grid < (first_out_below if first_out_below is not None else -np.inf)) | (
            grid > (first_out_above if first_out_above is not None else np.inf)
        )
        disconnected = bool(np.any(inside & outside))
        to_l = lambda t: float(math.exp(t))  # noqa: E731
        return {
            "interval_over_width": [to_l(lo_t), to_l(hi_t)],
            "interval_reaches_lower_bound": bool(lo_t <= self.lower[index] + AT_BOUND_LOG10 * math.log(10)),
            "interval_reaches_upper_bound": bool(hi_t >= self.upper[index] - AT_BOUND_LOG10 * math.log(10)),
            "other_region_within_tolerance": disconnected,
            "log10_grid_over_width": (grid / math.log(10)).tolist(),
            "profile_relative_residual": values.tolist(),
        }


def fit_lid_layer(
    x: np.ndarray, y: np.ndarray, u_target: np.ndarray, width: float, lid: float, mask: np.ndarray | None = None, profiles: bool = True
) -> dict:
    """Multi-start fit with convergence, uniqueness and identifiability diagnostics."""
    problem = LidLayerFit(x, y, u_target, width, lid, mask)
    starts = [np.log([10.0**a, 10.0**b]) for a in START_LOG10_DELTA for b in START_LOG10_EPS]
    solutions = [problem.solve(s) for s in starts]
    best = min(solutions, key=lambda s: s["relative_residual"])
    ln10 = math.log(10)

    # distinct local minima reached from the starts
    minima = []
    for s in solutions:
        if not s["success"]:
            continue
        for m in minima:
            if np.all(np.abs(s["theta"] - m["theta"]) / ln10 < SAME_MINIMUM_LOG10):
                m["starts"] += 1
                break
        else:
            minima.append({"theta": s["theta"], "relative_residual": s["relative_residual"], "starts": 1})
    minima.sort(key=lambda m: m["relative_residual"])
    competing = [m for m in minima[1:] if m["relative_residual"] <= best["relative_residual"] * (1 + PROFILE_TOLERANCE)]

    delta, eps = (float(v) for v in np.exp(best["theta"]))
    spacing = float(np.min(np.diff(x))) / width
    out = {
        "delta_over_width": delta,
        "eps_over_width": eps,
        "relative_residual_u": best["relative_residual"],
        "rms_residual_u_over_lid": best["relative_residual"] * problem.norm / math.sqrt(int(problem.mask.sum())) / lid,
        "nodes": int(problem.mask.sum()),
        "grid_spacing_over_width": spacing,
        "converged": bool(best["success"]),
        "least_squares_status": best["status"],
        "first_order_optimality": best["optimality"],
        "starts": len(starts),
        "starts_converged": sum(s["success"] for s in solutions),
        "starts_reaching_best": sum(
            bool(np.all(np.abs(s["theta"] - best["theta"]) / ln10 < SAME_MINIMUM_LOG10)) for s in solutions
        ),
        "distinct_minima": [
            {"delta_over_width": float(np.exp(m["theta"][0])), "eps_over_width": float(np.exp(m["theta"][1])),
             "relative_residual_u": m["relative_residual"], "starts": m["starts"]}
            for m in minima
        ],
        "competing_minima_within_tolerance": len(competing),
    }
    at_bound = {
        "delta": [abs(best["theta"][0] - problem.lower[0]) / ln10 < AT_BOUND_LOG10, abs(best["theta"][0] - problem.upper[0]) / ln10 < AT_BOUND_LOG10],
        "eps": [abs(best["theta"][1] - problem.lower[1]) / ln10 < AT_BOUND_LOG10, abs(best["theta"][1] - problem.upper[1]) / ln10 < AT_BOUND_LOG10],
    }
    out["at_bound"] = {k: bool(any(v)) for k, v in at_bound.items()}
    if profiles:
        out["profiles"] = {"delta": problem.profile(0, best["theta"]), "eps": problem.profile(1, best["theta"])}
        out["identifiability"] = {
            name: classify(value, spacing, out["at_bound"][name], out["profiles"][name], out["competing_minima_within_tolerance"])
            for name, value in (("delta", delta), ("eps", eps))
        }
    return out


def classify(value: float, spacing: float, at_bound: bool, profile: dict, competing: int) -> str:
    """One label per parameter, the first that applies.

    - ``at_bound``: the optimum lies on a bound of the search box.
    - ``non_unique``: another local minimum, or a disconnected region of the profile, is within the tolerance.
    - ``unbounded``: the profile interval reaches a bound, so the data do not limit the parameter on that side.
    - ``below_grid_spacing``: the value is below the node spacing; only an upper bound is resolved.
    - ``identified``: none of the above.
    """
    if at_bound:
        return "at_bound"
    if competing or profile["other_region_within_tolerance"]:
        return "non_unique"
    if profile["interval_reaches_lower_bound"] or profile["interval_reaches_upper_bound"]:
        return "unbounded"
    if value < spacing:
        return "below_grid_spacing"
    return "identified"


def lid_corner_mask(x: np.ndarray, y: np.ndarray, width: float, radius: float) -> np.ndarray:
    """Nodes at least ``radius * width`` from both lid corners (the definition of ``engine.corner_robust_metrics``)."""
    xx, yy = np.meshgrid(x, y, indexing="ij")
    top = y[-1]
    r = np.minimum(np.hypot(xx - x[0], yy - top), np.hypot(xx - x[-1], yy - top)) / width
    return r >= radius


def is_constant_field(u: np.ndarray, v: np.ndarray, lid: float, tolerance: float = 1e-6) -> bool:
    """Spatial standard deviation of both components below ``tolerance * lid``: the collapse of audit F2."""
    return bool(u.std() < tolerance * lid and v.std() < tolerance * lid)


def refit_delta(x, y, u_target, width: float, lid: float, eps_over_width: float, mask=None) -> dict:
    """Best ``delta`` for a fixed ``eps``, and the residual there (used where ``eps`` is not resolved)."""
    problem = LidLayerFit(x, y, u_target, width, lid, mask)
    t_eps = math.log(eps_over_width)
    r = minimize_scalar(lambda t: problem.relative_residual(np.array([t, t_eps])), bounds=(problem.lower[0], problem.upper[0]),
                        method="bounded", options={"xatol": 1e-10})
    return {"delta_over_width": float(math.exp(r.x)), "eps_over_width": eps_over_width, "relative_residual_u": float(r.fun)}
