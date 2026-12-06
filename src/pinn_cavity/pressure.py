"""Reference pressure of the steady cavity flow (gap G5).

The finite-difference reference (:mod:`pinn_cavity.reference`) solves for the stream function and
the vorticity only. The pressure follows from the velocity. In dimensionless form (unit square, unit
lid speed, unit density) the steady momentum equation is

    grad p = g,     g = -(u . grad) u + (1/Re) lap u = -(u . grad) u + (1/Re) (-omega_y, omega_x),

with omega = v_x - u_y, using lap u = -curl omega for a divergence-free field. Taking the divergence
and using continuity gives the pressure Poisson equation, and the normal component at the walls gives
its Neumann data:

    lap p = 2 (u_x v_y - u_y v_x)          in the cavity,
    dp/dn = n . g                           on the walls.

On the cavity walls the velocity is constant along the wall and its normal component vanishes, so
the convective part of n . g is zero and dp/dn = (1/Re) d(omega)/ds, a tangential derivative of the
wall vorticity: +omega_x / Re on the lid, -omega_x / Re on the bottom, +omega_y / Re on the left wall
and -omega_y / Re on the right wall. The general form n . g is evaluated here, so that the same code
handles manufactured flows that do not satisfy the cavity boundary conditions.

Lid corners. At (0, 1) and (1, 1) the velocity is discontinuous. Locally the flow is Stokes flow in the
corner between a sliding and a fixed wall, whose pressure is (1/Re) K (pi Y + 2 X) / R^2 in local
coordinates (``stokes_corner_pressure``): p grows like 1/r and the Neumann data like 1/r^2. The pressure
is integrable, so its mean is defined, but its L2 norm grows logarithmically with grid refinement, and
no comparison includes the corner nodes. Two regularisations are provided: the analytic corner pressure
can be subtracted (its gradient removed from g and the pressure added back), and the remaining target can
be dropped within a radius of each lid corner (``lid_corner_exclusion``). Comparisons are made on regions
that leave out a neighbourhood of each lid corner, with the gauge fixed on that region.

Two discretisations of the same continuous problem are implemented.

* Weak form (the reference): the least-squares projection of g onto gradients on the grid edges
  (:func:`projection_pressure`, built on :mod:`pinn_cavity.pressure_projection`). Its Euler-Lagrange
  equations are lap p = div g with dp/dn = g . n, and div g = 2 (u_x v_y - u_y v_x) for a divergence-free
  field, so it solves the problem above with the Neumann condition imposed naturally, without pointwise
  wall data.
* Strong form (:func:`solve_poisson_neumann`): nodal source and nodal Neumann data from the wall vorticity,
  five-point Laplacian with a mirror ghost node outside each wall that carries the Neumann data
  (p_ghost = p_inner + 2 h dp/dn). This is the vertex-centred finite-volume scheme with half and quarter
  control volumes on the walls and corners, it is diagonalised by the type-I discrete cosine transform,
  and it is second-order accurate on smooth manufactured flows (Kovasznay flow). Solvability requires the
  trapezoidal sum of the right-hand side to vanish; the discrete defect is removed by a uniform shift of
  the source and reported. On the cavity it does not converge: the side-wall Neumann data next to each lid
  corner carry a net flux of order 1/h (measured: it doubles with each refinement, with opposite signs on
  the left and right walls) that the lid data do not balance locally. The global solvability defect stays
  small, but the field acquires a left-right tilt of order 1/h. Subtracting the corner pressure does not
  remove it, because the imbalance is in the discrete wall vorticity next to the corner. The strong form is
  kept as a documented negative result of the corner sensitivity study.

In both forms the mean of p is fixed to zero, and derivatives of the velocity are second-order central
differences inside and second-order one-sided differences at the walls (``numpy.gradient`` with
``edge_order=2``). The wall vorticity is rebuilt from the stream function exactly as the reference solver
defines it (Thom's formula), so g uses the solver's own vorticity.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.fft import dctn, idctn

from . import pressure_projection as proj

WALLS = ("bottom", "top", "left", "right")


def derivatives(f: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """``(f_x, f_y)`` on the nodes of a field indexed ``[i, j]`` for ``(x_i, y_j)``."""
    return np.gradient(f, h, edge_order=2)


def vorticity_from_streamfunction(psi: np.ndarray, h: float, lid_speed: float = 1.0) -> np.ndarray:
    """The vorticity of the reference solver: ``-lap psi`` inside, Thom's formula on the walls, 0 at the corners.

    Reproduces ``reference.solve_cavity``'s ``omega`` up to its Newton tolerance.
    """
    n = psi.shape[0]
    omega = np.zeros_like(psi)
    omega[1:-1, 1:-1] = -(psi[2:, 1:-1] + psi[:-2, 1:-1] + psi[1:-1, 2:] + psi[1:-1, :-2] - 4 * psi[1:-1, 1:-1]) / h**2
    inner = slice(1, n - 1)
    omega[0, inner] = -2 * psi[1, inner] / h**2
    omega[-1, inner] = -2 * psi[-2, inner] / h**2
    omega[inner, 0] = -2 * psi[inner, 1] / h**2
    omega[inner, -1] = -2 * psi[inner, -2] / h**2 - 2 * lid_speed / h
    return omega


def poisson_source(u: np.ndarray, v: np.ndarray, h: float) -> np.ndarray:
    """``2 (u_x v_y - u_y v_x)`` on the nodes."""
    ux, uy = derivatives(u, h)
    vx, vy = derivatives(v, h)
    return 2 * (ux * vy - uy * vx)


def momentum_target(u: np.ndarray, v: np.ndarray, omega: np.ndarray, reynolds: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """``g = -(u . grad) u + (1/Re) (-omega_y, omega_x)`` on the nodes."""
    ux, uy = derivatives(u, h)
    vx, vy = derivatives(v, h)
    wx, wy = derivatives(omega, h)
    return -(u * ux + v * uy) - wy / reynolds, -(u * vx + v * vy) + wx / reynolds


def _tangential(values: np.ndarray, h: float) -> np.ndarray:
    """Derivative along a wall from its inner nodes; the corner entries are extrapolated linearly."""
    d = np.empty_like(values)
    d[1:-1] = np.gradient(values[1:-1], h, edge_order=2)
    d[0] = 2 * d[1] - d[2]
    d[-1] = 2 * d[-2] - d[-3]
    return d


def wall_neumann(u: np.ndarray, v: np.ndarray, omega: np.ndarray, reynolds: float, h: float) -> dict:
    """``dp/dn = n . g`` along each wall, arrays of length n ordered by the wall coordinate.

    The viscous part uses the tangential derivative of the wall vorticity (inner wall nodes only, so the
    corner values of omega are never used); the convective part uses one-sided differences of u and v.
    """
    ux, uy = derivatives(u, h)
    vx, vy = derivatives(v, h)
    conv_x, conv_y = -(u * ux + v * uy), -(u * vx + v * vy)
    return {
        "bottom": -conv_y[:, 0] - _tangential(omega[:, 0], h) / reynolds,
        "top": conv_y[:, -1] + _tangential(omega[:, -1], h) / reynolds,
        "left": -conv_x[0, :] + _tangential(omega[0, :], h) / reynolds,
        "right": conv_x[-1, :] - _tangential(omega[-1, :], h) / reynolds,
    }


def lid_corner_distance(n: int) -> np.ndarray:
    """Distance of every node of the unit square from the nearer lid corner, (0, 1) or (1, 1)."""
    s = np.linspace(0.0, 1.0, n)
    x, y = np.meshgrid(s, s, indexing="ij")
    return np.minimum(np.hypot(x, y - 1), np.hypot(x - 1, y - 1))


def solve_reflected_laplacian(rhs: np.ndarray, h: float) -> np.ndarray:
    """Solution of ``L p = rhs`` for the five-point Laplacian with mirror ghost nodes (``p[-1] = p[1]``).

    The cosines ``cos(pi k i / (n - 1))`` are its eigenvectors, so the type-I discrete cosine transform
    diagonalises it. ``rhs`` must have zero trapezoidal sum; the result has mean zero.
    """
    n = rhs.shape[0]
    lam = 2 - 2 * np.cos(np.pi * np.arange(n) / (n - 1))
    eig = -(lam[:, None] + lam[None, :]) / h**2
    eig[0, 0] = 1.0
    coeff = dctn(rhs, type=1) / eig
    coeff[0, 0] = 0.0
    p = idctn(coeff, type=1)
    return p - p.mean()


def trapezoid_weights(n: int) -> np.ndarray:
    """Control-volume areas over h^2: 1 inside, 1/2 on a wall, 1/4 at a corner."""
    w = np.ones(n)
    w[0] = w[-1] = 0.5
    return w[:, None] * w[None, :]


def solve_poisson_neumann(
    source: np.ndarray, neumann: dict, h: float, lid_corner_exclusion: float = 0.0, singular_lid_corners: bool = True
) -> dict:
    """Second-order solve of ``lap p = source`` with ``dp/dn`` from ``neumann``, mean(p) = 0.

    Ghost nodes outside each wall carry the Neumann data, ``p_ghost = p_inner + 2 h dp/dn``, so a wall
    node's equation is the reflected five-point Laplacian with the source ``f - (2/h) dp/dn`` (summed
    over both walls at a corner). This is the vertex-centred finite-volume scheme with half and quarter
    control volumes on the walls and corners, scaled by the volume.

    ``lid_corner_exclusion``: wall nodes closer than this to a lid corner contribute no Neumann data.
    With ``singular_lid_corners`` the two lid-corner nodes contribute none in any case (their data are
    undefined for the cavity). The solvability defect (the trapezoidal sum of the right-hand side) is
    removed by a uniform shift of the source and reported relative to the sum of absolute terms.
    """
    n = source.shape[0]
    flux = np.zeros((n, n))
    flux[:, 0] += neumann["bottom"]
    flux[:, -1] += neumann["top"]
    flux[0, :] += neumann["left"]
    flux[-1, :] += neumann["right"]
    dist = lid_corner_distance(n)
    drop = dist < lid_corner_exclusion - 1e-12
    if singular_lid_corners:
        drop |= dist < 1e-12
    flux[drop] = 0.0
    rhs = source - 2 * flux / h
    w = trapezoid_weights(n)
    defect = float(np.sum(w * rhs))
    scale = float(np.sum(w * np.abs(source)) + np.sum(w * np.abs(2 * flux / h)))
    rhs = rhs - defect / w.sum()
    return {
        "p": solve_reflected_laplacian(rhs, h),
        "solvability_defect": defect / scale if scale > 0 else 0.0,
        "excluded_wall_nodes": int(np.count_nonzero(drop & _wall_mask(n))),
    }


def _wall_mask(n: int) -> np.ndarray:
    m = np.zeros((n, n), dtype=bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = True
    return m


# Stokes flow in the corner between a sliding and a fixed wall at a right angle (Taylor's scraper).
# In local coordinates with the sliding wall on Y = 0 moving at unit speed away from the corner along +X and
# the fixed wall on X = 0, psi = r F(theta) with F(0) = 0, F'(0) = 1, F(pi/2) = F'(pi/2) = 0, and
#     p = (1/Re) K (pi Y + 2 X) / (X^2 + Y^2),     K = 4 / (4 - pi^2),
# which is harmonic and satisfies grad p = (1/Re) lap u exactly (verified symbolically, and by a test).
STOKES_CORNER_K = 4.0 / (4.0 - np.pi**2)


def _corner_q(xl: np.ndarray, yl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``q = (pi Y + 2 X) / R^2`` and its derivatives in local coordinates; zero at the corner itself."""
    r2 = xl**2 + yl**2
    safe = np.where(r2 > 0, r2, 1.0)
    num = np.pi * yl + 2 * xl
    q = np.where(r2 > 0, num / safe, 0.0)
    qx = np.where(r2 > 0, 2 / safe - 2 * xl * num / safe**2, 0.0)
    qy = np.where(r2 > 0, np.pi / safe - 2 * yl * num / safe**2, 0.0)
    return q, qx, qy


def stokes_corner_pressure(x: np.ndarray, y: np.ndarray, reynolds: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Singular Stokes pressure of both lid corners of the unit cavity, and its gradient, at points ``(x, y)``.

    Left corner (0, 1): local X = x, Y = 1 - y, and the lid moves away from it. Right corner (1, 1):
    local X = 1 - x, Y = 1 - y, and the lid moves towards it, which reverses the sign of the flow and of p.
    The values at the two corner points themselves are set to zero.
    """
    k = STOKES_CORNER_K / reynolds
    ql, qlx, qly = _corner_q(x, 1 - y)
    qr, qrx, qry = _corner_q(1 - x, 1 - y)
    p = k * (ql - qr)
    px = k * (qlx + qrx)
    py = k * (-qly + qry)
    return p, px, py


def _grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, 1.0, n)
    return np.meshgrid(s, s, indexing="ij")


def subtract_corner_neumann(neumann: dict, reynolds: float, n: int) -> dict:
    """Neumann data minus the normal derivative of :func:`stokes_corner_pressure` on each wall."""
    x, y = _grid(n)
    _, px, py = stokes_corner_pressure(x, y, reynolds)
    return {
        "bottom": neumann["bottom"] + py[:, 0],
        "top": neumann["top"] - py[:, -1],
        "left": neumann["left"] + px[0, :],
        "right": neumann["right"] - px[-1, :],
    }


def regularised_pressure(source: np.ndarray, neumann: dict, reynolds: float, h: float, lid_corner_exclusion: float = 0.0) -> dict:
    """Poisson solve with the Stokes corner singularity subtracted: p = p_corner + p_regular.

    p_corner is harmonic, so p_regular has the same source and the Neumann data minus those of p_corner,
    which removes their 1/r^2 growth at the lid corners. The result has mean zero over the nodes; the
    two corner nodes, where p is undefined, hold the regular part only.
    """
    n = source.shape[0]
    x, y = _grid(n)
    p_corner, _, _ = stokes_corner_pressure(x, y, reynolds)
    out = solve_poisson_neumann(source, subtract_corner_neumann(neumann, reynolds, n), h, lid_corner_exclusion)
    p = out["p"] + p_corner
    out["p"] = p - p.mean()
    return out


def projection_pressure(u: np.ndarray, v: np.ndarray, omega: np.ndarray, reynolds: float, h: float,
                        subtract_corners: bool = True, lid_corner_exclusion: float = 0.0) -> dict:
    """Least-squares projection of the momentum target g onto gradients, on the grid edges.

    g is evaluated on the nodes and averaged to the edge midpoints. With ``subtract_corners`` the gradient
    of :func:`stokes_corner_pressure` is removed from g first and that pressure added back afterwards.
    ``lid_corner_exclusion``: the (remaining) target is set to zero at nodes closer than this to a lid
    corner. Returns p (mean zero) and the share of g that is not a gradient.
    """
    gx, gy = momentum_target(u, v, omega, reynolds, h)
    n = u.shape[0]
    p_corner = np.zeros((n, n))
    if subtract_corners:
        x, y = _grid(n)
        p_corner, cx, cy = stokes_corner_pressure(x, y, reynolds)
        gx, gy = gx - cx, gy - cy
    if lid_corner_exclusion > 0:
        drop = lid_corner_distance(n) < lid_corner_exclusion - 1e-12
        gx, gy = np.where(drop, 0.0, gx), np.where(drop, 0.0, gy)
    ex = 0.5 * (gx[1:, :] + gx[:-1, :])
    ey = 0.5 * (gy[:, 1:] + gy[:, :-1])
    out = proj.project(ex, ey, h)
    p = out["p"] + p_corner
    return {"p": p - p.mean(), "record": out["record"]}


def region_mask(n: int, lid_corner_radius: float = 0.0, core: float | None = None) -> np.ndarray:
    """Nodes at least ``lid_corner_radius`` from both lid corners, optionally within ``[core, 1 - core]^2``."""
    mask = lid_corner_distance(n) >= lid_corner_radius
    if core is not None:
        s = np.linspace(0.0, 1.0, n)
        inside = (s >= core - 1e-12) & (s <= 1 - core + 1e-12)
        mask &= inside[:, None] & inside[None, :]
    return mask


def gauge(p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``p`` minus its mean over ``mask`` (the best constant shift on that region)."""
    return p - p[mask].mean()


def compare(p: np.ndarray, p_ref: np.ndarray, mask: np.ndarray) -> dict:
    """Pressure difference on ``mask`` with both gauges fixed on ``mask``, relative to the reference."""
    a, b = gauge(p, mask)[mask], gauge(p_ref, mask)[mask]
    norm = float(np.sqrt(np.sum(b**2)))
    diff = a - b
    sa, sb = float(np.std(a)), float(np.std(b))
    return {
        "nodes": int(mask.sum()),
        "rel_l2": float(np.sqrt(np.sum(diff**2)) / norm) if norm > 0 else float("nan"),
        "max_abs_difference": float(np.abs(diff).max()),
        "reference_rms": float(np.sqrt(np.mean(b**2))),
        "rms_ratio": sa / sb if sb > 0 else float("nan"),
        "correlation": float(np.mean(a * b) / (sa * sb)) if sa > 0 and sb > 0 else float("nan"),
    }


def momentum_consistency(p: np.ndarray, u: np.ndarray, v: np.ndarray, omega: np.ndarray, reynolds: float, h: float,
                         mask: np.ndarray) -> float:
    """``|grad p - g| / |g|`` over ``mask`` (inner nodes only): how far g is from being the gradient of p."""
    gx, gy = momentum_target(u, v, omega, reynolds, h)
    px, py = derivatives(p, h)
    inner = np.zeros_like(mask)
    inner[1:-1, 1:-1] = True
    m = mask & inner
    num = np.sum((px - gx)[m] ** 2 + (py - gy)[m] ** 2)
    den = np.sum(gx[m] ** 2 + gy[m] ** 2)
    return float(np.sqrt(num / den))


def reference_pressure(psi: np.ndarray, u: np.ndarray, v: np.ndarray, reynolds: float, lid_corner_exclusion: float = 0.0) -> dict:
    """Pressure of a dimensionless reference solution (unit square, unit lid speed): weak form, corners subtracted."""
    n = psi.shape[0]
    h = 1.0 / (n - 1)
    omega = vorticity_from_streamfunction(psi, h)
    out = projection_pressure(u, v, omega, reynolds, h, subtract_corners=True, lid_corner_exclusion=lid_corner_exclusion)
    out["omega"] = omega
    return out


# Kovasznay (1948): an exact steady Navier-Stokes solution with a known pressure, used as manufactured data.
def kovasznay(reynolds: float, n: int, x0: float = -0.5, y0: float = -0.5) -> dict:
    """Velocity, vorticity and pressure of Kovasznay flow on ``[x0, x0 + 1] x [y0, y0 + 1]`` with n nodes per side."""
    lam = reynolds / 2 - np.sqrt(reynolds**2 / 4 + 4 * np.pi**2)
    s = np.linspace(0.0, 1.0, n)
    x, y = np.meshgrid(x0 + s, y0 + s, indexing="ij")
    e = np.exp(lam * x)
    u = 1 - e * np.cos(2 * np.pi * y)
    v = lam / (2 * np.pi) * e * np.sin(2 * np.pi * y)
    omega = (lam**2 / (2 * np.pi) - 2 * np.pi) * e * np.sin(2 * np.pi * y)
    p = 0.5 * (1 - np.exp(2 * lam * x))
    return {"u": u, "v": v, "omega": omega, "p": p - p.mean(), "lambda": lam}


def kovasznay_errors(reynolds: float, n: int) -> dict:
    """Errors of the Poisson solve and of the projection against the exact Kovasznay pressure."""
    k = kovasznay(reynolds, n)
    h = 1.0 / (n - 1)
    full = np.ones((n, n), dtype=bool)
    sol = solve_poisson_neumann(poisson_source(k["u"], k["v"], h), wall_neumann(k["u"], k["v"], k["omega"], reynolds, h), h,
                                singular_lid_corners=False)
    lsq = projection_pressure(k["u"], k["v"], k["omega"], reynolds, h, subtract_corners=False)
    return {
        "nodes_per_side": n,
        "poisson_rel_l2": compare(sol["p"], k["p"], full)["rel_l2"],
        "poisson_max_abs": compare(sol["p"], k["p"], full)["max_abs_difference"],
        "projection_rel_l2": compare(lsq["p"], k["p"], full)["rel_l2"],
        "solvability_defect": sol["solvability_defect"],
    }


def observed_order(errors: list[float]) -> list[float]:
    """``log2(e_k / e_{k+1})`` for errors on grids refined by factors of two."""
    return [float(np.log2(a / b)) for a, b in pairwise(errors)]
