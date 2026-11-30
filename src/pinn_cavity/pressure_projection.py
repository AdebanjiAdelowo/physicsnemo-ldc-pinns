"""Least-squares projection of a vector field onto pressure gradients (amendment G2-R1).

Continuous problem. On the cavity Omega with boundary dOmega and outward normal n, given a target
field g, find the pressure p that minimises

    J(p) = integral over Omega of |grad p - g|^2.

Its Euler-Lagrange equations are the Neumann problem

    lap p = div g                in Omega,
    dp/dn = g . n                on dOmega        (natural boundary condition of J),

which is solvable for every g, since integral(div g) = boundary integral(g . n) by the divergence
theorem. Its solution is unique up to a constant (the gauge), fixed here by mean(p) = 0; grad p
does not depend on the gauge. The remainder r = g - grad p satisfies div r = 0 in Omega and
r . n = 0 on dOmega, and is L2-orthogonal to every gradient: g = grad p + r is the Helmholtz-Hodge
decomposition of g, with grad p the solvable (realisable) component and r the incompatible one.

Discretisation. Nodes of a uniform n x n grid with spacing h. The unknown p lives on the nodes,
and the gradient on the grid edges, by the two-point differences

    (D p) on the edge (i+1/2, j) = (p[i+1, j] - p[i, j]) / h,    and likewise in y,

with the target sampled at the edge midpoints. The discrete functional |D p - g|^2 summed over all
edges has the normal equations D^T D p = D^T g. D^T D is the five-point Laplacian with the discrete
natural (Neumann) boundary condition: a graph Laplacian, whose null space holds only the constants
(no odd-even modes, unlike central differences on the nodes). It is diagonalised by the type-II
discrete cosine transform, with eigenvalues (2 - 2 cos(pi k / n) + 2 - 2 cos(pi l / n)) / h^2, so
the solve is exact up to rounding. The discrete remainder r = g - D p satisfies D^T r = 0 exactly
(discrete divergence-free with zero boundary flux) and sum(r * D p) = 0. Values at the nodes are
the averages of the two adjacent edges (one edge at the boundary).
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn


def edge_gradient(p: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """``D p``: differences on the x edges, shape (n-1, n), and on the y edges, shape (n, n-1)."""
    return np.diff(p, axis=0) / h, np.diff(p, axis=1) / h


def divergence_transpose(gx: np.ndarray, gy: np.ndarray, h: float) -> np.ndarray:
    """``D^T g`` on the nodes, for edge fields ``gx`` (n-1, n) and ``gy`` (n, n-1)."""
    n = gx.shape[1]
    out = np.zeros((n, n))
    out[:-1, :] -= gx
    out[1:, :] += gx
    out[:, :-1] -= gy
    out[:, 1:] += gy
    return out / h


def solve(gx: np.ndarray, gy: np.ndarray, h: float) -> np.ndarray:
    """The mean-zero minimiser of ``|D p - g|^2`` over the nodes."""
    rhs = divergence_transpose(gx, gy, h)
    n = rhs.shape[0]
    lam = 2 - 2 * np.cos(np.pi * np.arange(n) / n)
    eig = (lam[:, None] + lam[None, :]) / h**2
    eig[0, 0] = 1.0
    coeff = dctn(rhs, type=2, norm="ortho") / eig
    coeff[0, 0] = 0.0                       # gauge: mean(p) = 0
    return idctn(coeff, type=2, norm="ortho")


def node_values(ex: np.ndarray, ey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edge fields averaged onto the nodes (the single adjacent edge on the boundary)."""
    n = ex.shape[1]
    nx, ny = np.empty((n, n)), np.empty((n, n))
    nx[1:-1, :] = 0.5 * (ex[:-1, :] + ex[1:, :])
    nx[0, :], nx[-1, :] = ex[0, :], ex[-1, :]
    ny[:, 1:-1] = 0.5 * (ey[:, :-1] + ey[:, 1:])
    ny[:, 0], ny[:, -1] = ey[:, 0], ey[:, -1]
    return nx, ny


def project(gx: np.ndarray, gy: np.ndarray, h: float) -> dict:
    """Helmholtz-Hodge split of the edge field ``g`` into ``D p`` and the remainder, with its record."""
    p = solve(gx, gy, h)
    px, py = edge_gradient(p, h)
    rx, ry = gx - px, gy - py
    g2 = float(np.sum(gx**2) + np.sum(gy**2))
    s2 = float(np.sum(px**2) + np.sum(py**2))
    r2 = float(np.sum(rx**2) + np.sum(ry**2))
    div_r = divergence_transpose(rx, ry, h)
    return {
        "p": p, "px": px, "py": py, "rx": rx, "ry": ry,
        "record": {
            "nodes_per_side": int(p.shape[0]),
            "spacing": float(h),
            "target_norm_sq": g2,
            "solvable_share_of_norm": float(np.sqrt(s2 / g2)) if g2 > 0 else 0.0,
            "incompatible_share_of_norm": float(np.sqrt(r2 / g2)) if g2 > 0 else 0.0,
            "orthogonality": float(abs(np.sum(rx * px) + np.sum(ry * py)) / g2) if g2 > 0 else 0.0,
            "max_discrete_divergence_of_remainder": float(np.max(np.abs(div_r)) * h / np.sqrt(g2 / (2 * p.size))) if g2 > 0 else 0.0,
            "compatibility_sum_of_rhs": float(abs(np.sum(divergence_transpose(gx, gy, h)))),
            "pressure_mean": float(np.mean(p)),
        },
    }
