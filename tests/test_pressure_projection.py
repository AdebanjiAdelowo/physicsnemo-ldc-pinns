"""Least-squares projection onto pressure gradients (G2-R1): synthetic fields with known decompositions."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

from pinn_cavity import pressure_projection as pp

L = 0.1


def grid(n):
    x = np.linspace(-L / 2, L / 2, n)
    return x, x[1] - x[0], 0.5 * (x[:-1] + x[1:])


def phi(x, y):
    """A smooth pressure with non-zero normal derivative on every wall."""
    s, t = x / L, y / L
    return np.sin(2.3 * s + 0.4) * np.cosh(1.7 * t) + 3 * s**3 * t


def grad_phi(x, y):
    s, t = x / L, y / L
    gx = (2.3 * np.cos(2.3 * s + 0.4) * np.cosh(1.7 * t) + 9 * s**2 * t) / L
    gy = (1.7 * np.sin(2.3 * s + 0.4) * np.sinh(1.7 * t) + 3 * s**3) / L
    return gx, gy


def curl_psi(x, y):
    """(d psi/dy, -d psi/dx) for psi = sin^2(pi s') sin^2(pi t'), s' = s + 1/2: divergence-free, zero normal flux."""
    a, b = np.pi * (x / L + 0.5), np.pi * (y / L + 0.5)
    return np.sin(a) ** 2 * 2 * np.sin(b) * np.cos(b) * np.pi / L, -2 * np.sin(a) * np.cos(a) * np.pi / L * np.sin(b) ** 2


def edges(field, n):
    x, _, xm = grid(n)
    ex = field(*np.meshgrid(xm, x, indexing="ij"))[0]
    ey = field(*np.meshgrid(x, xm, indexing="ij"))[1]
    return ex, ey


def norm(*a):
    return np.sqrt(sum(np.sum(b**2) for b in a))


@pytest.mark.parametrize("n", [33, 65])
def test_a_gradient_field_is_recovered_with_a_vanishing_remainder(n):
    x, h, _ = grid(n)
    gx, gy = edges(grad_phi, n)
    out = pp.project(gx, gy, h)
    exact = phi(*np.meshgrid(x, x, indexing="ij"))
    assert out["record"]["incompatible_share_of_norm"] < 2e-3
    assert np.max(np.abs(out["p"] - (exact - exact.mean()))) / np.ptp(exact) < 2e-3
    assert abs(out["record"]["pressure_mean"]) < 1e-12


def test_the_error_on_a_gradient_field_falls_at_second_order():
    errs = []
    for n in (33, 65, 129):
        _, h, _ = grid(n)
        gx, gy = edges(grad_phi, n)
        errs.append(pp.project(gx, gy, h)["record"]["incompatible_share_of_norm"])
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rates > 1.8), rates


def test_a_divergence_free_field_without_normal_flux_has_no_realisable_part():
    _, h, _ = grid(65)
    gx, gy = edges(curl_psi, 65)
    out = pp.project(gx, gy, h)
    assert out["record"]["solvable_share_of_norm"] < 5e-3
    assert out["record"]["incompatible_share_of_norm"] > 0.999


def test_a_mixed_field_is_split_into_its_two_parts():
    n = 129
    _, h, _ = grid(n)
    ax, ay = edges(grad_phi, n)
    bx, by = edges(curl_psi, n)
    out = pp.project(ax + bx, ay + by, h)
    assert norm(out["px"] - ax, out["py"] - ay) / norm(ax, ay) < 2e-3
    assert norm(out["rx"] - bx, out["ry"] - by) / norm(bx, by) < 2e-3


def test_remainder_is_orthogonal_and_discretely_divergence_free():
    rng = np.random.default_rng(0)
    n = 40
    gx, gy = rng.normal(size=(n - 1, n)), rng.normal(size=(n, n - 1))
    out = pp.project(gx, gy, 0.01)
    assert out["record"]["orthogonality"] < 1e-12
    assert np.max(np.abs(pp.divergence_transpose(out["rx"], out["ry"], 0.01))) < 1e-9 * np.max(np.abs(pp.divergence_transpose(gx, gy, 0.01)))
    assert out["record"]["compatibility_sum_of_rhs"] < 1e-9


def test_the_solve_matches_an_independent_sparse_least_squares_and_is_gauge_invariant():
    rng = np.random.default_rng(1)
    n, h = 17, 0.02
    gx, gy = rng.normal(size=(n - 1, n)), rng.normal(size=(n, n - 1))
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []
    k = 0
    for i in range(n - 1):
        for j in range(n):
            rows += [k, k]; cols += [idx[i + 1, j], idx[i, j]]; vals += [1 / h, -1 / h]; k += 1
    for i in range(n):
        for j in range(n - 1):
            rows += [k, k]; cols += [idx[i, j + 1], idx[i, j]]; vals += [1 / h, -1 / h]; k += 1
    D = sp.csr_matrix((vals, (rows, cols)), shape=(k, n * n))
    b = np.concatenate([gx.ravel(), gy.ravel()])
    ref = lsqr(D, b, atol=1e-14, btol=1e-14, iter_lim=50000)[0].reshape(n, n)
    p = pp.solve(gx, gy, h)
    # the same pressure up to a constant, the same gradient whatever the constant
    assert np.max(np.abs((p - p.mean()) - (ref - ref.mean()))) < 1e-8 * np.ptp(ref)
    for c in (0.0, 3.7, -1e3):
        px, py = pp.edge_gradient(p + c, h)
        rx, ry = pp.edge_gradient(ref, h)
        assert np.max(np.abs(px - rx)) < 1e-8 * np.max(np.abs(rx)) and np.max(np.abs(py - ry)) < 1e-8 * np.max(np.abs(ry))


def test_node_values_average_the_adjacent_edges():
    ex = np.arange(12.0).reshape(3, 4)
    ey = np.arange(12.0).reshape(4, 3)
    nx, ny = pp.node_values(ex, ey)
    assert nx.shape == ny.shape == (4, 4)
    assert nx[1, 2] == 0.5 * (ex[0, 2] + ex[1, 2]) and nx[0, 2] == ex[0, 2] and nx[3, 2] == ex[2, 2]
    assert ny[2, 1] == 0.5 * (ey[2, 0] + ey[2, 1]) and ny[2, 0] == ey[2, 0] and ny[2, 3] == ey[2, 2]
