"""Gap G6, feasibility only: the cost measurement runs on a tiny grid, and the record is consistent."""

import json
import sys

import numpy as np

from pinn_cavity import reference as ref
from pinn_cavity.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
try:
    import estimate_g6_cost as g6
finally:
    sys.path.remove(str(REPO_ROOT / "scripts"))


def _residual(psi, omega, re):
    """The residual of reference.solve_cavity, written out from its source."""
    n = psi.shape[0]
    dx, dy, lap = ref._operators(n)
    a_wall, b_wall = ref._wall_vorticity(n)
    interior = np.zeros((n, n), dtype=bool)
    interior[1:-1, 1:-1] = True
    interior = interior.ravel()
    psi, omega = psi.ravel(), omega.ravel()
    f_psi = np.where(interior, lap @ psi + omega, psi)
    transport = (dy @ psi) * (dx @ omega) - (dx @ psi) * (dy @ omega) - (lap @ omega) / re
    f_omega = np.where(interior, transport, omega - a_wall @ psi - b_wall)
    return np.concatenate([f_psi, f_omega])


def test_jacobian_is_the_derivative_of_the_solver_residual():
    n, re = 17, 100.0
    sol = ref.solve_cavity(re, n)
    assert np.abs(_residual(sol["psi"], sol["omega"], re)).max() < 1e-8   # the written-out residual is the solver's
    jac = g6.jacobian(sol["psi"], sol["omega"], re)
    rng = np.random.default_rng(0)
    d = rng.standard_normal(2 * n * n)
    dpsi, domega = d[: n * n].reshape(n, n), d[n * n :].reshape(n, n)
    eps = 1e-3   # the residual is quadratic, so the central difference is exact up to rounding
    fd = (_residual(sol["psi"] + eps * dpsi, sol["omega"] + eps * domega, re)
          - _residual(sol["psi"] - eps * dpsi, sol["omega"] - eps * domega, re)) / (2 * eps)
    assert np.allclose(jac @ d, fd, rtol=1e-8, atol=1e-6 * np.abs(fd).max())


def test_measure_one_on_a_tiny_grid():
    r = g6.measure_one(33)
    assert r["unknowns"] == 2 * 33**2 and r["lu_nnz"] > r["jacobian_nnz"] > 0 and r["peak_rss_bytes"] > 0


def test_power_law_through_the_last_two_points():
    a, c = g6.power_law([1.0, 2.0, 4.0], [5.0, 3.0, 12.0])
    assert np.isclose(a, 2.0) and np.isclose(c * 4.0**a, 12.0)


def test_feasibility_record():
    rec = json.loads((REPO_ROOT / "results" / "audit" / "g6_feasibility.json").read_text())
    assert [r["nodes_per_side"] for r in rec["measured"]] == [65, 129, 257, 513]
    proj = rec["projection_1025"]
    assert proj["unknowns"] == 2 * 1025**2
    assert proj["peak_rss_bytes_from_lu"] > proj["lu_bytes_estimate"] > rec["measured"][-1]["lu_bytes_estimate"]
    assert proj["newton_factorisations_per_reynolds_number"] == {"10": 4, "100": 5, "400": 10}
