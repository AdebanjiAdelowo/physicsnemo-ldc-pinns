"""Gap G5: reference pressure. Deterministic, CPU only, no network access, a few seconds."""

import json
from pathlib import Path

import numpy as np
import pytest

from pinn_cavity import pressure as pr
from pinn_cavity import reference as ref

ROOT = Path(__file__).resolve().parents[1]


def test_strong_form_is_second_order_on_kovasznay_flow():
    errs = [pr.kovasznay_errors(10.0, n) for n in (33, 65, 129)]
    orders = pr.observed_order([e["poisson_rel_l2"] for e in errs])
    assert min(orders) > 1.9
    assert errs[-1]["poisson_rel_l2"] < 2e-3


def test_weak_form_is_second_order_on_kovasznay_flow():
    errs = [pr.kovasznay_errors(40.0, n) for n in (33, 65, 129)]
    orders = pr.observed_order([e["projection_rel_l2"] for e in errs])
    assert min(orders) > 1.8
    assert errs[-1]["projection_rel_l2"] < 1e-3


def test_kovasznay_pressure_satisfies_the_momentum_equation():
    # the manufactured data themselves: grad p = -(u.grad)u + (1/Re)(-omega_y, omega_x) to discretisation error
    re, n = 20.0, 257
    k = pr.kovasznay(re, n)
    h = 1 / (n - 1)
    full = np.ones((n, n), dtype=bool)
    assert pr.momentum_consistency(k["p"], k["u"], k["v"], k["omega"], re, h, full) < 1e-3


def test_vorticity_rebuilt_from_psi_matches_the_solver():
    sol = ref.solve_cavity(10.0, 33)
    omega = pr.vorticity_from_streamfunction(sol["psi"], 1 / 32)
    assert np.abs(omega - sol["omega"]).max() < 1e-9 * np.abs(sol["omega"]).max()


def test_stokes_corner_pressure_gradient_and_harmonicity():
    x, y = np.meshgrid(np.linspace(0.2, 0.8, 7), np.linspace(0.3, 0.9, 7), indexing="ij")
    p, px, py = pr.stokes_corner_pressure(x, y, 50.0)
    d = 1e-6
    fx = (pr.stokes_corner_pressure(x + d, y, 50.0)[0] - pr.stokes_corner_pressure(x - d, y, 50.0)[0]) / (2 * d)
    fy = (pr.stokes_corner_pressure(x, y + d, 50.0)[0] - pr.stokes_corner_pressure(x, y - d, 50.0)[0]) / (2 * d)
    assert np.allclose(px, fx, rtol=1e-6, atol=1e-8)
    assert np.allclose(py, fy, rtol=1e-6, atol=1e-8)
    d = 1e-3
    lap = sum(pr.stokes_corner_pressure(x + a, y + b, 50.0)[0] for a, b in ((d, 0), (-d, 0), (0, d), (0, -d))) - 4 * p
    assert np.abs(lap / d**2).max() < 1e-4 * np.abs(p).max() / 0.1**2
    # sign: suction where the lid leaves the left corner, overpressure where it enters the right corner
    near = 0.01
    assert pr.stokes_corner_pressure(np.array(near), np.array(1.0), 1.0)[0] < 0
    assert pr.stokes_corner_pressure(np.array(1 - near), np.array(1.0), 1.0)[0] > 0


def _stokes_corner_velocity(xl, yl):
    """Velocity of Taylor's scraper flow in local coordinates (lid on Y = 0 moving along +X)."""
    c = 4 - np.pi**2
    th = np.arctan2(yl, xl)
    f = (2 * np.pi * th * np.sin(th) + 4 * th * np.cos(th) - np.pi**2 * np.sin(th)) / c
    fp = (2 * np.pi * (np.sin(th) + th * np.cos(th)) + 4 * (np.cos(th) - th * np.sin(th)) - np.pi**2 * np.cos(th)) / c
    ur, ut = fp, -f
    return ur * np.cos(th) - ut * np.sin(th), ur * np.sin(th) + ut * np.cos(th)


def test_stokes_corner_pressure_balances_the_viscous_term_of_the_scraper_flow():
    # grad p = (1/Re) lap u for the local Stokes solution of the left lid corner (local X = x, Y = 1 - y)
    re, d = 7.0, 1e-3
    pts = [(0.03, 0.05), (0.08, 0.02), (0.05, 0.1)]
    for xl, yl in pts:
        lap = []
        for comp in (0, 1):
            def f(a, b, comp=comp):
                return _stokes_corner_velocity(np.array(a), np.array(b))[comp]
            lap.append((f(xl + d, yl) + f(xl - d, yl) + f(xl, yl + d) + f(xl, yl - d) - 4 * f(xl, yl)) / d**2)
        q, qx, qy = pr._corner_q(np.array(xl), np.array(yl))
        k = pr.STOKES_CORNER_K / re
        assert np.isclose(k * qx, lap[0] / re, rtol=2e-3)   # finite-difference error (d / r)^2
        assert np.isclose(k * qy, lap[1] / re, rtol=2e-3)
        # the global function is this local one at the left corner (plus the far field of the right one)
        p, _, _ = pr.stokes_corner_pressure(np.array(xl), np.array(1 - yl), re)
        right = pr._corner_q(np.array(1 - xl), np.array(yl))[0]
        assert np.isclose(p, k * (q - right))


def test_compare_is_gauge_invariant():
    rng = np.random.default_rng(0)
    p_ref = rng.standard_normal((17, 17))
    mask = pr.region_mask(17, 0.1)
    out = pr.compare(p_ref + 3.0, p_ref, mask)
    assert out["rel_l2"] < 1e-12 and np.isclose(out["rms_ratio"], 1) and np.isclose(out["correlation"], 1)
    assert pr.compare(np.zeros_like(p_ref), p_ref, mask)["rel_l2"] == pytest.approx(1.0)


def test_region_masks():
    n = 513
    assert pr.region_mask(n, 0.0).all()
    m = pr.region_mask(n, 0.1)
    assert not m[0, -1] and not m[-1, -1] and m[0, 0] and m[n // 2, n // 2]
    core = pr.region_mask(n, 0.0, core=0.1)
    s = np.linspace(0, 1, n)
    assert core.sum() == np.count_nonzero((s >= 0.1) & (s <= 0.9)) ** 2


@pytest.fixture(scope="module")
def cavity_pressures():
    out = {}
    for n in (65, 129):
        sol = ref.solve_with_continuation(100.0, n)
        out[n] = (sol, pr.reference_pressure(sol["psi"], sol["u"], sol["v"], 100.0))
    return out


def test_cavity_weak_form_converges_and_satisfies_momentum(cavity_pressures):
    (_, p65), (sol129, p129) = cavity_pressures[65], cavity_pressures[129]
    m65 = pr.region_mask(65, 0.1)
    assert pr.compare(p65["p"], p129["p"][::2, ::2], m65)["rel_l2"] < 0.08
    m = pr.region_mask(129, 0.1)
    assert pr.momentum_consistency(p129["p"], sol129["u"], sol129["v"], p129["omega"], 100.0, 1 / 128, m) < 0.05
    # insensitive to dropping the target near the lid corners, away from them
    excl = pr.reference_pressure(sol129["psi"], sol129["u"], sol129["v"], 100.0, lid_corner_exclusion=0.05)
    assert pr.compare(excl["p"], p129["p"], m)["rel_l2"] < 0.03   # 0.0025 on 513 nodes


def test_cavity_strong_form_is_dominated_by_the_lid_corners(cavity_pressures):
    # the documented negative result: the nodal Neumann solve acquires a tilt that grows like 1/h
    rms = []
    for n, (sol, _) in cavity_pressures.items():
        h = 1 / (n - 1)
        omega = pr.vorticity_from_streamfunction(sol["psi"], h)
        p = pr.solve_poisson_neumann(pr.poisson_source(sol["u"], sol["v"], h), pr.wall_neumann(sol["u"], sol["v"], omega, 100.0, h), h)["p"]
        m = pr.region_mask(n, 0.1)
        rms.append(np.sqrt(np.mean(pr.gauge(p, m)[m] ** 2)))
    assert 1.8 < rms[1] / rms[0] < 2.2


def test_pressure_records_match_the_report():
    rec = json.loads((ROOT / "results" / "audit" / "pressure_reference.json").read_text())
    for re in ("10", "100", "400"):
        r = rec["references"][re]
        conv = r["grid_convergence"]["projection"]
        assert conv["r0.1"]["rel_l2_against_513"]["257"] < 0.01
        assert r["grids"]["513"]["momentum_consistency"]["projection"]["r0.1"] < 0.005
        for name in ("projection_excl0.01", "projection_excl0.02", "projection_excl0.05", "projection_unregularised"):
            assert r["grids"]["513"]["difference_from_reference"][name]["r0.05"]["rel_l2"] < 0.01
    net = json.loads((ROOT / "results" / "audit" / "pressure_networks.json").read_text())["runs"]
    assert len(net) == 19
    assert max(r["velocity_rel_l2_stored_relative_difference"] for r in net.values()) < 1e-5
    for r in net.values():
        c = r["comparison"]["core"]
        if r["reynolds"] == 10:
            assert c["correlation"] > 0.95 and c["rms_ratio"] < 0.9
        else:
            assert c["rms_ratio"] < 0.3
