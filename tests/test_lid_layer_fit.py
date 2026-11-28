"""The lid-layer fit of G7: formulation, Jacobian, parameter recovery, controls and the published records."""

import csv
import json
import math

import numpy as np
import pytest
import torch
from pinn_cavity import engine
from pinn_cavity import lid_layer_fit as llf
from pinn_cavity.config import REPO_ROOT
from pinn_cavity.diagnostics import LidLayer

L, U = 0.1, 1.0
X129 = np.linspace(-L / 2, L / 2, 129)
RECORDS = REPO_ROOT / "results" / "audit" / "lid_layer_fits.json"


@pytest.mark.parametrize("delta, eps", [(0.01, 0.005), (0.2, 0.05)])
def test_numpy_field_is_the_audit_lid_layer(delta, eps):
    xx, yy = np.meshgrid(X129, X129, indexing="ij")
    points = torch.tensor(np.stack([xx.ravel(), yy.ravel()], axis=1), dtype=torch.float64)
    with torch.no_grad():
        expected = LidLayer(L, U, delta * L, eps * L)(points)[:, 0].numpy().reshape(xx.shape)
    np.testing.assert_allclose(llf.lid_layer_u(X129, X129, L, U, delta * L, eps * L), expected, rtol=1e-12, atol=1e-14)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    target = llf.lid_layer_u(X129, X129, L, U, 0.04 * L, 0.01 * L) + 0.05 * rng.standard_normal((129, 129))
    problem = llf.LidLayerFit(X129, X129, target, L, U)
    theta = np.log([0.07, 0.02])
    jac = problem.jacobian(theta)
    h = 1e-6
    for k in range(2):
        step = np.zeros(2)
        step[k] = h
        fd = (problem.residual(theta + step) - problem.residual(theta - step)) / (2 * h)
        np.testing.assert_allclose(jac[:, k], fd, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("delta, eps", [(0.005, 0.002), (0.03, 0.02), (0.1, 0.05), (0.5, 0.2)])
def test_recovers_known_parameters_from_every_start(delta, eps):
    target = llf.lid_layer_u(X129, X129, L, U, delta * L, eps * L)
    fit = llf.fit_lid_layer(X129, X129, target, L, U, profiles=False)
    assert fit["converged"]
    assert fit["delta_over_width"] == pytest.approx(delta, rel=1e-6)
    assert fit["eps_over_width"] == pytest.approx(eps, rel=1e-6)
    assert fit["relative_residual_u"] < 1e-8
    assert fit["starts_reaching_best"] == fit["starts"]


def test_recovers_parameters_under_noise_and_brackets_them():
    rng = np.random.default_rng(1)
    target = llf.lid_layer_u(X129, X129, L, U, 0.03 * L, 0.02 * L) + 0.01 * rng.standard_normal((129, 129))
    fit = llf.fit_lid_layer(X129, X129, target, L, U)
    assert fit["delta_over_width"] == pytest.approx(0.03, rel=0.01)
    assert fit["eps_over_width"] == pytest.approx(0.02, rel=0.05)
    assert fit["identifiability"] == {"delta": "identified", "eps": "identified"}
    lo, hi = fit["profiles"]["delta"]["interval_over_width"]
    assert lo < fit["delta_over_width"] < hi and hi / lo < 1.2


def test_constant_field_is_not_identifiable():
    fit = llf.fit_lid_layer(X129, X129, np.full((129, 129), 1 / 3), L, U)
    assert fit["at_bound"]["delta"] and fit["identifiability"]["delta"] == "at_bound"
    assert fit["relative_residual_u"] > 0.3


def test_refit_delta_for_a_fixed_eps():
    target = llf.lid_layer_u(X129, X129, L, U, 0.04 * L, 0.01 * L)
    exact = llf.refit_delta(X129, X129, target, L, U, 0.01)
    assert exact["delta_over_width"] == pytest.approx(0.04, rel=1e-6) and exact["relative_residual_u"] < 1e-8
    off = llf.refit_delta(X129, X129, target, L, U, 0.03)
    assert off["relative_residual_u"] > exact["relative_residual_u"]


def test_zero_target_is_rejected():
    with pytest.raises(ValueError):
        llf.LidLayerFit(X129, X129, np.zeros((129, 129)), L, U)


def test_classification_order():
    profile = {"interval_reaches_lower_bound": False, "interval_reaches_upper_bound": False, "other_region_within_tolerance": False}
    assert llf.classify(0.05, 0.002, False, profile, 0) == "identified"
    assert llf.classify(0.001, 0.002, False, profile, 0) == "below_grid_spacing"
    assert llf.classify(0.05, 0.002, False, {**profile, "interval_reaches_upper_bound": True}, 0) == "unbounded"
    assert llf.classify(0.05, 0.002, False, profile, 1) == "non_unique"
    assert llf.classify(0.05, 0.002, True, profile, 1) == "at_bound"


def test_corner_mask_matches_the_corner_robust_metrics():
    reference = {"x": X129, "y": X129, "u": np.ones((129, 129)), "v": np.zeros((129, 129))}
    u = np.zeros((129, 129))
    u[0, -1] = 7.0  # a large error at one lid corner only
    metrics = engine.corner_robust_metrics(u, np.zeros_like(u), reference, L, U)
    keep = llf.lid_corner_mask(X129, X129, L, 0.05)
    err2 = (u - 1) ** 2
    assert metrics["velocity_rel_l2_without_lid_corners_r0.05"] == pytest.approx(math.sqrt(err2[keep].sum() / keep.sum()))
    assert not keep[0, -1] and not keep[-1, -1] and keep[64, 64]


def test_constant_field_detection():
    assert llf.is_constant_field(np.full((5, 5), 0.333), np.zeros((5, 5)) + 1e-23, U)
    assert not llf.is_constant_field(np.linspace(0, 1, 25).reshape(5, 5), np.zeros((5, 5)), U)


@pytest.fixture(scope="module")
def records():
    if not RECORDS.exists():
        pytest.skip("results/audit/lid_layer_fits.json has not been produced")
    return json.loads(RECORDS.read_text())


def test_records_cover_every_checkpoint(records):
    expected = {f"{s}/{engine.run_name(re, seed)}" for s in ("local", "full") for re in (10, 100, 400) for seed in (0, 1, 2)}
    assert set(records["runs"]) == expected | {"official/re0010_seed0"}
    for name, r in records["runs"].items():
        assert r["stored_metrics_worst_relative_difference"] < 1e-4, name
        assert r["fit"]["converged"], name


def test_records_are_internally_consistent(records):
    for name, r in records["runs"].items():
        comp, fit = r["comparison"], r["fit"]
        assert comp["u_fit_rel_l2"] == pytest.approx(fit["relative_residual_u"], rel=1e-9), name
        # vector discrepancy from its parts: |u - u_LL|^2 + |v|^2 over |u|^2 + |v|^2
        share = comp["v_share_of_velocity_norm"]
        assert comp["vector_discrepancy_rel_l2"] ** 2 == pytest.approx(comp["u_fit_rel_l2"] ** 2 * (1 - share**2) + share**2, rel=1e-9), name
        assert r["closer_to_lid_layer_than_to_reference"] == (comp["vector_discrepancy_rel_l2"] < r["evaluation"]["velocity_rel_l2"])
        assert r["loss"]["network_over_fitted_lid_layer"] == pytest.approx(r["loss"]["network"]["loss"] / r["loss"]["fitted_lid_layer"]["loss"])
        if r["constant_field"]:
            assert not r["fit_interpretable"], name
        smooth = r["loss"].get("smoothest_member_within_eps_interval")
        if r["fit"]["identifiability"]["eps"] != "identified" and not r["constant_field"]:
            # the smoothest member stays within the 1% profile tolerance of the best fit
            assert smooth["relative_residual_u"] <= fit["relative_residual_u"] * (1 + llf.PROFILE_TOLERANCE) * (1 + 1e-6), name
            assert smooth["eps_over_width"] == fit["profiles"]["eps"]["interval_over_width"][1]
        else:
            assert smooth is None, name


def test_continuous_fit_is_no_worse_than_the_grid_search(records):
    """``analyse_full.py`` searched a 16 x 8 grid of the same family with the same distance."""
    analysis = json.loads((REPO_ROOT / "results" / "full" / "analysis.json").read_text())
    for name, entry in analysis["runs"].items():
        fitted = records["runs"][f"full/{name}"]["comparison"]["vector_discrepancy_rel_l2"]
        assert fitted <= entry["nearest_lid_layer"]["distance_rel_l2"] + 1e-9, name


def test_csv_matches_json(records):
    with open(RECORDS.with_suffix(".csv")) as f:
        rows = {row["run"]: row for row in csv.DictReader(f)}
    assert set(rows) == set(records["runs"])
    for name, r in records["runs"].items():
        assert float(rows[name]["delta_over_width"]) == r["fit"]["delta_over_width"]
        assert float(rows[name]["vector_discrepancy_rel_l2"]) == r["comparison"]["vector_discrepancy_rel_l2"]


def test_synthetic_controls_recovered(records):
    for entry in records["controls"]["synthetic"]:
        tolerance = 1e-6 if entry["noise_over_lid"] == 0 else 0.02
        assert entry["delta_relative_error"] < tolerance and entry["eps_relative_error"] < tolerance, entry


def test_figures_render_from_the_records(records, tmp_path):
    import importlib
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        plot = importlib.import_module("plot_lid_layer")
    finally:
        sys.path.remove(str(REPO_ROOT / "scripts"))
    paths = plot.plot_all(RECORDS, tmp_path)
    assert len(paths) == 6 and all(p.stat().st_size > 10_000 for p in paths)
