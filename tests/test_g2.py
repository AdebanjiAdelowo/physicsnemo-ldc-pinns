"""G2: targets, derivatives, the unchanged continuation loop, matched collocation, gates and run bookkeeping."""

import json
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from pinn_cavity import engine, g2
from pinn_cavity import lid_layer_fit as llf
from pinn_cavity.config import REPO_ROOT, load_config
from pinn_cavity.diagnostics import LidLayer
from pinn_cavity.equations import viscosity

TINY = [
    "device=cpu", "model.layer_size=16", "model.num_layers=2", "reference.grid=33", "study.reynolds=[100]",
    "training.steps=20", "training.log_every=10", "training.error_every=10", "training.interior_points=64", "training.boundary_points=32",
    "evaluation.residual_grid=16", "g2.continuation.log_every=5", "g2.continuation.error_every=10", "g2.continuation.dense_every=5",
    "g2.continuation.dense_until=10", "g2.continuation.sparse_every=10", "g2.continuation.full_state_steps=[0,10,20]",
    "g2.pretrain.max_steps=60", "g2.pretrain.check_every=30", "g2.pretrain.points=256", "g2.pretrain.log_every=10", "g2.gates.loss_batches=2",
]
L, U = 0.1, 1.0


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    cfg = load_config("g2_pilot", TINY)
    root = tmp_path_factory.mktemp("g2")
    reference = engine.load_reference(cfg, 100, root)
    return cfg, reference, root


def test_lid_layer_derivatives_match_autograd():
    x = np.linspace(-L / 2, L / 2, 21)
    delta, eps = 0.03 * L, 0.02 * L
    d = g2.lid_layer_derivatives(x, x, L, U, delta, eps)
    model = LidLayer(L, U, delta, eps).double()
    xx, yy = np.meshgrid(x, x, indexing="ij")
    pts = torch.tensor(np.stack([xx.ravel(), yy.ravel()], 1), dtype=torch.float64, requires_grad=True)
    u = model(pts)[:, 0]
    gu = torch.autograd.grad(u.sum(), pts, create_graph=True)[0]
    uxx = torch.autograd.grad(gu[:, 0].sum(), pts, retain_graph=True)[0][:, 0]
    uyy = torch.autograd.grad(gu[:, 1].sum(), pts)[0][:, 1]
    for name, val in (("u", u), ("ux", gu[:, 0]), ("uy", gu[:, 1]), ("uxx", uxx), ("uyy", uyy)):
        np.testing.assert_allclose(d[name].ravel(), val.detach().numpy(), rtol=1e-9, atol=1e-9, err_msg=name)


def test_reference_target_differences_converge_to_the_analytic_field():
    """The finite-difference path of the reference target, applied to a smooth lid layer, recovers its exact derivatives."""
    errors = []
    for n in (65, 129, 257):
        x = np.linspace(-L / 2, L / 2, n)
        delta, eps, nu = 0.1 * L, 0.1 * L, L / 100
        exact = g2.lid_layer_target({"x": x, "y": x}, L, U, delta, eps, nu)
        fd = g2.reference_target({"x": x, "y": x, "u": exact["u"], "v": exact["v"]}, nu)
        mask = g2.derivative_mask(x, x, L, 0.05)
        errors.append(max(np.abs(fd[k] - exact[k])[mask].max() / np.abs(exact[k]).max() for k in ("ux", "uy", "gx")))
    assert errors[-1] < 1e-3 and errors[0] / errors[-1] > 10  # second order: about 16 over two halvings


def test_network_momentum_residual_equals_the_physics_informer(setup):
    cfg, _, _ = setup
    torch.manual_seed(3)
    model = engine.build_model(cfg)
    phy = engine.build_physics(cfg, 100, torch.device("cpu"))
    x, y = torch.rand(50) * L - L / 2, torch.rand(50) * L - L / 2
    expected = engine.residuals(model, phy, x, y)
    d = g2.network_derivatives(model, torch.stack([x, y], 1), second=True)
    rx, ry = g2.momentum_residuals(d, viscosity(100, U, L))
    np.testing.assert_allclose(rx.detach().numpy(), expected["momentum_x"].detach().numpy().ravel(), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(ry.detach().numpy(), expected["momentum_y"].detach().numpy().ravel(), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose((d["ux"] + d["vy"]).detach().numpy(), expected["continuity"].detach().numpy().ravel(), rtol=1e-5, atol=1e-7)


def test_continuation_is_the_training_loop_of_the_example(setup, tmp_path, monkeypatch):
    """Without the re-seeding, the continuation from the seed's initial weights reproduces engine.train_run exactly."""
    cfg, reference, _ = setup
    engine.train_run(cfg, 100, 0, tmp_path / "train", torch.device("cpu"), reference)
    expected = torch.load(tmp_path / "train" / "checkpoints" / "checkpoint.0.20.pt", weights_only=False)
    np.random.seed(0)  # the initialisation of engine.train_run
    torch.manual_seed(0)
    model = engine.build_model(cfg)
    monkeypatch.setattr(g2.torch, "manual_seed", lambda s: None)
    monkeypatch.setattr(g2.np.random, "seed", lambda s: None)
    g2.continue_pinn(cfg, 100, 0, model, tmp_path / "cont", torch.device("cpu"), reference)
    with open(tmp_path / "train" / "history.csv") as f:
        train_last = f.read().strip().splitlines()[-1].split(",")
    with open(tmp_path / "cont" / "history.csv") as f:
        cont_rows = f.read().strip().splitlines()
    header = cont_rows[0].split(",")
    cont_last = dict(zip(header, cont_rows[-1].split(",")))
    assert float(cont_last["loss"]) == pytest.approx(float(train_last[2]), rel=1e-6)
    final = torch.load(tmp_path / "cont" / "checkpoints" / "step000020.pt", weights_only=False)["model"]
    trained = engine.build_model(cfg)
    engine.load_checkpoint(tmp_path / "train" / "checkpoints", models=trained, device=torch.device("cpu"))
    for k, v in trained.state_dict().items():
        torch.testing.assert_close(final[k], v, rtol=0, atol=0)
    assert expected["epoch"] == 20


def test_strategies_draw_the_same_collocation_points(setup, tmp_path, monkeypatch):
    cfg, reference, _ = setup
    seen = {}
    original = engine.Cavity.sample_interior

    def record(self, n, device):
        out = original(self, n, device)
        seen.setdefault(current[0], []).append(out["x"].clone())
        return out

    current = [None]
    monkeypatch.setattr(engine.Cavity, "sample_interior", record)
    for name, seed in (("a", 0), ("b", 7)):
        current[0] = name
        torch.manual_seed(seed)
        model = engine.build_model(cfg)
        torch.rand(123)  # different RNG state before the continuation
        g2.continue_pinn(cfg, 100, 0, model, tmp_path / name, torch.device("cpu"), reference)
    assert len(seen["a"]) == len(seen["b"]) == cfg.training.steps
    for a, b in zip(seen["a"], seen["b"]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_checkpoints_hold_optimizer_scheduler_and_rng(setup, tmp_path):
    cfg, reference, _ = setup
    torch.manual_seed(0)
    model = engine.build_model(cfg)
    g2.continue_pinn(cfg, 100, 0, model, tmp_path, torch.device("cpu"), reference)
    names = sorted(p.name for p in (tmp_path / "checkpoints").glob("*.pt"))
    assert names == [f"step{s:06d}.pt" for s in g2.checkpoint_steps(cfg)] == ["step000000.pt", "step000005.pt", "step000010.pt", "step000020.pt"]
    full = torch.load(tmp_path / "checkpoints" / "step000010.pt", weights_only=False)
    assert {"model", "optimizer", "scheduler", "rng", "step"} <= set(full) and full["scheduler"]["last_epoch"] == 10
    light = torch.load(tmp_path / "checkpoints" / "step000005.pt", weights_only=False)
    assert set(light) == {"model", "step"}


def test_pretraining_reduces_the_supervised_loss(setup, tmp_path):
    cfg, reference, _ = setup
    torch.manual_seed(0)
    model = engine.build_model(cfg)
    target = g2.reference_target(reference, L / 100)
    info = g2.pretrain(cfg, model, target, torch.device("cpu"), tmp_path, 0)
    with open(tmp_path / "pretrain_history.csv") as f:
        rows = [line.split(",") for line in f.read().strip().splitlines()[1:]]
    assert float(rows[-1][2]) < float(rows[0][2])
    assert info["steps"] == info["max_steps"] == 60 and info["passed_at"] is None


def test_pretraining_stops_at_the_first_passing_check(setup, tmp_path):
    cfg, reference, _ = setup
    torch.manual_seed(0)
    model = engine.build_model(cfg)
    calls = []
    info = g2.pretrain(cfg, model, g2.reference_target(reference, L / 100), torch.device("cpu"), tmp_path, 0,
                       gate_fn=lambda m, s: (calls.append(s) or s >= 30, {}))
    assert calls == [30] and info["passed_at"] == 30 and info["steps"] == 30


def test_amendment_truncates_the_pre_registered_pretraining_schedule():
    cfg = load_config("g2_pilot")
    p = cfg.g2.pretrain
    assert int(p.max_steps) == 30000 and int(p.decay_steps) == 40000
    original = OmegaConf.create({"lr": p.lr, "lr_final": p.lr_final, "max_steps": 40000})
    assert g2.lr_decay_per_step(p) == g2.lr_decay_per_step(original)
    assert abs(float(p.lr) * g2.lr_decay_per_step(p) ** 40000 - float(p.lr_final)) < 1e-12


def test_gates_fail_for_an_untrained_network_and_pass_for_an_exact_target(setup):
    cfg, reference, _ = setup
    torch.manual_seed(0)
    model = engine.build_model(cfg)
    ok, rec = g2.gate_report(model, "reference", cfg, 100, reference, g2.reference_target(reference, L / 100), torch.device("cpu"), full=False)
    assert not ok and not rec["checks"]["velocity_rel_l2"]
    # the analytic lid-layer module itself (with a zero pressure) satisfies every lid-layer gate
    delta, eps = 0.03 * L, 0.01 * L
    target = g2.lid_layer_target(reference, L, U, delta, eps, L / 100)
    exact = LidLayer(L, U, delta, eps)
    ok, rec = g2.gate_report(exact, "lid_layer", cfg, 100, reference, target, torch.device("cpu"), full=False)
    assert rec["target_rel_l2"] < 1e-6 and rec["checks"]["v_share"] and rec["checks"]["no_recirculation"] and rec["checks"]["target_rel_l2"]


def test_pre_registered_lid_layer_target_follows_from_the_g7_records():
    records = json.loads((REPO_ROOT / "results" / "audit" / "lid_layer_fits.json").read_text())
    rule = g2.select_lid_layer_target(records, 400)
    cfg = load_config("g2_pilot")
    assert rule["delta_over_width"] == cfg.g2.lid_layer_target.delta_over_width
    assert rule["eps_over_width"] == cfg.g2.lid_layer_target.eps_over_width
    assert len(rule["networks"]) == 6


def test_pilot_configuration_is_the_reduced_study_on_cuda():
    pilot, local = load_config("g2_pilot"), load_config("local")
    assert pilot.device == "cuda" and list(pilot.study.reynolds) == [400] and list(pilot.study.seeds) == [0]
    for key in ("model", "training", "scheduler", "problem", "geometry", "reference"):
        assert OmegaConf.to_container(pilot[key]) == OmegaConf.to_container(local[key]), key


def test_manifest_detects_a_modified_file(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import run_g2
    finally:
        sys.path.remove(str(REPO_ROOT / "scripts"))
    (tmp_path / "a.txt").write_text("x")
    run_g2.write_manifest(tmp_path)
    assert run_g2.verified(tmp_path)
    (tmp_path / "a.txt").write_text("y")
    assert not run_g2.verified(tmp_path)


def test_lid_corner_mask_is_used_for_derivative_targets():
    x = np.linspace(-L / 2, L / 2, 33)
    mask = g2.derivative_mask(x, x, L, 0.02)
    assert not mask[0].any() and not mask[:, -1].any()
    assert mask.sum() == (llf.lid_corner_mask(x, x, L, 0.02)[1:-1, 1:-1]).sum()


def _classify():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import analyse_g2
    finally:
        sys.path.remove(str(REPO_ROOT / "scripts"))
    return analyse_g2.classify


def _traj(e0, e1, d0, d1, l0, l1, psi1):
    return [{"step": 0, "velocity_rel_l2": e0, "lid_layer_distance": d0, "loss": l0, "psi_min_over_reference": 1.0},
            {"step": 5000, "velocity_rel_l2": e1, "lid_layer_distance": d1, "loss": l1, "psi_min_over_reference": psi1}]


@pytest.mark.parametrize("ref, lid, rand, reading", [
    (_traj(0.03, 0.10, 0.8, 0.8, 1e-3, 5e-4, 0.9), _traj(0.8, 0.85, 0.02, 0.05, 1e-3, 1e-3, 0.0), _traj(1.0, 0.9, 0.5, 0.2, 1, 1e-2, 0.0),
     "supports an optimisation"),
    (_traj(0.03, 0.70, 0.8, 0.25, 1e-3, 5e-4, 0.1), _traj(0.8, 0.85, 0.02, 0.05, 1e-3, 1e-3, 0.0), _traj(1.0, 0.9, 0.5, 0.2, 1, 1e-2, 0.0),
     "supports the loss-degeneracy"),
    (_traj(0.03, 0.70, 0.8, 0.25, 1e-3, 2e-3, 0.1), _traj(0.8, 0.5, 0.02, 0.3, 1e-3, 1e-3, 0.3), _traj(1.0, 0.9, 0.5, 0.2, 1, 1e-2, 0.0),
     "E: inconclusive (both"),
])
def test_interpretation_rules_as_registered(ref, lid, rand, reading):
    out = _classify()({"reference": ref, "lid_layer": lid, "random": rand}, {"gate failed": False})
    assert out["reading"].startswith(reading), out


def test_any_problem_makes_the_reading_inconclusive():
    t = _traj(0.03, 0.10, 0.8, 0.8, 1e-3, 5e-4, 0.9)
    out = _classify()({"reference": t, "lid_layer": t, "random": t}, {"gate failed": True})
    assert out["reading"].startswith("E: inconclusive (gate failed")
