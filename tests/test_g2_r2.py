"""G2-R2: continuations of A and B only, matched and hashed collocation points, registered reading rules."""

import ast
import hashlib
import json
import re
import subprocess
import sys

import pytest
import torch
from omegaconf import OmegaConf

from pinn_cavity import engine, g2
from pinn_cavity.config import REPO_ROOT, load_config

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyse_g2

sys.path.remove(str(REPO_ROOT / "scripts"))

TINY = [
    "device=cpu", "model.layer_size=16", "model.num_layers=2", "reference.grid=33", "training.steps=20", "training.log_every=10",
    "training.error_every=10", "training.interior_points=64", "training.boundary_points=32", "evaluation.residual_grid=16",
    "g2.continuation.log_every=5", "g2.continuation.error_every=10", "g2.continuation.checkpoint_list=[0,10,20]",
    "g2.continuation.full_state_steps=[0,10,20]", "g2.pretrain.max_steps=40", "g2.pretrain.check_every=20", "g2.pretrain.points=256",
    "g2.pretrain.log_every=10", "g2.gates.loss_batches=2",
    *(f"g2.gates.reference.{k}=1e9" for k in ("velocity_rel_l2", "velocity_rel_l2_core", "centreline_rms", "psi_min_ratio_tolerance",
                                             "vortex_centre_distance", "no_slip_rms", "lid_rms", "gradient_rel_l2", "continuity_ratio",
                                             "momentum_ratio", "pressure_gradient_rel_l2")),
]


def test_r2_changes_only_the_strategies_the_sampling_seed_and_the_records():
    r1, r2 = (OmegaConf.to_container(load_config(n), resolve=True) for n in ("g2_r1", "g2_r2"))
    for key in ("model", "training", "scheduler", "problem", "geometry", "reference", "study", "device"):
        assert r1[key] == r2[key], key
    assert r1["g2"]["gates"] == r2["g2"]["gates"] and r1["g2"]["reuse_init"] == r2["g2"]["reuse_init"]
    assert r2["g2"]["strategies"] == ["reference", "random"] and r2["g2"]["gated_strategies"] == ["reference"] and r2["g2"]["pretrain_strategies"] == []
    c = r2["g2"]["continuation"]
    assert c["checkpoint_list"] == [0, 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000, 5000] and c["full_state_steps"] == c["checkpoint_list"]
    assert c["collocation_seed_offset"] != 0 and c["hash_collocation"] is True and r2["output_dir"] == "runs/g2_r2"
    for k in ("log_every", "error_every"):
        assert c[k] == r1["g2"]["continuation"][k]
    rules = r2["g2"]["r2_rules"]
    assert (rules["accurate_velocity_rel_l2"], rules["accurate_psi_ratio"], rules["failed_velocity_rel_l2"], rules["deteriorated_velocity_rel_l2"]) == (0.15, 0.8, 0.6, 0.30)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    cfg = load_config("g2_r2", TINY)
    root = tmp_path_factory.mktemp("r2")
    return cfg, engine.load_reference(cfg, 400, root)


def _model(cfg, seed):
    torch.manual_seed(seed)
    return engine.build_model(cfg)


def test_hashing_does_not_change_the_trajectory_and_two_starts_see_the_same_points(tiny, tmp_path):
    cfg, reference = tiny
    off = load_config("g2_r2", [*TINY, "g2.continuation.hash_collocation=false"])
    a = _model(cfg, 0)
    b = _model(cfg, 0)
    g2.continue_pinn(cfg, 400, 0, a, tmp_path / "on", torch.device("cpu"), reference)
    g2.continue_pinn(off, 400, 0, b, tmp_path / "off", torch.device("cpu"), reference)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    other = _model(cfg, 123)
    g2.continue_pinn(cfg, 400, 0, other, tmp_path / "other", torch.device("cpu"), reference)
    h1 = json.loads((tmp_path / "on" / "collocation_hashes.json").read_text())
    h2 = json.loads((tmp_path / "other" / "collocation_hashes.json").read_text())
    assert h1["running_digest_at_step"] == h2["running_digest_at_step"] and set(h1["running_digest_at_step"]) == {"10", "20"}
    assert h1["collocation_seed"] == 0 + cfg.g2.continuation.collocation_seed_offset
    assert sorted(p.name for p in (tmp_path / "on" / "checkpoints").glob("*.pt")) == ["step000000.pt", "step000010.pt", "step000020.pt"]
    blob = g2.load_checkpoint(tmp_path / "on" / "checkpoints" / "step000010.pt", torch.device("cpu"))
    assert {"model", "optimizer", "scheduler", "rng"} <= set(blob)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, config, *extra, stage="all"):
    return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_g2.py"), "--config", config, "--root", str(root), "--stage", stage,
                           *TINY, *extra], capture_output=True, text=True, cwd=REPO_ROOT, check=False)


def test_r2_runs_b_and_a_only_from_a_verified_checkpoint(tmp_path):
    first = run(tmp_path / "a", "g2_r2", "g2.pretrain_strategies=[reference]", "~g2.reuse_init", stage="init")
    assert first.returncode == 0, first.stdout + first.stderr
    source = tmp_path / "a" / "runs" / "g2_r2" / "re0400_seed0" / "reference" / "init"
    digest = sha(source / "init.pt")
    out = run(tmp_path / "b", "g2_r2", f"g2.reuse_init.reference.path={source}", f"g2.reuse_init.reference.init_sha256={digest}")
    assert out.returncode == 0, out.stdout + out.stderr
    base = tmp_path / "b" / "runs" / "g2_r2" / "re0400_seed0"
    assert sorted(p.name for p in base.iterdir() if p.is_dir()) == ["random", "reference"]
    assert sha(base / "reference" / "init" / "init.pt") == digest
    ha = json.loads((base / "random" / "continuation" / "collocation_hashes.json").read_text())
    hb = json.loads((base / "reference" / "continuation" / "collocation_hashes.json").read_text())
    assert ha["running_digest_at_step"] == hb["running_digest_at_step"]
    info = json.loads((base / "reference" / "continuation" / "continuation.json").read_text())
    assert info["collocation_digest_final"] == hb["running_digest_at_step"]["20"]


def _traj(e_b, e_a, d_b=(0.9, 0.9), psi_b=1.0, psi_a=0.2, e_b_4000=None):
    def rows(e0, e4, e5, d0, d5, psi):
        return [{"step": 0, "velocity_rel_l2": e0, "psi_min_over_reference": 1.0, "lid_layer_distance": d0},
                {"step": 4000, "velocity_rel_l2": e4, "psi_min_over_reference": psi, "lid_layer_distance": d5},
                {"step": 5000, "velocity_rel_l2": e5, "psi_min_over_reference": psi, "lid_layer_distance": d5}]
    return {"reference": rows(0.02, e_b if e_b_4000 is None else e_b_4000, e_b, *d_b, psi_b), "random": rows(1.0, e_a, e_a, 0.5, 0.2, psi_a)}


RULES = load_config("g2_r2").g2.r2_rules


@pytest.mark.parametrize("traj, diff, letter", [
    (_traj(0.05, 0.8), -0.0001, "A"),
    (_traj(0.5, 0.8, d_b=(0.9, 0.3), psi_b=0.2), -0.001, "B"),
    (_traj(0.5, 0.8, d_b=(0.9, 0.8), psi_b=0.2), -0.001, "C"),
    (_traj(0.5, 0.8, d_b=(0.9, 0.3), psi_b=0.2), +0.001, "C"),      # no loss decrease: not B
    (_traj(0.05, 0.05, psi_a=0.95), 0.0, "D"),
    (_traj(0.05, 0.4), 0.0, "E"),                                    # A neither failed nor accurate
    (_traj(0.5, 0.8, d_b=(0.9, 0.3), psi_b=0.2, e_b_4000=0.1), -0.001, "E"),   # transient, not sustained
    (_traj(0.14, 0.8), 0.0, "E"),                                    # within device variation of 0.15
])
def test_r2_reading_rules(traj, diff, letter):
    out = analyse_g2.classify_r2(traj, {"gate failed": False}, {"mean": diff, "standard_error": 1e-4}, RULES)
    assert out["reading"][0] == letter, out


def test_any_problem_makes_the_r2_reading_inconclusive():
    out = analyse_g2.classify_r2(_traj(0.05, 0.8), {"collocation points differ": True}, {"mean": 0.0, "standard_error": 1e-4}, RULES)
    assert out["reading"].startswith("E") and "collocation" in out["reading"]


# ----------------------------------------------------------------------------- launcher (static)

NB = REPO_ROOT / "kaggle" / "run_g2_r2.ipynb"


def _code():
    return ["".join(c["source"]) for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]


def test_r2_notebook_parses_and_is_guarded():
    for cell in json.loads(NB.read_text())["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []
    first, text = _code()[0], "\n".join(_code())
    assert re.search(r'^MODE = "PROBE_ONLY"', first, re.MULTILINE) and "BUDGET_HOURS = 0.65" in first and 'CONFIG = "g2_r2"' in first
    assert 'STRATEGIES = ["reference", "random"]' in first and "lid_layer/init" not in text and "g2r1" not in text
    main = next(c for c in _code() if "--stage init" in c)
    assert main.index("PILOT_INIT_SHA256") < main.index("> hours_left()") < main.index("--stage init") < main.index("if rc == 2:") < main.index("--stage continuation")
    smoke = next(c for c in _code() if "SMOKE = (" in c)
    ns = {}
    exec(smoke[smoke.index("SMOKE = ("):smoke.index('sh(f"{PY} scripts/run_g2.py --config')], ns)  # noqa: S102
    cfg = load_config("g2_r2", ns["SMOKE"].split())
    assert "reuse_init" not in cfg.g2 and list(cfg.g2.pretrain_strategies) == ["reference"]


def test_prepare_r2_kernel(tmp_path):
    subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_g2_kernel.py"), "--ref", "c" * 40, "--notebook", "run_g2_r2.ipynb", "--mode", "R2",
                    "--budget-hours", "0.65", "--kernel-source", "adebanjiadelowo/physicsnemo-ldc-pinns-g2-pilot-0f0dd30", "--out", str(tmp_path)], check=True)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["code_file"] == "run_g2_r2.ipynb" and meta["id"].endswith("g2-r2-r2-ccccccc") and meta["kernel_sources"]
    bad = subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_g2_kernel.py"), "--ref", "c" * 40, "--mode", "R2", "--out", str(tmp_path / "x")],
                         capture_output=True, check=False)
    assert bad.returncode != 0
