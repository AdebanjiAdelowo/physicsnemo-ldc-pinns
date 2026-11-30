"""G2-R1: the amended no-slip gate, the projected lid-layer target, the reuse of an initialisation."""

import hashlib
import json
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

from pinn_cavity import g2
from pinn_cavity.config import REPO_ROOT, load_config
from pinn_cavity.equations import viscosity

L, U = 0.1, 1.0
SMOKE = [
    "device=cpu", "model.layer_size=16", "model.num_layers=2", "reference.grid=33", "training.steps=20", "training.log_every=10",
    "training.error_every=10", "training.interior_points=64", "training.boundary_points=32", "evaluation.residual_grid=16",
    "g2.continuation.log_every=5", "g2.continuation.error_every=10", "g2.continuation.dense_every=5", "g2.continuation.dense_until=10",
    "g2.continuation.sparse_every=10", "g2.continuation.full_state_steps=[0,10,20]", "g2.pretrain.max_steps=40", "g2.pretrain.check_every=20",
    "g2.pretrain.points=256", "g2.pretrain.log_every=10", "g2.gates.loss_batches=2", "g2.projection.refine=2",
    *(f"g2.gates.reference.{k}=1e9" for k in ("velocity_rel_l2", "velocity_rel_l2_core", "centreline_rms", "psi_min_ratio_tolerance",
                                             "vortex_centre_distance", "no_slip_rms", "lid_rms", "gradient_rel_l2", "continuity_ratio",
                                             "momentum_ratio", "pressure_gradient_rel_l2")),
    *(f"g2.gates.lid_layer.{k}=1e9" for k in ("target_rel_l2", "delta_tolerance", "v_share", "psi_min_ratio")),
]


def grid(n=65):
    x = np.linspace(-L / 2, L / 2, n)
    return x, x.copy()


def test_no_slip_split_separates_the_lid_corner_regions():
    x, y = grid()
    u, v = np.zeros((65, 65)), np.zeros((65, 65))
    top = (y[-1] - y) / L
    near = (top > 0) & (top < 0.02)
    u[0, near], u[-1, near] = 0.5, 0.5          # error only on side-wall nodes just below the lid corners
    m = g2.no_slip_split(u, v, x, y, L, U, 0.02)
    assert m["no_slip_rms_error_away_from_lid_corners_r0.02"] == 0.0
    assert m["no_slip_lid_corner_region_nodes_r0.02"] == 2 * near.sum()
    assert np.isclose(m["no_slip_rms_error_lid_corner_regions_r0.02"], 0.5)
    assert m["no_slip_share_of_squared_error_in_lid_corner_regions_r0.02"] == 1.0
    u[30, 0] = 0.1                              # and on one bottom node, which is never in a corner region
    m = g2.no_slip_split(u, v, x, y, L, U, 0.02)
    assert m["no_slip_rms_error_away_from_lid_corners_r0.02"] > 0


def test_the_pilot_gate_is_unchanged_and_r1_only_changes_the_no_slip_metric():
    field = {"no_slip_rms_error_without_corners": 0.029, "no_slip_rms_error_away_from_lid_corners_r0.02": 0.005}
    pilot, r1 = load_config("g2_pilot"), load_config("g2_r1")
    assert g2.no_slip_value(field, pilot.g2.gates.reference) == 0.029
    assert g2.no_slip_value(field, r1.g2.gates.reference) == 0.005
    a, b = OmegaConf.to_container(pilot, resolve=True), OmegaConf.to_container(r1, resolve=True)
    assert b["g2"]["gates"]["reference"].pop("no_slip_side_exclusion") == 0.02
    assert a["g2"]["gates"] == b["g2"]["gates"]
    for key in ("model", "training", "scheduler", "problem", "geometry", "reference", "study", "device"):
        assert a[key] == b[key], key
    for key in ("lid_layer_target", "pretrain", "continuation"):
        assert a["g2"][key] == b["g2"][key], key
    assert b["g2"]["pretrain"]["max_steps"] == 30000 and b["output_dir"] == "runs/g2_r1" != a["output_dir"]
    assert b["g2"]["pretrain_strategies"] == ["lid_layer"] and b["g2"]["lid_layer_pressure_target"] == "projected"


def test_the_reused_checkpoint_is_the_pilot_checkpoint():
    cfg = load_config("g2_r1")
    manifest = (REPO_ROOT / "results" / "g2" / "pilot" / "init" / "reference" / "SHA256SUMS").read_text()
    assert f"{cfg.g2.reuse_init.reference.init_sha256}  init.pt" in manifest


def test_projected_target_keeps_the_velocity_and_the_original_g():
    x, y = grid(33)
    ref = {"x": x, "y": y}
    nu = viscosity(400, U, L)
    a = g2.lid_layer_target(ref, L, U, 0.0264 * L, 0.003 * L, nu)
    b = g2.projected_lid_layer_target(ref, L, U, 0.0264 * L, 0.003 * L, nu, 2)
    for k in ("u", "v", "ux", "uy", "vx", "vy"):
        assert np.array_equal(a[k], b[k]), k
    assert np.array_equal(a["gx"], b["gx_momentum"]) and np.array_equal(a["gy"], b["gy_momentum"])
    assert not np.allclose(a["gx"], b["gx"])
    assert b["projection"]["refine"] == 2 and b["projection"]["orthogonality"] < 1e-10
    assert 0 < b["projection"]["incompatible_share_of_norm"] < 1


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, *extra, stage="all"):
    return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_g2.py"), "--config", "g2_r1", "--root", str(root), "--stage", stage,
                           *SMOKE, *extra], capture_output=True, text=True, cwd=REPO_ROOT, check=False)


def test_r1_reuses_a_verified_initialisation_pretrains_only_c_and_refuses_a_wrong_checksum(tmp_path):
    first = run(tmp_path / "a", "g2.pretrain_strategies=[reference,lid_layer]", "~g2.reuse_init", stage="init")
    assert first.returncode == 0, first.stdout + first.stderr
    source = tmp_path / "a" / "runs" / "g2_r1" / "re0400_seed0" / "reference" / "init"
    digest = sha(source / "init.pt")

    bad = run(tmp_path / "b", f"g2.reuse_init.reference.path={source}", "g2.reuse_init.reference.init_sha256=" + "0" * 64)
    assert bad.returncode != 0 and "expected" in bad.stdout + bad.stderr

    good = run(tmp_path / "c", f"g2.reuse_init.reference.path={source}", f"g2.reuse_init.reference.init_sha256={digest}")
    assert good.returncode == 0, good.stdout + good.stderr
    base = tmp_path / "c" / "runs" / "g2_r1" / "re0400_seed0"
    assert sha(base / "reference" / "init" / "init.pt") == digest
    assert (base / "reference" / "init" / "gates_original_protocol.json").exists()
    assert json.loads((base / "reference" / "init" / "reuse.json").read_text())["init_sha256"] == digest
    assert "[reuse] reference" in good.stdout and "pretraining" not in good.stdout.split("[reuse]")[0]
    assert json.loads((base / "lid_layer" / "init" / "projection.json").read_text())["refine"] == 2
    assert not (base / "reference" / "init" / "pretrain_optimizer").exists()
    for s in ("random", "reference", "lid_layer"):
        assert (base / s / "continuation" / "DONE").exists(), s
    # a second invocation verifies every stage and skips it
    again = run(tmp_path / "c", f"g2.reuse_init.reference.path={source}", f"g2.reuse_init.reference.init_sha256={digest}")
    assert again.returncode == 0 and again.stdout.count("[skip]") >= 4, again.stdout


# ----------------------------------------------------------------------------- the Kaggle launcher (static)

R1_NOTEBOOK = REPO_ROOT / "kaggle" / "run_g2_r1.ipynb"


def _code():
    return ["".join(c["source"]) for c in json.loads(R1_NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]


def test_r1_notebook_parses_defaults_to_a_probe_and_pins_the_pilot_archive():
    import ast
    import re

    for cell in json.loads(R1_NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []
    first = _code()[0]
    assert re.search(r'^MODE = "PROBE_ONLY"', first, re.MULTILINE) and "BUDGET_HOURS = 2.5" in first and 'CONFIG = "g2_r1"' in first
    archive = (REPO_ROOT / "results" / "g2" / "pilot" / "kaggle_0f0dd30_SHA256SUMS.txt").read_text().split()[0]
    assert f'PILOT_INIT_SHA256 = "{archive}"' in first


def test_r1_notebook_order_guards_and_timing():
    text = "\n".join(_code())
    assert text.index("pytest -q") < text.index("--root /tmp/g2-smoke") < text.index("--probe") < text.index("--stage init") < text.index("--stage continuation")
    main = next(c for c in _code() if "--stage init" in c)
    assert main.index('if MODE == "PROBE_ONLY":') < main.index("PILOT_INIT_SHA256") < main.index("> hours_left()") < main.index("--stage init")
    assert main.index("if rc == 2:") < main.index("--stage continuation") and "CONT_HOURS > hours_left()" in main
    assert text.count("--config {CONFIG}") == 4 and "g2r1-timing.json" in text
    for step in ("clone", "environment", "tests", "smoke", "probe", "init", "total_notebook"):
        assert f'mark("{step}"' in text, step


def test_r1_smoke_overrides_compose():
    smoke = next(c for c in _code() if "SMOKE = (" in c)
    namespace = {}
    exec(smoke[smoke.index("SMOKE = ("):smoke.index('sh(f"{PY} scripts/run_g2.py --config')], namespace)
    cfg = load_config("g2_r1", namespace["SMOKE"].split())
    assert cfg.device == "cuda" and cfg.model.num_layers == 2 and "reuse_init" not in cfg.g2 and list(cfg.g2.pretrain_strategies) == ["reference", "lid_layer"]


def test_prepare_r1_kernel_attaches_the_pilot_output(tmp_path):
    ref = "b" * 40
    subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_g2_kernel.py"), "--ref", ref, "--notebook", "run_g2_r1.ipynb", "--mode", "R1",
                    "--budget-hours", "2.4", "--kernel-source", "adebanjiadelowo/physicsnemo-ldc-pinns-g2-pilot-0f0dd30", "--out", str(tmp_path)], check=True)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["code_file"] == "run_g2_r1.ipynb" and meta["kernel_sources"] == ["adebanjiadelowo/physicsnemo-ldc-pinns-g2-pilot-0f0dd30"]
    assert meta["id"].endswith("physicsnemo-ldc-pinns-g2-r1-r1-bbbbbbb") and meta["is_private"] and meta["enable_gpu"]
    first = "".join(next(c for c in json.loads((tmp_path / "run_g2_r1.ipynb").read_text())["cells"] if c["cell_type"] == "code")["source"])
    assert f'REF = "{ref}"' in first and 'MODE = "R1"' in first and "BUDGET_HOURS = 2.4" in first
    bad = subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_g2_kernel.py"), "--ref", ref, "--mode", "R1", "--out", str(tmp_path / "x")],
                         capture_output=True, text=True, check=False)
    assert bad.returncode != 0
