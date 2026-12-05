"""G2-R4: the R2 A/B comparison with an independently fitted B (seed 4); CPU only, no network access."""

import ast
import hashlib
import json
import re
import subprocess
import sys
import zipfile

import pytest
import torch
from omegaconf import OmegaConf

from pinn_cavity import engine, g2
from pinn_cavity.config import REPO_ROOT, load_config

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyse_g2
import verify_g2_r2
from run_g2 import initial_model

sys.path.remove(str(REPO_ROOT / "scripts"))

TINY = [
    "device=cpu", "model.layer_size=16", "model.num_layers=2", "reference.grid=33", "training.steps=20", "training.log_every=10",
    "training.error_every=10", "training.interior_points=64", "training.boundary_points=32", "evaluation.residual_grid=16",
    "g2.continuation.log_every=5", "g2.continuation.error_every=10", "g2.continuation.checkpoint_list=[0,10,20]",
    "g2.continuation.full_state_steps=[0,10,20]", "g2.pretrain.max_steps=40", "g2.pretrain.points=256",
    "g2.pretrain.log_every=10", "g2.gates.loss_batches=2",
]
RELAXED = [f"g2.gates.reference.{k}=1e9" for k in ("velocity_rel_l2", "velocity_rel_l2_core", "centreline_rms", "psi_min_ratio_tolerance",
                                                   "vortex_centre_distance", "no_slip_rms", "lid_rms", "gradient_rel_l2", "continuity_ratio",
                                                   "momentum_ratio", "pressure_gradient_rel_l2")]
ARCHIVED_B = "999b91f693943906f617ec06d5bf2a28c9d89d760a5e403f17067a27726e44b7"


def test_r4_changes_only_the_seed_the_b_fit_the_names_and_the_budget():
    r2, r4 = (OmegaConf.to_container(load_config(n), resolve=True) for n in ("g2_r2", "g2_r4"))
    changed = {k for k in set(r2) | set(r4) if r2.get(k) != r4.get(k)}
    assert changed == {"name", "output_dir", "study", "g2"}
    assert r4["name"] == "g2_r4" and r4["output_dir"] == "runs/g2_r4"
    assert r2["study"] == {**r4["study"], "seeds": [0]} and r4["study"]["seeds"] == [4] and r4["study"]["reynolds"] == [400]
    g_changed = {k for k in set(r2["g2"]) | set(r4["g2"]) if r2["g2"].get(k) != r4["g2"].get(k)}
    assert g_changed == {"amendment", "pretrain_strategies", "reuse_init", "pretrain", "replication", "budget"}
    assert r4["g2"]["amendment"] == "R4" and r4["g2"]["pretrain_strategies"] == ["reference"] and r4["g2"]["reuse_init"] is None
    # the supervised fit is the pilot's, apart from when the gates are checked
    assert {k for k in r2["g2"]["pretrain"] if r2["g2"]["pretrain"][k] != r4["g2"]["pretrain"][k]} == {"check_every"}
    assert r4["g2"]["pretrain"]["check_every"] == r4["g2"]["pretrain"]["max_steps"] == 30000
    assert r4["g2"]["pretrain"]["decay_steps"] == 40000 and r4["g2"]["pretrain"]["points"] == 8192
    assert r4["g2"]["budget"]["gpu_hours"] == 2.0
    assert {k: v for k, v in r4["g2"]["budget"].items() if k != "gpu_hours"} == {k: v for k, v in r2["g2"]["budget"].items() if k != "gpu_hours"}
    for key in ("model", "training", "scheduler", "problem", "geometry", "reference", "evaluation", "device"):
        assert r2[key] == r4[key], key
    for key in ("strategies", "gated_strategies", "gates", "continuation", "r2_rules", "lid_layer_target"):
        assert r2["g2"][key] == r4["g2"][key], key
    assert r4["g2"]["gates"]["reference"]["no_slip_side_exclusion"] == 0.02     # the R1 amendment
    assert r4["training"]["steps"] == 5000 and r4["g2"]["continuation"]["checkpoint_list"][-1] == 5000


def test_r4_seed_streams_and_replicated_runs():
    used = {s for n in ("full", "local", "g2_pilot", "g2_r1", "g2_r2", "g2_r3") for s in load_config(n).study.seeds}
    assert used == {0, 1, 2, 3}
    cfg = load_config("g2_r4")
    seed = int(cfg.study.seeds[0])
    assert seed == 4 and seed not in used
    assert seed + int(cfg.g2.continuation.collocation_seed_offset) == 1004 not in {0, 1, 2, 1000, 1003}
    previous = g2.replications(cfg)
    assert [r.of for r in previous] == ["g2_r2", "g2_r3"]
    for r in previous:
        verified = json.loads((REPO_ROOT / r.records).read_text())
        assert verified["collocation"]["5000"] == r.final_collocation_digest
        assert verified["arms"]["B"]["continuation"]["init_sha256"] == r.b_init_sha256 == ARCHIVED_B
        assert verified["arms"]["B"]["continuation"]["collocation_seed"] == r.collocation_seed == r.seed + 1000
    # the R3 configuration still reads as one replicated run
    assert [r.of for r in g2.replications(load_config("g2_r3"))] == ["g2_r2"] and g2.replications(load_config("g2_r2")) == []
    a4 = initial_model(cfg, seed, torch.device("cpu"))
    for other in (0, 3):
        a = initial_model(cfg, other, torch.device("cpu"))
        assert all(not torch.equal(x, y) for x, y in zip(a4.parameters(), a.parameters()) if x.dim() > 1)


def test_pilot_b_was_trained_for_the_full_30000_steps():
    """The basis for checking the R4 gates only at step 30 000: the archived B never passed earlier."""
    record = json.loads((REPO_ROOT / "results/g2/pilot/init/reference/pretrain.json").read_text())
    assert record["steps"] == record["max_steps"] == 30000 and record["passed_at"] is None
    assert [c["step"] for c in record["checks"]] == [5000, 10000, 15000, 20000, 25000, 30000]
    assert all(not c["passed"] for c in record["checks"])
    # from step 15 000 only the original no-slip gate failed, which the R1 amendment relaxes
    assert all([k for k, v in c["checks"].items() if not v] == ["no_slip"] for c in record["checks"][2:])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, *extra, stage="all", config="g2_r4"):
    return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_g2.py"), "--config", config, "--root", str(root), "--stage", stage,
                           *TINY, *extra], capture_output=True, text=True, cwd=REPO_ROOT, check=False)


@pytest.fixture(scope="module")
def tiny_r4(tmp_path_factory):
    """The full R4 pipeline at tiny size: B pretrained for 40 steps and gated at step 40 only, then both continuations."""
    tmp = tmp_path_factory.mktemp("r4")
    out = run(tmp, *RELAXED, "g2.pretrain.check_every=40")
    assert out.returncode == 0, out.stdout + out.stderr
    return tmp, tmp / "runs" / "g2_r4" / "re0400_seed4"


def test_r4_pipeline_fits_b_and_shares_a_new_stream(tiny_r4):
    _, base = tiny_r4
    assert sorted(p.name for p in base.iterdir() if p.is_dir()) == ["random", "reference"]
    b_init = base / "reference" / "init"
    assert not (b_init / "reuse.json").exists()
    pretrain = json.loads((b_init / "pretrain.json").read_text())
    assert pretrain["steps"] == pretrain["max_steps"] == pretrain["passed_at"] == 40 and [c["step"] for c in pretrain["checks"]] == [40]
    assert sha(b_init / "init.pt") != ARCHIVED_B
    ha, hb = (json.loads((base / s / "continuation" / "collocation_hashes.json").read_text()) for s in ("random", "reference"))
    assert ha["running_digest_at_step"] == hb["running_digest_at_step"] and ha["collocation_seed"] == hb["collocation_seed"] == 1004
    cfg = load_config("g2_r4", TINY)
    a = torch.load(base / "random" / "init" / "init.pt", weights_only=False, map_location="cpu")["model"]
    assert all(torch.equal(v, initial_model(cfg, 4, torch.device("cpu")).state_dict()[k]) for k, v in a.items())
    for strategy in ("random", "reference"):
        info = json.loads((base / strategy / "continuation" / "continuation.json").read_text())
        assert info["steps"] == 20 and info["collocation_seed"] == 1004
    b = torch.load(b_init / "init.pt", weights_only=False, map_location="cpu")["model"]
    assert any(not torch.equal(v, a[k]) for k, v in b.items())          # B was trained away from A's start
    verify_g2_r2.check_b_origin(load_config("g2_r4", [*TINY, "g2.pretrain.max_steps=40"]), b_init, sha(b_init / "init.pt"),
                                g2.replications(cfg))


def test_r4_verifier_rejects_a_short_or_repeated_b(tiny_r4):
    _, base = tiny_r4
    b_init = base / "reference" / "init"
    digest = sha(b_init / "init.pt")
    cfg = load_config("g2_r4", [*TINY, "g2.pretrain.max_steps=40"])
    with pytest.raises(ValueError, match="pretraining length"):
        verify_g2_r2.check_b_origin(load_config("g2_r4"), b_init, digest, [])          # 40 steps, not the registered 30 000
    with pytest.raises(ValueError, match="repeats the initialisation"):
        verify_g2_r2.check_b_origin(cfg, b_init, digest, g2.replications(load_config("g2_r4", [f"g2.replication.0.b_init_sha256={digest}"])))
    with pytest.raises(ValueError, match="frozen initial checksum"):
        verify_g2_r2.check_b_origin(load_config("g2_r3"), b_init, digest, [])


def test_gate_checks_do_not_change_the_fitted_b(tmp_path):
    """Checking the gates every 20 steps or only at the end trains the same weights when no check passes."""
    strict = [*RELAXED, "g2.gates.reference.velocity_rel_l2=0"]
    states = []
    for every in (20, 40):
        out = run(tmp_path / str(every), *strict, f"g2.pretrain.check_every={every}", stage="init")
        assert out.returncode == 2, out.stdout + out.stderr                              # the gate fails, as intended
        record = json.loads((tmp_path / str(every) / "runs/g2_r4/re0400_seed4/reference/init/pretrain.json").read_text())
        assert record["steps"] == 40 and len(record["checks"]) == 40 // every
        states.append(torch.load(tmp_path / str(every) / "runs/g2_r4/re0400_seed4/reference/init/init.pt", weights_only=False, map_location="cpu")["model"])
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_r4_analysis_flags_a_repeated_stream_or_b(tiny_r4):
    _, base = tiny_r4
    digest = sha(base / "reference" / "init" / "init.pt")
    cases = (([], False, False), (["g2.replication.1.collocation_seed=1004"], True, False),
             ([f"g2.replication.0.b_init_sha256={digest}"], False, True))
    for overrides, repeated_stream, repeated_b in cases:
        problems = {}
        out = analyse_g2.r2_checks(load_config("g2_r4", [*TINY, *overrides]), 400, base, {}, problems)
        assert out["collocation"]["identical_at_every_checkpoint"] and not problems["collocation points differ"]
        assert problems["collocation stream repeats the replicated run"] is repeated_stream
        assert problems["B repeats the initialisation of a replicated run"] is repeated_b
        assert out["b_initialisation"]["init_sha256"] == digest
        assert out["classification"]["reading"].startswith("E")      # no trajectories given here


def test_r4_archive_verification(tiny_r4, tmp_path):
    tmp, base = tiny_r4
    stages = {"init": [base / "reference" / "init", base / "random" / "init"],
              "reference": [base / "reference" / "continuation"], "random": [base / "random" / "continuation"]}
    lines = []
    for name, dirs in stages.items():
        path = tmp_path / f"g2r4-{name}.zip"
        with zipfile.ZipFile(path, "w") as z:
            for d in dirs:
                for f in sorted(d.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(tmp).as_posix())
        lines.append(f"{sha(path)}  {path.name}\n")
    (tmp_path / "g2r4-SHA256SUMS.txt").write_text("".join(lines))
    assert set(verify_g2_r2.verify_archives(tmp_path, tmp, "g2_r4")) == {"g2r4-init.zip", "g2r4-reference.zip", "g2r4-random.zip"}


# ----------------------------------------------------------------------------- launcher (static)

NB = REPO_ROOT / "kaggle" / "run_g2_r4.ipynb"


def _code(path=NB):
    return ["".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]


def test_r4_notebook_is_the_r3_notebook_without_the_reused_b():
    for cell in json.loads(NB.read_text())["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []
    first, text = _code()[0], "\n".join(_code())
    assert re.search(r'^MODE = "PROBE_ONLY"', first, re.MULTILINE) and re.search(r"^BUDGET_HOURS = 2\.0 ", first, re.MULTILINE)
    assert 'CONFIG = "g2_r4"' in first and 'RUN = "runs/g2_r4/re0400_seed4"' in first and 'STRATEGIES = ["reference", "random"]' in first
    for gone in ("g2r3", "g2_r3", "PILOT_INIT_SHA256", "/kaggle/input", "reuse_init", "lid_layer/init"):
        assert gone not in text, gone
    renamed = [c.replace("g2r4", "g2r3").replace("runs/g2_r4", "runs/g2_r3").replace("re0400_seed4", "re0400_seed3")
               .replace('CONFIG = "g2_r4"', 'CONFIG = "g2_r3"').replace("R4", "R3") for c in _code()]
    original = _code(REPO_ROOT / "kaggle" / "run_g2_r3.ipynb")
    assert len(renamed) == len(original)
    for i, (new, old) in enumerate(zip(renamed, original)):
        removed = [line for line in old.splitlines() if line not in new.splitlines()]
        added = [line for line in new.splitlines() if line not in old.splitlines()]
        if i == 0:
            assert [line.split("=")[0] for line in removed] == ["BUDGET_HOURS ", "PILOT_INIT_SHA256 "] and len(added) == 1
        elif "SMOKE = (" in old:
            assert removed == ['         "g2.pretrain_strategies=[reference] ~g2.reuse_init "'] and added == ['         "g2.pretrain_strategies=[reference] "']
        elif "--stage init" in old:
            lines = old.splitlines()
            start = lines.index("    # B: the pilot's reference initialisation, from the attached output of the pilot kernel")
            assert removed == lines[start:start + 8] and lines[start + 7].startswith('    print("unpacked B from"')
            assert added == ["    # B is pretrained by the init stage below; no initialisation is reused"]
        else:
            assert new == old, i
    main = next(c for c in _code() if "--stage init" in c)
    assert main.index("> hours_left()") < main.index("--stage init") < main.index("if rc == 2:") < main.index("--stage continuation")
    smoke = next(c for c in _code() if "SMOKE = (" in c)
    ns = {}
    exec(smoke[smoke.index("SMOKE = ("):smoke.index('sh(f"{PY} scripts/run_g2.py --config')], ns)  # noqa: S102
    cfg = load_config("g2_r4", ns["SMOKE"].split())
    assert cfg.g2.get("reuse_init") is None and list(cfg.g2.pretrain_strategies) == ["reference"] and cfg.g2.pretrain.check_every == 20


def test_prepare_r4_kernel(tmp_path):
    subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_g2_kernel.py"), "--ref", "d" * 40, "--notebook", "run_g2_r4.ipynb", "--mode", "R4",
                    "--budget-hours", "2.0", "--out", str(tmp_path)], check=True)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["code_file"] == "run_g2_r4.ipynb" and meta["id"].endswith("g2-r4-r4-ddddddd") and meta["is_private"]
    assert meta["kernel_sources"] == [] and meta["enable_gpu"]
    first = _code(tmp_path / "run_g2_r4.ipynb")[0]
    assert 'MODE = "R4"' in first and f'REF = "{"d" * 40}"' in first
    assert float(re.search(r"^BUDGET_HOURS = ([0-9.]+)", first, re.MULTILINE).group(1)) == 2.0


def test_engine_run_name_for_r4():
    assert engine.run_name(400, 4) == "re0400_seed4"
