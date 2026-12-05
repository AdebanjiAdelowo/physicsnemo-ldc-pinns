"""G2-R3: one replication of R2 with a new seed; everything but the seed is inherited unchanged (CPU only)."""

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

from pinn_cavity import engine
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
    "g2.continuation.full_state_steps=[0,10,20]", "g2.pretrain.max_steps=40", "g2.pretrain.check_every=20", "g2.pretrain.points=256",
    "g2.pretrain.log_every=10", "g2.gates.loss_batches=2",
    *(f"g2.gates.reference.{k}=1e9" for k in ("velocity_rel_l2", "velocity_rel_l2_core", "centreline_rms", "psi_min_ratio_tolerance",
                                             "vortex_centre_distance", "no_slip_rms", "lid_rms", "gradient_rel_l2", "continuity_ratio",
                                             "momentum_ratio", "pressure_gradient_rel_l2")),
]
R2_RECORDS = REPO_ROOT / "results" / "g2" / "r2"


def test_r3_changes_only_the_seed_the_names_and_the_budget():
    r2, r3 = (OmegaConf.to_container(load_config(n), resolve=True) for n in ("g2_r2", "g2_r3"))
    changed = {k for k in set(r2) | set(r3) if r2.get(k) != r3.get(k)}
    assert changed == {"name", "output_dir", "study", "g2"}
    assert r3["name"] == "g2_r3" and r3["output_dir"] == "runs/g2_r3"
    assert r2["study"] == {**r3["study"], "seeds": [0]} and r3["study"]["seeds"] == [3] and r3["study"]["reynolds"] == [400]
    g_changed = {k for k in set(r2["g2"]) | set(r3["g2"]) if r2["g2"].get(k) != r3["g2"].get(k)}
    assert g_changed == {"amendment", "replication", "budget"}
    assert r3["g2"]["amendment"] == "R3" and r3["g2"]["budget"]["gpu_hours"] == 0.50
    assert {k: v for k, v in r3["g2"]["budget"].items() if k != "gpu_hours"} == {k: v for k, v in r2["g2"]["budget"].items() if k != "gpu_hours"}
    # frozen elements, spelled out
    for key in ("model", "training", "scheduler", "problem", "geometry", "reference", "evaluation", "device"):
        assert r2[key] == r3[key], key
    for key in ("strategies", "gated_strategies", "pretrain_strategies", "reuse_init", "gates", "continuation", "r2_rules"):
        assert r2["g2"][key] == r3["g2"][key], key
    assert r3["g2"]["reuse_init"]["reference"]["init_sha256"].startswith("999b91f6")
    assert r3["training"]["steps"] == 5000 and r3["g2"]["continuation"]["checkpoint_list"][-1] == 5000


def test_r3_seed_and_collocation_stream_are_new():
    used_seeds = {s for n in ("full", "local", "g2_pilot", "g2_r1", "g2_r2") for s in load_config(n).study.seeds}
    assert used_seeds == {0, 1, 2}
    cfg = load_config("g2_r3")
    seed = int(cfg.study.seeds[0])
    collocation = seed + int(cfg.g2.continuation.collocation_seed_offset)
    assert seed not in used_seeds and collocation == 1003
    # the replicated run's stream, as recorded and as written into the configuration
    r2 = json.loads((R2_RECORDS / "g2_r2.json").read_text())["r2"]["collocation"]
    assert r2["seeds"] == [1000, 1000] == [int(cfg.g2.replication.collocation_seed)] * 2
    assert r2["final_digest"] == cfg.g2.replication.final_collocation_digest
    verified = json.loads((REPO_ROOT / cfg.g2.replication.records).read_text())["collocation"]
    assert verified["5000"] == cfg.g2.replication.final_collocation_digest
    # pilot (offset 0, seed 0), G1 (seeds 0-2) and R2 (1000) never drew from 1003
    assert collocation not in {0, 1, 2, 1000}
    # A's start is not the start of R2's A
    a3, a0 = initial_model(cfg, seed, torch.device("cpu")), initial_model(cfg, 0, torch.device("cpu"))
    # weight matrices differ (biases start at zero for every seed)
    assert all(not torch.equal(x, y) for x, y in zip(a3.parameters(), a0.parameters()) if x.dim() > 1)


def test_r3_cpu_gate_record_of_b_passes_and_matches_r2():
    r3 = json.loads((REPO_ROOT / "results/g2/r3/reference_gates_amended_cpu.json").read_text())
    r2 = json.loads((R2_RECORDS / "reference_gates_amended_cpu.json").read_text())
    assert r3["passed"] and r3["amendment"] == "R3" and len(r3["checks"]) == 11 and all(r3["checks"].values())
    assert r3["checks"] == r2["checks"]
    for group in ("field", "derivatives"):
        for key, value in r2[group].items():
            if isinstance(value, float):
                assert r3[group][key] == pytest.approx(value, rel=1e-6, abs=1e-12), (group, key)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, config, *extra, stage="all"):
    return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_g2.py"), "--config", config, "--root", str(root), "--stage", stage,
                           *TINY, *extra], capture_output=True, text=True, cwd=REPO_ROOT, check=False)


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    """A tiny B fitted once, then the R3 pipeline and the R2 pipeline from that same verified B."""
    tmp = tmp_path_factory.mktemp("r3")
    first = run(tmp / "src", "g2_r3", "g2.pretrain_strategies=[reference]", "~g2.reuse_init", stage="init")
    assert first.returncode == 0, first.stdout + first.stderr
    source = tmp / "src" / "runs" / "g2_r3" / "re0400_seed3" / "reference" / "init"
    reuse = [f"g2.reuse_init.reference.path={source}", f"g2.reuse_init.reference.init_sha256={sha(source / 'init.pt')}"]
    for config in ("g2_r3", "g2_r2"):
        out = run(tmp / config, config, *reuse)
        assert out.returncode == 0, out.stdout + out.stderr
    return tmp, sha(source / "init.pt")


def _hashes(base, strategy):
    return json.loads((base / strategy / "continuation" / "collocation_hashes.json").read_text())


def test_r3_pipeline_shares_a_new_stream_and_reuses_b_unchanged(tiny_runs):
    tmp, b_digest = tiny_runs
    base = tmp / "g2_r3" / "runs" / "g2_r3" / "re0400_seed3"
    r2_base = tmp / "g2_r2" / "runs" / "g2_r2" / "re0400_seed0"
    assert sorted(p.name for p in base.iterdir() if p.is_dir()) == ["random", "reference"]
    assert sha(base / "reference" / "init" / "init.pt") == sha(r2_base / "reference" / "init" / "init.pt") == b_digest
    ha, hb = _hashes(base, "random"), _hashes(base, "reference")
    assert ha["running_digest_at_step"] == hb["running_digest_at_step"] and ha["collocation_seed"] == hb["collocation_seed"] == 1003
    r2 = _hashes(r2_base, "reference")
    assert r2["collocation_seed"] == 1000
    assert not set(hb["running_digest_at_step"].values()) & set(r2["running_digest_at_step"].values())
    cfg = load_config("g2_r3", TINY)
    a = torch.load(base / "random" / "init" / "init.pt", weights_only=False, map_location="cpu")["model"]
    assert all(torch.equal(v, initial_model(cfg, 3, torch.device("cpu")).state_dict()[k]) for k, v in a.items())
    assert all(not torch.equal(v, initial_model(cfg, 0, torch.device("cpu")).state_dict()[k]) for k, v in a.items() if v.dim() > 1)
    for strategy in ("random", "reference"):
        info = json.loads((base / strategy / "continuation" / "continuation.json").read_text())
        assert info["steps"] == 20 and info["collocation_seed"] == 1003


def test_r3_analysis_flags_a_repeated_stream(tiny_runs):
    tmp, _ = tiny_runs
    base = tmp / "g2_r3" / "runs" / "g2_r3" / "re0400_seed3"
    for overrides, repeated in (([], False), (["g2.replication.collocation_seed=1003"], True)):
        problems = {}
        out = analyse_g2.r2_checks(load_config("g2_r3", [*TINY, *overrides]), 400, base, {}, problems)
        assert out["collocation"]["identical_at_every_checkpoint"] and not problems["collocation points differ"]
        assert problems["collocation stream repeats the replicated run"] is repeated
        assert out["classification"]["reading"].startswith("E")      # no trajectories given here
        assert ("repeats the replicated run" in out["classification"]["reading"]) is repeated


def test_r3_archive_verification(tiny_runs, tmp_path):
    tmp, _ = tiny_runs
    root = tmp / "g2_r3"
    base = root / "runs" / "g2_r3" / "re0400_seed3"
    stages = {"init": [base / "reference" / "init", base / "random" / "init"],
              "reference": [base / "reference" / "continuation"], "random": [base / "random" / "continuation"]}
    lines = []
    for name, dirs in stages.items():
        path = tmp_path / f"g2r3-{name}.zip"
        with zipfile.ZipFile(path, "w") as z:
            for d in dirs:
                for f in sorted(d.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(root).as_posix())
        lines.append(f"{sha(path)}  {path.name}\n")
    (tmp_path / "g2r3-SHA256SUMS.txt").write_text("".join(lines))
    sums = verify_g2_r2.verify_archives(tmp_path, root, "g2_r3")
    assert set(sums) == {"g2r3-init.zip", "g2r3-reference.zip", "g2r3-random.zip"}
    with pytest.raises(FileNotFoundError):
        verify_g2_r2.verify_archives(tmp_path, root)          # the default stays R2


# ----------------------------------------------------------------------------- launcher (static)

NB = REPO_ROOT / "kaggle" / "run_g2_r3.ipynb"


def _code(path=NB):
    return ["".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]


def test_r3_notebook_is_the_r2_notebook_with_r3_names_only():
    for cell in json.loads(NB.read_text())["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []
    first, text = _code()[0], "\n".join(_code())
    assert re.search(r'^MODE = "PROBE_ONLY"', first, re.MULTILINE) and "BUDGET_HOURS = 0.50" in first
    assert 'CONFIG = "g2_r3"' in first and 'RUN = "runs/g2_r3/re0400_seed3"' in first and 'STRATEGIES = ["reference", "random"]' in first
    assert "g2r2" not in text and "g2_r2" not in text and "lid_layer/init" not in text
    renamed = [c.replace("g2r3", "g2r2").replace("runs/g2_r3", "runs/g2_r2").replace("re0400_seed3", "re0400_seed0")
               .replace('CONFIG = "g2_r3"', 'CONFIG = "g2_r2"').replace("R3", "R2") for c in _code()]
    original = _code(REPO_ROOT / "kaggle" / "run_g2_r2.ipynb")
    assert renamed[1:] == original[1:]
    differing = [(a, b) for a, b in zip(renamed[0].splitlines(), original[0].splitlines()) if a != b]
    assert len(differing) == 1 and differing[0][0].startswith("BUDGET_HOURS = 0.50") and differing[0][1].startswith("BUDGET_HOURS = 0.65")
    main = next(c for c in _code() if "--stage init" in c)
    assert main.index("PILOT_INIT_SHA256") < main.index("> hours_left()") < main.index("--stage init") < main.index("if rc == 2:") < main.index("--stage continuation")
    smoke = next(c for c in _code() if "SMOKE = (" in c)
    ns = {}
    exec(smoke[smoke.index("SMOKE = ("):smoke.index('sh(f"{PY} scripts/run_g2.py --config')], ns)  # noqa: S102
    cfg = load_config("g2_r3", ns["SMOKE"].split())
    assert "reuse_init" not in cfg.g2 and list(cfg.g2.pretrain_strategies) == ["reference"]


def test_prepare_r3_kernel(tmp_path):
    subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_g2_kernel.py"), "--ref", "d" * 40, "--notebook", "run_g2_r3.ipynb", "--mode", "R3",
                    "--budget-hours", "0.50", "--kernel-source", "adebanjiadelowo/physicsnemo-ldc-pinns-g2-pilot-0f0dd30", "--out", str(tmp_path)], check=True)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["code_file"] == "run_g2_r3.ipynb" and meta["id"].endswith("g2-r3-r3-ddddddd") and meta["is_private"]
    first = _code(tmp_path / "run_g2_r3.ipynb")[0]
    assert 'MODE = "R3"' in first and f'REF = "{"d" * 40}"' in first
    assert float(re.search(r"^BUDGET_HOURS = ([0-9.]+)", first, re.MULTILINE).group(1)) == 0.50
    bad = subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_g2_kernel.py"), "--ref", "d" * 40, "--notebook", "run_g2_r2.ipynb",
                          "--mode", "R3", "--out", str(tmp_path / "x")], capture_output=True, check=False)
    assert bad.returncode != 0


def test_engine_run_name_for_r3():
    assert engine.run_name(400, 3) == "re0400_seed3"
