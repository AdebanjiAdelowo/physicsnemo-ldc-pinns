"""Gap G10: final-iterate sensitivity. Synthetic trajectories and a tiny CPU-trained study only."""

import json
import sys

import numpy as np
import pytest
import torch
from physicsnemo.utils import load_checkpoint

from pinn_cavity import engine
from pinn_cavity import iterate_spread as its
from pinn_cavity.config import REPO_ROOT, load_config

sys.path.insert(0, str(REPO_ROOT / "scripts"))
try:
    import analyse_iterates
finally:
    sys.path.remove(str(REPO_ROOT / "scripts"))


def test_trajectory_summary_of_a_final_spike():
    steps = [1000 * k for k in range(1, 11)]
    values = [0.9, 0.7, 0.5, 0.45, 0.42, 0.35, 0.33, 0.36, 0.30, 0.50]
    s = its.trajectory_summary(steps, values, 5000)
    assert s["window_steps"] == [5000, 6000, 7000, 8000, 9000, 10000]
    assert s["final"] == 0.50 and s["final_rank"] == 6 and s["iterates"] == 6
    assert s["window_median"] == pytest.approx(np.median([0.42, 0.35, 0.33, 0.36, 0.30, 0.50]))
    assert s["best"] == 0.30 and s["best_step"] == 9000
    assert s["final_minus_median"] == pytest.approx(0.50 - s["window_median"])


def test_trajectory_summary_orders_by_step_and_handles_higher_is_better():
    s = its.trajectory_summary([30, 10, 20], [0.2, 0.5, 0.1], 10, lower_is_better=False)
    assert s["window_values"] == [0.5, 0.1, 0.2] and s["final"] == 0.2
    assert s["final_rank"] == 2 and s["best"] == 0.5 and s["best_step"] == 10


def test_window_needs_two_samples():
    with pytest.raises(ValueError):
        its.trajectory_summary([1000, 2000], [0.1, 0.2], 2000)


def test_seed_summary_separates_final_iterate_spread_from_seed_spread():
    # three seeds with identical plateaus; one ends on a spike
    steps = [5, 6, 7, 8]
    runs = {
        "a": its.trajectory_summary(steps, [0.40, 0.41, 0.39, 0.40], 5),
        "b": its.trajectory_summary(steps, [0.40, 0.39, 0.41, 0.40], 5),
        "c": its.trajectory_summary(steps, [0.40, 0.41, 0.39, 0.60], 5),
    }
    g = its.seed_summary(runs)
    assert g["final"]["range"] == pytest.approx(0.20)
    assert g["window_median"]["range"] < 0.02
    assert g["final_range_over_median_range"] > 10
    assert g["runs_whose_final_is_worst_in_window"] == ["c"]
    assert g["max_abs_final_minus_median"] == pytest.approx(0.60 - np.median([0.40, 0.41, 0.39, 0.60]))


def test_history_series_skips_untracked_rows():
    rows = [{"step": "1", "velocity_rel_l2": ""}, {"step": "500", "velocity_rel_l2": "0.5"}, {"step": "1000", "velocity_rel_l2": "0.4"}]
    assert its.history_series(rows) == ([500, 1000], [0.5, 0.4])


def test_g10_config_is_full_plus_snapshots():
    full, g10 = load_config("full"), load_config("g10")
    engine.validate_study(g10)
    assert engine.checkpoint_every(g10) == 1000 and engine.checkpoint_every(full) is None
    assert g10.output_dir == "runs/g10"
    for key in ("problem", "model", "geometry", "scheduler", "reference", "evaluation", "study"):
        assert g10[key] == full[key], key
    assert {k: v for k, v in g10.training.items() if k != "checkpoint_every"} == dict(full.training)


@pytest.mark.parametrize("value", ["3", "0", "-5"])
def test_checkpoint_every_must_divide_the_steps(value):
    with pytest.raises(ValueError):
        engine.validate_study(load_config("smoke", ["training.steps=20", "training.log_every=10", "training.error_every=10",
                                                    f"+training.checkpoint_every={value}"]))


OVERRIDES = ["training.steps=20", "training.log_every=10", "training.error_every=10", "study.reynolds=[10]"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("g10")
    device = engine.resolve_device("cpu")
    cfg = load_config("smoke", [*OVERRIDES, "name=g10_smoke", "+training.checkpoint_every=5", "study.seeds=[0,1]"])
    plain = load_config("smoke", OVERRIDES)
    reference = engine.load_reference(cfg, 10, root)
    out = root / cfg.output_dir
    metrics = {s: engine.train_run(cfg, 10, s, out / engine.run_name(10, s), device, reference) for s in (0, 1)}
    baseline = engine.train_run(plain, 10, 0, root / "plain" / "re0010_seed0", device, reference)
    return cfg, root, metrics, baseline


def test_snapshots_do_not_change_training(tiny):
    cfg, root, metrics, baseline = tiny
    assert metrics[0]["final_train_loss"] == baseline["final_train_loss"]
    assert metrics[0]["checkpoint_every"] == 5 and "checkpoint_every" not in baseline
    run = root / cfg.output_dir / "re0010_seed0"
    assert sorted(p.name for p in (run / "iterates").iterdir()) == [f"model_step{k:06d}.pt" for k in (5, 10, 15, 20)]
    # the last snapshot is the final checkpoint
    model = engine.build_model(cfg)
    load_checkpoint(str(run / "checkpoints"), models=model, device="cpu")
    last = torch.load(run / "iterates" / "model_step000020.pt", weights_only=True)
    assert all(torch.equal(last[k], v) for k, v in model.state_dict().items())


def test_iterate_analysis_on_the_tiny_study(tiny):
    cfg, root, _, _ = tiny
    report = analyse_iterates.analyse(cfg, "iterates", 10, root / "runs", root / "results", loss_batches=2, data_root=root)
    assert set(report["runs"]) == {"re0010_seed0", "re0010_seed1"}
    for r in report["runs"].values():
        assert r["iterate_steps"] == [5, 10, 15, 20]
        for metric in analyse_iterates.ITERATE_METRICS:
            s = r["metrics"][metric]
            assert s["window_steps"] == [10, 15, 20] and np.isfinite(s["window_values"]).all()
    g = report["by_reynolds"]["velocity_rel_l2"]["10"]
    assert g["runs"] == ["re0010_seed0", "re0010_seed1"]
    # the final velocity error equals a direct evaluation of the final checkpoint on the same grid
    metrics, _ = engine.evaluate_run(cfg, 10, root / cfg.output_dir / "re0010_seed0", engine.resolve_device("cpu"),
                                     engine.load_reference(cfg, 10, root), write=False)
    final = report["runs"]["re0010_seed0"]["metrics"]["velocity_rel_l2"]["final"]
    assert final == pytest.approx(metrics["velocity_rel_l2"], rel=1e-6)
    json.dumps(report)


def test_history_records_of_the_published_studies():
    for study, n_window in (("full", 6), ("local", 6)):
        rec = json.loads((REPO_ROOT / "results" / "audit" / f"iterate_spread_{study}_history.json").read_text())
        assert len(rec["runs"]) == 9
        for r in rec["runs"].values():
            assert r["metrics"]["tracked_velocity_rel_l2"]["iterates"] == n_window
    full = json.loads((REPO_ROOT / "results" / "audit" / "iterate_spread_full_history.json").read_text())
    spike = full["runs"]["re0010_seed2"]["metrics"]["tracked_velocity_rel_l2"]
    assert spike["final_rank"] == spike["iterates"] and spike["best_step"] == 9000


def test_prepare_kernel_for_g10(tmp_path):
    import ast
    import subprocess

    ref = "a" * 40
    out = tmp_path / "kernel"
    subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_kernel.py"), "--ref", ref, "--reynolds", "10", "--run-full",
                    "--config", "g10", "--budget-hours", "3", "--out", str(out)], check=True, capture_output=True)
    nb = json.loads((out / "run_cuda.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        ast.parse(c)
    step_b = next(c for c in code if "--resume" in c)
    assert "--config g10 --resume device=cuda {RE_OVERRIDE}" in step_b and "--config full --resume" not in step_b
    assert "results.py iterates runs/g10" in step_b and "physicsnemo-ldc-pinns-g10-{TAG}-iterates.zip" in step_b
    assert step_b.index("results.py iterates") < step_b.index("full_done = True")
    assert "runs/full" not in step_b and "REYNOLDS = [10]" in code[0] and "RUN_FULL = True" in code[0]
    # step A (tests, smoke, probe) is unchanged, and the tracked notebook is untouched
    tracked = json.loads((REPO_ROOT / "kaggle" / "run_cuda.ipynb").read_text())
    tracked_code = ["".join(c["source"]) for c in tracked["cells"] if c["cell_type"] == "code"]
    assert code[1:] != tracked_code[1:] and [c for c in code[1:] if "--resume" not in c] == [c for c in tracked_code[1:] if "--resume" not in c]
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"].endswith(f"physicsnemo-ldc-pinns-g10-re10-{ref[:7]}") and meta["is_private"] and meta["enable_gpu"]


def test_results_iterates_archive(tiny, tmp_path):
    import subprocess
    import zipfile

    cfg, root, _, _ = tiny
    study_dir = root / cfg.output_dir
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "results.py"), "iterates", str(study_dir)], check=True, capture_output=True)
    with zipfile.ZipFile(study_dir.parent / f"{study_dir.name}_iterates.zip") as z:
        names = sorted(z.namelist())
    assert len(names) == 8 and names[0] == "runs/g10_smoke/re0010_seed0/iterates/model_step000005.pt"
