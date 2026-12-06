"""Gap G10: spread of the reported metrics over the late iterates of training, on CPU.

Two sources:

``--source histories`` reads the velocity error that training recorded every ``error_every`` steps
(``history.csv``, on every 4th node of the reference grid) for every run of a published study in
``results/<study>/``. No checkpoint is needed; this works for the existing ``local`` and ``full`` studies.

``--source iterates`` loads the model snapshots of ``runs/<study>/<run>/iterates/model_step*.pt``,
written when ``training.checkpoint_every`` is set (``configs/g10.yaml``), and recomputes on CPU, for
every snapshot: the velocity error on the full reference grid and in the core, the pressure error against
the G5 reference (``r >= 0.1`` from the lid corners), and the loss of the example averaged over
``--loss-batches`` fixed draws of collocation points (the same draws for every snapshot of a run).

For each run the final iterate is compared with the window of iterates from ``--window-start`` (default:
half of the steps), and across the seeds of each Reynolds number the spread of the final values is
compared with the spread of the window medians (``pinn_cavity.iterate_spread``).

    python scripts/analyse_iterates.py --source histories --study full --out results/audit/iterate_spread_full_history.json
    python scripts/analyse_iterates.py --source iterates --study g10 --out results/audit/iterate_spread_g10.json
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from _bootstrap import ROOT

from pinn_cavity import engine
from pinn_cavity import iterate_spread as its
from pinn_cavity import pressure as pr
from pinn_cavity.config import load_config
from pinn_cavity.diagnostics import sampled_loss
from pinn_cavity.provenance import collect_metadata, write_json

DEVICE = torch.device("cpu")
ITERATE_METRICS = ("velocity_rel_l2", "velocity_rel_l2_core", "pressure_rel_l2_r0.1", "loss")


def by_reynolds(runs: dict, metric: str) -> dict:
    groups = {}
    for name, r in runs.items():
        groups.setdefault(r["reynolds"], {})[name] = r["metrics"][metric]
    return {str(re): its.seed_summary(g) for re, g in sorted(groups.items())}


def from_histories(cfg, results_root: Path, start: int) -> dict:
    runs = {}
    for reynolds, seed in engine.study_runs(cfg):
        name = engine.run_name(reynolds, seed)
        with open(results_root / cfg.name / name / "history.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        steps, values = its.history_series(rows)
        runs[name] = {"reynolds": reynolds, "seed": seed,
                      "metrics": {"tracked_velocity_rel_l2": its.trajectory_summary(steps, values, start)}}
    return runs


def iterate_metrics(model, cfg, reynolds: int, reference: dict, p_ref: np.ndarray, loss_batches: int, loss_seed: int) -> dict:
    n = len(reference["x"])
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    pred = engine.predict(model, engine.grid_points(reference, 1, DEVICE))
    u, v, p = (pred[:, k].reshape(n, n) for k in range(3))
    s = (reference["x"] - reference["x"][0]) / width
    core = np.ix_((s >= 0.1) & (s <= 0.9), (s >= 0.1) & (s <= 0.9))
    out = {
        "velocity_rel_l2": engine.relative_l2(np.stack([u, v]), np.stack([reference["u"], reference["v"]])),
        "velocity_rel_l2_core": engine.relative_l2(np.stack([u[core], v[core]]), np.stack([reference["u"][core], reference["v"][core]])),
        "pressure_rel_l2_r0.1": pr.compare(p / lid**2, p_ref, pr.region_mask(n, 0.1))["rel_l2"],
    }
    loss = sampled_loss(model, cfg, reynolds, int(cfg.training.interior_points), int(cfg.training.boundary_points), loss_batches, seed=loss_seed)
    out["loss"] = loss["loss"]
    out["loss_standard_error"] = loss["loss_standard_error"]
    return out


def reference_pressure(reference: dict, width: float, lid: float, reynolds: int) -> np.ndarray:
    return pr.reference_pressure(reference["psi"] / (lid * width), reference["u"] / lid, reference["v"] / lid, float(reynolds))["p"]


def from_iterates(cfg, runs_root: Path, start: int, loss_batches: int, data_root: Path = ROOT) -> dict:
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    runs = {}
    for reynolds, seed in engine.study_runs(cfg):
        tick = time.perf_counter()
        name = engine.run_name(reynolds, seed)
        paths = sorted((runs_root / cfg.name / name / "iterates").glob("model_step*.pt"))
        if not paths:
            raise FileNotFoundError(f"no iterates in {runs_root / cfg.name / name / 'iterates'}")
        reference = engine.load_reference(cfg, reynolds, data_root)
        p_ref = reference_pressure(reference, width, lid, reynolds)
        model = engine.build_model(cfg).to(DEVICE)
        series = {k: [] for k in ITERATE_METRICS}
        steps = []
        for path in paths:
            model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
            model.eval()
            m = iterate_metrics(model, cfg, reynolds, reference, p_ref, loss_batches, loss_seed=5000 + seed)
            steps.append(int(path.stem.removeprefix("model_step")))
            for k in ITERATE_METRICS:
                series[k].append(m[k])
        if steps[-1] != int(cfg.training.steps):
            raise RuntimeError(f"{name}: the last iterate is at step {steps[-1]}, expected {cfg.training.steps}")
        runs[name] = {"reynolds": reynolds, "seed": seed, "iterate_steps": steps,
                      "metrics": {k: its.trajectory_summary(steps, series[k], start) for k in ITERATE_METRICS},
                      "seconds": time.perf_counter() - tick}
        print(f"[iterates] {name}: {len(steps)} snapshots, final velocity error {series['velocity_rel_l2'][-1]:.3f}, "
              f"window median {runs[name]['metrics']['velocity_rel_l2']['window_median']:.3f} ({runs[name]['seconds']:.0f} s)", flush=True)
    return runs


def analyse(cfg, source: str, start: int, runs_root: Path, results_root: Path, loss_batches: int, data_root: Path = ROOT) -> dict:
    if source == "histories":
        runs = from_histories(cfg, results_root, start)
    else:
        runs = from_iterates(cfg, runs_root, start, loss_batches, data_root)
    metrics = next(iter(runs.values()))["metrics"].keys()
    return {
        "settings": {"study": cfg.name, "source": source, "window_start_step": start, "final_step": int(cfg.training.steps),
                     "loss_batches": loss_batches if source == "iterates" else None},
        "runs": runs,
        "by_reynolds": {m: by_reynolds(runs, m) for m in metrics},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("histories", "iterates"), required=True)
    parser.add_argument("--study", required=True, help="config name: local, full, g10, ...")
    parser.add_argument("--window-start", type=int, default=None, help="first step of the window (default: half of the steps)")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--loss-batches", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides of the study config")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tick = time.perf_counter()
    cfg = load_config(args.study, ["device=cpu", *args.overrides])
    start = args.window_start if args.window_start is not None else int(cfg.training.steps) // 2
    report = {"metadata": collect_metadata(DEVICE)} | analyse(cfg, args.source, start, args.runs_root, args.results_root, args.loss_batches)
    report["seconds"] = time.perf_counter() - tick
    write_json(args.out, report)
    for metric, groups in report["by_reynolds"].items():
        for re, g in groups.items():
            print(f"[{metric}] Re {re}: finals {g['final']['mean']:.3f} (range {g['final']['range']:.3f}), window medians "
                  f"{g['window_median']['mean']:.3f} (range {g['window_median']['range']:.3f}), mean |final - median| "
                  f"{g['mean_abs_final_minus_median']:.3f}; worst-in-window finals: {g['runs_whose_final_is_worst_in_window']}")
    print(args.out)


if __name__ == "__main__":
    main()
