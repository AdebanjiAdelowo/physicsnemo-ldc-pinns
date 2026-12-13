"""Final states and collapse events of the G10 runs (gap G10, with evidence for G4), CPU only.

For every run of ``configs/g10.yaml``: recirculation, loss of the example on the validation draws
of ``analyse_full.py``, hidden-layer state, and the records at which the network is a constant
field. ``analyse_full.collapsed`` (more than half of a layer identically zero) and its history
scan (residuals below 1e-20) were set on the one collapse of the reduced study and miss a collapse
with fewer dead neurons, so the test here is on the field: the spread of the predicted velocity.

    python scripts/g10_final_states.py --runs-root runs --out results/audit/g10_final_states.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from _bootstrap import ROOT
from analyse_full import collapsed, recirculation
from audit import DEVICE, compare_stored, network_state

from pinn_cavity import engine
from pinn_cavity.config import load_config
from pinn_cavity.diagnostics import sampled_loss
from pinn_cavity.provenance import collect_metadata, write_json

SPREAD_TOLERANCE = 1e-6  # of the lid velocity
RESIDUAL_TOLERANCE = 1e-12  # weighted loss terms as recorded in history.csv


def constant_velocity(state: dict, lid: float) -> bool:
    """True if neither velocity component varies over the cavity."""
    return max(state["output_spread"][:2]) < SPREAD_TOLERANCE * lid


def vanished_residuals(path: Path) -> dict:
    """Records after the first one at which every residual term is below ``RESIDUAL_TOLERANCE``."""
    with open(path) as f:
        rows = list(csv.DictReader(f))[1:]
    flags = [all(float(r[name]) < RESIDUAL_TOLERANCE for name in engine.RESIDUALS) for r in rows]
    steps = [int(r["step"]) for r, flag in zip(rows, flags) if flag]
    first = flags.index(True) if steps else None
    return {
        "records": len(steps),
        "first_step": steps[0] if steps else None,
        "last_step_before": int(rows[first - 1]["step"]) if first else None,
        "persists_to_the_end": bool(steps) and all(flags[first:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--loss-batches", type=int, default=25)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config("g10", ["device=cpu", "evaluation.timing_warmup=0", "evaluation.timing_repeats=1"])
    lid = float(cfg.problem.lid_velocity)
    full = json.loads((ROOT / "results" / "full" / "analysis.json").read_text())["by_reynolds"]
    report = {"metadata": collect_metadata(DEVICE), "runs": {}}
    for reynolds, seed in engine.study_runs(cfg):
        name = engine.run_name(reynolds, seed)
        run_dir = args.runs_root / cfg.name / name
        reference = engine.load_reference(cfg, reynolds, ROOT)
        metrics, fields = engine.evaluate_run(cfg, reynolds, run_dir, DEVICE, reference, write=False)
        stored = json.loads((run_dir / "eval_metrics_cuda.json").read_text())
        model = engine.build_model(cfg)
        states = {}
        for path in sorted((run_dir / "iterates").glob("model_step*.pt")):
            model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
            model.eval()
            states[int(path.stem.removeprefix("model_step"))] = network_state(model, reference)
        final = states[int(cfg.training.steps)]  # the model now holds the final snapshot
        loss = sampled_loss(model, cfg, reynolds, 4000, 2000, args.loss_batches, seed=2000 + seed)
        report["runs"][name] = {
            "evaluation": {k: v for k, v in metrics.items() if k not in {"reference_file", "inference_ms", "inference_points"}},
            "check_against_gpu_evaluation": compare_stored(stored, metrics),
            "validation_loss": loss,
            "validation_loss_over_lid_layer_loss": loss["loss"] / full[str(reynolds)]["lid_layer_best_loss"],
            "recirculation": recirculation(fields["u"], reference)[0],
            "final_network_state": final,
            "constant_velocity_at_the_end": constant_velocity(final, lid),
            "constant_velocity_snapshots": [s for s, state in states.items() if constant_velocity(state, lid)],
            "collapsed_by_the_criterion_of_analyse_full": collapsed(final),
            "vanished_residuals": vanished_residuals(run_dir / "history.csv"),
        }
        r = report["runs"][name]
        print(f"[final] {name}: error {metrics['velocity_rel_l2']:.3f}, v error {metrics['v_rel_l2']:.3f}, loss {loss['loss']:.2e} "
              f"({r['validation_loss_over_lid_layer_loss']:.2f} x lid layer), psi ratio {r['recirculation']['psi_min_over_reference']:.3f}, "
              f"centre distance {r['recirculation']['vortex_centre_distance_over_width']:.2f}, "
              f"constant {r['constant_velocity_snapshots']}, residuals {r['vanished_residuals']}", flush=True)
    write_json(args.out, report)
    print(args.out)


if __name__ == "__main__":
    main()
