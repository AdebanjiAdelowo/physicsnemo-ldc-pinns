"""Independent CPU analysis of the G2 pilot (docs/G2_OPTIMIZATION_STUDY.md, section 2).

1. verifies the SHA-256 manifest of every stage and that every continuation reached its last step
   and started from its initialisation;
2. recomputes the initialisation gates on CPU from the saved weights and compares them with the
   GPU record;
3. computes the pre-registered diagnostics at every saved checkpoint on fixed points;
4. runs the full G7 fit at the principal checkpoints and checks the cheap fit against it;
5. applies the interpretation rules of section 2.4.

Writes ``results/g2/pilot/g2_pilot.json``, ``trajectories.csv`` and ``fields.npz``; for G2-R1
(``--config g2_r1 --out results/g2/r1``) the report is ``g2_r1.json``; G2-R2 and G2-R3 (``--config g2_r3 --out
results/g2/r3``) add the matched-point checks and the registered A/B reading; G2-R4 (``--config g2_r4``) applies
the same rules to an independently fitted B.
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from _bootstrap import ROOT

from pinn_cavity import engine, g2
from pinn_cavity import lid_layer_fit as llf
from pinn_cavity.config import load_config
from pinn_cavity.diagnostics import sampled_loss
from pinn_cavity.equations import viscosity
from pinn_cavity.provenance import collect_metadata

sys.path.insert(0, str(ROOT / "scripts"))
import run_g2

DEVICE = torch.device("cpu")
CHEAP_DELTA_TOLERANCE = 0.05
CHEAP_DISTANCE_TOLERANCE = 0.01
TRAJECTORY_COLUMNS = [
    "strategy", "step", "velocity_rel_l2", "velocity_rel_l2_core", "lid_layer_distance", "delta_over_width", "eps_over_width",
    "psi_min_over_reference", "vortex_x", "vortex_y", "v_share_of_velocity_norm", "loss", *engine.LOSS_TERMS,
    "residual_rms_continuity", "residual_rms_momentum_x", "residual_rms_momentum_y", "no_slip_rms_error_without_corners",
    "lid_u_rms_error_without_corners", "no_slip_rms_error_away_from_lid_corners_r0.02", "no_slip_rms_error_lid_corner_regions_r0.02",
    "v_rms_over_lid", "loss_standard_error",
]


def compare(stored, recomputed, path=""):
    """Largest relative difference between two nested records of numbers."""
    worst = 0.0
    if isinstance(stored, dict):
        for k in stored:
            if k in recomputed:
                worst = max(worst, compare(stored[k], recomputed[k], f"{path}/{k}"))
    elif isinstance(stored, (int, float)) and not isinstance(stored, bool) and isinstance(recomputed, (int, float)):
        worst = abs(stored - recomputed) / max(abs(stored), 1e-12)
    elif isinstance(stored, list) and isinstance(recomputed, list) and len(stored) == len(recomputed):
        for a, b in zip(stored, recomputed):
            worst = max(worst, compare(a, b, path))
    return worst


def unweighted_residuals(model, cfg, reynolds) -> dict:
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    phy = engine.build_physics(cfg, reynolds, DEVICE)
    m = cfg.evaluation.residual_grid
    centres = (torch.arange(m, dtype=torch.float) + 0.5) / m * width - width / 2
    cx, cy = torch.meshgrid(centres, centres, indexing="ij")
    res = engine.residuals(model, phy, cx.reshape(-1), cy.reshape(-1))
    scale = {"continuity": width / lid, "momentum_x": width / lid**2, "momentum_y": width / lid**2}
    return {f"residual_rms_{k}": float(torch.sqrt(torch.mean(res[k].detach() ** 2)).item() * scale[k]) for k in engine.RESIDUALS}


def checkpoint_diagnostics(model, cfg, reynolds, reference, loss_batches) -> tuple[dict, dict]:
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    pred = g2.predict_grid(model, reference, 1, DEVICE)
    f = g2.field_metrics(pred["u"], pred["v"], reference, width, lid)
    x4, y4 = reference["x"][::4], reference["y"][::4]
    cheap = llf.fit_lid_layer(x4, y4, pred["u"][::4, ::4], width, lid, profiles=False)
    u_ll = llf.lid_layer_u(reference["x"], reference["y"], width, lid, cheap["delta_over_width"] * width, cheap["eps_over_width"] * width)
    distance = float(np.sqrt(np.sum((pred["u"] - u_ll) ** 2 + pred["v"] ** 2) / np.sum(pred["u"] ** 2 + pred["v"] ** 2)))
    loss = sampled_loss(model, cfg, reynolds, 4000, 2000, loss_batches, seed=3000)
    row = {
        "velocity_rel_l2": f["velocity_rel_l2"], "velocity_rel_l2_core": f["velocity_rel_l2_core"], "lid_layer_distance": distance,
        "delta_over_width": cheap["delta_over_width"], "eps_over_width": cheap["eps_over_width"],
        "psi_min_over_reference": f["psi_min_over_reference"], "vortex_x": f["vortex_centre"][0], "vortex_y": f["vortex_centre"][1],
        "v_share_of_velocity_norm": f["v_share_of_velocity_norm"], "loss": loss["loss"], **{k: loss[k] for k in engine.LOSS_TERMS},
        **unweighted_residuals(model, cfg, reynolds),
        "no_slip_rms_error_without_corners": f["no_slip_rms_error_without_corners"],
        "lid_u_rms_error_without_corners": f["lid_u_rms_error_without_corners"],
        "no_slip_rms_error_away_from_lid_corners_r0.02": f["no_slip_rms_error_away_from_lid_corners_r0.02"],
        "no_slip_rms_error_lid_corner_regions_r0.02": f["no_slip_rms_error_lid_corner_regions_r0.02"],
        "v_rms_over_lid": f["v_rms_over_lid"], "loss_standard_error": loss["loss_standard_error"],
    }
    extra = {"field": f, "cheap_fit": cheap, "loss": loss, "pred": pred}
    return row, extra


def full_fit(pred, reference, width, lid) -> dict:
    fit = llf.fit_lid_layer(reference["x"], reference["y"], pred["u"], width, lid)
    u_ll = llf.lid_layer_u(reference["x"], reference["y"], width, lid, fit["delta_over_width"] * width, fit["eps_over_width"] * width)
    distance = float(np.sqrt(np.sum((pred["u"] - u_ll) ** 2 + pred["v"] ** 2) / np.sum(pred["u"] ** 2 + pred["v"] ** 2)))
    keep = {k: fit[k] for k in ("delta_over_width", "eps_over_width", "relative_residual_u", "converged", "starts_reaching_best", "identifiability")}
    keep["delta_interval"] = fit["profiles"]["delta"]["interval_over_width"]
    keep["eps_interval"] = fit["profiles"]["eps"]["interval_over_width"]
    keep["distance"] = distance
    return keep


def principal_steps(steps: int, cfg=None) -> tuple[int, ...]:
    """0, 1000, 2500 and 5000 for the pilot: the start, a fifth, half and the end; R2: ``g2.continuation.principal_steps``."""
    if cfg is not None and cfg.g2.continuation.get("principal_steps", None):
        return tuple(int(s) for s in cfg.g2.continuation.principal_steps)
    return (0, steps // 5, steps // 2, steps)


def paired_loss(cfg, reynolds, models: dict, batches: int, seed: int = 3000) -> dict:
    """The PINN loss of several networks on the same ``batches`` draws, and paired differences to the first."""
    out = {k: sampled_loss(m, cfg, reynolds, 4000, 2000, batches, seed=seed, per_batch=True) for k, m in models.items()}
    keys = list(out)
    base = np.array(out[keys[0]]["batch_losses"])
    diffs = {}
    for k in keys[1:]:
        d = np.array(out[k]["batch_losses"]) - base
        diffs[f"{k}_minus_{keys[0]}"] = {"mean": float(d.mean()), "standard_error": float(d.std(ddof=1) / np.sqrt(len(d))),
                                         "relative_mean": float(d.mean() / base.mean()),
                                         "terms": {t: out[k][t] - out[keys[0]][t] for t in engine.LOSS_TERMS}}
    return {"estimates": {k: {kk: vv for kk, vv in v.items() if kk != "batch_losses"} for k, v in out.items()}, "paired": diffs,
            "batches": batches, "points_per_draw": {"interior": 4000, "boundary": 2000}, "seed": seed}


def classify_r2(traj: dict, problems: dict, paired: dict, rules, final: int = 5000) -> dict:
    """The interpretation rules of section 8.3 (G2-R2), as registered in ``g2.r2_rules``."""
    def at(s, step, key):
        return next(r[key] for r in traj[s] if r["step"] == step)

    r = rules
    eb, pb = at("reference", final, "velocity_rel_l2"), at("reference", final, "psi_min_over_reference")
    ea, pa = at("random", final, "velocity_rel_l2"), at("random", final, "psi_min_over_reference")
    d0, d1 = at("reference", 0, "lid_layer_distance"), at("reference", final, "lid_layer_distance")
    diff = paired["mean"]
    se = paired["standard_error"]
    b_accurate = eb <= r.accurate_velocity_rel_l2 and pb >= r.accurate_psi_ratio
    a_accurate = ea <= r.accurate_velocity_rel_l2 and pa >= r.accurate_psi_ratio
    a_failed = ea >= r.failed_velocity_rel_l2
    sustained = all(at("reference", int(s), "velocity_rel_l2") >= r.deteriorated_velocity_rel_l2 for s in r.sustained_steps)
    lid_approach = d1 <= r.lid_distance_fraction * d0 and d1 < eb
    loss_decrease = diff < 0 and abs(diff) > r.loss_decrease_standard_errors * se
    peak = max(traj["reference"], key=lambda row: row["velocity_rel_l2"])
    margin = r.device_variation
    near = {"E_B vs 0.15": abs(eb - r.accurate_velocity_rel_l2) < margin, "E_B vs 0.30": abs(eb - r.deteriorated_velocity_rel_l2) < margin,
            "E_A vs 0.6": abs(ea - r.failed_velocity_rel_l2) < margin, "E_A vs 0.15": abs(ea - r.accurate_velocity_rel_l2) < margin}
    facts = {"E_B_final": eb, "Psi_B_final": pb, "E_A_final": ea, "Psi_A_final": pa, "D_B_initial": d0, "D_B_final": d1,
             "loss_B_final_minus_initial": diff, "loss_B_difference_standard_error": se, "B_accurate": b_accurate, "A_accurate": a_accurate,
             "A_failed": a_failed, "B_sustained_deterioration": sustained, "B_approaches_lid_layer": lid_approach,
             "B_loss_decreased": loss_decrease, "B_peak_error": peak["velocity_rel_l2"], "B_peak_error_step": peak["step"],
             "B_transient_deterioration": peak["velocity_rel_l2"] >= r.deteriorated_velocity_rel_l2 and not sustained,
             "within_device_variation_of_a_threshold": {k: v for k, v in near.items() if v}}
    reasons = [k for k, v in problems.items() if v]
    if reasons:
        reading = "E: inconclusive (" + ", ".join(reasons) + ")"
    elif b_accurate and a_failed:
        reading = "A: B remains accurate while A fails (supports an optimisation or initialisation explanation under these conditions)"
    elif sustained and lid_approach and loss_decrease:
        reading = "B: B deteriorates towards a lid layer while the loss decreases (supports that the objective can favour inaccurate states)"
    elif sustained:
        reading = "C: B deteriorates without approaching a lid layer (investigate the loss terms and the pressure)"
    elif b_accurate and a_accurate:
        reading = "D: both networks are accurate"
    else:
        reading = "E: inconclusive (ambiguous trajectories)"
    decisive = {"A": ("E_B vs 0.15", "E_A vs 0.6"), "B": ("E_B vs 0.30",), "C": ("E_B vs 0.30",), "D": ("E_B vs 0.15", "E_A vs 0.15")}
    letter = reading[0]
    if letter in decisive and any(near[k] for k in decisive[letter]):
        reading = f"E: inconclusive (outcome {letter} depends on an error within {margin} of its threshold)"
    return {"reading": reading, **facts}


def classify(traj: dict, rules_seen: dict, final: int = 5000) -> dict:
    """The interpretation rules of section 2.4, applied as registered (``final`` is the last step)."""
    def at(s, step, key):
        return next(r[key] for r in traj[s] if r["step"] == step)

    out = {}
    if "reference" in traj:
        e, psi = at("reference", final, "velocity_rel_l2"), at("reference", final, "psi_min_over_reference")
        d0, d1 = at("reference", 0, "lid_layer_distance"), at("reference", final, "lid_layer_distance")
        l0, l1 = at("reference", 0, "loss"), at("reference", final, "loss")
        a = e <= 0.15 and psi >= 0.8
        b = e >= 0.30 and d1 <= d0 / 2 and d1 < e and l1 < l0
        out["reference"] = {"outcome": "A: stays accurate" if a else "B: moves to a lid layer" if b else "intermediate",
                            "E_final": e, "Psi_final": psi, "D_initial": d0, "D_final": d1, "loss_initial": l0, "loss_final": l1}
    if "lid_layer" in traj:
        e, psi = at("lid_layer", final, "velocity_rel_l2"), at("lid_layer", final, "psi_min_over_reference")
        d1 = at("lid_layer", final, "lid_layer_distance")
        c = e <= 0.30 and psi >= 0.5
        d = d1 <= 0.15 and e >= 0.6
        out["lid_layer"] = {"outcome": "C: escapes" if c else "D: persists" if d else "intermediate",
                            "E_final": e, "Psi_final": psi, "D_initial": at("lid_layer", 0, "lid_layer_distance"), "D_final": d1}
    if "random" in traj:
        out["random"] = {"E_final": at("random", final, "velocity_rel_l2"), "Psi_final": at("random", final, "psi_min_over_reference"),
                         "D_final": at("random", final, "lid_layer_distance")}
    reasons = [k for k, v in rules_seen.items() if v]
    ref = out.get("reference", {}).get("outcome", "")
    lid = out.get("lid_layer", {}).get("outcome", "")
    if reasons:
        reading = "E: inconclusive (" + ", ".join(reasons) + ")"
    elif ref.startswith("A") and out.get("random", {}).get("E_final", 0) >= 0.6:
        reading = "supports an optimisation or initialisation explanation (outcome A with a failed random start)"
    elif ref.startswith("B"):
        reading = "supports the loss-degeneracy hypothesis (outcome B)"
    elif ref == "intermediate" and lid == "intermediate":
        reading = "E: inconclusive (both B and C intermediate)"
    else:
        reading = "partial: see the outcome of each strategy"
    out["reading"] = reading
    return out


def r2_checks(cfg, reynolds, base: Path, trajectories: dict, problems: dict) -> dict:
    """G2-R2: matched collocation points of A and B, the paired PINN loss of B, and the classification."""
    out = {}
    hashes = {s: json.loads((base / s / "continuation" / "collocation_hashes.json").read_text()) for s in ("reference", "random")
              if (base / s / "continuation" / "collocation_hashes.json").exists()}
    if len(hashes) == 2:
        a, b = hashes["random"]["running_digest_at_step"], hashes["reference"]["running_digest_at_step"]
        out["collocation"] = {"steps_compared": sorted(int(k) for k in a), "identical_at_every_checkpoint": a == b,
                              "final_digest": b.get(str(cfg.training.steps)), "seeds": [hashes[s]["collocation_seed"] for s in hashes]}
        problems["collocation points differ"] = not out["collocation"]["identical_at_every_checkpoint"]
        previous = g2.replications(cfg)
        if previous:
            # G2-R3 and R4: the shared stream must be new, not the stream of a replicated run
            fresh = all(int(hashes["reference"]["collocation_seed"]) != int(r.collocation_seed) and
                        b.get(str(cfg.training.steps)) != str(r.final_collocation_digest) for r in previous)
            out["collocation"]["differs_from_replicated_run"] = fresh
            problems["collocation stream repeats the replicated run"] = not fresh
        if cfg.g2.get("reuse_init", None) is None and any("b_init_sha256" in r for r in previous):
            # G2-R4: B must be a new fit, not the reused B of a replicated run
            init_sha = json.loads((base / "reference" / "continuation" / "continuation.json").read_text())["init_sha256"]
            new_b = all(init_sha != str(r.b_init_sha256) for r in previous if "b_init_sha256" in r)
            out["b_initialisation"] = {"init_sha256": init_sha, "differs_from_replicated_runs": new_b}
            problems["B repeats the initialisation of a replicated run"] = not new_b
    else:
        problems["collocation records missing"] = True
    if not all(s in trajectories for s in ("reference", "random")):
        out["classification"] = {"reading": "E: inconclusive (" + ", ".join(k for k, v in problems.items() if v) + ")"}
        return out
    final = int(cfg.training.steps)
    models = {}
    for step in (0, final):
        models[f"B_step{step}"], _ = g2.load_model_state(cfg, base / "reference" / "continuation" / "checkpoints" / f"step{step:06d}.pt", DEVICE)
    models["A_step0"], _ = g2.load_model_state(cfg, base / "random" / "continuation" / "checkpoints" / "step000000.pt", DEVICE)
    models[f"A_step{final}"], _ = g2.load_model_state(cfg, base / "random" / "continuation" / "checkpoints" / f"step{final:06d}.pt", DEVICE)
    rules = cfg.g2.r2_rules
    out["paired_loss"] = paired_loss(cfg, reynolds, models, int(rules.loss_batches))
    out["classification"] = classify_r2(trajectories, problems, out["paired_loss"]["paired"][f"B_step{final}_minus_B_step0"], rules, final)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="g2_pilot", choices=("g2_pilot", "g2_r1", "g2_r2", "g2_r3", "g2_r4"))
    parser.add_argument("--sums", default=None, help="checksum file of the archives (default: g2-SHA256SUMS.txt, or g2r1-SHA256SUMS.txt for g2_r1)")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--archives", type=Path, default=None, help="directory with g2-SHA256SUMS.txt and the g2-*.zip of the session")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--loss-batches", type=int, default=25)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "g2" / "pilot")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tick_all = time.perf_counter()
    cfg = load_config(args.config, ["device=cpu", *args.overrides])
    (reynolds,), (seed,) = cfg.study.reynolds, cfg.study.seeds
    reynolds, seed = int(reynolds), int(seed)
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    nu = viscosity(reynolds, lid, width)
    reference = engine.load_reference(cfg, reynolds, args.root)
    base = args.root / cfg.output_dir / engine.run_name(reynolds, seed)
    report = {"metadata": collect_metadata(DEVICE), "verification": {}, "gates": {}, "strategies": {}}
    problems = {"gate failed": False, "run incomplete": False, "non-finite values": False}

    if args.archives is not None:
        sums_name = args.sums or {"g2_r1": "g2r1-SHA256SUMS.txt", "g2_r2": "g2r2-SHA256SUMS.txt", "g2_r3": "g2r3-SHA256SUMS.txt", "g2_r4": "g2r4-SHA256SUMS.txt"}.get(args.config, "g2-SHA256SUMS.txt")
        sums = (args.archives / sums_name).read_text().splitlines()
        report["verification"]["archives"] = {line.split("  ")[1]: run_g2.sha256(args.archives / line.split("  ")[1]) == line.split("  ")[0]
                                              for line in sums}
    fields = {"x": reference["x"][::4], "y": reference["y"][::4], "y_full": reference["y"], "x_full": reference["x"],
              "reference_u_centre": reference["u"][len(reference["x"]) // 2, :], "reference_v_centre": reference["v"][:, len(reference["y"]) // 2],
              "reference_u": reference["u"][::4, ::4], "reference_v": reference["v"][::4, ::4]}
    trajectories = {}
    for strategy in g2.STRATEGIES:
        init, cont = base / strategy / "init", base / strategy / "continuation"
        if not init.exists():
            continue
        ver = {"init_manifest": run_g2.verified(init), "continuation_manifest": run_g2.verified(cont) if cont.exists() else None}
        stored_gates = json.loads((init / "gates.json").read_text())
        target = run_g2.target_for(strategy, cfg, reynolds, reference)
        model, _ = g2.load_model_state(cfg, init / "init.pt", DEVICE)
        passed, recomputed = g2.gate_report(model, strategy, cfg, reynolds, reference, target, DEVICE, full=True)
        report["gates"][strategy] = {
            "passed_gpu": stored_gates["passed"], "passed_cpu": passed, "checks_cpu": recomputed["checks"],
            "worst_relative_difference_gpu_cpu": compare({k: stored_gates[k] for k in ("field", "derivatives", "target_rel_l2") if k in stored_gates},
                                                         {k: recomputed[k] for k in ("field", "derivatives", "target_rel_l2") if k in recomputed}),
            "cpu": {k: v for k, v in recomputed.items() if k != "checks"},
        }
        if strategy in ("reference", "lid_layer"):
            report["gates"][strategy]["pretrain"] = json.loads((init / "pretrain.json").read_text())
            problems["gate failed"] |= not (passed and stored_gates["passed"])
        print(f"[gates] {strategy}: GPU {stored_gates['passed']} CPU {passed}", flush=True)
        if not cont.exists():
            problems["run incomplete"] = True
            report["verification"][strategy] = ver
            continue
        info = json.loads((cont / "continuation.json").read_text())
        with open(cont / "history.csv") as f:
            history = list(csv.DictReader(f))
        steps = sorted(int(p.stem[4:]) for p in (cont / "checkpoints").glob("step*.pt"))
        first, _ = g2.load_model_state(cfg, cont / "checkpoints" / "step000000.pt", DEVICE)
        same_start = all(torch.equal(a, b) for a, b in zip(first.state_dict().values(), model.state_dict().values()))
        ver.update({"last_history_step": int(history[-1]["step"]), "checkpoint_steps": steps, "steps_expected": int(cfg.training.steps),
                    "starts_from_init": same_start, "init_sha256_matches": info["init_sha256"] == run_g2.sha256(init / "init.pt"),
                    "finite": all(math.isfinite(float(r["loss"])) for r in history)})
        problems["run incomplete"] |= ver["last_history_step"] != cfg.training.steps or steps[-1] != cfg.training.steps or not same_start
        problems["non-finite values"] |= not ver["finite"]
        report["verification"][strategy] = ver
        rows, principal = [], {}
        for step in steps:
            m, _ = g2.load_model_state(cfg, cont / "checkpoints" / f"step{step:06d}.pt", DEVICE)
            row, extra = checkpoint_diagnostics(m, cfg, reynolds, reference, args.loss_batches)
            rows.append({"strategy": strategy, "step": step, **row})
            if step in principal_steps(int(cfg.training.steps), cfg):
                principal[step] = {"full_fit": full_fit(extra["pred"], reference, width, lid),
                                   "derivatives_vs_reference": g2.derivative_metrics(m, g2.reference_target(reference, nu), nu, width, lid, DEVICE,
                                                                                     int(cfg.g2.gates.derivative_stride), float(cfg.g2.gates.wall_margin))}
            if step in (0, cfg.training.steps):
                tag = "initial" if step == 0 else "final"
                fields[f"{strategy}_{tag}_u"] = extra["pred"]["u"][::4, ::4].astype(np.float32)
                fields[f"{strategy}_{tag}_v"] = extra["pred"]["v"][::4, ::4].astype(np.float32)
                fields[f"{strategy}_{tag}_u_centre"] = extra["pred"]["u"][len(reference["x"]) // 2, :]
                fields[f"{strategy}_{tag}_v_centre"] = extra["pred"]["v"][:, len(reference["y"]) // 2]
            print(f"[{strategy}] step {step}: E {row['velocity_rel_l2']:.3f} D {row['lid_layer_distance']:.3f} psi {row['psi_min_over_reference']:.3f} "
                  f"loss {row['loss']:.3e}", flush=True)
        trajectories[strategy] = rows
        cheap_check = {}
        for step, p in principal.items():
            row = next(r for r in rows if r["step"] == step)
            cheap_check[step] = {"delta_relative_difference": abs(row["delta_over_width"] / p["full_fit"]["delta_over_width"] - 1),
                                 "distance_difference": abs(row["lid_layer_distance"] - p["full_fit"]["distance"])}
        cheap_ok = all(c["delta_relative_difference"] <= CHEAP_DELTA_TOLERANCE and c["distance_difference"] <= CHEAP_DISTANCE_TOLERANCE
                       for c in cheap_check.values())
        report["strategies"][strategy] = {"continuation": info, "principal": principal, "cheap_fit_check": cheap_check, "cheap_fit_accepted": cheap_ok,
                                          "minibatch_history": {k: [float(r[k]) if r[k] not in ("", "None") else None for r in history]
                                                                for k in ("step", "loss", *engine.LOSS_TERMS, "grad_norm", "velocity_rel_l2")}}
    if args.config in ("g2_r2", "g2_r3", "g2_r4"):   # R3 and R4 apply the R2 rules unchanged
        report["r2"] = r2_checks(cfg, reynolds, base, trajectories, problems)
        report["classification"] = report["r2"]["classification"]
    else:
        report["classification"] = classify(trajectories, problems, int(cfg.training.steps)) if all(s in trajectories for s in g2.STRATEGIES) else {
            "reading": "E: inconclusive (" + ", ".join(k for k, v in problems.items() if v) + ")"}
    report["problems"] = problems
    report["seconds"] = time.perf_counter() - tick_all
    args.out.mkdir(parents=True, exist_ok=True)
    g2.write_record(args.out / f"{args.config}.json", report)
    with open(args.out / "trajectories.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRAJECTORY_COLUMNS)
        writer.writeheader()
        for rows in trajectories.values():
            writer.writerows(rows)
    np.savez_compressed(args.out / "fields.npz", **fields)
    print(json.dumps(report["classification"], indent=1, default=str))
    print(f"{args.out} ({report['seconds'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
