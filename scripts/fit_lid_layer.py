"""Gap G7: fit the analytic lid-layer family of audit F1 to every trained network, on CPU.

For each checkpoint of the reduced study (``local``), the upstream-budget study (``full``)
and, as a supplement, the example at its own settings (``official``), this script

1. evaluates the network on the 513-node reference grid (``engine.evaluate_run``) and checks
   the recomputed metrics against the stored ``eval_metrics.json``;
2. fits ``delta`` and ``eps`` of ``diagnostics.LidLayer`` to the network's ``u`` by bounded
   nonlinear least squares from 24 starting points (``pinn_cavity.lid_layer_fit``), with
   profiles of the residual for identifiability;
3. repeats the fit on coarser grids (every 2nd and 4th node) and without the nodes near the
   lid corners;
4. reports the discrepancy of the fitted field from the network (``u``, ``v`` and the vector),
   the network's error against the reference, its recirculation, and the loss of the example
   for the network and for the fitted lid-layer field on the same collocation points.

Controls: synthetic lid-layer fields with known parameters (with and without noise), the
reference solution of each Reynolds number, and a constant field. A network whose velocity
is constant over the cavity (the collapse of audit F2) is fitted but reported separately.

No network is trained. Outputs: ``results/audit/lid_layer_fits.json``, ``.csv`` and
``lid_layer_fields.npz`` (the fields used by ``scripts/plot_lid_layer.py``).
"""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from _bootstrap import ROOT

from pinn_cavity import engine
from pinn_cavity import lid_layer_fit as llf
from pinn_cavity.config import load_config
from pinn_cavity.diagnostics import LidLayer, primary_vortex, sampled_loss, streamfunction
from pinn_cavity.provenance import collect_metadata, write_json

DEVICE = torch.device("cpu")
STUDIES = ("local", "full", "official")
BUDGET = {
    "local": "reduced: 5000 steps, 1000 / 500 points",
    "full": "upstream: 10 000 steps, 4000 / 2000 points",
    "official": "upstream: 10 000 steps, 4000 / 2000 points",
}
SYNTHETIC = [(0.005, 0.002), (0.015, 0.005), (0.03, 0.02), (0.06, 0.01), (0.1, 0.05), (0.3, 0.1)]
SYNTHETIC_NOISE = 0.01  # standard deviation of additive Gaussian noise, in units of U
STRIDES = (2, 4)
CORNER_RADII = (0.02, 0.05, 0.1)
CHECKED_METRICS = ("velocity_rel_l2", "u_rel_l2", "v_rel_l2", "velocity_rel_l2_core", "centreline_u_min")
FIELD_STRIDE = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compact(fit: dict) -> dict:
    """The fit without its profiles and minima, for the sensitivity tables."""
    keys = ("delta_over_width", "eps_over_width", "relative_residual_u", "nodes", "converged", "at_bound")
    return {k: fit[k] for k in keys}


def sensitivity(x, y, u, width, lid) -> dict:
    out = {}
    for stride in STRIDES:
        out[f"stride{stride}"] = compact(llf.fit_lid_layer(x[::stride], y[::stride], u[::stride, ::stride], width, lid, profiles=False))
    for radius in CORNER_RADII:
        mask = llf.lid_corner_mask(x, y, width, radius)
        out[f"without_lid_corners_r{radius:g}"] = compact(llf.fit_lid_layer(x, y, u, width, lid, mask=mask, profiles=False))
    return out


def comparison(u, v, fit, reference, width, lid) -> dict:
    """Discrepancy between the field and its fitted lid layer, on the whole grid and the core."""
    x, y = reference["x"], reference["y"]
    u_ll = llf.lid_layer_u(x, y, width, lid, fit["delta_over_width"] * width, fit["eps_over_width"] * width)
    s = (x - x[0]) / width
    core = np.ix_((s >= 0.1) & (s <= 0.9), (s >= 0.1) & (s <= 0.9))
    speed2 = u**2 + v**2

    def vector(sel):
        return float(np.sqrt(np.sum(((u - u_ll)[sel]) ** 2 + v[sel] ** 2) / np.sum(speed2[sel])))

    return {
        "u_fit_rel_l2": float(np.sqrt(np.sum((u - u_ll) ** 2) / np.sum(u**2))),
        "u_fit_rms_over_lid": float(np.sqrt(np.mean((u - u_ll) ** 2)) / lid),
        "v_rms_over_lid": float(np.sqrt(np.mean(v**2)) / lid),
        "v_share_of_velocity_norm": float(np.sqrt(np.sum(v**2) / np.sum(speed2))),
        "vector_discrepancy_rel_l2": vector(np.s_[:, :]),
        "vector_discrepancy_rel_l2_core": vector(core),
        "max_abs_u_difference_over_lid": float(np.abs(u - u_ll).max() / lid),
    }


def recirculation(u, reference) -> dict:
    x, y = reference["x"], reference["y"]
    psi = streamfunction(u, y)
    vortex, vortex_ref = primary_vortex(psi, x, y), primary_vortex(reference["psi"], x, y)
    return {"psi_min_over_reference": vortex["psi_min"] / vortex_ref["psi_min"], "psi_min": vortex["psi_min"],
            "psi_min_reference": vortex_ref["psi_min"]}


def control_fits(references: dict, width: float, lid: float, constant_value: float) -> dict:
    x = next(iter(references.values()))["x"]
    y = next(iter(references.values()))["y"]
    synthetic = []
    rng = np.random.default_rng(20261128)
    for delta, eps in SYNTHETIC:
        clean = llf.lid_layer_u(x, y, width, lid, delta * width, eps * width)
        for noise in (0.0, SYNTHETIC_NOISE):
            target = clean + noise * lid * rng.standard_normal(clean.shape) if noise else clean
            fit = llf.fit_lid_layer(x, y, target, width, lid, profiles=bool(noise))
            entry = {"true_delta_over_width": delta, "true_eps_over_width": eps, "noise_over_lid": noise, **compact(fit),
                     "delta_relative_error": abs(fit["delta_over_width"] / delta - 1), "eps_relative_error": abs(fit["eps_over_width"] / eps - 1)}
            if noise:
                entry["identifiability"] = fit["identifiability"]
                entry["profile_intervals"] = {k: fit["profiles"][k]["interval_over_width"] for k in ("delta", "eps")}
            synthetic.append(entry)
            print(f"[synthetic] delta {delta} eps {eps} noise {noise}: recovered {fit['delta_over_width']:.6g}, {fit['eps_over_width']:.6g}", flush=True)
    out = {"synthetic": synthetic, "reference_solution": {}, "constant_field": {}}
    for reynolds, reference in references.items():
        u, v = reference["u"], reference["v"]
        fit = llf.fit_lid_layer(x, y, u, width, lid)
        out["reference_solution"][str(reynolds)] = {
            "fit": fit, "comparison": comparison(u, v, fit, reference, width, lid), "sensitivity": sensitivity(x, y, u, width, lid)}
        print(f"[control] reference Re {reynolds}: delta {fit['delta_over_width']:.4g}, eps {fit['eps_over_width']:.4g}, "
              f"vector discrepancy {out['reference_solution'][str(reynolds)]['comparison']['vector_discrepancy_rel_l2']:.3f}", flush=True)
    u = np.full((len(x), len(y)), constant_value)
    fit = llf.fit_lid_layer(x, y, u, width, lid)
    out["constant_field"] = {"u_over_lid": constant_value, "fit": fit,
                             "comparison": comparison(u, np.zeros_like(u), fit, next(iter(references.values())), width, lid)}
    print(f"[control] constant u = {constant_value:.4f}: {fit['identifiability']}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs", help="directory with runs/<study>/<run>/checkpoints")
    parser.add_argument("--studies", nargs="+", default=list(STUDIES))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--loss-batches", type=int, default=25)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "audit" / "lid_layer_fits.json")
    parser.add_argument("--csv-only", action="store_true", help="rewrite the CSV summary from an existing JSON record and stop")
    args = parser.parse_args()
    if args.csv_only:
        write_csv(json.loads(args.out.read_text()), args.out.with_suffix(".csv"))
        return
    torch.set_num_threads(args.threads)
    tick_all = time.perf_counter()
    overrides = ["device=cpu", "evaluation.timing_warmup=0", "evaluation.timing_repeats=1"]
    base = load_config("full", overrides)
    width, lid = float(base.problem.width), float(base.problem.lid_velocity)
    references = {int(r): engine.load_reference(base, int(r), ROOT) for r in base.study.reynolds}
    report = {
        "metadata": collect_metadata(DEVICE),
        "settings": {
            "objective": "relative L2 of u_LL - u over the nodes, equal weights; v_LL = 0",
            "parameters": "theta = ln(delta / L), ln(eps / L)",
            "bounds_over_width": {"delta": llf.DELTA_BOUNDS, "eps": llf.EPS_BOUNDS},
            "starts_log10_over_width": {"delta": llf.START_LOG10_DELTA, "eps": llf.START_LOG10_EPS},
            "least_squares": {"method": "trf", **llf.TOLERANCES},
            "same_minimum_log10": llf.SAME_MINIMUM_LOG10,
            "profile_tolerance": llf.PROFILE_TOLERANCE,
            "profile_points": llf.PROFILE_POINTS,
            "strides": STRIDES,
            "lid_corner_radii_over_width": CORNER_RADII,
            "loss": f"loss of the example, mean of {args.loss_batches} draws of 4000 interior and 2000 boundary points; "
                    "the network and its fitted lid layer use the same draws (seed 3000 + seed)",
        },
        "runs": {},
    }
    fields = {"x": references[10]["x"][::FIELD_STRIDE], "y": references[10]["y"][::FIELD_STRIDE], "y_full": references[10]["y"],
              "x_full": references[10]["x"]}
    for reynolds, reference in references.items():
        fields[f"re{reynolds:04d}_reference_u_centre"] = reference["u"][len(reference["x"]) // 2, :]
        fields[f"re{reynolds:04d}_reference_v_centre"] = reference["v"][:, len(reference["y"]) // 2]

    constant_value = None
    for study in args.studies:
        cfg = load_config(study, overrides)
        meta = json.loads((ROOT / "results" / study / "study_metadata.json").read_text())
        device = meta["device"] + (f" ({meta['gpu_name']})" if meta.get("gpu_name") else "")
        for reynolds, seed in engine.study_runs(cfg):
            tick = time.perf_counter()
            name = engine.run_name(reynolds, seed)
            run_dir = args.runs_root / study / name
            reference = references[reynolds]
            metrics, pred = engine.evaluate_run(cfg, reynolds, run_dir, DEVICE, reference, write=False)
            stored = json.loads((ROOT / "results" / study / name / "eval_metrics.json").read_text())
            check = max(abs(metrics[k] - stored[k]) / max(abs(stored[k]), 1e-30) for k in CHECKED_METRICS)
            u, v = pred["u"], pred["v"]
            constant = llf.is_constant_field(u, v, lid)
            if constant:
                constant_value = float(u.mean())
            fit = llf.fit_lid_layer(reference["x"], reference["y"], u, width, lid)
            model = engine.build_model(cfg)
            engine.load_checkpoint(run_dir / "checkpoints", models=model, device=DEVICE)
            model.eval()
            layer = LidLayer(width, lid, fit["delta_over_width"] * width, fit["eps_over_width"] * width)
            loss_net = sampled_loss(model, cfg, reynolds, 4000, 2000, args.loss_batches, seed=3000 + seed)
            loss_ll = sampled_loss(layer, cfg, reynolds, 4000, 2000, args.loss_batches, seed=3000 + seed)
            comp = comparison(u, v, fit, reference, width, lid)
            loss = {"network": loss_net, "fitted_lid_layer": loss_ll, "network_over_fitted_lid_layer": loss_net["loss"] / loss_ll["loss"]}
            if fit["identifiability"]["eps"] != "identified" and not constant:
                # eps is not resolved, and the loss of a lid layer grows as eps shrinks: score also the smoothest
                # member within the 1% interval of eps, with delta re-fitted for that eps
                smooth = llf.refit_delta(reference["x"], reference["y"], u, width, lid, fit["profiles"]["eps"]["interval_over_width"][1])
                smooth_layer = LidLayer(width, lid, smooth["delta_over_width"] * width, smooth["eps_over_width"] * width)
                smooth["loss"] = sampled_loss(smooth_layer, cfg, reynolds, 4000, 2000, args.loss_batches, seed=3000 + seed)
                smooth["network_over_lid_layer"] = loss_net["loss"] / smooth["loss"]["loss"]
                loss["smoothest_member_within_eps_interval"] = smooth
            interpretable = (not constant) and fit["converged"] and all(
                label in ("identified", "below_grid_spacing") for label in fit["identifiability"].values())
            entry = {
                "study": study, "reynolds": reynolds, "seed": seed, "device": device, "budget": BUDGET[study],
                "checkpoint_sha256": {p.name: sha256(p) for p in sorted((run_dir / "checkpoints").glob("*")) if p.is_file()},
                "stored_metrics_worst_relative_difference": check,
                "constant_field": constant,
                "u_mean_over_lid": float(u.mean() / lid),
                "evaluation": {k: metrics[k] for k in ("velocity_rel_l2", "u_rel_l2", "v_rel_l2", "velocity_rel_l2_core",
                                                         "centreline_u_min", "centreline_u_min_reference")},
                "recirculation": recirculation(u, reference),
                "fit": fit,
                "fit_interpretable": interpretable,
                "comparison": comp,
                "closer_to_lid_layer_than_to_reference": bool(comp["vector_discrepancy_rel_l2"] < metrics["velocity_rel_l2"]),
                "sensitivity": sensitivity(reference["x"], reference["y"], u, width, lid),
                "loss": loss,
                "seconds": None,
            }
            entry["seconds"] = time.perf_counter() - tick
            report["runs"][f"{study}/{name}"] = entry
            key = f"{study}_{name}"
            fields[f"{key}_u_centre"] = u[len(reference["x"]) // 2, :]
            fields[f"{key}_v_centre"] = v[:, len(reference["y"]) // 2]
            if seed == 0:
                fields[f"{key}_u"] = u[::FIELD_STRIDE, ::FIELD_STRIDE].astype(np.float32)
                fields[f"{key}_v"] = v[::FIELD_STRIDE, ::FIELD_STRIDE].astype(np.float32)
            print(f"[run] {study}/{name}: delta {fit['delta_over_width']:.4g} eps {fit['eps_over_width']:.4g} "
                  f"{fit['identifiability']} vector discrepancy {comp['vector_discrepancy_rel_l2']:.3f} "
                  f"error {metrics['velocity_rel_l2']:.3f} loss ratio {entry['loss']['network_over_fitted_lid_layer']:.3g} "
                  f"constant {constant} check {check:.1e} ({entry['seconds']:.0f} s)", flush=True)

    report["controls"] = control_fits(references, width, lid, constant_value if constant_value is not None else 1 / 3)
    report["seconds_total"] = time.perf_counter() - tick_all
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    np.savez_compressed(args.out.with_name("lid_layer_fields.npz"), **fields)
    write_csv(report, args.out.with_suffix(".csv"))
    print(args.out, f"{report['seconds_total'] / 60:.1f} min")


CSV_COLUMNS = [
    "run", "study", "reynolds", "seed", "device", "constant_field", "fit_interpretable", "delta_over_width", "eps_over_width",
    "delta_identifiability", "eps_identifiability", "delta_interval_low", "delta_interval_high", "eps_interval_low", "eps_interval_high",
    "converged", "starts_reaching_best", "distinct_minima", "u_fit_rel_l2", "u_fit_rms_over_lid", "v_rms_over_lid",
    "v_share_of_velocity_norm", "vector_discrepancy_rel_l2", "vector_discrepancy_rel_l2_core", "velocity_rel_l2", "velocity_rel_l2_core",
    "closer_to_lid_layer_than_to_reference", "psi_min_over_reference", "loss_network", "loss_fitted_lid_layer",
    "loss_network_over_fitted_lid_layer", "loss_network_over_smoothest_lid_layer_within_eps_interval", "delta_stride4", "delta_without_lid_corners_r0.05", "stored_metrics_worst_relative_difference",
]


def csv_row(name: str, r: dict) -> dict:
    fit, comp = r["fit"], r["comparison"]
    return {
        "run": name, "study": r["study"], "reynolds": r["reynolds"], "seed": r["seed"], "device": r["device"],
        "constant_field": r["constant_field"], "fit_interpretable": r["fit_interpretable"],
        "delta_over_width": fit["delta_over_width"], "eps_over_width": fit["eps_over_width"],
        "delta_identifiability": fit["identifiability"]["delta"], "eps_identifiability": fit["identifiability"]["eps"],
        "delta_interval_low": fit["profiles"]["delta"]["interval_over_width"][0], "delta_interval_high": fit["profiles"]["delta"]["interval_over_width"][1],
        "eps_interval_low": fit["profiles"]["eps"]["interval_over_width"][0], "eps_interval_high": fit["profiles"]["eps"]["interval_over_width"][1],
        "converged": fit["converged"], "starts_reaching_best": fit["starts_reaching_best"], "distinct_minima": len(fit["distinct_minima"]),
        "u_fit_rel_l2": comp["u_fit_rel_l2"], "u_fit_rms_over_lid": comp["u_fit_rms_over_lid"], "v_rms_over_lid": comp["v_rms_over_lid"],
        "v_share_of_velocity_norm": comp["v_share_of_velocity_norm"], "vector_discrepancy_rel_l2": comp["vector_discrepancy_rel_l2"],
        "vector_discrepancy_rel_l2_core": comp["vector_discrepancy_rel_l2_core"], "velocity_rel_l2": r["evaluation"]["velocity_rel_l2"],
        "velocity_rel_l2_core": r["evaluation"]["velocity_rel_l2_core"],
        "closer_to_lid_layer_than_to_reference": r["closer_to_lid_layer_than_to_reference"],
        "psi_min_over_reference": r["recirculation"]["psi_min_over_reference"],
        "loss_network": r["loss"]["network"]["loss"], "loss_fitted_lid_layer": r["loss"]["fitted_lid_layer"]["loss"],
        "loss_network_over_fitted_lid_layer": r["loss"]["network_over_fitted_lid_layer"],
        "loss_network_over_smoothest_lid_layer_within_eps_interval": (
            r["loss"]["smoothest_member_within_eps_interval"]["network_over_lid_layer"]
            if "smoothest_member_within_eps_interval" in r["loss"] else ""
        ),
        "delta_stride4": r["sensitivity"]["stride4"]["delta_over_width"],
        "delta_without_lid_corners_r0.05": r["sensitivity"]["without_lid_corners_r0.05"]["delta_over_width"],
        "stored_metrics_worst_relative_difference": r["stored_metrics_worst_relative_difference"],
    }


def write_csv(report: dict, path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for name, r in report["runs"].items():
            writer.writerow(csv_row(name, r))


if __name__ == "__main__":
    main()
