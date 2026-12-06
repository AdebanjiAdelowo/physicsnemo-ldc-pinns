"""Gap G5: reference pressure of the cavity and its comparison with the trained networks, on CPU.

1. Manufactured solution: Kovasznay flow (exact steady Navier-Stokes, known pressure) at Re = 10 and 40
   on 33 to 513 nodes, through the same source and Neumann code as the cavity; observed order.
2. The vorticity rebuilt from the stored stream function reproduces the reference solver's vorticity.
3. For Re = 10, 100 and 400 on 129, 257 and 513 nodes: the pressure by the Poisson solve with Neumann
   data from the momentum equation, with four lid-corner treatments (Neumann data dropped within
   0, 0.01, 0.02 and 0.05 L of a lid corner), and by the independent least-squares projection; the
   sensitivity of p to the corner treatment, the grid convergence (129 and 257 against 513, observed
   order) and how close grad p is to the momentum target. The 513-node references are the cached ones
   used by every study; the 129 and 257-node references are solved here and cached under data/.
4. For every trained checkpoint (reduced study, upstream-budget study, the example at its own settings),
   the network's p on the 513-node grid against the reference, with the gauge fixed on each comparison
   region and several lid-corner exclusions.

No network is trained. Outputs: results/audit/pressure_reference.json, results/audit/pressure_networks.json
and results/audit/pressure_fields.npz (every 4th node of the 513-node pressures, float32).
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from _bootstrap import ROOT

from pinn_cavity import engine
from pinn_cavity import pressure as pr
from pinn_cavity import reference as ref
from pinn_cavity.config import load_config
from pinn_cavity.provenance import collect_metadata, write_json

DEVICE = torch.device("cpu")
REYNOLDS = (10, 100, 400)
GRIDS = (129, 257, 513)
KOVASZNAY_RE = (10, 40)
KOVASZNAY_GRIDS = (33, 65, 129, 257, 513)
EXCLUSIONS = (0.01, 0.02, 0.05)               # target or Neumann data dropped within this distance of a lid corner (units of L)
REGION_RADII = (0.02, 0.05, 0.1)               # comparison regions: nodes at least this far from both lid corners
CORE = 0.1                                     # core region: [0.1, 0.9]^2
STUDIES = ("local", "full", "official")
FIELD_STRIDE = 4
BASE = "projection"                            # the reference pressure: weak form, Stokes corner pressure subtracted, full target


def regions(n: int) -> dict:
    out = {f"r{r:g}": pr.region_mask(n, r) for r in REGION_RADII}
    out["core"] = pr.region_mask(n, 0.0, core=CORE)
    return out


def dimensionless(reference: dict, width: float, lid: float) -> dict:
    return {"u": reference["u"] / lid, "v": reference["v"] / lid, "psi": reference["psi"] / (lid * width)}


def load_grid(reynolds: int, n: int, base, width: float, lid: float) -> dict:
    if n == int(base.reference.grid):
        r = engine.load_reference(base, reynolds, ROOT)
    else:
        r = ref.load_or_solve(float(reynolds), n, width, float(base.problem.height), lid, ROOT / base.data_dir)
    return dimensionless(r, width, lid) | {"file": str(r["file"])}


def thom_check() -> dict:
    out = {}
    for reynolds in REYNOLDS:
        sol = ref.solve_with_continuation(float(reynolds), 65)
        omega = pr.vorticity_from_streamfunction(sol["psi"], 1 / 64)
        out[str(reynolds)] = float(np.abs(omega - sol["omega"]).max() / np.abs(sol["omega"]).max())
    return out


def reference_study(base, width: float, lid: float) -> tuple[dict, dict]:
    report, p513 = {}, {}
    for reynolds in REYNOLDS:
        tick = time.perf_counter()
        per_grid, fields = {}, {}
        for n in GRIDS:
            d = load_grid(reynolds, n, base, width, lid)
            h = 1.0 / (n - 1)
            omega = pr.vorticity_from_streamfunction(d["psi"], h)
            src = pr.poisson_source(d["u"], d["v"], h)
            neu = pr.wall_neumann(d["u"], d["v"], omega, reynolds, h)
            variants = {
                "projection": pr.projection_pressure(d["u"], d["v"], omega, reynolds, h),
                **{f"projection_excl{e:g}": pr.projection_pressure(d["u"], d["v"], omega, reynolds, h, lid_corner_exclusion=e)
                   for e in EXCLUSIONS},
                "projection_unregularised": pr.projection_pressure(d["u"], d["v"], omega, reynolds, h, subtract_corners=False),
                "strong_unregularised": pr.solve_poisson_neumann(src, neu, h),
                **{f"strong_regularised_excl{e:g}": pr.regularised_pressure(src, neu, reynolds, h, e) for e in (0.0, *EXCLUSIONS)},
            }
            masks = regions(n)
            base_p = variants[BASE]["p"]
            entry = {
                "reference_file": d["file"],
                "strong_form_solvability_defect": {k: v["solvability_defect"] for k, v in variants.items() if "solvability_defect" in v},
                "projection_record": {k: variants[BASE]["record"][k] for k in ("solvable_share_of_norm", "incompatible_share_of_norm")},
                "difference_from_reference": {
                    name: {region: pr.compare(v["p"], base_p, m) for region, m in masks.items()}
                    for name, v in variants.items() if name != BASE
                },
                "momentum_consistency": {
                    name: {region: pr.momentum_consistency(v["p"], d["u"], d["v"], omega, reynolds, h, m) for region, m in masks.items()}
                    for name, v in variants.items()
                },
                "pressure_range_core": [float(pr.gauge(base_p, masks["core"])[masks["core"]].min()),
                                        float(pr.gauge(base_p, masks["core"])[masks["core"]].max())],
                "pressure_rms": {region: float(np.sqrt(np.mean(pr.gauge(base_p, m)[m] ** 2))) for region, m in masks.items()},
            }
            per_grid[str(n)] = entry
            fields[n] = {k: v["p"] for k, v in variants.items()}
        # grid convergence: coarse grids against 513 at the common nodes, per corner treatment
        convergence = {}
        for name in fields[513]:
            conv = {}
            for region in regions(129):
                diffs = {}
                for n in (129, 257):
                    stride = 512 // (n - 1)
                    m = regions(n)[region]
                    diffs[str(n)] = pr.compare(fields[n][name], fields[513][name][::stride, ::stride], m)["rel_l2"]
                m129 = regions(129)[region]
                d_129_257 = pr.compare(fields[129][name], fields[257][name][::2, ::2], m129)["rel_l2"]
                d_257_513 = pr.compare(fields[257][name][::2, ::2], fields[513][name][::4, ::4], m129)["rel_l2"]
                conv[region] = {
                    "rel_l2_against_513": diffs,
                    "observed_order_129_257_513": float(np.log2(d_129_257 / d_257_513)) if d_257_513 > 0 else None,
                }
            convergence[name] = conv
        report[str(reynolds)] = {"grids": per_grid, "grid_convergence": convergence, "seconds": time.perf_counter() - tick}
        p513[reynolds] = fields[513]
        c = convergence[BASE]["r0.1"]
        print(f"[reference] Re {reynolds}: 257 vs 513 (r >= 0.1) {c['rel_l2_against_513']['257']:.2e}, order {c['observed_order_129_257_513']:.2f}; "
              f"strong form vs reference (r >= 0.1) {per_grid['513']['difference_from_reference']['strong_unregularised']['r0.1']['rel_l2']:.2e} "
              f"({report[str(reynolds)]['seconds']:.0f} s)", flush=True)
    return report, p513


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def network_study(runs_root: Path, p513: dict, width: float, lid: float) -> tuple[dict, dict]:
    report, fields = {}, {}
    masks = regions(513)
    for study in STUDIES:
        cfg = load_config(study, ["device=cpu"])
        for reynolds, seed in engine.study_runs(cfg):
            name = engine.run_name(reynolds, seed)
            run_dir = runs_root / study / name
            reference = engine.load_reference(cfg, reynolds, ROOT)
            model = engine.build_model(cfg).to(DEVICE)
            step = engine.load_checkpoint(run_dir / "checkpoints", models=model, device=DEVICE)
            model.eval()
            pred = engine.predict(model, engine.grid_points(reference, 1, DEVICE))
            n = len(reference["x"])
            u, v, p = (pred[:, k].reshape(n, n) for k in range(3))
            p = p / lid**2   # dimensionless pressure (rho = 1)
            vel_err = engine.relative_l2(np.stack([u, v]), np.stack([reference["u"], reference["v"]]))
            stored = json.loads((ROOT / "results" / study / name / "eval_metrics.json").read_text())["velocity_rel_l2"]
            p_ref = p513[reynolds]
            entry = {
                "study": study, "reynolds": reynolds, "seed": seed, "checkpoint_step": int(step),
                "checkpoint_sha256": {q.name: sha256(q) for q in sorted((run_dir / "checkpoints").glob("*")) if q.is_file()},
                "velocity_rel_l2": vel_err,
                "velocity_rel_l2_stored_relative_difference": abs(vel_err - stored) / stored,
                "comparison": {region: pr.compare(p, p_ref[BASE], m) for region, m in masks.items()},
                "comparison_reference_variants_r0.1": {k: pr.compare(p, f, masks["r0.1"])["rel_l2"] for k, f in p_ref.items()},
            }
            report[f"{study}/{name}"] = entry
            if seed == 0:
                fields[f"{study}_{name}_p"] = p[::FIELD_STRIDE, ::FIELD_STRIDE].astype(np.float32)
            c = entry["comparison"]
            print(f"[network] {study}/{name}: velocity {vel_err:.3f}; pressure rel L2 r>=0.02 {c['r0.02']['rel_l2']:.3f}, "
                  f"r>=0.1 {c['r0.1']['rel_l2']:.3f}, core {c['core']['rel_l2']:.3f}, rms ratio core {c['core']['rms_ratio']:.3f}, "
                  f"corr core {c['core']['correlation']:.3f}", flush=True)
    return report, fields


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "audit")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-networks", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tick = time.perf_counter()
    base = load_config("full", ["device=cpu"])
    width, lid = float(base.problem.width), float(base.problem.lid_velocity)

    kov = {}
    for reynolds in KOVASZNAY_RE:
        errs = [pr.kovasznay_errors(reynolds, n) for n in KOVASZNAY_GRIDS]
        kov[str(reynolds)] = {
            "grids": errs,
            "observed_order_poisson": pr.observed_order([e["poisson_rel_l2"] for e in errs]),
            "observed_order_projection": pr.observed_order([e["projection_rel_l2"] for e in errs]),
        }
        print(f"[kovasznay] Re {reynolds}: Poisson rel L2 {errs[-1]['poisson_rel_l2']:.2e} at 513, orders "
              f"{[round(o, 2) for o in kov[str(reynolds)]['observed_order_poisson']]}", flush=True)
    thom = thom_check()
    print(f"[vorticity] rebuilt from psi against the solver, max relative difference: {thom}", flush=True)
    reference_report, p513 = reference_study(base, width, lid)

    settings = {
        "reference": "weak form: least-squares projection of g = -(u.grad)u + (1/Re)(-omega_y, omega_x) onto edge gradients, "
                     "whose Euler-Lagrange equations are the Poisson problem below",
        "equations": "lap p = 2 (u_x v_y - u_y v_x); dp/dn = n . (-(u.grad)u + (1/Re)(-omega_y, omega_x)) on the walls; mean(p) = 0",
        "units": "dimensionless: unit square, unit lid speed, unit density; network p divided by lid_velocity^2",
        "corner_regularisation": "the singular Stokes pressure of each lid corner, (1/Re) K (pi Y + 2 X) / R^2 with K = 4 / (4 - pi^2), "
                                 "is subtracted from the Neumann data (and from the projection target) and added back",
        "strong_form": "five-point Laplacian with mirror ghost nodes carrying nodal Neumann data, solved by DCT-I; "
                       "second-order on Kovasznay flow, not convergent on the cavity (see docs/PRESSURE_STUDY.md)",
        "derivatives": "second-order differences of u, v (one-sided at the walls); wall vorticity by Thom's formula as in the solver",
        "exclusions_over_width": EXCLUSIONS,
        "region_radii_over_width": REGION_RADII,
        "core": [CORE, 1 - CORE],
        "gauge": "both fields shifted to zero mean over each comparison region before comparing",
        "kovasznay": {"reynolds": KOVASZNAY_RE, "domain": "[-0.5, 0.5]^2", "grids": KOVASZNAY_GRIDS},
    }
    meta = collect_metadata(DEVICE)
    write_json(args.out_dir / "pressure_reference.json", {
        "metadata": meta, "settings": settings, "kovasznay": kov, "vorticity_reconstruction_n65": thom,
        "references": reference_report, "seconds": time.perf_counter() - tick,
    })
    fields = {"s": np.linspace(0, 1, 513)[::FIELD_STRIDE]}
    for reynolds, f in p513.items():
        fields[f"re{reynolds:04d}_reference_p"] = f[BASE][::FIELD_STRIDE, ::FIELD_STRIDE].astype(np.float32)
    if not args.skip_networks:
        net_report, net_fields = network_study(args.runs_root, p513, width, lid)
        fields |= net_fields
        write_json(args.out_dir / "pressure_networks.json", {
            "metadata": meta, "settings": settings | {"reference_variant": f"{BASE} on 513 nodes"},
            "runs": net_report, "seconds": time.perf_counter() - tick,
        })
    np.savez_compressed(args.out_dir / "pressure_fields.npz", **fields)
    print(f"done in {(time.perf_counter() - tick) / 60:.1f} min")


if __name__ == "__main__":
    main()
