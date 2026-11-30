"""CPU verification of the projected lid-layer pressure target of G2-R1 (docs/G2_OPTIMIZATION_STUDY.md, section 6).

1. Synthetic fields with known Helmholtz-Hodge splits on grids of 33 to 257 nodes per side: a
   gradient (remainder must vanish at second order), a divergence-free field without normal flux
   (realisable part must vanish), their sum (both parts recovered), orthogonality, gauge.
2. The lid-layer target of the pilot on grids 1, 2, 4 and 8 times finer than the reference grid:
   solvable and incompatible shares of g*, and the change of the projected target at the reference
   nodes between refinements, on the nodes the pretraining uses.
3. Attainability: the smallest value that any pressure, differentiated by central differences on
   the reference nodes the pretraining uses, reaches for the pressure term of the supervised loss,
   for the original and the projected target (the floor of the pilot was 0.112 on 257 nodes).

Writes ``results/g2/r1/projection_verification.json``. Exits with status 1 if a check fails.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from _bootstrap import ROOT
from scipy.sparse.linalg import lsqr

from pinn_cavity import engine, g2
from pinn_cavity import pressure_projection as pp
from pinn_cavity.config import load_config
from pinn_cavity.equations import viscosity

sys.path.insert(0, str(ROOT / "tests"))
from test_pressure_projection import curl_psi, edges, grad_phi, grid, norm


def synthetic() -> dict:
    rows = []
    for n in (33, 65, 129, 257):
        _, h, _ = grid(n)
        ax, ay = edges(grad_phi, n)
        bx, by = edges(curl_psi, n)
        a, b, m = pp.project(ax, ay, h), pp.project(bx, by, h), pp.project(ax + bx, ay + by, h)
        rows.append({
            "nodes_per_side": n,
            "gradient_field_incompatible_share": a["record"]["incompatible_share_of_norm"],
            "solenoidal_field_solvable_share": b["record"]["solvable_share_of_norm"],
            "mixed_field_gradient_part_error": float(norm(m["px"] - ax, m["py"] - ay) / norm(ax, ay)),
            "mixed_field_remainder_error": float(norm(m["rx"] - bx, m["ry"] - by) / norm(bx, by)),
            "orthogonality": m["record"]["orthogonality"],
            "pressure_mean": m["record"]["pressure_mean"],
        })
    rates = [float(np.log2(rows[i]["gradient_field_incompatible_share"] / rows[i + 1]["gradient_field_incompatible_share"])) for i in range(3)]
    return {"grids": rows, "gradient_field_convergence_order": rates}


def floor(gx: np.ndarray, gy: np.ndarray, x: np.ndarray, mask: np.ndarray, width: float, lid: float) -> float:
    """min over p of mean |central-difference grad p - g|^2 L^2/U^4 on the masked nodes."""
    n, h = len(x), float(x[1] - x[0])
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals, rhs = [], [], [], []
    k = 0
    for i, j in zip(*np.nonzero(mask)):
        for comp, (di, dj) in enumerate(((1, 0), (0, 1))):
            rows += [k, k]
            cols += [idx[i + di, j + dj], idx[i - di, j - dj]]
            vals += [1 / (2 * h), -1 / (2 * h)]
            rhs.append(gx[i, j] if comp == 0 else gy[i, j])
            k += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(k, n * n))
    b = np.array(rhs)
    res = A @ lsqr(A, b, atol=1e-13, btol=1e-13, iter_lim=40000)[0] - b
    return float((res**2).sum() / mask.sum() * width**2 / lid**4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "g2" / "r1" / "projection_verification.json")
    args = parser.parse_args()
    cfg = load_config("g2_r1", ["device=cpu"])
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    nu = viscosity(400, lid, width)
    reference = engine.load_reference(cfg, 400, ROOT)
    t = cfg.g2.lid_layer_target
    delta, eps = t.delta_over_width * width, t.eps_over_width * width
    x, y = reference["x"], reference["y"]
    mask = g2.derivative_mask(x, y, width, float(cfg.g2.pretrain.corner_exclusion))

    out = {"synthetic": synthetic(), "lid_layer": {"delta_over_width": t.delta_over_width, "eps_over_width": t.eps_over_width, "refinements": {}}}
    targets = {}
    for refine in (1, 2, 4, 8):
        tg = g2.projected_lid_layer_target(reference, width, lid, delta, eps, nu, refine)
        targets[refine] = tg
        out["lid_layer"]["refinements"][refine] = tg["projection"]
    used = int(cfg.g2.projection.refine)
    ref_g = targets[8]
    for refine in (1, 2, 4):
        g = targets[refine]
        num = np.sqrt(np.sum((g["gx"] - ref_g["gx"])[mask] ** 2 + (g["gy"] - ref_g["gy"])[mask] ** 2))
        den = np.sqrt(np.sum(ref_g["gx"][mask] ** 2 + ref_g["gy"][mask] ** 2))
        out["lid_layer"]["refinements"][refine]["projected_target_change_to_refine_8_on_pretraining_nodes"] = float(num / den)
    g = targets[used]
    orig2 = np.sum(g["gx_momentum"][mask] ** 2 + g["gy_momentum"][mask] ** 2)
    proj2 = np.sum(g["gx"][mask] ** 2 + g["gy"][mask] ** 2)
    out["lid_layer"]["refine_used"] = used
    out["lid_layer"]["on_pretraining_nodes"] = {
        "nodes": int(mask.sum()),
        "projected_over_original_norm": float(np.sqrt(proj2 / orig2)),
        "original_minus_projected_over_original_norm": float(np.sqrt(np.sum((g["gx_momentum"] - g["gx"])[mask] ** 2 + (g["gy_momentum"] - g["gy"])[mask] ** 2) / orig2)),
        "original_mean_square": float(orig2 / mask.sum() * width**2 / lid**4),
        "projected_mean_square": float(proj2 / mask.sum() * width**2 / lid**4),
    }
    att = {}
    for stride in (4, 2):
        xs, ys = x[::stride], y[::stride]
        ms = g2.derivative_mask(xs, ys, width, float(cfg.g2.pretrain.corner_exclusion))

        def sub(a, k=stride):
            return a[::k, ::k]

        att[f"stride_{stride}"] = {
            "nodes_per_side": len(xs),
            "floor_original": floor(sub(g["gx_momentum"]), sub(g["gy_momentum"]), xs, ms, width, lid),
            "floor_projected": floor(sub(g["gx"]), sub(g["gy"]), xs, ms, width, lid),
            "projected_mean_square": float(np.sum(sub(g["gx"])[ms] ** 2 + sub(g["gy"])[ms] ** 2) / ms.sum() * width**2 / lid**4),
        }
    out["attainability"] = att

    s = out["synthetic"]
    lr = out["lid_layer"]["refinements"]
    checks = {
        "gradient_fields_recovered_at_second_order": all(r > 1.8 for r in s["gradient_field_convergence_order"]),
        "solenoidal_fields_have_no_realisable_part": all(r["solenoidal_field_solvable_share"] < 2e-3 for r in s["grids"][1:]),
        "mixed_fields_split": all(r["mixed_field_gradient_part_error"] < 2e-3 and r["mixed_field_remainder_error"] < 2e-3 for r in s["grids"][2:]),
        "orthogonal_and_gauge_fixed": all(r["orthogonality"] < 1e-12 and abs(r["pressure_mean"]) < 1e-9 for r in s["grids"]),
        "lid_layer_target_converged_at_refine_used": lr[used]["projected_target_change_to_refine_8_on_pretraining_nodes"] < 0.01,
        "projected_target_attainable": all(a["floor_projected"] < 0.01 * a["floor_original"] for a in att.values()),
    }
    out["checks"] = checks
    out["passed"] = all(checks.values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"lid_layer": out["lid_layer"], "attainability": att, "checks": checks}, indent=1))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
