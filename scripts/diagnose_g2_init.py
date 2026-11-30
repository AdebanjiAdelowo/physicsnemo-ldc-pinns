"""Diagnosis of the failed initialisation gates of the G2 pilot (docs/G2_OPTIMIZATION_STUDY.md, section 5).

On CPU, from the saved initial weights:

1. where the wall error of each initialised network lies, with and without the side-wall nodes near
   the lid corners;
2. where the error of the lid-layer initialisation against its analytic target lies;
3. the least-squares floor of the pressure term of the lid-layer pretraining loss: the smallest value
   of mean |grad p - g*|^2 L^2 / U^4 that any pressure reaches on the masked nodes, with grad p
   approximated by central differences.

Checkpoints are loaded with ``weights_only=True``. Writes ``results/g2/pilot/init_diagnosis.json``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import numpy._core.multiarray as _multiarray
import scipy.sparse as sp
import torch
from _bootstrap import ROOT
from scipy.sparse.linalg import lsqr

from pinn_cavity import engine, g2
from pinn_cavity.config import load_config
from pinn_cavity.equations import viscosity

SAFE = [_multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("uint32")), type(np.dtype("float64")), type(np.dtype("int64"))]


def load_init(cfg, path: Path):
    model = engine.build_model(cfg)
    with torch.serialization.safe_globals(SAFE):
        blob = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(blob["model"])
    return model.eval()


def wall_errors(u, v, reference, width, lid) -> dict:
    y = reference["y"]
    speed = np.hypot(u, v)
    left, right, bottom = speed[0, :-1], speed[-1, :-1], speed[1:-1, 0]   # as engine.corner_robust_metrics
    height = (y[:-1] - y[0]) / width
    walls = np.concatenate([left, right, bottom])
    out = {"no_slip_rms_as_gated": float(np.sqrt(np.mean(walls**2)) / lid), "bottom_rms": float(np.sqrt(np.mean(bottom**2)) / lid)}
    for r in (0.02, 0.05):
        keep = height < 1 - r
        kept = np.concatenate([left[keep], right[keep], bottom])
        near = np.concatenate([~keep, ~keep, np.zeros(len(bottom), bool)])
        out[f"no_slip_rms_without_side_nodes_within_{r:g}L_of_lid"] = float(np.sqrt(np.mean(kept**2)) / lid)
        out[f"share_of_squared_wall_error_within_{r:g}L_of_lid"] = float(np.sum(walls[near] ** 2) / np.sum(walls**2))
        out[f"side_nodes_within_{r:g}L_of_lid"] = int(near.sum())
    out["left_wall_speed_top_six_nodes_below_corner"] = [float(s) / lid for s in left[-6:]]
    return out


def target_errors(u, v, target, reference, width, lid, delta) -> dict:
    x, y = reference["x"], reference["y"]
    X, Y = np.meshgrid((x - x[0]) / width, (y - y[0]) / width, indexing="ij")
    below_lid, side = 1 - Y, np.minimum(X, 1 - X)
    corner = np.minimum(np.hypot(X, below_lid), np.hypot(1 - X, below_lid))
    err2, t2 = (u - target["u"]) ** 2 + v**2, target["u"] ** 2
    out = {"target_rel_l2": float(np.sqrt(err2.sum() / t2.sum())),
           "target_rel_l2_without_lid_corners_r0.05": float(np.sqrt(err2[corner >= 0.05].sum() / t2[corner >= 0.05].sum()))}
    regions = {"within_1.5_delta_of_lid": below_lid < 1.5 * delta, "below_1.5_delta": below_lid >= 1.5 * delta,
               "within_0.02L_of_a_side_wall": side < 0.02, "within_0.05L_of_a_lid_corner": corner < 0.05}
    out.update({f"share_of_squared_error_{k}": float(err2[m].sum() / err2.sum()) for k, m in regions.items()})
    interior = below_lid >= 3 * delta
    out["u_rms_below_3_delta"] = float(np.sqrt(np.mean(u[interior] ** 2)) / lid)
    out["u_min_below_3_delta"] = float(u[interior].min() / lid)
    mid = len(x) // 2
    out["centreline_u_top_twelve_nodes_network_and_target"] = [[float(a) / lid, float(b) / lid] for a, b in zip(u[mid, -12:], target["u"][mid, -12:])]
    return out


def pressure_floor(cfg, reference, width, lid, nu, stride) -> dict:
    sub = {"x": reference["x"][::stride], "y": reference["y"][::stride]}
    p = cfg.g2.lid_layer_target
    t = g2.lid_layer_target(sub, width, lid, p.delta_over_width * width, p.eps_over_width * width, nu)
    x, y = sub["x"], sub["y"]
    n, h = len(x), x[1] - x[0]
    mask = g2.derivative_mask(x, y, width, float(cfg.g2.pretrain.corner_exclusion))
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals, rhs = [], [], [], []
    k = 0
    for i, j in zip(*np.nonzero(mask)):
        for comp, (di, dj) in enumerate(((1, 0), (0, 1))):
            rows += [k, k]
            cols += [idx[i + di, j + dj], idx[i - di, j - dj]]
            vals += [1 / (2 * h), -1 / (2 * h)]
            rhs.append(t["gx"][i, j] if comp == 0 else t["gy"][i, j])
            k += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(k, n * n))
    b = np.array(rhs)
    residual = A @ lsqr(A, b, atol=1e-12, btol=1e-12, iter_lim=20000)[0] - b
    m, scale = int(mask.sum()), width**2 / lid**4
    return {"grid_nodes_per_side": n, "masked_nodes": m, "floor": float((residual**2).sum() / m * scale),
            "target_mean_square": float((b**2).sum() / m * scale), "irreducible_share_of_target_norm": float(np.sqrt((residual**2).sum() / (b**2).sum()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs" / "g2_pilot" / "re0400_seed0")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "g2" / "pilot" / "init_diagnosis.json")
    args = parser.parse_args()
    cfg = load_config("g2_pilot", ["device=cpu"])
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    nu = viscosity(400, lid, width)
    reference = engine.load_reference(cfg, 400, ROOT)
    p = cfg.g2.lid_layer_target
    target = g2.lid_layer_target(reference, width, lid, p.delta_over_width * width, p.eps_over_width * width, nu)
    out = {"source": str(args.runs), "strategies": {}}
    for s in ("reference", "lid_layer"):
        f = g2.predict_grid(load_init(cfg, args.runs / s / "init" / "init.pt"), reference, 1, torch.device("cpu"))
        rec = {"walls": wall_errors(f["u"], f["v"], reference, width, lid)}
        if s == "lid_layer":
            rec["against_target"] = target_errors(f["u"], f["v"], target, reference, width, lid, float(p.delta_over_width))
        out["strategies"][s] = rec
    out["lid_layer_pressure_floor"] = {f"stride_{k}": pressure_floor(cfg, reference, width, lid, nu, k) for k in (4, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
