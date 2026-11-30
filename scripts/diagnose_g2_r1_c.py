"""Where the supervised loss of the G2-R1 lid-layer initialisation sits (docs/G2_OPTIMIZATION_STUDY.md, section 7).

On CPU, from the saved weights: the velocity, gradient and pressure terms of the supervised loss at
every pretraining node (projected pressure target), split into the bands within 3 eps of a side wall,
within 3 delta of the lid, and the rest; and the spread of the gradient term over batches of 8192
nodes. Writes ``results/g2/r1/c_loss_decomposition.json``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from _bootstrap import ROOT

from pinn_cavity import engine, g2
from pinn_cavity.config import load_config
from pinn_cavity.equations import viscosity

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runs", type=Path, default=ROOT / "runs" / "g2_r1" / "re0400_seed0")
parser.add_argument("--out", type=Path, default=ROOT / "results" / "g2" / "r1" / "c_loss_decomposition.json")
args = parser.parse_args()
X = args.runs
cfg = load_config("g2_r1", ["device=cpu"])
W, U = float(cfg.problem.width), float(cfg.problem.lid_velocity); nu = viscosity(400, U, W)
ref = engine.load_reference(cfg, 400, ROOT)
t = cfg.g2.lid_layer_target; d, e = t.delta_over_width, t.eps_over_width
tg = g2.projected_lid_layer_target(ref, W, U, d * W, e * W, nu, 4)
model, _ = g2.load_model_state(cfg, X / "lid_layer" / "init" / "init.pt", torch.device("cpu"))
x, y = ref["x"], ref["y"]; n = len(x)
mask = g2.derivative_mask(x, y, W, 0.02)
xx, yy = np.meshgrid(x, y, indexing="ij")
pts = torch.tensor(np.stack([xx[mask], yy[mask]], 1), dtype=torch.float)
cols = {k: [] for k in ("u", "v", "ux", "uy", "vx", "vy", "px", "py")}
for i in range(0, len(pts), 16384):
    dd = g2.network_derivatives(model, pts[i:i + 16384])
    for k, v in cols.items():
        v.append(dd[k].detach().numpy())
net = {k: np.concatenate(v).astype(float) for k, v in cols.items()}
T = {k: tg[k][mask] for k in ("u", "v", "ux", "uy", "vx", "vy", "gx", "gy")}
s1, s2 = W / U, W / U**2
vel = ((net["u"] - T["u"])**2 + (net["v"] - T["v"])**2) / U**2
grad = ((net["ux"] - T["ux"])**2 + (net["uy"] - T["uy"])**2 + (net["vx"] - T["vx"])**2 + (net["vy"] - T["vy"])**2) * s1**2
pres = ((net["px"] - T["gx"])**2 + (net["py"] - T["gy"])**2) * s2**2
gtarget = (T["ux"]**2 + T["uy"]**2) * s1**2
X_, Y_ = (xx[mask] - x[0]) / W, (yy[mask] - y[0]) / W
side, top = np.minimum(X_, 1 - X_), 1 - Y_
regions = {"side_band_<3eps": side < 3 * e, "lid_band_<3delta_not_side": (top < 3 * d) & (side >= 3 * e), "rest": (top >= 3 * d) & (side >= 3 * e)}
out = {"means": {"velocity": vel.mean(), "gradient": grad.mean(), "pressure": pres.mean(), "target_gradient_mean_square": gtarget.mean()}}
for name, m in regions.items():
    out[name] = {"node_share": m.mean(), "velocity_share": vel[m].sum() / vel.sum(), "gradient_share": grad[m].sum() / grad.sum(),
                 "pressure_share": pres[m].sum() / pres.sum(), "target_gradient_sq_share": gtarget[m].sum() / gtarget.sum()}
# sampling noise of the gradient term with 8192-node batches
rng = np.random.default_rng(0)
b = [grad[rng.integers(0, len(grad), 8192)].mean() for _ in range(400)]
out["gradient_term_8192_batch"] = {"mean": float(np.mean(b)), "std": float(np.std(b)), "p95_over_median": float(np.percentile(b, 95) / np.median(b))}
out["grid_spacing_over_eps"] = float((x[1] - x[0]) / (e * W))
text = json.dumps(out, indent=1, default=float)
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(text + "\n")
print(text)
