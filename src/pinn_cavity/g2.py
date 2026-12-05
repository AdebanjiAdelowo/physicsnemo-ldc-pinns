"""Gap G2: supervised initialisation of the PINN and continuation with the PINN loss of the example.

Three strategies share the network, the domain, the Reynolds number, the loss, the optimiser,
the learning-rate schedule, the step count and the sequence of collocation points of the
continuation; only the weights at its first step differ:

- ``random``: the initial weights of ``engine.train_run`` for the seed;
- ``reference``: those weights after supervised training on the finite-difference reference;
- ``lid_layer``: those weights after supervised training on one analytic lid-layer field.

Supervised pretraining (``pretrain``) fits, at nodes of the reference grid, the velocity, its
gradient and the gradient of the pressure:

    L_sup = mean |(u, v) - (u, v)*|^2 / U^2
          + w_grad * mean |grad(u, v) - grad(u, v)*|^2 (L/U)^2
          + w_pres * mean |grad p - g*|^2 (L/U^2)^2,

with ``g* = -(u . grad) u + nu lap u`` evaluated from the target velocity: the pressure gradient
that makes the target satisfy the momentum equations (rho = 1). For the reference the targets
come from central differences on its grid; for the lid layer, whose ``g*`` has a curl and is
not the gradient of any pressure, from closed-form derivatives. Only first derivatives of the
network are needed. The gradient and pressure terms leave out nodes on the walls and near the
two lid corners, where the reference derivatives are singular.

The continuation (``continue_pinn``) repeats the loop of ``engine.train_run`` with a new Adam
optimiser and scheduler, after re-seeding so that every strategy draws the same points.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from torch.optim import Adam, lr_scheduler

from . import engine, pressure_projection
from . import lid_layer_fit as llf
from .diagnostics import LidLayer, primary_vortex, sampled_loss, streamfunction
from .equations import viscosity
from .provenance import write_json

STRATEGIES = ("random", "reference", "lid_layer")
CONTINUATION_FIELDS = ["step", "learning_rate", "loss", *engine.LOSS_TERMS, "grad_norm", "velocity_rel_l2", "elapsed_seconds"]
PRETRAIN_FIELDS = ["step", "learning_rate", "loss", "velocity", "gradient", "pressure", "elapsed_seconds"]


def replications(cfg: DictConfig) -> list:
    """The earlier runs a replication is compared with: ``g2.replication`` as one mapping (R3) or a list (R4)."""
    value = cfg.g2.get("replication", None)
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) or type(value).__name__ == "ListConfig" else [value]


# ----------------------------------------------------------------------------- targets


def _second_differences(f: np.ndarray, h: float, axis: int) -> np.ndarray:
    out = np.zeros_like(f)
    sl = [slice(None)] * 2
    c, p, m = list(sl), list(sl), list(sl)
    c[axis], p[axis], m[axis] = slice(1, -1), slice(2, None), slice(None, -2)
    out[tuple(c)] = (f[tuple(p)] - 2 * f[tuple(c)] + f[tuple(m)]) / h**2
    return out


def reference_target(reference: dict, nu: float) -> dict:
    """Velocity, velocity gradient and momentum-consistent pressure gradient of the reference, on its nodes."""
    x, y, u, v = reference["x"], reference["y"], reference["u"], reference["v"]
    hx, hy = float(x[1] - x[0]), float(y[1] - y[0])
    ux, uy = np.gradient(u, hx, axis=0), np.gradient(u, hy, axis=1)
    vx, vy = np.gradient(v, hx, axis=0), np.gradient(v, hy, axis=1)
    lap_u = _second_differences(u, hx, 0) + _second_differences(u, hy, 1)
    lap_v = _second_differences(v, hx, 0) + _second_differences(v, hy, 1)
    gx = -(u * ux + v * uy) + nu * lap_u
    gy = -(u * vx + v * vy) + nu * lap_v
    return {"x": x, "y": y, "u": u, "v": v, "ux": ux, "uy": uy, "vx": vx, "vy": vy, "gx": gx, "gy": gy}


def lid_layer_derivatives(x: np.ndarray, y: np.ndarray, width: float, lid: float, delta: float, eps: float) -> dict:
    """Closed-form ``u``, its first and second derivatives, of ``diagnostics.LidLayer`` on a tensor grid."""
    h = width / 2
    a, b = np.exp(-(h - x) / eps), np.exp(-(h + x) / eps)
    g = (1 - a) * (1 - b)
    g1 = -(a / eps) * (1 - b) + (1 - a) * (b / eps)
    g2 = -(a + b) / eps**2
    e = np.exp(-(h - y) / delta)
    return {
        "u": lid * np.outer(g, e),
        "ux": lid * np.outer(g1, e),
        "uy": lid * np.outer(g, e / delta),
        "uxx": lid * np.outer(g2, e),
        "uyy": lid * np.outer(g, e / delta**2),
    }


def lid_layer_target(reference: dict, width: float, lid: float, delta: float, eps: float, nu: float) -> dict:
    """The analytic lid-layer field on the reference nodes, with ``v = 0`` and ``g* = (-u u_x + nu lap u, 0)``."""
    x, y = reference["x"], reference["y"]
    d = lid_layer_derivatives(x, y, width, lid, delta, eps)
    zero = np.zeros_like(d["u"])
    gx = -d["u"] * d["ux"] + nu * (d["uxx"] + d["uyy"])
    return {"x": x, "y": y, "u": d["u"], "v": zero, "ux": d["ux"], "uy": d["uy"], "vx": zero, "vy": zero, "gx": gx, "gy": zero,
            "delta": delta, "eps": eps}


def projected_lid_layer_target(reference: dict, width: float, lid: float, delta: float, eps: float, nu: float, refine: int) -> dict:
    """``lid_layer_target`` with ``g*`` replaced by its realisable part, the pressure gradient closest to it (G2-R1).

    The projection (``pressure_projection``) is solved on a grid ``refine`` times finer than the
    reference grid, with ``g*`` in closed form at the edge midpoints, and its gradient is sampled at
    the reference nodes. The velocity targets are unchanged. ``gx_momentum`` and ``gy_momentum`` keep
    the original ``g*``; ``projection`` holds the record of the split.
    """
    target = lid_layer_target(reference, width, lid, delta, eps, nu)
    x, y = reference["x"], reference["y"]
    n = len(x)
    xf = np.linspace(x[0], x[-1], (n - 1) * refine + 1)
    yf = np.linspace(y[0], y[-1], (n - 1) * refine + 1)
    h = float(xf[1] - xf[0])
    xm = 0.5 * (xf[:-1] + xf[1:])
    d = lid_layer_derivatives(xm, yf, width, lid, delta, eps)
    ex = -d["u"] * d["ux"] + nu * (d["uxx"] + d["uyy"])       # g*_x on the x edges
    ey = np.zeros((len(xf), len(yf) - 1))                      # g*_y = 0 since v = 0
    split = pressure_projection.project(ex, ey, h)
    gx, gy = pressure_projection.node_values(split["px"], split["py"])
    out = dict(target)
    out["gx_momentum"], out["gy_momentum"] = target["gx"], target["gy"]
    out["gx"], out["gy"] = gx[::refine, ::refine], gy[::refine, ::refine]
    out["p"] = split["p"][::refine, ::refine]
    out["projection"] = {"refine": int(refine), **split["record"]}
    return out


def derivative_mask(x: np.ndarray, y: np.ndarray, width: float, corner_exclusion: float) -> np.ndarray:
    """Interior nodes at least ``corner_exclusion * width`` from both lid corners."""
    mask = llf.lid_corner_mask(x, y, width, corner_exclusion)
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    return mask


def select_lid_layer_target(records: dict, reynolds: int) -> dict:
    """The pre-registered rule: medians over the G7 fits of every network at this Reynolds number.

    ``delta``: median of the fitted values. ``eps``: median of the upper ends of the 1% intervals
    (the smoothest member within the interval), because the best-fit ``eps`` lies on the bound of
    the search for most of these networks. Collapsed (constant) fields are left out.
    """
    runs = [r for r in records["runs"].values() if r["reynolds"] == reynolds and not r["constant_field"]]
    if not runs:
        raise ValueError(f"no G7 fit at Re = {reynolds}")
    deltas = [r["fit"]["delta_over_width"] for r in runs]
    epss = [r["fit"]["profiles"]["eps"]["interval_over_width"][1] for r in runs]
    return {"delta_over_width": float(np.median(deltas)), "eps_over_width": float(np.median(epss)), "networks": sorted(
        f"{r['study']}/{engine.run_name(r['reynolds'], r['seed'])}" for r in runs)}


# ----------------------------------------------------------------------------- network derivatives


def network_derivatives(model, points: torch.Tensor, second: bool = False) -> dict:
    """Outputs and their derivatives with respect to ``(x, y)`` at ``points`` (n, 2), by autograd."""
    pts = points.clone().requires_grad_(True)
    out = model(pts)
    u, v, p = out[:, 0], out[:, 1], out[:, 2]
    d = {"u": u, "v": v, "p": p}
    for name, f in (("u", u), ("v", v), ("p", p)):
        g = torch.autograd.grad(f.sum(), pts, create_graph=True)[0]
        d[name + "x"], d[name + "y"] = g[:, 0], g[:, 1]
    if second:
        for name in ("u", "v"):
            gx = torch.autograd.grad(d[name + "x"].sum(), pts, create_graph=True)[0]
            gy = torch.autograd.grad(d[name + "y"].sum(), pts, create_graph=True)[0]
            d[name + "xx"], d[name + "yy"] = gx[:, 0], gy[:, 1]
    return d


def momentum_residuals(d: dict, nu: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The momentum residuals of ``equations.NavierStokes`` (rho = 1) from ``network_derivatives(..., second=True)``."""
    rx = d["u"] * d["ux"] + d["v"] * d["uy"] + d["px"] - nu * (d["uxx"] + d["uyy"])
    ry = d["u"] * d["vx"] + d["v"] * d["vy"] + d["py"] - nu * (d["vxx"] + d["vyy"])
    return rx, ry


# ----------------------------------------------------------------------------- pretraining


class TargetSampler:
    """Random batches of nodes with the supervised targets, on the device."""

    def __init__(self, target: dict, width: float, corner_exclusion: float, device: torch.device):
        xx, yy = np.meshgrid(target["x"], target["y"], indexing="ij")
        mask = derivative_mask(target["x"], target["y"], width, corner_exclusion).ravel()
        cols = ["u", "v", "ux", "uy", "vx", "vy", "gx", "gy"]
        self.points = torch.tensor(np.stack([xx.ravel(), yy.ravel()], 1), dtype=torch.float, device=device)
        self.values = torch.tensor(np.stack([target[c].ravel() for c in cols], 1), dtype=torch.float, device=device)
        self.inner = torch.tensor(np.flatnonzero(mask), device=device)
        self.device = device

    def batch(self, n: int, generator: torch.Generator):
        all_idx = torch.randint(0, len(self.points), (n,), device=self.device, generator=generator)
        inner_idx = self.inner[torch.randint(0, len(self.inner), (n,), device=self.device, generator=generator)]
        return self.points[all_idx], self.values[all_idx], self.points[inner_idx], self.values[inner_idx]


def supervised_loss(model, sampler: TargetSampler, n: int, generator: torch.Generator, width: float, lid: float, w_grad: float, w_pres: float) -> dict:
    pts, val, ipts, ival = sampler.batch(n, generator)
    out = model(pts)
    velocity = torch.mean((out[:, 0] - val[:, 0]) ** 2 + (out[:, 1] - val[:, 1]) ** 2) / lid**2
    d = network_derivatives(model, ipts)
    s1, s2 = width / lid, width / lid**2
    gradient = torch.mean(
        ((d["ux"] - ival[:, 2]) ** 2 + (d["uy"] - ival[:, 3]) ** 2 + (d["vx"] - ival[:, 4]) ** 2 + (d["vy"] - ival[:, 5]) ** 2) * s1**2
    )
    pressure = torch.mean(((d["px"] - ival[:, 6]) ** 2 + (d["py"] - ival[:, 7]) ** 2) * s2**2)
    return {"velocity": velocity, "gradient": gradient, "pressure": pressure, "loss": velocity + w_grad * gradient + w_pres * pressure}


def lr_decay_per_step(p) -> float:
    """Per-step factor of the pretraining learning rate: ``lr`` to ``lr_final`` over ``decay_steps``.

    ``decay_steps`` defaults to ``max_steps``. Setting it apart from ``max_steps`` truncates the schedule
    without changing it (amendment 1 of the G2 pilot).
    """
    span = int(p.get("decay_steps", None) or p.max_steps)
    return (float(p.lr_final) / float(p.lr)) ** (1 / max(span, 1))


def pretrain(cfg: DictConfig, model, target: dict, device: torch.device, run_dir: Path, seed: int, steps: int | None = None,
             gate_fn=None) -> dict:
    """Supervised training of ``model`` on ``target``. With ``gate_fn``, stops at the first check that passes.

    ``gate_fn(model, step)`` returns ``(passed, record)``; it is called every ``pretrain.check_every`` steps
    and at the last step. Writes ``pretrain_history.csv`` and returns timing and the gate records.
    """
    p = cfg.g2.pretrain
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    steps = int(steps if steps is not None else p.max_steps)
    sampler = TargetSampler(target, width, float(p.corner_exclusion), device)
    generator = torch.Generator(device=device).manual_seed(seed + 1000)
    optimizer = Adam(model.parameters(), lr=float(p.lr))
    decay = lr_decay_per_step(p)
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: decay**s)
    history, checks = [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    engine.synchronise(device)
    start = time.perf_counter()
    check_seconds = 0.0
    passed_at = None
    for i in range(1, steps + 1):
        optimizer.zero_grad()
        terms = supervised_loss(model, sampler, int(p.points), generator, width, lid, float(p.weight_gradient), float(p.weight_pressure))
        lr_now = optimizer.param_groups[0]["lr"]
        terms["loss"].backward()
        optimizer.step()
        scheduler.step()
        if i % int(p.log_every) == 0 or i == 1:
            row = {"step": i, "learning_rate": lr_now, **{k: float(v.detach()) for k, v in terms.items()}}
            if not math.isfinite(row["loss"]):
                raise RuntimeError(f"non-finite supervised loss at step {i}")
            engine.synchronise(device)
            row["elapsed_seconds"] = time.perf_counter() - start
            history.append(row)
        if gate_fn is not None and (i % int(p.check_every) == 0 or i == steps):
            engine.synchronise(device)
            tick = time.perf_counter()
            model.eval()
            ok, record = gate_fn(model, i)
            model.train()
            check_seconds += time.perf_counter() - tick
            checks.append({"step": i, "passed": ok, **record})
            if ok:
                passed_at = i
                break
    engine.synchronise(device)
    seconds = time.perf_counter() - start
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "pretrain_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PRETRAIN_FIELDS)
        writer.writeheader()
        writer.writerows(history)
    done = history[-1]["step"] if passed_at is None else passed_at
    return {
        "steps": int(done),
        "max_steps": steps,
        "passed_at": passed_at,
        "seconds": seconds,
        "gate_check_seconds": check_seconds,
        "seconds_per_step": (seconds - check_seconds) / max(done, 1),
        "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
        "checks": checks,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
    }


# ----------------------------------------------------------------------------- field diagnostics


@torch.no_grad()
def predict_grid(model, reference: dict, stride: int, device: torch.device) -> dict:
    pts = engine.grid_points(reference, stride, device)
    out = engine.predict(model, pts)
    n = len(reference["x"][::stride])
    return {k: out[:, i].reshape(n, n) for i, k in enumerate("uvp")}


NO_SLIP_SIDE_EXCLUSION = 0.02   # G2-R1: the corner radius of the pretraining targets (g2.pretrain.corner_exclusion)


def no_slip_split(u: np.ndarray, v: np.ndarray, x: np.ndarray, y: np.ndarray, width: float, lid: float, radius: float) -> dict:
    """Wall speed RMS on the nodes of ``engine.corner_robust_metrics``, split by distance to the lid corners.

    ``away``: the wall nodes at least ``radius * width`` from both lid corners (the side-wall nodes
    within that distance below a lid corner are left out; the bottom wall is never within it);
    ``corner_regions``: the side-wall nodes closer than that, the two corner nodes still excluded.
    """
    speed = np.hypot(u, v)
    keep = llf.lid_corner_mask(x, y, width, radius)
    walls = np.concatenate([speed[0, :-1], speed[-1, :-1], speed[1:-1, 0]])
    far = np.concatenate([keep[0, :-1], keep[-1, :-1], keep[1:-1, 0]])
    tag = f"{radius:g}"
    return {
        f"no_slip_rms_error_away_from_lid_corners_r{tag}": float(np.sqrt(np.mean(walls[far] ** 2)) / lid),
        f"no_slip_rms_error_lid_corner_regions_r{tag}": float(np.sqrt(np.mean(walls[~far] ** 2)) / lid) if (~far).any() else 0.0,
        f"no_slip_lid_corner_region_nodes_r{tag}": int((~far).sum()),
        f"no_slip_share_of_squared_error_in_lid_corner_regions_r{tag}": float(np.sum(walls[~far] ** 2) / np.sum(walls**2)) if np.sum(walls**2) > 0 else 0.0,
    }


def field_metrics(u: np.ndarray, v: np.ndarray, reference: dict, width: float, lid: float, stride: int = 1) -> dict:
    """Errors against the reference, recirculation and boundary errors of a velocity field on ``reference[::stride]``."""
    x, y = reference["x"][::stride], reference["y"][::stride]
    ur, vr = reference["u"][::stride, ::stride], reference["v"][::stride, ::stride]
    s = (x - x[0]) / width
    core = np.ix_((s >= 0.1) & (s <= 0.9), (s >= 0.1) & (s <= 0.9))
    mid = len(x) // 2
    psi = streamfunction(u, y)
    vortex = primary_vortex(psi, x, y)
    vortex_ref = primary_vortex(streamfunction(ur, y), x, y)
    sub = {"x": x, "y": y, "u": ur, "v": vr}
    robust = engine.corner_robust_metrics(u, v, sub, width, lid)
    speed2 = u**2 + v**2
    return {
        "velocity_rel_l2": engine.relative_l2(np.stack([u, v]), np.stack([ur, vr])),
        "velocity_rel_l2_core": engine.relative_l2(np.stack([u[core], v[core]]), np.stack([ur[core], vr[core]])),
        "centreline_u_rms_error": float(np.sqrt(np.mean((u[mid, :] - ur[mid, :]) ** 2)) / lid),
        "centreline_v_rms_error": float(np.sqrt(np.mean((v[:, mid] - vr[:, mid]) ** 2)) / lid),
        "psi_min_over_reference": vortex["psi_min"] / vortex_ref["psi_min"],
        "vortex_centre": [vortex["x"], vortex["y"]],
        "vortex_centre_reference": [vortex_ref["x"], vortex_ref["y"]],
        "vortex_centre_distance_over_width": math.hypot(vortex["x"] - vortex_ref["x"], vortex["y"] - vortex_ref["y"]) / width,
        "v_share_of_velocity_norm": float(np.sqrt(np.sum(v**2) / np.sum(speed2))),
        "v_rms_over_lid": float(np.sqrt(np.mean(v**2)) / lid),
        "no_slip_rms_error_without_corners": robust["no_slip_rms_error_without_corners"],
        "lid_u_rms_error_without_corners": robust["lid_u_rms_error_without_corners"],
        **no_slip_split(u, v, x, y, width, lid, NO_SLIP_SIDE_EXCLUSION),
    }


def derivative_metrics(model, target: dict, nu: float, width: float, lid: float, device: torch.device, stride: int, wall_margin: float) -> dict:
    """Derivatives of the network against ``target`` on nodes at least ``wall_margin * width`` from every wall.

    - ``gradient_rel_l2``: relative L2 error of (u_x, u_y, v_x, v_y) against the target gradient;
    - ``continuity_ratio``: RMS of div(u, v) over the RMS Frobenius norm of the target gradient;
    - ``momentum_ratio``: RMS of the network's momentum residual over the RMS of its own
      ``(u . grad) u - nu lap u`` (zero when its pressure balances its velocity exactly);
    - ``pressure_gradient_rel_l2``: relative L2 error of grad p against ``g*`` of the target.
    """
    x, y = target["x"][::stride], target["y"][::stride]
    s = (x - x[0]) / width
    keep = (s >= wall_margin) & (s <= 1 - wall_margin)
    xx, yy = np.meshgrid(x[keep], y[keep], indexing="ij")
    pts = torch.tensor(np.stack([xx.ravel(), yy.ravel()], 1), dtype=torch.float, device=device)
    sel = np.ix_(np.flatnonzero(keep) * stride, np.flatnonzero(keep) * stride)
    keys = ("ux", "uy", "vx", "vy", "gx", "gy") + (("gx_momentum", "gy_momentum") if "gx_momentum" in target else ())
    tg = {k: target[k][sel].ravel() for k in keys}
    rows = {k: [] for k in ("ux", "uy", "vx", "vy", "px", "py", "rx", "ry", "adv_x", "adv_y")}
    for i in range(0, len(pts), 8192):
        d = network_derivatives(model, pts[i : i + 8192], second=True)
        rx, ry = momentum_residuals(d, nu)
        rows["rx"].append(rx.detach().cpu().numpy())
        rows["ry"].append(ry.detach().cpu().numpy())
        rows["adv_x"].append((rx - d["px"]).detach().cpu().numpy())
        rows["adv_y"].append((ry - d["py"]).detach().cpu().numpy())
        for k in ("ux", "uy", "vx", "vy", "px", "py"):
            rows[k].append(d[k].detach().cpu().numpy())
    n = {k: np.concatenate(v).astype(np.float64) for k, v in rows.items()}
    grad_err = sum(np.sum((n[k] - tg[k]) ** 2) for k in ("ux", "uy", "vx", "vy"))
    grad_ref = sum(np.sum(tg[k] ** 2) for k in ("ux", "uy", "vx", "vy"))
    div = n["ux"] + n["vy"]
    p_err = np.sum((n["px"] - tg["gx"]) ** 2 + (n["py"] - tg["gy"]) ** 2)
    p_ref = np.sum(tg["gx"] ** 2 + tg["gy"] ** 2)
    adv = np.sum(n["adv_x"] ** 2 + n["adv_y"] ** 2)
    extra = {}
    if "gx_momentum" in tg:
        m_err = np.sum((n["px"] - tg["gx_momentum"]) ** 2 + (n["py"] - tg["gy_momentum"]) ** 2)
        m_ref = np.sum(tg["gx_momentum"] ** 2 + tg["gy_momentum"] ** 2)
        extra["pressure_gradient_rel_l2_against_momentum_target"] = float(np.sqrt(m_err / m_ref)) if m_ref > 0 else None
    return extra | {
        "nodes": int(len(pts)),
        "gradient_rel_l2": float(np.sqrt(grad_err / grad_ref)),
        "continuity_ratio": float(np.sqrt(np.mean(div**2)) / np.sqrt(grad_ref / len(div))),
        "continuity_rms": float(np.sqrt(np.mean(div**2)) * width / lid),
        "momentum_ratio": float(np.sqrt(np.sum(n["rx"] ** 2 + n["ry"] ** 2) / adv)),
        "momentum_rms": float(np.sqrt(np.mean(n["rx"] ** 2 + n["ry"] ** 2)) * width / lid**2),
        "pressure_gradient_rel_l2": float(np.sqrt(p_err / p_ref)) if p_ref > 0 else None,
    }


def no_slip_value(field: dict, gates) -> float:
    """The wall error the no-slip gate uses: as pre-registered, or with the G2-R1 corner regions left out."""
    radius = float(gates.get("no_slip_side_exclusion", 0) or 0)
    if radius == 0:
        return field["no_slip_rms_error_without_corners"]
    if radius != NO_SLIP_SIDE_EXCLUSION:
        raise ValueError(f"no_slip_side_exclusion must be 0 or {NO_SLIP_SIDE_EXCLUSION}, got {radius}")
    return field[f"no_slip_rms_error_away_from_lid_corners_r{radius:g}"]


def gate_report(model, strategy: str, cfg: DictConfig, reynolds: int, reference: dict, target: dict | None, device: torch.device,
                full: bool = True) -> tuple[bool, dict]:
    """Metrics of the pre-registered initialisation gates and whether all of them pass.

    ``full=False`` skips the profile computation of the lid-layer fit and the sampled loss, for
    the periodic checks during pretraining; the final record always uses ``full=True``.
    """
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    nu = viscosity(reynolds, lid, width)
    g = cfg.g2.gates
    pred = predict_grid(model, reference, 1, device)
    metrics = {"field": field_metrics(pred["u"], pred["v"], reference, width, lid)}
    checks = {}
    if strategy == "reference":
        f = metrics["field"]
        metrics["derivatives"] = derivative_metrics(model, target, nu, width, lid, device, int(g.derivative_stride), float(g.wall_margin))
        dm = metrics["derivatives"]
        checks = {
            "velocity_rel_l2": f["velocity_rel_l2"] <= g.reference.velocity_rel_l2,
            "velocity_rel_l2_core": f["velocity_rel_l2_core"] <= g.reference.velocity_rel_l2_core,
            "centreline_rms": max(f["centreline_u_rms_error"], f["centreline_v_rms_error"]) <= g.reference.centreline_rms,
            "psi_min_ratio": abs(f["psi_min_over_reference"] - 1) <= g.reference.psi_min_ratio_tolerance,
            "vortex_centre": f["vortex_centre_distance_over_width"] <= g.reference.vortex_centre_distance,
            "no_slip": no_slip_value(f, g.reference) <= g.reference.no_slip_rms,
            "lid": f["lid_u_rms_error_without_corners"] <= g.reference.lid_rms,
            "gradient": dm["gradient_rel_l2"] <= g.reference.gradient_rel_l2,
            "continuity": dm["continuity_ratio"] <= g.reference.continuity_ratio,
            "momentum": dm["momentum_ratio"] <= g.reference.momentum_ratio,
            "pressure_gradient": dm["pressure_gradient_rel_l2"] <= g.reference.pressure_gradient_rel_l2,
        }
    elif strategy == "lid_layer":
        delta, eps = target["delta"], target["eps"]
        u_t = llf.lid_layer_u(reference["x"], reference["y"], width, lid, delta, eps)
        target_error = float(np.sqrt(np.sum((pred["u"] - u_t) ** 2 + pred["v"] ** 2) / np.sum(u_t**2)))
        x4, y4 = reference["x"][::4], reference["y"][::4]
        fit = llf.fit_lid_layer(reference["x"] if full else x4, reference["y"] if full else y4,
                                pred["u"] if full else pred["u"][::4, ::4], width, lid, profiles=full)
        metrics["target_rel_l2"] = target_error
        # diagnostic only (G2-R1), not a gate: the same error in absolute terms
        metrics["target_rms_error_over_lid"] = float(np.sqrt(np.mean((pred["u"] - u_t) ** 2 + pred["v"] ** 2)) / lid)
        metrics["fit"] = fit
        metrics["derivatives"] = derivative_metrics(model, target, nu, width, lid, device, int(g.derivative_stride), float(g.wall_margin))
        f = metrics["field"]
        checks = {
            "target_rel_l2": target_error <= g.lid_layer.target_rel_l2,
            "fitted_delta": abs(fit["delta_over_width"] * width / delta - 1) <= g.lid_layer.delta_tolerance,
            "v_share": f["v_share_of_velocity_norm"] <= g.lid_layer.v_share,
            "no_recirculation": abs(f["psi_min_over_reference"]) <= g.lid_layer.psi_min_ratio,
        }
    if full and strategy in ("reference", "lid_layer", "random"):
        metrics["loss"] = sampled_loss(model, cfg, reynolds, 4000, 2000, int(g.loss_batches), seed=3000, device=device)
        if strategy == "lid_layer":
            metrics["analytic_lid_layer_loss"] = sampled_loss(
                LidLayer(width, lid, target["delta"], target["eps"]).to(device), cfg, reynolds, 4000, 2000, int(g.loss_batches), seed=3000, device=device)
    metrics["checks"] = checks
    return (all(checks.values()) if checks else True), metrics


# ----------------------------------------------------------------------------- continuation


def rng_state(device: torch.device) -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def save_state(path: Path, model, optimizer=None, scheduler=None, step: int = 0, device: torch.device | None = None, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {"step": step, "model": model.state_dict()}
    if optimizer is not None:
        blob["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        blob["scheduler"] = scheduler.state_dict()
    if device is not None:
        blob["rng"] = rng_state(device)
    if extra:
        blob.update(extra)
    torch.save(blob, path)


def _safe_globals() -> list:
    """NumPy types of the saved RNG state: the only non-tensor objects that ``weights_only`` loading must accept."""
    from numpy._core import multiarray

    return [multiarray._reconstruct, np.ndarray, np.dtype, *{type(np.dtype(t)) for t in ("uint32", "float64", "int64", "int32")}]


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """``torch.load`` with ``weights_only=True``: tensors, containers, numbers and NumPy arrays only, no arbitrary objects."""
    with torch.serialization.safe_globals(_safe_globals()):
        return torch.load(path, map_location=device, weights_only=True)


def load_model_state(cfg: DictConfig, path: Path, device: torch.device):
    model = engine.build_model(cfg).to(device)
    blob = load_checkpoint(path, device)
    model.load_state_dict(blob["model"])
    model.eval()
    return model, blob


def checkpoint_steps(cfg: DictConfig) -> list[int]:
    c = cfg.g2.continuation
    if c.get("checkpoint_list", None):
        return sorted({int(s) for s in c.checkpoint_list if int(s) <= cfg.training.steps})
    steps = set(range(0, int(c.dense_until) + 1, int(c.dense_every))) | set(range(0, cfg.training.steps + 1, int(c.sparse_every)))
    return sorted(s for s in steps if s <= cfg.training.steps)


def continue_pinn(cfg: DictConfig, reynolds: int, seed: int, model, run_dir: Path, device: torch.device, reference: dict) -> dict:
    """The optimisation loop of ``engine.train_run`` from the given weights, with recorded diagnostics.

    The optimiser and scheduler are new. All RNGs are re-seeded with the seed before the first
    step, so every strategy draws the same collocation points.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    steps = int(cfg.training.steps)
    c = cfg.g2.continuation
    cavity = engine.Cavity(cfg, device)
    phy_inf = engine.build_physics(cfg, reynolds, device)
    optimizer = Adam(model.parameters(), lr=cfg.scheduler.initial_lr)
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: cfg.training.lr_decay_per_step**step)
    collocation_seed = int(seed) + int(c.collocation_seed_offset)
    np.random.seed(collocation_seed)
    torch.manual_seed(collocation_seed)
    stride = max(1, (cfg.reference.grid - 1) // 128)
    keep = set(checkpoint_steps(cfg))
    full_states = {int(s) for s in c.full_state_steps}
    # G2-R2: a running SHA-256 of the collocation points of every step; reads the points only, draws nothing
    hasher = hashlib.sha256() if c.get("hash_collocation", False) else None
    hashes = {}
    ckpt_dir = run_dir / "checkpoints"
    model.train()
    save_state(ckpt_dir / "step000000.pt", model, optimizer, scheduler, 0, device)
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    engine.synchronise(device)
    start = time.perf_counter()
    tracking = 0.0
    for i in range(1, steps + 1):
        optimizer.zero_grad()
        bc_data = cavity.sample_boundary(cfg.training.boundary_points, device)
        int_data = cavity.sample_interior(cfg.training.interior_points, device)
        if hasher is not None:
            for t in (bc_data["x"], bc_data["y"], int_data["x"], int_data["y"]):
                hasher.update(t.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
        terms = engine.loss_terms(model, phy_inf, cavity, bc_data, int_data, cfg.problem.lid_velocity)
        loss = sum(terms[name] for name in engine.LOSS_TERMS)
        lr_now = optimizer.param_groups[0]["lr"]
        loss.backward()
        log = i % int(c.log_every) == 0 or i == 1
        if log:
            grad_norm = torch.sqrt(sum(p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None)).item()
        optimizer.step()
        scheduler.step()
        if log:
            row = {"step": i, "learning_rate": lr_now, "loss": loss.item(), **{n: terms[n].item() for n in engine.LOSS_TERMS}, "grad_norm": grad_norm}
            if not math.isfinite(row["loss"]):
                raise RuntimeError(f"non-finite training loss at step {i}")
            row["velocity_rel_l2"] = None
            if i % int(c.error_every) == 0:
                engine.synchronise(device)
                tick = time.perf_counter()
                row["velocity_rel_l2"] = engine.velocity_error(model, reference, stride, device)
                tracking += time.perf_counter() - tick
            engine.synchronise(device)
            row["elapsed_seconds"] = time.perf_counter() - start
            history.append(row)
        if hasher is not None and (i in keep or i == steps):
            hashes[i] = hasher.copy().hexdigest()
        if i in keep:
            tick = time.perf_counter()
            if i in full_states:
                save_state(ckpt_dir / f"step{i:06d}.pt", model, optimizer, scheduler, i, device)
            else:
                save_state(ckpt_dir / f"step{i:06d}.pt", model, step=i)
            tracking += time.perf_counter() - tick
    engine.synchronise(device)
    seconds = time.perf_counter() - start
    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CONTINUATION_FIELDS)
        writer.writeheader()
        writer.writerows(history)
    if hasher is not None:
        write_record(run_dir / "collocation_hashes.json", {"algorithm": "sha256 over float32 bytes of boundary x, y and interior x, y of each step, in order",
                                                           "collocation_seed": collocation_seed, "running_digest_at_step": hashes})
    return {
        "steps": steps,
        "seconds": seconds,
        "tracking_and_checkpoint_seconds": tracking,
        "seconds_per_step": (seconds - tracking) / steps,
        "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
        "collocation_seed": collocation_seed,
        "collocation": {"interior_points": int(cfg.training.interior_points), "boundary_points": int(cfg.training.boundary_points),
                        "sampler": "engine.Cavity (physicsnemo.mesh, uniform on cells)", "reseeded_before_step_1": True},
        "collocation_digest_final": hashes.get(steps) if hasher is not None else None,
        "final_loss": history[-1]["loss"],
        "final_loss_terms": {n: history[-1][n] for n in engine.LOSS_TERMS},
    }


def write_record(path: Path, obj: dict) -> None:
    """``write_json`` for records that may hold tensors (optimizer states are dropped)."""
    clean = json.loads(json.dumps(obj, default=lambda o: None))
    write_json(path, clean)
