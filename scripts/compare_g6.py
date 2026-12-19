"""Gap G6: the 513-node references at Re = 10 and 400 against a 1025-node solution, CPU only.

The solutions must exist under ``data/`` (the solve needs about 11 GB; see docs/EXPERIMENT_GAPS.md,
G6). For every Reynolds number: differences between successive grids on their common nodes, the
observed orders, the error of the 513-node solution predicted from the coarser grids alone and the
one measured with the finest grid, centreline extrema, the recovered pressure, and the change of
the networks' velocity errors when they are scored against the finer reference.

    python scripts/compare_g6.py --out results/audit/g6_comparison.json
"""

from __future__ import annotations

import argparse
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
from _bootstrap import ROOT
from verify_reference import extrema

from pinn_cavity import engine
from pinn_cavity import pressure as pr
from pinn_cavity.config import load_config
from pinn_cavity.provenance import collect_metadata, write_json
from pinn_cavity.reference import load_or_solve

GRIDS = (129, 257, 513, 1025)
CORE = (0.1, 0.9)


def velocity_difference(coarse: dict, fine: dict, nodes: int, core: bool) -> float:
    """Relative L2 difference of the velocity on the nodes of the ``nodes``-grid, relative to ``fine``."""
    a, b = (s["u"].shape[0] - 1 for s in (coarse, fine))
    if a % (nodes - 1) or b % (nodes - 1):
        raise ValueError("the grids are not nested")
    s = np.linspace(0.0, 1.0, nodes)
    keep = (s >= CORE[0]) & (s <= CORE[1]) if core else np.ones(nodes, dtype=bool)
    pick = np.ix_(keep, keep)
    uv = [np.stack([sol[k][:: m // (nodes - 1), :: m // (nodes - 1)][pick] for k in ("u", "v")]) for sol, m in ((coarse, a), (fine, b))]
    return engine.relative_l2(uv[0], uv[1])


def successive(solutions: list[dict], core: bool) -> dict:
    """Differences of successive grids on the coarsest one, orders, and the error of the second finest grid.

    For an error ``C h^p`` the differences shrink by ``2^p`` per refinement, and the error of a
    grid is its difference to the next finer grid times ``2^p / (2^p - 1)``. ``predicted`` uses
    only the grids up to the second finest; ``measured`` uses the finest one.
    """
    nodes = solutions[0]["u"].shape[0]
    d = [velocity_difference(a, b, nodes, core) for a, b in pairwise(solutions)]
    orders = [math.log2(a / b) for a, b in pairwise(d)]
    return {
        "nodes_compared": nodes,
        "differences": d,
        "observed_orders": orders,
        "predicted_error_of_second_finest": d[-2] / (2 ** orders[-2] - 1),
        "measured_error_of_second_finest": d[-1] * 2 ** orders[-1] / (2 ** orders[-1] - 1),
    }


def pressure_difference(coarse: dict, fine: dict, reynolds: float, lid: float, width: float) -> dict:
    """Relative L2 difference of the recovered pressures on the nodes of the coarser grid."""
    p, q = (pr.reference_pressure(s["psi"] / (lid * width), s["u"] / lid, s["v"] / lid, reynolds)["p"] for s in (coarse, fine))
    n = p.shape[0]
    step = (q.shape[0] - 1) // (n - 1)
    masks = {"r0.05": pr.region_mask(n, 0.05), "r0.1": pr.region_mask(n, 0.1), "core": pr.region_mask(n, core=CORE[0])}
    return {k: pr.compare(p, q[::step, ::step], m)["rel_l2"] for k, m in masks.items()}


def rescored(cfg, reynolds: int, runs_root: Path, coarse: dict, fine: dict) -> dict:
    """Velocity errors of the trained networks against both references, on the nodes of ``coarse``."""
    step = (fine["u"].shape[0] - 1) // (coarse["u"].shape[0] - 1)
    refs = [np.stack([coarse["u"], coarse["v"]]), np.stack([fine["u"][::step, ::step], fine["v"][::step, ::step]])]
    out = {}
    for seed in cfg.study.seeds:
        name = engine.run_name(reynolds, seed)
        model = engine.build_model(cfg)
        engine.load_checkpoint(runs_root / cfg.name / name / "checkpoints", models=model, device="cpu")
        model.eval()
        n = coarse["u"].shape[0]
        field = engine.predict(model, engine.grid_points(coarse, 1, "cpu"))
        uv = np.stack([field[:, k].reshape(n, n) for k in (0, 1)])
        a, b = (engine.relative_l2(uv, r) for r in refs)
        out[f"{cfg.name}/{name}"] = {"against_coarse": a, "against_fine": b, "change": b - a}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--reynolds", type=int, nargs="+", default=[10, 400])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfgs = [load_config(name, ["device=cpu"]) for name in ("full", "g10")]
    width, lid = float(cfgs[0].problem.width), float(cfgs[0].problem.lid_velocity)
    report = {"metadata": collect_metadata("cpu"), "grids": list(GRIDS), "by_reynolds": {}}
    for reynolds in args.reynolds:
        if not list((ROOT / "data").glob(f"reference_re{reynolds}_n{GRIDS[-1]}_*.npz")):
            raise SystemExit(f"no {GRIDS[-1]}-node solution at Re = {reynolds}; this script does not start the solve.")
        sols = [load_or_solve(float(reynolds), n, width, width, lid, ROOT / "data") for n in GRIDS]
        entry = {
            "solve_seconds": float(sols[-1]["solve_seconds"]),
            "newton_final_residual": float(sols[-1]["newton_final_residual"]),
            "velocity_whole": successive(sols, core=False),
            "velocity_core": successive(sols, core=True),
            "velocity_513_against_1025_on_513_nodes": {k: velocity_difference(sols[2], sols[3], 513, c) for k, c in (("whole", False), ("core", True))},
            "extrema": {str(n): extrema({"u": s["u"] / lid, "v": s["v"] / lid, "psi": s["psi"] / (lid * width)}) for n, s in zip(GRIDS, sols)},
            "pressure_513_against_1025": pressure_difference(sols[2], sols[3], reynolds, lid, width),
            "networks": {k: v for cfg in cfgs for k, v in rescored(cfg, reynolds, args.runs_root, sols[2], sols[3]).items()},
        }
        report["by_reynolds"][str(reynolds)] = entry
        print(f"Re {reynolds}: {entry}", flush=True)
    write_json(args.out, report)
    print(args.out)


if __name__ == "__main__":
    main()
