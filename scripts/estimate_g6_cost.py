"""Gap G6, feasibility only: cost of one Newton step of the reference solver on 65 to 513 nodes, extrapolated to 1025.

For each grid, in a fresh process (so that the peak resident memory belongs to that grid alone), the
Jacobian of ``reference.solve_cavity`` is assembled at a converged Re = 100 solution exactly as the solver
assembles it, factorised with ``scipy.sparse.linalg.splu`` (the solver's call, default options) and used
for one solve. Recorded: assembly, factorisation and solve times, nonzeros of the Jacobian and of the LU
factors, and the peak resident memory of the process. The Newton iteration counts of a full solve with
continuation are recorded on 257 nodes.

Power laws in the number of unknowns N = 2 n^2 are fitted to the two finest grids and evaluated at
n = 1025. The 1025-node solve itself is not run.

    python scripts/estimate_g6_cost.py --out results/audit/g6_feasibility.json
"""

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from _bootstrap import ROOT
from scipy.sparse.linalg import splu

from pinn_cavity import reference as ref
from pinn_cavity.provenance import write_json

TARGET = 1025


def jacobian(psi: np.ndarray, omega: np.ndarray, reynolds: float):
    """The Newton Jacobian of ``reference.solve_cavity`` (same operators and block structure)."""
    n = psi.shape[0]
    dx, dy, lap = ref._operators(n)
    a_wall, _ = ref._wall_vorticity(n)
    interior = np.zeros((n, n), dtype=bool)
    interior[1:-1, 1:-1] = True
    interior = interior.ravel()
    m_int = sp.diags(interior.astype(float), format="csr")
    m_bnd = sp.diags((~interior).astype(float), format="csr")
    psi, omega = psi.ravel(), omega.ravel()
    j_pp = m_bnd + m_int @ lap
    j_po = m_int
    j_op = -a_wall + m_int @ (sp.diags(dx @ omega) @ dy - sp.diags(dy @ omega) @ dx)
    j_oo = m_bnd + m_int @ (sp.diags(dy @ psi) @ dx - sp.diags(dx @ psi) @ dy - lap / reynolds)
    return sp.bmat([[j_pp, j_po], [j_op, j_oo]], format="csc")


def measure_one(n: int) -> dict:
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sol = ref.solve_cavity(100.0, n) if n <= 129 else None
    if sol is None:
        # converged solutions of the larger grids come from the cache written by the studies (data/)
        import glob

        path = sorted(glob.glob(str(ROOT / "data" / f"reference_re100_n{n}_*.npz")))
        if not path:
            raise SystemExit(f"no cached Re = 100 reference on {n} nodes under data/; run scripts/pressure_study.py first")
        with np.load(path[0]) as z:
            psi = z["psi"] / (float(z["x"][-1] - z["x"][0]) * 1.0)
        from pinn_cavity.pressure import vorticity_from_streamfunction

        omega = vorticity_from_streamfunction(psi, 1 / (n - 1))
    else:
        psi, omega = sol["psi"], sol["omega"]
    tick = time.perf_counter()
    jac = jacobian(psi, omega, 100.0)
    t_assemble = time.perf_counter() - tick
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tick = time.perf_counter()
    lu = splu(jac)
    t_factor = time.perf_counter() - tick
    tick = time.perf_counter()
    lu.solve(np.ones(jac.shape[0]))
    t_solve = time.perf_counter() - tick
    rss2 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, kilobytes on Linux
    return {
        "nodes_per_side": n,
        "unknowns": int(jac.shape[0]),
        "jacobian_nnz": int(jac.nnz),
        "lu_nnz": int(lu.L.nnz + lu.U.nnz),
        "lu_bytes_estimate": int((lu.L.nnz + lu.U.nnz) * 12),   # float64 value + int32 index per nonzero
        "assemble_seconds": t_assemble,
        "factor_seconds": t_factor,
        "solve_seconds": t_solve,
        "peak_rss_bytes": int(rss2 * unit),
        "peak_rss_before_factor_bytes": int(rss1 * unit),
        "rss_at_start_bytes": int(rss0 * unit),
    }


def power_law(x: list[float], y: list[float]) -> tuple[float, float]:
    """``y = c x^a`` through the last two points: returns (a, c)."""
    a = float(np.log(y[-1] / y[-2]) / np.log(x[-1] / x[-2]))
    return a, float(y[-1] / x[-1] ** a)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grids", type=int, nargs="+", default=[65, 129, 257, 513])
    parser.add_argument("--one", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.one:
        print(json.dumps(measure_one(args.one)))
        return
    rows = []
    for n in args.grids:
        out = subprocess.run([sys.executable, __file__, "--one", str(n)], check=True, capture_output=True, text=True).stdout
        rows.append(json.loads(out.strip().splitlines()[-1]))
        r = rows[-1]
        print(f"n = {n}: N = {r['unknowns']}, LU nnz {r['lu_nnz']:.3g}, factor {r['factor_seconds']:.2f} s, "
              f"peak RSS {r['peak_rss_bytes'] / 2**30:.2f} GiB", flush=True)
    newton = {}
    for reynolds in (10, 100, 400):
        sol = ref.solve_with_continuation(float(reynolds), 257)
        newton[str(reynolds)] = {str(k): len(v) - 1 for k, v in sol["newton_residuals"].items()}
    x = [r["unknowns"] for r in rows]
    n_target = 2 * TARGET**2
    fits, projection = {}, {"nodes_per_side": TARGET, "unknowns": n_target}
    for key in ("lu_nnz", "factor_seconds", "peak_rss_bytes"):
        a, c = power_law(x, [r[key] for r in rows])
        fits[key] = {"exponent": a, "coefficient": c}
        projection[key] = c * n_target**a
    projection["lu_bytes_estimate"] = projection["lu_nnz"] * 12
    # memory: the peak above the process baseline is a fixed multiple of the LU storage on the measured grids,
    # so the projection scales the LU estimate by the largest measured multiple (the power law of the peak
    # itself is dominated by the baseline on the small grids and underestimates)
    ratios = [(r["peak_rss_bytes"] - r["rss_at_start_bytes"]) / r["lu_bytes_estimate"] for r in rows[-2:]]
    projection["peak_over_lu_bytes_measured"] = ratios
    projection["peak_rss_bytes_from_lu"] = rows[-1]["rss_at_start_bytes"] + max(ratios) * projection["lu_bytes_estimate"]
    steps = {re: sum(v.values()) for re, v in newton.items()}
    projection["newton_factorisations_per_reynolds_number"] = steps
    projection["total_factor_hours"] = {re: s * projection["factor_seconds"] / 3600 for re, s in steps.items()}
    report = {
        "settings": {"reynolds_for_timing": 100, "solver": "scipy.sparse.linalg.splu, default options (as reference.solve_cavity)",
                     "fit": "power law in the number of unknowns through the two finest measured grids", "target_nodes_per_side": TARGET},
        "measured": rows,
        "newton_steps_on_257_nodes": newton,
        "fits": fits,
        "projection_1025": projection,
    }
    print(json.dumps(projection, indent=2))
    if args.out:
        write_json(args.out, report)


if __name__ == "__main__":
    main()
