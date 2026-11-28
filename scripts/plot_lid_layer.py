"""Figures of gap G7 from its records alone (``lid_layer_fits.json`` and ``lid_layer_fields.npz``).

The fitted lid-layer fields are evaluated from the recorded ``delta`` and ``eps``, so every
figure follows from the published numbers without the checkpoints.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from _bootstrap import ROOT

from pinn_cavity import lid_layer_fit as llf
from pinn_cavity.plotting import INK, MUTED, plt, reynolds_colours

MARKERS = {"local": "o", "full": "s", "official": "D"}
LABELS = {"local": "Reduced budget (MPS)", "full": "Upstream budget (CUDA)", "official": "Example settings (MPS)"}
OFFSETS = {"local": -0.18, "full": 0.0, "official": 0.18}


def _runs(records: dict) -> list[dict]:
    return [{"name": k, **v} for k, v in records["runs"].items()]


def plot_fields(records: dict, fields: dict, path: Path, study: str = "full", seed: int = 0) -> None:
    width, lid = 0.1, 1.0
    x, y = fields["x"], fields["y"]
    extent = (0, 1, 0, 1)
    runs = [r for r in _runs(records) if r["study"] == study and r["seed"] == seed]
    fig, axes = plt.subplots(len(runs), 4, figsize=(11.2, 2.75 * len(runs)), squeeze=False)
    for row, r in zip(axes, runs):
        key = f"{study}_re{r['reynolds']:04d}_seed{seed}"
        u, v = fields[f"{key}_u"].astype(float), fields[f"{key}_v"].astype(float)
        u_ll = llf.lid_layer_u(x, y, width, lid, r["fit"]["delta_over_width"] * width, r["fit"]["eps_over_width"] * width)
        res = u - u_ll
        # colour limit from the 99.5th percentile: single lid-corner nodes would otherwise set the scale
        lim = float(np.percentile(np.abs(np.concatenate([res.ravel(), v.ravel()])), 99.5))
        panels = [
            (u, "viridis", -0.4, 1.0, f"Re = {r['reynolds']}: network $u/U$"),
            (u_ll, "viridis", -0.4, 1.0, rf"fitted lid layer, $\delta = {r['fit']['delta_over_width']:.3f}L$"),
            (res, "RdBu_r", -lim, lim, "$u - u_{LL}$"),
            (v, "RdBu_r", -lim, lim, r"network $v/U$ ($v_{LL} = 0$)"),
        ]
        for ax, (data, cmap, vmin, vmax, title) in zip(row, panels):
            im = ax.imshow(data.T, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title)
            ax.set_xlabel("$x/L$")
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_centrelines(records: dict, fields: dict, path: Path, study: str = "full") -> None:
    width, lid = 0.1, 1.0
    xf, yf = fields["x_full"], fields["y_full"]
    s = yf / width + 0.5
    runs = [r for r in _runs(records) if r["study"] == study]
    reynolds = sorted({r["reynolds"] for r in runs})
    shades = ["#86b6ef", "#3987e5", "#0d366b"]
    fig, axes = plt.subplots(2, len(reynolds), figsize=(11.2, 7.0), sharey="row")
    for k, re in enumerate(reynolds):
        top, bottom = axes[0, k], axes[1, k]
        top.plot(fields[f"re{re:04d}_reference_u_centre"], s, color=INK, lw=2.4, label="Reference")
        bottom.plot(xf / width + 0.5, fields[f"re{re:04d}_reference_v_centre"], color=INK, lw=2.4, label="Reference")
        for r in sorted((r for r in runs if r["reynolds"] == re), key=lambda r: r["seed"]):
            c = shades[r["seed"] % len(shades)]
            key = f"{study}_re{re:04d}_seed{r['seed']}"
            top.plot(fields[f"{key}_u_centre"], s, color=c, label=f"Network, seed {r['seed']}")
            u_ll = llf.lid_layer_u(np.array([0.0]), yf, width, lid, r["fit"]["delta_over_width"] * width, r["fit"]["eps_over_width"] * width)[0]
            top.plot(u_ll, s, color=c, ls=(0, (2, 1.5)), lw=1.6, label=f"Fitted lid layer, seed {r['seed']}")
            bottom.plot(xf / width + 0.5, fields[f"{key}_v_centre"], color=c, label=f"Network, seed {r['seed']}")
        bottom.axhline(0, color=MUTED, ls=(0, (2, 1.5)), lw=1.4, label="Lid layer ($v = 0$)")
        top.set_title(f"Re = {re}")
        top.set_xlabel("$u/U$ on $x = L/2$")
        bottom.set_xlabel("$x/L$")
        bottom.set_title(f"Re = {re}")
    axes[0, 0].set_ylabel("$y/L$")
    axes[1, 0].set_ylabel("$v/U$ on $y = L/2$")
    axes[0, 1].legend(fontsize=7.5, loc="lower right")
    axes[1, 0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_thickness(records: dict, path: Path) -> None:
    runs = _runs(records)
    reynolds = sorted({r["reynolds"] for r in runs})
    pos = {re: i for i, re in enumerate(reynolds)}
    colours = reynolds_colours(reynolds)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    seen = set()
    for r in runs:
        if r["constant_field"]:
            continue
        lo, hi = r["fit"]["profiles"]["delta"]["interval_over_width"]
        d = r["fit"]["delta_over_width"]
        xpos = pos[r["reynolds"]] + OFFSETS[r["study"]] + 0.05 * (r["seed"] - 1)
        filled = r["fit_interpretable"]
        ax.errorbar(xpos, d, yerr=[[d - lo], [hi - d]], fmt=MARKERS[r["study"]], color=colours[r["reynolds"]],
                    mfc=colours[r["reynolds"]] if filled else "white", capsize=2, lw=1.2,
                    label=LABELS[r["study"]] if r["study"] not in seen else None)
        seen.add(r["study"])
    for re, ctrl in records["controls"]["reference_solution"].items():
        ax.plot([pos[int(re)] - 0.32, pos[int(re)] + 0.32], [ctrl["fit"]["delta_over_width"]] * 2, color=INK, lw=1.4, ls=(0, (3, 2)),
                label="Fit to the reference solution" if re == str(reynolds[0]) else None)
    ax.set_yscale("log")
    ax.set_xticks(range(len(reynolds)), [f"Re = {re}" for re in reynolds])
    ax.set_ylabel(r"Fitted layer thickness $\delta / L$")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="best")
    ax.set_title("Bars: values within 1% of the minimal fitting residual (profile).\nHollow: side-wall length eps not resolved by the grid; delta is identified. Collapsed run omitted.", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_discrepancy(records: dict, path: Path) -> None:
    runs = _runs(records)
    reynolds = sorted({r["reynolds"] for r in runs})
    pos = {re: i for i, re in enumerate(reynolds)}
    colours = reynolds_colours(reynolds)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    seen = set()
    for r in runs:
        c = colours[r["reynolds"]]
        d = r["comparison"]["vector_discrepancy_rel_l2"]
        e = r["evaluation"]["velocity_rel_l2"]
        xpos = pos[r["reynolds"]] + OFFSETS[r["study"]] + 0.05 * (r["seed"] - 1)
        mfc = "white" if r["constant_field"] else c
        left.plot(xpos, d, MARKERS[r["study"]], color=c, mfc=mfc, label=LABELS[r["study"]] if r["study"] not in seen else None)
        seen.add(r["study"])
        right.plot(e, d, MARKERS[r["study"]], color=c, mfc=mfc)
        if r["constant_field"]:
            right.annotate("constant field", (e, d), xytext=(-8, 8), textcoords="offset points", ha="right", fontsize=8, color=MUTED)
    for re, ctrl in records["controls"]["reference_solution"].items():
        left.plot([pos[int(re)] - 0.32, pos[int(re)] + 0.32], [ctrl["comparison"]["vector_discrepancy_rel_l2"]] * 2, color=INK, lw=1.4,
                  ls=(0, (3, 2)), label="Reference solution (control)" if re == str(reynolds[0]) else None)
    left.set_xticks(range(len(reynolds)), [f"Re = {re}" for re in reynolds])
    left.set_ylabel("Distance to the fitted lid layer\n(relative $L^2$, velocity vector)")
    left.set_ylim(0, 1.3)
    left.grid(axis="x", visible=False)
    left.legend(fontsize=8, loc="upper center", ncols=2)
    top = max(1.05, max(r["evaluation"]["velocity_rel_l2"] for r in runs) * 1.05)
    right.plot([0, top], [0, top], color=MUTED, lw=1, ls=(0, (2, 2)))
    right.text(0.64, 0.72, "equal distance", ha="right", fontsize=8, color=MUTED)
    right.set_xlim(0, top)
    right.set_ylim(0, 1.05)
    right.set_xlabel("Error against the reference (relative $L^2$)")
    right.set_ylabel("Distance to the fitted lid layer")
    for re in reynolds:
        right.plot([], [], "o", color=colours[re], label=f"Re = {re}")
    right.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loss(records: dict, path: Path) -> None:
    runs = _runs(records)
    colours = reynolds_colours(sorted({r["reynolds"] for r in runs}))
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    seen = set()
    values = []
    for r in runs:
        a = r["loss"]["network"]["loss"]
        # where eps is not resolved, the smoothest lid layer within its 1% interval (the best-fit eps is set by the bound)
        smooth = r["loss"].get("smoothest_member_within_eps_interval")
        b = smooth["loss"]["loss"] if smooth else r["loss"]["fitted_lid_layer"]["loss"]
        values += [a, b]
        key = (r["study"], r["reynolds"])
        ax.plot(a, b, MARKERS[r["study"]], color=colours[r["reynolds"]], mfc="white" if r["constant_field"] else colours[r["reynolds"]],
                label=f"Re = {r['reynolds']}, {LABELS[r['study']][0].lower() + LABELS[r['study']][1:]}" if key not in seen else None)
        seen.add(key)
    lo, hi = min(values) / 2, max(values) * 2
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=(0, (2, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Loss of the trained network")
    ax.set_ylabel("Loss of its fitted lid-layer field")
    ax.set_title("Same collocation points for both. Below the line: the lid layer scores lower.\nWhere eps is not resolved: the smoothest member within its 1% interval.", fontsize=8.5, color=MUTED)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_all(records_path: Path, out: Path) -> list[Path]:
    records = json.loads(Path(records_path).read_text())
    with np.load(Path(records_path).with_name("lid_layer_fields.npz")) as f:
        fields = {k: f[k] for k in f.files}
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / f"lid_layer_{name}.png" for name in ("fields", "fields_reduced", "centrelines", "thickness", "discrepancy", "loss")}
    plot_fields(records, fields, paths["fields"], study="full")
    plot_fields(records, fields, paths["fields_reduced"], study="local")
    plot_centrelines(records, fields, paths["centrelines"])
    plot_thickness(records, paths["thickness"])
    plot_discrepancy(records, paths["discrepancy"])
    plot_loss(records, paths["loss"])
    return list(paths.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "results" / "audit" / "lid_layer_fits.json")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    for path in plot_all(args.records, args.out):
        print(path)


if __name__ == "__main__":
    main()
