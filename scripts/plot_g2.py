"""Figures of the G2 pilot from its records alone (``results/g2/pilot``)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from _bootstrap import ROOT

from pinn_cavity import engine
from pinn_cavity.plotting import INK, MUTED, plt

STYLE = {"random": ("#52514e", "o", "A: random start"), "reference": ("#1c5cab", "s", "B: reference start"),
         "lid_layer": ("#c2410c", "^", "C: lid-layer start")}
ORDER = ("random", "reference", "lid_layer")


def load(records_dir: Path, report_name: str = "g2_pilot.json"):
    report = json.loads((records_dir / report_name).read_text())
    with open(records_dir / "trajectories.csv") as f:
        rows = list(csv.DictReader(f))
    traj = {}
    for r in rows:
        traj.setdefault(r["strategy"], []).append({k: (float(v) if k != "strategy" and v not in ("", "None") else v) for k, v in r.items()})
    with np.load(records_dir / "fields.npz") as f:
        fields = {k: f[k] for k in f.files}
    return report, traj, fields


def plot_trajectories(traj: dict, report: dict, path: Path) -> None:
    panels = [("velocity_rel_l2", "Error against the reference", False), ("lid_layer_distance", "Distance to the closest lid-layer field", False),
              ("loss", "Loss of the example (25 draws)", True), ("psi_min_over_reference", r"$\psi_{\min}$ / reference", False)]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    for ax, (key, title, log) in zip(axes.ravel(), panels):
        for s in ORDER:
            if s in traj:
                c, m, label = STYLE[s]
                ax.plot([r["step"] for r in traj[s]], [r[key] for r in traj[s]], color=c, marker=m, ms=4, label=label)
        ax.set_title(title)
        ax.set_xlabel("Continuation step")
        if log:
            ax.set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loss_terms(report: dict, path: Path) -> None:
    strategies = [s for s in ORDER if s in report["strategies"]]
    fig, axes = plt.subplots(1, len(strategies), figsize=(4.0 * len(strategies), 3.8), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], strategies):
        h = report["strategies"][s]["minibatch_history"]
        for term in engine.LOSS_TERMS:
            vals = np.array(h[term], dtype=float)
            ax.plot(h["step"], np.where(vals > 0, vals, np.nan), lw=1.1, label=term)
        ax.set_yscale("log")
        ax.set_title(STYLE[s][2])
        ax.set_xlabel("Continuation step")
    axes[0, 0].set_ylabel("Minibatch loss term")
    axes[0, -1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_fields(fields: dict, report: dict, path: Path) -> None:
    strategies = [s for s in ORDER if f"{s}_initial_u" in fields]
    fig, axes = plt.subplots(len(strategies) + 1, 2, figsize=(7.6, 3.2 * (len(strategies) + 1)), squeeze=False)
    extent = (0, 1, 0, 1)

    def show(ax, u, v, title):
        im = ax.imshow(np.hypot(u, v).T, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=1)
        x = np.linspace(0, 1, u.shape[0])
        ax.streamplot(x, x, u.T, v.T, color="white", density=0.7, linewidth=0.5, arrowsize=0.5)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(False)
        return im

    im = show(axes[0, 0], fields["reference_u"], fields["reference_v"], "Reference, Re = 400")
    axes[0, 1].axis("off")
    for row, s in zip(axes[1:], strategies):
        for ax, tag, label in ((row[0], "initial", "step 0"), (row[1], "final", "step 5000")):
            if f"{s}_{tag}_u" in fields:
                im = show(ax, fields[f"{s}_{tag}_u"].astype(float), fields[f"{s}_{tag}_v"].astype(float), f"{STYLE[s][2]}, {label}")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="speed / U")
    fig.savefig(path)
    plt.close(fig)


def plot_centrelines(fields: dict, path: Path) -> None:
    s_y = fields["y_full"] / 0.1 + 0.5
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    left.plot(fields["reference_u_centre"], s_y, color=INK, lw=2.4, label="Reference")
    right.plot(s_y, fields["reference_v_centre"], color=INK, lw=2.4, label="Reference")
    for s in ORDER:
        if f"{s}_final_u_centre" in fields:
            c, _, label = STYLE[s]
            left.plot(fields[f"{s}_initial_u_centre"], s_y, color=c, lw=1.2, ls=(0, (2, 1.5)))
            left.plot(fields[f"{s}_final_u_centre"], s_y, color=c, label=f"{label}, step 5000")
            right.plot(s_y, fields[f"{s}_initial_v_centre"], color=c, lw=1.2, ls=(0, (2, 1.5)))
            right.plot(s_y, fields[f"{s}_final_v_centre"], color=c, label=f"{label}, step 5000")
    left.set_xlabel("$u/U$ on $x = L/2$")
    left.set_ylabel("$y/L$")
    right.set_xlabel("$x/L$")
    right.set_ylabel("$v/U$ on $y = L/2$")
    left.legend(fontsize=7.5, loc="lower right")
    left.set_title("Dashed: step 0", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_momentum(report: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for s in ORDER:
        p = report["strategies"].get(s, {}).get("principal", {})
        if not p:
            continue
        steps = sorted(int(k) for k in p)
        c, m, label = STYLE[s]
        left.plot(steps, [p[str(k) if str(k) in p else k]["derivatives_vs_reference"]["pressure_gradient_rel_l2"] for k in steps], color=c, marker=m, label=label)
        right.plot(steps, [p[str(k) if str(k) in p else k]["derivatives_vs_reference"]["momentum_ratio"] for k in steps], color=c, marker=m, label=label)
    left.set_title(r"$\nabla p$ against $-(u\cdot\nabla)u + \nu\Delta u$ of the reference", fontsize=9)
    right.set_title("Momentum residual / its advective-viscous part (network)", fontsize=9)
    for ax in (left, right):
        ax.set_xlabel("Continuation step")
        ax.set_yscale("log")
    left.set_ylabel("Relative $L^2$")
    left.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_all(records_dir: Path, out: Path, name: str = "g2_pilot") -> list[Path]:
    report, traj, fields = load(records_dir, f"{name}.json")
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"{name}_{k}.png" for k in ("trajectories", "loss_terms", "fields", "centrelines", "momentum")}
    plot_trajectories(traj, report, paths["trajectories"])
    plot_loss_terms(report, paths["loss_terms"])
    plot_fields(fields, report, paths["fields"])
    plot_centrelines(fields, paths["centrelines"])
    plot_momentum(report, paths["momentum"])
    return list(paths.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "results" / "g2" / "pilot")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--name", default="g2_pilot", choices=("g2_pilot", "g2_r1", "g2_r2"), help="report name and figure prefix")
    args = parser.parse_args()
    for p in plot_all(args.records, args.out, args.name):
        print(p)


if __name__ == "__main__":
    main()
