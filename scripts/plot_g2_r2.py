"""Generate R2 figures from the committed CPU records."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _bootstrap import ROOT

TERMS = ("continuity", "momentum_x", "momentum_y", "u_no_slip", "v_no_slip", "u_lid", "v_lid")
COLORS = ("#0072B2", "#D55E00")
LABELS = ("A · random", "B · reference start")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def generate(records, out, g7_csv):
    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(records / "verified_checkpoints.csv")
    intervals = json.loads((records / "independent_verification.json").read_text())
    groups = [[row for row in rows if row["strategy"] == key] for key in ("random", "reference")]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    def series(ax, key, label, reference=None, log=False):
        for group, color, name in zip(groups, COLORS, LABELS):
            ax.plot([int(r["step"]) for r in group], [float(r[key]) for r in group],
                    ".-", color=color, label=name)
        if reference is not None:
            ax.legend()
            ax.axhline(reference, color="0.5", linestyle="--", linewidth=1)
        if log:
            ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 10, 100, 1000, 5000], ["0", "10", "100", "1000", "5000"])
        ax.set_xlim(-0.2, 5700)
        ax.set(xlabel="Continuation step", ylabel=label)
        ax.grid(alpha=0.16)

    for name, key, label in [
        ("reference_error", "velocity_rel_l2", "Relative velocity error"),
        ("objective", "loss", "Original PINN loss (25 draws)"),
        ("recirculation", "psi_min_over_reference", "Streamfunction minimum / reference"),
        ("vertical_velocity", "v_rms_over_lid", "Vertical velocity RMS / U"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
        series(ax, key, label, 0.30 if name == "reference_error" else None, log=name == "objective")
        ax.legend()
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained", sharey=True)
    series(axes[0], "lid_layer_distance", "Relative vector discrepancy", log=True)
    series(axes[1], "vector_discrepancy_rel_l2", "", log=True)
    axes[0].set_title("129-node fit, 513-node score")
    axes[1].set_title("513-node G7 fit and score")
    axes[0].legend()
    save(fig, "lid_layer_distance")

    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for ax, term in zip(axes.flat, TERMS):
        series(ax, term, term.replace("_", " "), log=True)
    axes.flat[0].legend()
    axes.flat[-1].set_visible(False)
    save(fig, "loss_components")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for ax, key, parameter in zip(axes, ("delta", "epsilon"), ("delta", "eps")):
        series(ax, "full_" + key, f"{key} / L", log=True)
        for group, arm, color in zip(groups, ("A", "B"), COLORS):
            for row in group:
                step = row["step"]
                fit = intervals["fits"][arm][step]
                low, high = fit["profiles"][parameter]["interval_over_width"]
                ax.vlines(int(step), low, high, color=color, alpha=0.35, linewidth=1.5)
                if fit["identifiability"][parameter] != "identified" or not fit["converged"]:
                    ax.scatter(int(step), float(row["full_" + key]), edgecolor=color, facecolor="white", zorder=5)
        ax.axhline(1 / 512, color="0.5", linestyle="--", linewidth=1)
    axes[0].legend()
    axes[1].set_title("Open markers indicate unresolved parameters", fontsize=9)
    save(fig, "fit_parameters")

    with np.load(records / "verified_fields.npz", allow_pickle=False) as fields:
        width = float(np.ptp(fields["x_full"]))
        x, y = fields["x"] / width, fields["y"] / width
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained", sharex=True, sharey=True)
        tags = [f"{arm}_{step}" for arm in ("A", "B") for step in (0, 10, 5000)]
        limit = max(np.hypot(fields[tag + "_u"], fields[tag + "_v"]).max() for tag in tags)
        for ax, tag in zip(axes.flat, tags):
            speed = np.hypot(fields[tag + "_u"], fields[tag + "_v"])
            mesh = ax.pcolormesh(x, y, speed.T, vmin=0, vmax=limit, cmap="viridis", shading="nearest")
            ax.set(title=tag.replace("_", " · step "), aspect="equal")
        fig.supxlabel("x / L")
        fig.supylabel("y / L")
        fig.colorbar(mesh, ax=axes, label="Speed / U")
        save(fig, "velocity_fields")

        fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained", sharex=True, sharey=True)
        tags = ("reference", "B_0", "A_5000", "B_5000")
        names = ("Reference", "B · step 0", "A · step 5000", "B · step 5000")
        for ax, tag, label in zip(axes, tags, names):
            ax.streamplot(x, y, fields[tag + "_u"].T, fields[tag + "_v"].T, density=1.1, color="#285F84")
            ax.set(title=label, aspect="equal", xlabel="x / L")
        axes[0].set_ylabel("y / L")
        save(fig, "streamlines")

        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
        for tag, label, color, style in zip(tags, names, ("black", COLORS[1], *COLORS), ("-", "--", "-", "-")):
            axes[0].plot(fields[tag + "_u_centre"], fields["y_full"] / width, style, color=color, label=label)
            axes[1].plot(fields["x_full"] / width, fields[tag + "_v_centre"], style, color=color)
        axes[0].set(xlabel="u / U at x = 0", ylabel="y / L")
        axes[1].set(xlabel="x / L", ylabel="v / U at y = 0")
        axes[0].legend()
        save(fig, "centerlines")

    samples = [r for r in read_csv(records / "paired_draws.csv") if r["checkpoint"].startswith("B")]
    fig, ax = plt.subplots(figsize=(6.2, 3.4), layout="constrained")
    for i, seed in enumerate(("3000", "3001")):
        sample = {(r["draw"], r["checkpoint"]): float(r["loss"]) for r in samples if r["seed"] == seed}
        difference = np.array([sample[draw, "B5000"] - initial
                               for (draw, name), initial in sample.items() if name == "B0"]) * 1e4
        ax.scatter(difference, i + np.linspace(-0.15, 0.15, len(difference)), s=9, alpha=0.35, color=COLORS[i])
        ax.errorbar(difference.mean(), i, xerr=difference.std(ddof=1) / np.sqrt(len(difference)),
                    marker="D", color="black", capsize=4, zorder=5)
    ax.axvline(0, color="0.5", linestyle="--")
    ax.set(yticks=[0, 1], yticklabels=["Seed 3000", "Seed 3001"], xlabel="Final minus initial B loss (× 10⁻⁴)")
    save(fig, "paired_loss")

    fig, ax = plt.subplots(figsize=(6, 3.7), layout="constrained")
    prior = [r for r in read_csv(g7_csv) if r["reynolds"] == "400" and r["study"] in ("local", "full")]
    for study, label, marker in (("local", "Reduced budget · G7 fits", "s"), ("full", "Upstream budget (G1) · G7 fits", "^")):
        subset = [r for r in prior if r["study"] == study]
        ax.scatter([float(r["velocity_rel_l2"]) for r in subset],
                   [float(r["vector_discrepancy_rel_l2"]) for r in subset], marker=marker, label=label, color="0.5")
    for group, color, name in zip(groups, COLORS, LABELS):
        for row, marker in ((group[0], "o"), (group[-1], "D")):
            ax.scatter(float(row["velocity_rel_l2"]), float(row["vector_discrepancy_rel_l2"]),
                       color=color, marker=marker, label=f"{name} · step {row['step']}")
    ax.set(xlabel="Relative velocity error", ylabel="G7 vector discrepancy")
    ax.legend(fontsize=8, loc="best")
    save(fig, "g1_g7_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "results/g2/r2")
    parser.add_argument("--out", type=Path, default=ROOT / "figures/g2/r2")
    args = parser.parse_args()
    generate(args.records, args.out, ROOT / "results/audit/lid_layer_fits.csv")


if __name__ == "__main__":
    main()
