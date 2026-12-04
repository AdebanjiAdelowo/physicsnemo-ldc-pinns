"""Regression checks for the CPU-only R2 records and figure pipeline."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from plot_g2_r2 import generate
from verify_g2_r2 import engine, summarize_pair


def test_paired_loss_uses_draw_identity_and_sample_standard_error():
    rows = []
    for label, totals in (("B0", [5, 6, 8]), ("B5000", [3, 5, 4])):
        for draw, value in enumerate(totals):
            terms = dict.fromkeys(engine.LOSS_TERMS, 0)
            terms["u_lid"] = value
            rows.append({"draw": draw, "checkpoint": label, "loss": value, **terms})
    result = summarize_pair(rows[::-1])
    assert result["mean"] == pytest.approx(-7 / 3)
    assert result["standard_error"] == pytest.approx(np.std([-2, -1, -4], ddof=1) / np.sqrt(3))
    assert result["terms"]["u_lid"] == pytest.approx(result["mean"])
    assert result["leave_one_draw_out_range"] == [-3.0, -1.5]
    with pytest.raises(ValueError, match="Unpaired draws"):
        summarize_pair(rows[:-1])


def test_r2_figures_reproduce_from_records(tmp_path):
    names = {
        "reference_error", "lid_layer_distance", "objective", "loss_components", "recirculation",
        "vertical_velocity", "velocity_fields", "streamlines", "centerlines", "fit_parameters",
        "paired_loss", "g1_g7_comparison",
    }
    generate(ROOT / "results/g2/r2", tmp_path, ROOT / "results/audit/lid_layer_fits.csv")
    assert {path.stem for path in tmp_path.glob("*.png")} == names
    # Compare independently on this environment. A different Matplotlib build may render different bytes.
    second = tmp_path / "second"
    generate(ROOT / "results/g2/r2", second, ROOT / "results/audit/lid_layer_fits.csv")
    for name in names:
        first_bytes = (tmp_path / f"{name}.png").read_bytes()
        assert first_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert hashlib.sha256(first_bytes).digest() == hashlib.sha256((second / f"{name}.png").read_bytes()).digest()


def test_recomputed_registered_metrics_and_complete_full_fits():
    import csv
    import json

    records = ROOT / "results/g2/r2"
    independent = json.loads((records / "independent_verification.json").read_text())
    registered = json.loads((records / "g2_r2.json").read_text())
    for key in ("E_A_final", "E_B_final", "D_B_initial", "D_B_final",
                "loss_B_final_minus_initial", "loss_B_difference_standard_error"):
        assert independent["classification"][key] == pytest.approx(
            registered["classification"][key], rel=1e-4, abs=1e-8
        )
    with (records / "verified_checkpoints.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    steps = [0, 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000, 5000]
    assert len(rows) == 22
    for arm, strategy in (("A", "random"), ("B", "reference")):
        assert [int(r["step"]) for r in rows if r["strategy"] == strategy] == steps
        assert set(map(int, independent["fits"][arm])) == set(steps)
        for fit in independent["fits"][arm].values():
            assert fit["nodes"] == 513**2
            assert fit["starts"] == 24
            assert set(fit["identifiability"]) == {"delta", "eps"}

    paired = independent["paired_loss"]
    assert sum(paired["terms"].values()) == pytest.approx(paired["mean"], abs=1e-12)
    assert paired["leave_one_draw_out_range"][1] < 0
    assert independent["paired_loss_seed_3001"]["mean"] < 0
    assert independent["classification"]["reading"].startswith("B:")
