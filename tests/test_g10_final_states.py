"""Collapse detection of scripts/g10_final_states.py on synthetic states and histories."""

import csv
import sys

from pinn_cavity import engine
from pinn_cavity.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
try:
    import g10_final_states as gfs
finally:
    sys.path.remove(str(REPO_ROOT / "scripts"))


def write_history(path, residuals):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", *engine.RESIDUALS])
        for k, r in enumerate(residuals):
            w.writerow([100 * k or 1, *([r] * len(engine.RESIDUALS))])
    return path


def test_constant_velocity_is_judged_on_the_field_not_on_the_pressure():
    assert gfs.constant_velocity({"output_spread": [0.0, 3e-11, 5.0]}, lid=1.0)
    assert not gfs.constant_velocity({"output_spread": [0.16, 1e-11, 0.0]}, lid=1.0)
    assert not gfs.constant_velocity({"output_spread": [0.0, 1e-3, 0.0]}, lid=1.0)


def test_vanished_residuals_ignores_the_initial_record_and_finds_the_event(tmp_path):
    # the untrained network has tiny residuals too, so the first record never counts
    out = gfs.vanished_residuals(write_history(tmp_path / "a.csv", [1e-15, 1e-4, 1e-5, 1e-15, 1e-21]))
    assert out == {"records": 2, "first_step": 300, "last_step_before": 200, "persists_to_the_end": True}


def test_vanished_residuals_without_an_event_and_with_a_recovery(tmp_path):
    none = gfs.vanished_residuals(write_history(tmp_path / "a.csv", [1e-15, 1e-4, 1e-9]))
    assert none == {"records": 0, "first_step": None, "last_step_before": None, "persists_to_the_end": False}
    back = gfs.vanished_residuals(write_history(tmp_path / "b.csv", [1e-15, 1e-4, 1e-15, 1e-4]))
    assert back["records"] == 1 and not back["persists_to_the_end"]
