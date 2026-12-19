"""Gap G6: grid comparison on synthetic nested fields with a known error, no solve."""

import sys

import numpy as np
import pytest

from pinn_cavity.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
try:
    import compare_g6
finally:
    sys.path.remove(str(REPO_ROOT / "scripts"))


def field(n, order, amplitude=1.0):
    s = np.linspace(0.0, 1.0, n)
    x, y = np.meshgrid(s, s, indexing="ij")
    u = np.sin(np.pi * x) * np.cos(np.pi * y)
    return {"u": u * (1 + amplitude * (1 / (n - 1)) ** order), "v": 0.5 * u}


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("core", [False, True])
def test_order_and_error_of_the_second_finest_grid_are_recovered(order, core):
    out = compare_g6.successive([field(n, order) for n in (17, 33, 65, 129)], core)
    exact = compare_g6.velocity_difference(field(65, order), field(65, order, 0.0), 17, core)
    assert out["observed_orders"] == pytest.approx([order, order], abs=0.05)
    assert out["predicted_error_of_second_finest"] == pytest.approx(exact, rel=0.05)
    assert out["measured_error_of_second_finest"] == pytest.approx(exact, rel=0.05)


def test_identical_and_non_nested_grids():
    assert compare_g6.velocity_difference(field(33, 2, 0.0), field(65, 2, 0.0), 33, False) == pytest.approx(0.0, abs=1e-14)
    with pytest.raises(ValueError, match="nested"):
        compare_g6.velocity_difference(field(30, 2), field(65, 2), 17, False)
