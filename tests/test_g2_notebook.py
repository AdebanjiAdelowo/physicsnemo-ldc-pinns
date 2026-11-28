"""Static checks of the G2 Kaggle launcher; it cannot be executed without a CUDA session."""

import ast
import json
import re
import subprocess
import sys

from pinn_cavity.config import REPO_ROOT

NOTEBOOK = REPO_ROOT / "kaggle" / "run_g2.ipynb"


def _code():
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_cells_parse_and_have_no_stored_output():
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []


def test_defaults_are_a_probe_of_a_pinned_commit_of_this_repository():
    first = _code()[0]
    assert re.search(r'^MODE = "PROBE_ONLY"', first, re.M)
    assert 'fullmatch(r"[0-9a-f]{40}", REF)' in first
    url = re.search(r'^repository-code: "(.+)"$', (REPO_ROOT / "CITATION.cff").read_text(), re.M).group(1)
    assert f'REPO_URL = "{url}.git"' in first
    assert "BUDGET_HOURS = 3.0" in first


def test_order_of_steps_and_guards():
    text = "\n".join(_code())
    assert "uv sync --frozen" in text and text.index('os.environ["MPLBACKEND"] = "Agg"') < text.index("pytest -q")
    assert text.index("pytest -q") < text.index("run_g2.py --root /tmp/g2-smoke") < text.index("run_g2.py --probe")
    assert text.index("run_g2.py --probe") < text.index("--stage init") < text.index("--stage continuation")
    pilot = next(c for c in _code() if "--stage init" in c)
    # nothing beyond the probe runs in the default mode, the budget is checked first, and continuations need the gates
    assert pilot.index('if MODE == "PROBE_ONLY":') < pilot.index("--stage init")
    assert pilot.index("> hours_left()") < pilot.index("--stage init")
    assert pilot.index("if rc == 2:") < pilot.index("--stage continuation")
    assert "CONT_HOURS > hours_left()" in pilot and "Nothing was reduced" in pilot
    assert pilot.count("pack(") >= 3


def test_smoke_overrides_parse_and_touch_only_existing_keys():
    from pinn_cavity.config import load_config

    smoke = next(c for c in _code() if "SMOKE = (" in c)
    namespace = {}
    exec(smoke[smoke.index("SMOKE = ("):smoke.index("sh(f\"{PY} scripts/run_g2.py --root")], namespace)
    cfg = load_config("g2_pilot", namespace["SMOKE"].split())
    assert cfg.device == "cuda" and cfg.model.num_layers == 2


def test_prepare_kernel_sets_only_the_first_cell(tmp_path):
    ref = "a" * 40
    subprocess.run([sys.executable, str(REPO_ROOT / "kaggle" / "prepare_g2_kernel.py"), "--ref", ref, "--mode", "PILOT", "--out", str(tmp_path)], check=True)
    nb = json.loads((tmp_path / "run_g2.ipynb").read_text())
    original = json.loads(NOTEBOOK.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert f'REF = "{ref}"' in "".join(code[0]["source"]) and 'MODE = "PILOT"' in "".join(code[0]["source"])
    assert [c["source"] for c in nb["cells"][2:]] == [c["source"] for c in original["cells"][2:]]
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"] and meta["code_file"] == "run_g2.ipynb"
