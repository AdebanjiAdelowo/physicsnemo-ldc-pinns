"""Write a private Kaggle kernel that runs ``run_g2.ipynb`` for one commit.

    python kaggle/prepare_g2_kernel.py --ref <40-character SHA> --mode PILOT --out /tmp/kernel-g2
    kaggle kernels push -p /tmp/kernel-g2

The tracked notebook is not modified: the kernel directory gets a copy in which only the
settings of the first code cell are replaced, plus ``kernel-metadata.json`` (private, GPU and
internet on). Outputs are downloaded afterwards with ``kaggle kernels output <id> -p <dir>``.
"""

import argparse
import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent / "run_g2.ipynb"


def parametrise(cell: str, settings: dict) -> str:
    for name, value in settings.items():
        cell, n = re.subn(rf"^{name} = [^#\n]*?(\s*#|$)", rf"{name} = {value}\1", cell, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"setting {name} not found in the first code cell of {NOTEBOOK}")
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True, help="full commit SHA, pushed to GitHub")
    parser.add_argument("--mode", choices=("PROBE_ONLY", "PILOT", "RESUME"), default="PROBE_ONLY")
    parser.add_argument("--budget-hours", type=float, default=3.0)
    parser.add_argument("--user", default="adebanjiadelowo")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.ref):
        raise SystemExit("--ref must be a full 40-character commit SHA")
    nb = json.loads(NOTEBOOK.read_text())
    first = next(c for c in nb["cells"] if c["cell_type"] == "code")
    settings = {"REF": f'"{args.ref}"', "MODE": f'"{args.mode}"', "BUDGET_HOURS": str(args.budget_hours)}
    first["source"] = parametrise("".join(first["source"]), settings).splitlines(keepends=True)
    slug = f"physicsnemo-ldc-pinns-g2-{args.mode.lower().replace('_', '-')}-{args.ref[:7]}"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_g2.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    metadata = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": "run_g2.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata["id"])


if __name__ == "__main__":
    main()
