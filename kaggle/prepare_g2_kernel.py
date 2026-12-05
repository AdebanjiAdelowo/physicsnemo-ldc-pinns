"""Write a private Kaggle kernel that runs ``run_g2.ipynb`` for one commit.

    python kaggle/prepare_g2_kernel.py --ref <40-character SHA> --mode PILOT --out /tmp/kernel-g2
    kaggle kernels push -p /tmp/kernel-g2

G2-R1: ``--notebook run_g2_r1.ipynb --mode R1 --kernel-source <user>/<pilot kernel>`` attaches the
output of the pilot kernel (its ``g2-init.zip`` holds the reused initialisation B). G2-R2 and G2-R3
(``--notebook run_g2_r3.ipynb --mode R3``) attach the same pilot kernel output. G2-R4
(``--notebook run_g2_r4.ipynb --mode R4``) fits B again and attaches no kernel output.

The tracked notebook is not modified: the kernel directory gets a copy in which only the
settings of the first code cell are replaced, plus ``kernel-metadata.json`` (private, GPU and
internet on). Outputs are downloaded afterwards with ``kaggle kernels output <id> -p <dir>``.
"""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "run_g2.ipynb"
SLUGS = {"run_g2.ipynb": "g2", "run_g2_r1.ipynb": "g2-r1", "run_g2_r2.ipynb": "g2-r2", "run_g2_r3.ipynb": "g2-r3", "run_g2_r4.ipynb": "g2-r4"}
MODE_NOTEBOOK = {"PILOT": "run_g2.ipynb", "R1": "run_g2_r1.ipynb", "R2": "run_g2_r2.ipynb", "R3": "run_g2_r3.ipynb", "R4": "run_g2_r4.ipynb"}


def parametrise(cell: str, settings: dict) -> str:
    for name, value in settings.items():
        cell, n = re.subn(rf"^{name} = [^#\n]*?(\s*#|$)", rf"{name} = {value}\1", cell, count=1, flags=re.MULTILINE)
        if n != 1:
            raise SystemExit(f"setting {name} not found in the first code cell of the notebook")
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True, help="full commit SHA, pushed to GitHub")
    parser.add_argument("--notebook", choices=tuple(SLUGS), default=NOTEBOOK.name)
    parser.add_argument("--mode", choices=("PROBE_ONLY", "PILOT", "R1", "R2", "R3", "R4", "RESUME"), default="PROBE_ONLY")
    parser.add_argument("--kernel-source", action="append", default=[], help="kernel whose output is attached as input (repeatable)")
    parser.add_argument("--budget-hours", type=float, default=3.0)
    parser.add_argument("--user", default="adebanjiadelowo")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.ref):
        raise SystemExit("--ref must be a full 40-character commit SHA")
    if args.mode in MODE_NOTEBOOK and MODE_NOTEBOOK[args.mode] != args.notebook:
        raise SystemExit(f"mode {args.mode} does not belong to {args.notebook}")
    notebook = HERE / args.notebook
    nb = json.loads(notebook.read_text())
    first = next(c for c in nb["cells"] if c["cell_type"] == "code")
    settings = {"REF": f'"{args.ref}"', "MODE": f'"{args.mode}"', "BUDGET_HOURS": str(args.budget_hours)}
    first["source"] = parametrise("".join(first["source"]), settings).splitlines(keepends=True)
    slug = f"physicsnemo-ldc-pinns-{SLUGS[args.notebook]}-{args.mode.lower().replace('_', '-')}-{args.ref[:7]}"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / args.notebook).write_text(json.dumps(nb, indent=1) + "\n")
    metadata = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": args.notebook, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": list(args.kernel_source), "model_sources": [],
    }
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata["id"])


if __name__ == "__main__":
    main()
