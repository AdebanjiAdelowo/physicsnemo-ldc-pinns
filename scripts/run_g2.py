"""Run the G2 pilot: supervised initialisations, their gates, and the PINN continuations.

    python scripts/run_g2.py --probe                      # timing probe and runtime projection only
    python scripts/run_g2.py                              # pretraining, gates, then all continuations
    python scripts/run_g2.py --stage init                 # pretraining and gates only
    python scripts/run_g2.py --stage continuation --strategies reference
    python scripts/run_g2.py --config g2_r1 --stage reuse   # G2-R1: copy and re-gate a reused initialisation only

Arguments after the options are Hydra overrides of ``configs/g2_pilot.yaml``. Outputs go to
``<root>/runs/g2_pilot/re<Re>_seed<seed>/<strategy>/{init,continuation}``. A finished stage
holds a ``DONE`` file and a ``SHA256SUMS`` manifest; a stage whose manifest verifies is skipped,
and an unfinished stage is restarted from its beginning (there is no resumption inside a stage).

G2-R1 (``--config g2_r1``): the initialisations listed under ``g2.reuse_init`` are copied from an
earlier stage after their manifest and the configured SHA-256 of ``init.pt`` verify, and their gates
are recomputed; only ``g2.pretrain_strategies`` are pretrained; with ``g2.lid_layer_pressure_target:
projected`` the lid-layer pressure target is the least-squares projection of ``g*``.

Exit status 0: finished. 2: a gate failed, no continuation was run. 3: the projection exceeds
``--budget-hours``.
"""

import argparse
import copy
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from _bootstrap import ROOT
from omegaconf import OmegaConf

from pinn_cavity import engine, g2
from pinn_cavity.config import load_config
from pinn_cavity.equations import viscosity
from pinn_cavity.provenance import collect_metadata


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(stage: Path) -> None:
    files = sorted(p for p in stage.rglob("*") if p.is_file() and p.name not in {"SHA256SUMS", "DONE"})
    (stage / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(stage).as_posix()}\n" for p in files))
    (stage / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")


def verified(stage: Path) -> bool:
    manifest = stage / "SHA256SUMS"
    if not (stage / "DONE").exists() or not manifest.exists():
        return False
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if not (stage / name).exists() or sha256(stage / name) != digest:
            return False
    return True


def initial_model(cfg, seed: int, device):
    """The initial weights of ``engine.train_run`` for this seed (initialised on CPU, then moved)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    return engine.build_model(cfg).to(device)


def target_for(strategy: str, cfg, reynolds: int, reference: dict):
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    nu = viscosity(reynolds, lid, width)
    if strategy == "reference":
        return g2.reference_target(reference, nu)
    if strategy == "lid_layer":
        t = cfg.g2.lid_layer_target
        args = (reference, width, lid, t.delta_over_width * width, t.eps_over_width * width, nu)
        mode = cfg.g2.get("lid_layer_pressure_target", "momentum")
        if mode == "projected":
            return g2.projected_lid_layer_target(*args, int(cfg.g2.projection.refine))
        if mode != "momentum":
            raise ValueError(f"g2.lid_layer_pressure_target must be momentum or projected, got {mode!r}")
        return g2.lid_layer_target(*args)
    return None


def pretrain_strategies(cfg) -> list[str]:
    value = cfg.g2.get("pretrain_strategies", None)
    return ["reference", "lid_layer"] if value is None else list(value)


def gated_strategies(cfg) -> list[str]:
    """The initialisations whose gates must pass before any continuation (G2-R2: the reference one only)."""
    value = cfg.g2.get("gated_strategies", None)
    return ["reference", "lid_layer"] if value is None else list(value)


def reuse_stage(cfg, strategy, reynolds, reference, device, source: Path, expected_sha: str, stage: Path) -> dict:
    """Copy a finished initialisation of an earlier run after its checksums verify, and gate it again under ``cfg``."""
    if not verified(source):
        raise SystemExit(f"reused initialisation {source} is missing or its manifest does not verify")
    digest = sha256(source / "init.pt")
    if digest != expected_sha:
        raise SystemExit(f"reused {source / 'init.pt'} has SHA-256 {digest}, expected {expected_sha}")
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "init.pt", stage / "init.pt")
    if sha256(stage / "init.pt") != expected_sha:
        raise SystemExit("the copied checkpoint does not match its source")
    for name, new in (("gates.json", "gates_original_protocol.json"), ("pretrain.json", "pretrain.json"),
                      ("pretrain_history.csv", "pretrain_history.csv"), ("SHA256SUMS", "SHA256SUMS_source")):
        shutil.copy2(source / name, stage / new)
    model, _ = g2.load_model_state(cfg, stage / "init.pt", device)
    tick = time.perf_counter()
    ok, report = g2.gate_report(model, strategy, cfg, reynolds, reference, target_for(strategy, cfg, reynolds, reference), device, full=True)
    seconds = time.perf_counter() - tick
    g2.write_record(stage / "gates.json", {"strategy": strategy, "passed": ok, "amendment": cfg.g2.get("amendment"), **report})
    g2.write_record(stage / "reuse.json", {"source": str(source),
                                          "init_sha256": digest, "gate_seconds": seconds, "device": str(device)})
    print(f"[reuse] {strategy}: {source} verified, gates {'PASS' if ok else 'FAIL'} {report['checks']}", flush=True)
    write_manifest(stage)
    return {"passed": ok}


def check_lid_layer_target(cfg, reynolds: int) -> dict:
    """The configured target must equal the pre-registered rule applied to the G7 records."""
    records = ROOT / "results" / "audit" / "lid_layer_fits.json"
    if not records.exists():
        return {"checked": False, "reason": "G7 records not present"}
    rule = g2.select_lid_layer_target(json.loads(records.read_text()), reynolds)
    t = cfg.g2.lid_layer_target
    if abs(rule["delta_over_width"] - t.delta_over_width) > 1e-12 or abs(rule["eps_over_width"] - t.eps_over_width) > 1e-12:
        raise SystemExit(f"configured lid-layer target {dict(t)} differs from the pre-registered rule {rule}")
    return {"checked": True, **rule}


def pretrain_stage(cfg, strategy, reynolds, seed, reference, device, stage: Path) -> dict:
    model = initial_model(cfg, seed, device)
    target = target_for(strategy, cfg, reynolds, reference)

    def gate_fn(m, step):
        ok, rec = g2.gate_report(m, strategy, cfg, reynolds, reference, target, device, full=False)
        print(f"[gate] {strategy} step {step}: {'pass' if ok else 'fail'} {rec['checks']}", flush=True)
        return ok, {"checks": rec["checks"], "field": rec["field"], **({"derivatives": rec["derivatives"]} if "derivatives" in rec else {})}

    if "projection" in target:
        stage.mkdir(parents=True, exist_ok=True)
        g2.write_record(stage / "projection.json", target["projection"])
        np.savez_compressed(stage / "pressure_target.npz", gx=target["gx"].astype(np.float32), gy=target["gy"].astype(np.float32),
                            gx_momentum=target["gx_momentum"].astype(np.float32), p=target["p"].astype(np.float32))
    info = g2.pretrain(cfg, model, target, device, stage, seed, gate_fn=gate_fn)
    ok, report = g2.gate_report(model, strategy, cfg, reynolds, reference, target, device, full=True)
    g2.save_state(stage / "init.pt", model, step=info["steps"], device=device,
                  extra={"pretrain_optimizer": info.pop("optimizer_state"), "pretrain_scheduler": info.pop("scheduler_state")})
    g2.write_record(stage / "pretrain.json", info)
    g2.write_record(stage / "gates.json", {"strategy": strategy, "passed": ok, **report})
    print(f"[gates] {strategy}: {'PASS' if ok else 'FAIL'} after {info['steps']} steps ({info['seconds'] / 60:.1f} min) {report['checks']}", flush=True)
    write_manifest(stage)
    return {"passed": ok, **info}


def random_init_stage(cfg, reynolds, seed, reference, device, stage: Path) -> None:
    model = initial_model(cfg, seed, device)
    _, report = g2.gate_report(model, "random", cfg, reynolds, reference, None, device, full=True)
    g2.save_state(stage / "init.pt", model, step=0, device=device)
    g2.write_record(stage / "gates.json", {"strategy": "random", "passed": True, "note": "no gate for the random initialisation", **report})
    write_manifest(stage)


def continuation_stage(cfg, strategy, reynolds, seed, reference, device, init: Path, stage: Path) -> None:
    model, _ = g2.load_model_state(cfg, init / "init.pt", device)
    info = g2.continue_pinn(cfg, reynolds, seed, model, stage, device, reference)
    info["strategy"] = strategy
    info["init_sha256"] = sha256(init / "init.pt")
    g2.write_record(stage / "continuation.json", info)
    print(f"[continuation] {strategy}: {info['steps']} steps, {info['seconds'] / 60:.1f} min, final loss {info['final_loss']:.3e}", flush=True)
    write_manifest(stage)


def probe(cfg, reynolds, seed, reference, device, out: Path, budget_hours: float) -> dict:
    """Seconds per step of pretraining and continuation, the cost of a gate check, and the projection."""
    b = cfg.g2.budget
    result = {"device": str(device), "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    trained = pretrain_strategies(cfg)
    for strategy in trained:
        model = initial_model(cfg, seed, device)
        target = target_for(strategy, cfg, reynolds, reference)
        info = g2.pretrain(cfg, model, target, device, out / strategy, seed, steps=int(b.probe_pretrain_steps))
        tick = time.perf_counter()
        g2.gate_report(model, strategy, cfg, reynolds, reference, target, device, full=False)
        quick = time.perf_counter() - tick
        tick = time.perf_counter()
        g2.gate_report(model, strategy, cfg, reynolds, reference, target, device, full=True)
        full = time.perf_counter() - tick
        result[strategy] = {"pretrain_seconds_per_step": info["seconds_per_step"], "pretrain_peak_memory_mb": info["peak_memory_mb"],
                            "gate_check_seconds": quick, "full_gate_seconds": full}
    short = copy.deepcopy(cfg)
    OmegaConf.update(short, "training.steps", int(b.probe_continuation_steps))
    OmegaConf.update(short, "g2.continuation.full_state_steps", [0])
    model = initial_model(cfg, seed, device)
    info = g2.continue_pinn(short, reynolds, seed, model, out / "continuation", device, reference)
    result["continuation"] = {"seconds_per_step": info["seconds_per_step"], "peak_memory_mb": info["peak_memory_mb"]}
    p = cfg.g2.pretrain
    checks = int(p.max_steps) // int(p.check_every)
    pre = sum(int(p.max_steps) * result[s]["pretrain_seconds_per_step"] + checks * result[s]["gate_check_seconds"] + result[s]["full_gate_seconds"]
              for s in trained)
    n_cont = len(cfg.g2.strategies)
    cont = n_cont * int(cfg.training.steps) * result["continuation"]["seconds_per_step"] * 1.15  # 15% for tracking and checkpoints
    result["projection_hours"] = {"pretraining_worst_case": pre / 3600, "continuation": cont / 3600, "overhead": float(b.overhead_hours),
                                  "total_worst_case": (pre + cont) / 3600 + float(b.overhead_hours)}
    result["budget_hours"] = budget_hours
    result["fits"] = result["projection_hours"]["total_worst_case"] <= budget_hours
    g2.write_record(out / "probe.json", result)
    return result


def strategy_list(text: str) -> list[str]:
    names = [s for s in text.split(",") if s]
    unknown = set(names) - set(g2.STRATEGIES)
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"strategies must be among {g2.STRATEGIES}, got {text!r}")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="g2_pilot")
    parser.add_argument("--probe", action="store_true", help="timing probe and projection only")
    parser.add_argument("--strategies", type=strategy_list, default=None, help="comma-separated, e.g. reference,random")
    parser.add_argument("--stage", choices=("all", "init", "continuation", "reuse"), default="all",
                        help="init: pretraining, gates and the random initialisation; continuation: requires both gates passed; "
                             "reuse: only the initialisations of g2.reuse_init")
    parser.add_argument("--budget-hours", type=float, default=None, help="hours left for this command (default: g2.budget.gpu_hours)")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    engine.validate_study(cfg)
    device = engine.resolve_device(cfg.device)
    (reynolds,), (seed,) = cfg.study.reynolds, cfg.study.seeds
    reference = engine.load_reference(cfg, int(reynolds), args.root)
    base = args.root / cfg.output_dir / engine.run_name(int(reynolds), int(seed))
    base.mkdir(parents=True, exist_ok=True)
    budget = args.budget_hours if args.budget_hours is not None else float(cfg.g2.budget.gpu_hours)

    if args.probe:
        result = probe(cfg, int(reynolds), int(seed), reference, device, base.parent / "probe", budget)
        print(json.dumps({k: result[k] for k in ("projection_hours", "budget_hours", "fits")}, indent=1))
        first = (pretrain_strategies(cfg) or [None])[0]
        pre = (f"pretraining ({first}) {result[first]['pretrain_seconds_per_step'] * 1e3:.1f} ms/step, " if first else "no pretraining, ")
        print(f"PROBE: {result.get('gpu_name')} {pre}"
              f"continuation {result['continuation']['seconds_per_step'] * 1e3:.1f} ms/step, peak "
              f"{max((result[first]['pretrain_peak_memory_mb'] or 0) if first else 0, result['continuation']['peak_memory_mb'] or 0):.0f} MB; "
              f"PROJECTION {result['projection_hours']['total_worst_case']:.2f} h of {budget:.2f} h")
        sys.exit(0 if result["fits"] else 3)

    metadata = collect_metadata(device)
    metadata["config"] = OmegaConf.to_container(cfg, resolve=True)
    metadata["lid_layer_target_rule"] = check_lid_layer_target(cfg, int(reynolds))
    metadata["reference_file"] = str(reference["file"])
    g2.write_record(base / f"metadata_{time.strftime('%Y%m%dT%H%M%S')}.json", metadata)

    strategies = list(args.strategies or cfg.g2.strategies)
    status = {}
    reuse = cfg.g2.get("reuse_init", None) or {}
    trained = pretrain_strategies(cfg)
    gated = gated_strategies(cfg)
    for strategy in gated:
        if strategy not in reuse and strategy not in trained:
            raise SystemExit(f"{strategy}: neither pretrained (g2.pretrain_strategies) nor reused (g2.reuse_init)")
    if set(strategies) - set(gated) - {"random"}:
        raise SystemExit(f"strategies {strategies} include an ungated initialisation; gated: {gated}")
    for strategy in gated:
        stage = base / strategy / "init"
        if strategy in reuse and not verified(stage):
            status[strategy] = reuse_stage(cfg, strategy, int(reynolds), reference, device, args.root / reuse[strategy].path,
                                           reuse[strategy].init_sha256, stage)["passed"]
            continue
        if args.stage == "reuse":
            if strategy in reuse:
                status[strategy] = json.loads((stage / "gates.json").read_text())["passed"]
            continue
        if verified(stage):
            status[strategy] = json.loads((stage / "gates.json").read_text())["passed"]
            print(f"[skip] {strategy} init verified, gates {'PASS' if status[strategy] else 'FAIL'}", flush=True)
        elif args.stage in ("all", "init"):
            status[strategy] = pretrain_stage(cfg, strategy, int(reynolds), int(seed), reference, device, stage)["passed"]
        else:
            status[strategy] = False
            print(f"[missing] {strategy} init has not been run or does not verify", flush=True)
    if args.stage == "reuse":
        print(f"G2 REUSE COMPLETE {status}", flush=True)
        sys.exit(0 if all(status.values()) else 2)
    # every continuation needs every gated initialisation to pass (pilot and R1: B and C; R2: B)
    if not all(status.values()):
        (base / "GATES_FAILED").write_text(json.dumps(status) + "\n")
        print(f"GATES FAILED {status}: no continuation is run.", flush=True)
        sys.exit(2)
    if not verified(base / "random" / "init"):
        random_init_stage(cfg, int(reynolds), int(seed), reference, device, base / "random" / "init")
    if args.stage == "init":
        print("G2 INIT COMPLETE", flush=True)
        return
    for strategy in strategies:
        stage = base / strategy / "continuation"
        if verified(stage):
            print(f"[skip] {strategy} continuation verified", flush=True)
            continue
        continuation_stage(cfg, strategy, int(reynolds), int(seed), reference, device, base / strategy / "init", stage)
    print("G2 RUN COMPLETE", flush=True)


if __name__ == "__main__":
    main()
