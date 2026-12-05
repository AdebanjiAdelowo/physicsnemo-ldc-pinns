"""Recompute the registered R2 reading and supplementary G7 fits on CPU.

``--config g2_r3`` applies the same checks to the G2-R3 replication (archives ``g2r3-*.zip``, records
``results/g2/r3``) and also requires its collocation stream and random start to differ from R2's.
``--config g2_r4`` does the same for G2-R4, whose B is fitted again: instead of the frozen B checksum it
requires the full 30 000-step pretraining record and a B that differs from the B of R2 and R3.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from _bootstrap import ROOT
from analyse_g2 import DEVICE, checkpoint_diagnostics, classify_r2
from fit_lid_layer import comparison
from run_g2 import initial_model, sha256, verified

from pinn_cavity import engine, g2, lid_layer_fit
from pinn_cavity.config import load_config
from pinn_cavity.equations import viscosity


def require(condition, message):
    if not condition:
        raise ValueError(message)


ARCHIVE_PREFIX = {"g2_r2": "g2r2", "g2_r3": "g2r3", "g2_r4": "g2r4"}


def check_b_origin(cfg, init, init_sha256, previous):
    """B is the frozen reused checkpoint (R2, R3) or, without ``g2.reuse_init`` (R4), a new full-length fit."""
    reuse = cfg.g2.get("reuse_init", None)
    if reuse is not None:
        require(init_sha256 == str(reuse.reference.init_sha256), "B frozen initial checksum")
        return
    # G2-R4: a new fit of the full length, gated only at its last step, unlike the B of the earlier runs
    pretrain = json.loads((init / "pretrain.json").read_text())
    steps_max = int(cfg.g2.pretrain.max_steps)
    require(pretrain["steps"] == pretrain["max_steps"] == steps_max and pretrain["passed_at"] == steps_max
            and [c["step"] for c in pretrain["checks"]] == [steps_max], "B pretraining length and gate checks")
    require(init_sha256 == sha256(init / "init.pt"), "B initial checksum")
    require(all(init_sha256 != str(r.b_init_sha256) for r in previous if "b_init_sha256" in r),
            "B repeats the initialisation of a replicated run")


def verify_archives(archives, root, config="g2_r2"):
    prefix = ARCHIVE_PREFIX[config]
    names = tuple(f"{prefix}-{stage}.zip" for stage in ("init", "random", "reference"))
    sums = dict(line.split("  ", 1)[::-1] for line in
                (archives / f"{prefix}-SHA256SUMS.txt").read_text().splitlines())
    require(set(sums) == set(names), "Unexpected archive manifest")
    stages = set()
    for name in names:
        require(sha256(archives / name) == sums[name], f"Bad archive checksum: {name}")
        with ZipFile(archives / name) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                relative = Path(member.filename)
                require(not relative.is_absolute() and ".." not in relative.parts
                        and relative.parts[:2] == ("runs", config), member.filename)
                require(sha256(root / relative) ==
                        hashlib.file_digest(archive.open(member), "sha256").hexdigest(), member.filename)
                if relative.name == "SHA256SUMS":
                    stages.add(root / relative.parent)
    require(len(stages) == 4 and all(verified(stage) for stage in stages), "Bad stage manifests")
    return sums


def paired_batches(cfg, reynolds, models, batches=100, seed=3000):
    """Reuse each sampled batch object across models and retain every weighted term."""
    torch.manual_seed(seed)
    cavity = engine.Cavity(cfg, DEVICE)
    physics = engine.build_physics(cfg, reynolds, DEVICE)
    rows = []
    for batch in range(batches):
        boundary = cavity.sample_boundary(2000, DEVICE)
        interior = cavity.sample_interior(4000, DEVICE)
        for label, model in models.items():
            terms = engine.loss_terms(model, physics, cavity, boundary, interior, cfg.problem.lid_velocity)
            values = {key: float(value.detach()) for key, value in terms.items()}
            rows.append({"draw": batch, "checkpoint": label, "loss": sum(values.values()), **values})
    return rows


def summarize_pair(rows, initial="B0", final="B5000"):
    a = {row["draw"]: row for row in rows if row["checkpoint"] == initial}
    b = {row["draw"]: row for row in rows if row["checkpoint"] == final}
    require(a.keys() == b.keys() and len(a) > 2, "Unpaired draws")
    keys = ("loss", *engine.LOSS_TERMS)
    estimates = {label: {key: float(np.mean([row[key] for row in table.values()])) for key in keys}
                 for label, table in ((initial, a), (final, b))}
    differences = np.array([b[draw]["loss"] - a[draw]["loss"] for draw in a])
    mean = float(differences.mean())
    leave_one_out = (differences.sum() - differences) / (len(differences) - 1)
    return {
        "estimates": estimates, "mean": mean,
        "standard_error": float(differences.std(ddof=1) / np.sqrt(len(differences))),
        "relative_mean": mean / estimates[initial]["loss"],
        "terms": {key: estimates[final][key] - estimates[initial][key] for key in engine.LOSS_TERMS},
        "leave_one_draw_out_range": [float(leave_one_out.min()), float(leave_one_out.max())],
        "negative_draws": int((differences < 0).sum()),
        "lag_one_draw_correlation": float(np.corrcoef(differences[:-1], differences[1:])[0, 1]),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recompute_checkpoint(job, config="g2_r2"):
    arm, strategy, step, path = job
    cfg = load_config(config, ["device=cpu"])
    reynolds = int(cfg.study.reynolds[0])
    reference = engine.load_reference(cfg, reynolds, ROOT)
    x, y = reference["x"], reference["y"]
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    nu = viscosity(reynolds, lid, width)
    target = g2.reference_target(reference, nu)
    model, state = g2.load_model_state(cfg, path, DEVICE)
    require(state["step"] == step and all(torch.isfinite(p).all() for p in model.parameters()), str(path))
    schedule = state["scheduler"]
    expected_lr = float(cfg.scheduler.initial_lr) * float(cfg.training.lr_decay_per_step)**step
    require(schedule["last_epoch"] == step and np.isclose(schedule["_last_lr"][0], expected_lr, rtol=1e-12, atol=0),
            f"{arm} scheduler at step {step}")
    require(all(int(values["step"]) == step for values in state["optimizer"]["state"].values()),
            f"{arm} Adam step counters at step {step}")
    row, extras = checkpoint_diagnostics(model, cfg, reynolds, reference, 25)
    row = {"strategy": strategy, "step": step, **row}
    u, v = (extras["pred"][key] for key in ("u", "v"))
    fit = lid_layer_fit.fit_lid_layer(x, y, u, width, lid)
    comp = comparison(u, v, fit, reference, width, lid)
    derivatives = g2.derivative_metrics(model, target, nu, width, lid, DEVICE,
                                        int(cfg.g2.gates.derivative_stride), float(cfg.g2.gates.wall_margin))
    fields = {}
    for key, field in (("u", u), ("v", v)):
        prefix = f"{arm}_{step}_{key}"
        fields[prefix] = field[::4, ::4].astype(np.float32)
        fields[f"{prefix}_centre"] = field[len(x) // 2, :] if key == "u" else field[:, len(y) // 2]
    rich = {
        **row, **comp, "full_delta": fit["delta_over_width"], "full_epsilon": fit["eps_over_width"],
        "delta_identifiability": fit["identifiability"]["delta"],
        "epsilon_identifiability": fit["identifiability"]["eps"],
        "fit_converged": fit["converged"], "constant_field": lid_layer_fit.is_constant_field(u, v, lid),
        **{f"derivative_{key}": value for key, value in derivatives.items() if isinstance(value, (int, float))},
    }
    print(arm, step, row["velocity_rel_l2"], comp["vector_discrepancy_rel_l2"], fit["identifiability"], flush=True)
    return row, rich, fit, fields


def recompute_paired(jobs, config="g2_r2"):
    cfg = load_config(config, ["device=cpu"])
    reynolds = int(cfg.study.reynolds[0])
    models = {f"{arm}{step}": g2.load_model_state(cfg, path, DEVICE)[0]
              for arm, _, step, path in jobs if step in (0, 5000)}
    registered = paired_batches(cfg, reynolds, models, batches=int(cfg.g2.r2_rules.loss_batches))
    repeat = paired_batches(cfg, reynolds, {k: models[k] for k in ("B0", "B5000")}, seed=3001)
    print("Paired draws completed", flush=True)
    return registered, repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--config", default="g2_r2", choices=tuple(ARCHIVE_PREFIX))
    parser.add_argument("--out", type=Path, default=None, help="default: results/g2/<r2|r3|r4>")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads per worker")
    parser.add_argument("--cache", type=Path, help="Trusted local directory for interrupted computation")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = args.config
    args.out = args.out or ROOT / "results/g2" / config.removeprefix("g2_")
    sums = verify_archives(args.archives, ROOT, config)
    cfg = load_config(config, ["device=cpu"])
    previous = g2.replications(cfg)
    reynolds, seed = int(cfg.study.reynolds[0]), int(cfg.study.seeds[0])
    reference = engine.load_reference(cfg, reynolds, ROOT)
    x, y = reference["x"], reference["y"]
    require(len(x) == len(y) == 513, "Unexpected reference grid")
    width, lid = float(cfg.problem.width), float(cfg.problem.lid_velocity)
    target = g2.reference_target(reference, viscosity(reynolds, lid, width))
    steps = g2.checkpoint_steps(cfg)
    base = ROOT / cfg.output_dir / engine.run_name(reynolds, seed)
    fields = {"x": x[::4], "y": y[::4], "x_full": x, "y_full": y}
    for key in ("u", "v"):
        fields[f"reference_{key}"] = reference[key][::4, ::4]
    fields["reference_u_centre"] = reference["u"][len(x) // 2, :]
    fields["reference_v_centre"] = reference["v"][:, len(y) // 2]
    trajectories, fits, verification, hashes, jobs = {}, {}, {}, [], []
    all_rows = []
    for arm, strategy in (("A", "random"), ("B", "reference")):
        init, cont = base / strategy / "init", base / strategy / "continuation"
        initial, _ = g2.load_model_state(cfg, init / "init.pt", DEVICE)
        gpu_gates = json.loads((init / "gates.json").read_text())
        info = json.loads((cont / "continuation.json").read_text())
        require(info["init_sha256"] == sha256(init / "init.pt"), f"{arm} initial checksum")
        if arm == "B":
            check_b_origin(cfg, init, info["init_sha256"], previous)
            passed, gates = g2.gate_report(initial, strategy, cfg, reynolds, reference, target, DEVICE, full=True)
            require(passed and gpu_gates["passed"] and len(gates["checks"]) == 11, "B initialization gates")
        else:
            expected = initial_model(cfg, seed, DEVICE)
            require(all(torch.equal(a, b) for a, b in zip(initial.parameters(), expected.parameters())), "A seed")
            for r in previous:
                earlier = initial_model(cfg, int(r.seed), DEVICE)
                require(all(not torch.equal(a, b) for a, b in zip(initial.parameters(), earlier.parameters()) if a.dim() > 1),
                        "A repeats the random start of the replicated run")
        with (cont / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        require(int(history[-1]["step"]) == info["steps"] == steps[-1] == 5000, f"{arm} history length")
        hashes_record = json.loads((cont / "collocation_hashes.json").read_text())
        digest = hashes_record["running_digest_at_step"]
        require(sorted(map(int, digest)) == steps[1:] and hashes_record["collocation_seed"] == seed + int(cfg.g2.continuation.collocation_seed_offset)
                and digest[str(steps[-1])] == info["collocation_digest_final"], f"{arm} collocation metadata")
        hashes.append(digest)
        paths = sorted((cont / "checkpoints").glob("step*.pt"))
        require([int(p.stem[4:]) for p in paths] == steps, f"{arm} checkpoint list")
        trajectories[strategy] = []
        fits[arm] = {}
        zero = g2.load_checkpoint(paths[0], DEVICE)
        require(all(torch.equal(value, zero["model"][key]) for key, value in initial.state_dict().items()),
                f"{arm} step 0")
        optimizer = torch.optim.Adam(initial.parameters(), lr=cfg.scheduler.initial_lr)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: cfg.training.lr_decay_per_step**i)
        require(zero["optimizer"] == optimizer.state_dict()
                and zero["scheduler"] == schedule.state_dict(), f"{arm} optimizer initialization")
        jobs.extend((arm, strategy, step, path) for step, path in zip(steps, paths))
        verification[arm] = {"checkpoints": steps, "history": history, "continuation": info,
                             "initial_state_verified": True, "gpu_gates": gpu_gates}
        if arm == "B":
            verification[arm]["cpu_gates"] = gates
    require(hashes[0] == hashes[1], "Different collocation points")
    for r in previous:
        replicated = json.loads((ROOT / str(r.records)).read_text())["collocation"]
        require(replicated[str(steps[-1])] == str(r.final_collocation_digest), f"Replicated {r.of} record")
        require(not set(hashes[0].values()) & set(replicated.values()), "Collocation stream repeats the replicated run")
    cache = args.cache
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        cache = cache / hashlib.sha256(json.dumps(sums, sort_keys=True).encode()).hexdigest()
        cache.mkdir(exist_ok=True)
    for job in jobs:
        arm, strategy, step, _ = job
        saved = cache / f"{arm}-{step}.json" if cache else None
        if saved and saved.exists():
            row, rich, fit, predictions = json.loads(saved.read_text())
        else:
            row, rich, fit, predictions = recompute_checkpoint(job, config)
            if saved:
                temporary = saved.with_suffix(".tmp")
                temporary.write_text(json.dumps([row, rich, fit, {k: a.tolist() for k, a in predictions.items()}]))
                temporary.replace(saved)
        trajectories[strategy].append(row)
        all_rows.append(rich)
        fits[arm][step] = fit
        fields.update({key: np.asarray(value, dtype=np.float64 if key.endswith("_centre") else np.float32)
                       for key, value in predictions.items()})
    original_batches, repeat_batches = recompute_paired(jobs, config)
    paired = summarize_pair(original_batches)
    reading = classify_r2(trajectories, {}, paired, cfg.g2.r2_rules)
    timing = json.loads((args.archives / f"{ARCHIVE_PREFIX[config]}-timing.json").read_text())
    fields["final_A_minus_B_relative_to_reference"] = np.linalg.norm(np.stack([
        fields["A_5000_u"] - fields["B_5000_u"], fields["A_5000_v"] - fields["B_5000_v"]
    ])) / np.linalg.norm(np.stack([fields["reference_u"], fields["reference_v"]]))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "verified_checkpoints.csv", all_rows)
    write_csv(args.out / "paired_draws.csv", [{"seed": 3000, **row} for row in original_batches]
              + [{"seed": 3001, **row} for row in repeat_batches])
    np.savez_compressed(args.out / "verified_fields.npz", **fields)
    g2.write_record(args.out / "independent_verification.json", {
        "archive_sha256": sums, "arms": verification, "collocation": hashes[0], "timing": timing,
        "fits": fits, "paired_loss": paired, "paired_loss_seed_3001": summarize_pair(repeat_batches),
        "classification": reading,
    })
    print(json.dumps(reading, indent=2))


if __name__ == "__main__":
    main()
