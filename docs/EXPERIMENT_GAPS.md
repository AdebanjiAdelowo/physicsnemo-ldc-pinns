# Experiment gaps and execution plan

What the evidence in this repository does not yet cover, ordered by how much each gap limits the conclusions. Findings F1 to F17 refer to [SCIENTIFIC_AUDIT.md](SCIENTIFIC_AUDIT.md).

Status: **DONE** means run and reported. **PENDING** means fully specified, with commands that exist in this repository. **NOT IMPLEMENTED** means a design only, with no code. G1 ([FULL_BUDGET_STUDY.md](FULL_BUDGET_STUDY.md)) and G7 ([LID_LAYER_STUDY.md](LID_LAYER_STUDY.md)) are complete. G2 includes a completed A/B comparison and unresolved C-specific questions.

## Budgets that must not be conflated

| Study | Steps | Points per step (interior / boundary) | Point evaluations | Re | Seeds | Status |
|---|---|---|---|---|---|---|
| `official` | 10 000 | 4000 / 2000 | $6.0 \times 10^7$ | 10 | 1 | run |
| `local` | 5000 | 1000 / 500 | $7.5 \times 10^6$ (1/8 of `official`) | 10, 100, 400 | 3 | run |
| `full` | 10 000 | 4000 / 2000 | $6.0 \times 10^7$ per run | 10, 100, 400 | 3 | run (CUDA, T4), artifacts verified |

Before G1, the only pair with the same Reynolds number and seed at both budgets was Re = 10, seed 0 (0.473 reduced, 0.383 upstream). G1 gives all nine pairs; the reduced and upstream-budget studies ran on different devices (MPS and CUDA), and the same configuration and seed differs by 0.03 between them (0.383 on MPS, 0.350 on CUDA).

## G1. The study at the upstream budget (`configs/full.yaml`): DONE

**Outcome.** Run on Kaggle T4 GPUs, one session per Reynolds number, 7.8 GPU-hours of training. The failure at Re = 100 and 400 persists (errors 0.66 to 0.90, no or a weak displaced primary vortex), the lid-layer counterexample still matches or beats every trained network at those Reynolds numbers, and the constant-field collapse did not recur (0 of 9). Report: [FULL_BUDGET_STUDY.md](FULL_BUDGET_STUDY.md). The plan below is kept as it was written; the executed procedure differs in that the launcher installs `uv.lock` (`uv sync --frozen`), takes `REYNOLDS` to split the study, and the sessions are combined with `scripts/results.py merge`, as in section 9 of the report.

**Verification (2026-11-28).** The nine checkpoints, optimiser states, histories and summaries were checked again on CPU: checksums match, every metric recomputes to $4.3 \times 10^{-11}$, and `analyse_full.py` reproduces `analysis.json` exactly ([FULL_BUDGET_STUDY.md, section 10](FULL_BUDGET_STUDY.md#10-independent-verification-of-the-artifacts)). G1 needs no further GPU session.

**Launcher capabilities not needed for G1.** For later GPU studies (G3, G9), `kaggle/run_cuda.ipynb` already pins a commit, installs `uv.lock`, runs the tests, a CUDA smoke study and a timing probe, refuses step B when the projection exceeds `SESSION_BUDGET_HOURS`, splits by Reynolds number and skips finished runs (`--resume`). It does **not** have:

| Capability | Status | Note |
|---|---|---|
| Named modes (probe only, full, selected runs, resume) | NOT IMPLEMENTED | `RUN_FULL` and `REYNOLDS` cover probe only, full and per-Reynolds-number selection; there is no per-seed selection |
| Two independent runs on two T4s (`CUDA_VISIBLE_DEVICES`) | NOT IMPLEMENTED, not measured | each G1 session was allocated two T4s and used one. Concurrent runs would need separate output and reference-cache paths, and their throughput has to be measured, not assumed to double |
| Resuming inside a run from an intermediate checkpoint | NOT IMPLEMENTED | `--resume` restarts an unfinished run from step 0. True resumption would need the optimiser, scheduler, RNG and sampler states restored and a test that it matches an uninterrupted run |
| Packaging after every run | NOT IMPLEMENTED | archives are written once, at the end of step B |
| Overhead in the projection | partial | the projection is training time only. In G1 a session took 0.09 to 0.16 h beyond its training time for setup, tests, probe, references, evaluation and packaging (session time minus `train_seconds`) |

**Question.** Does the failure at Re = 100 and 400 persist at the budget of the example? What is the seed spread at that budget?

F1 predicts that a larger budget cannot remove the degeneracy of the loss. It does not predict whether the optimiser finds the flow.

**Why not locally.** The recorded step time of the upstream recipe on the Apple M3 Pro (MPS) is 0.5 s isolated and 0.73 s on the shared machine. Nine runs of 10 000 steps would take 12 to 18 hours of continuous MPS training while other experiments share the machine. That conflicts with the machine policy, and the brief asks for CUDA instead.

**Resource estimate.** The GPU time is a projection; the probe in step A of the notebook measures it before anything long starts.

| Resource | Estimate | Basis |
|---|---|---|
| GPU time, 9 runs | 3 to 10 h on a T4 or P100 (0.1 to 0.4 s per step) | arithmetic of the 6 × 512 MLP with second derivatives at 4000 points, relative to 0.5 s per step on MPS; not measured |
| GPU memory | under 4 GB | 1.3 M parameters, 4000 interior points with second-order autograd graphs; the probe records the peak |
| CPU time for the three 513-node references | 5 to 15 min | 52 to 262 s each on the M3 Pro |
| Disk, outputs | about 160 MB | 16 MB checkpoint and optimiser state per run, 6 MB per reference, small records |
| Disk, environment | 3 to 5 GB | PhysicsNeMo with the `sym` extra and its dependencies, installed by `pip` in the session |
| Download | about 2 to 3 GB of packages, from PyPI and GitHub | no datasets or pretrained models |

**Kaggle (preferred: the launcher exists and is tested statically).**

1. Push the commit to run and note its SHA (`git rev-parse HEAD`).
2. Create a Kaggle notebook from [`kaggle/run_cuda.ipynb`](../kaggle/run_cuda.ipynb). Settings: Accelerator GPU (T4 ×2 or P100), Internet on.
3. In the first cell set `REF` to the SHA and `SESSION_BUDGET_HOURS` to the GPU time you accept (at most the session limit; Kaggle's limits change, so check them). Leave `RUN_FULL = False` for a first session.
4. Run all. Step A runs the tests, a CUDA smoke study and a 200-step probe at Re = 400, then prints `PROJECTION for step B: X h`.
5. If X fits the budget, set `RUN_FULL = True` and run all again. The notebook refuses to start step B if the projection does not fit, and it does not reduce the configuration.
6. Download `physicsnemo-pinn-cavity-full.zip` (records) and `physicsnemo-pinn-cavity-full-eval-bundle.zip` (checkpoints) from `/kaggle/working`.

If one session is too short for nine runs, split by Reynolds number. Use one session per value, with these overrides in the step B command of the notebook:

```text
python scripts/train.py --config full --resume device=cuda study.reynolds=[10]
python scripts/train.py --config full --resume device=cuda study.reynolds=[100]
python scripts/train.py --config full --resume device=cuda study.reynolds=[400]
```

Copy the nine run directories into one `runs/full/` locally, then run `python scripts/evaluate.py --config full` there. Inference times then belong to the local machine; training times stay those of the GPU.

**Colab (alternative, no launcher).** On a GPU runtime:

```bash
git clone https://github.com/AdebanjiAdelowo/physicsnemo-ldc-pinns.git && cd physicsnemo-ldc-pinns
git checkout <SHA>
pip install -q -r requirements.txt
python -m pytest -q
python scripts/train.py --config full --no-evaluate name=full_probe device=cuda study.reynolds=[400] study.seeds=[0] training.steps=200 training.error_every=200
python scripts/train.py --config full --resume device=cuda      # only if 9 x 10000 x seconds_per_step fits the runtime
python scripts/results.py package runs/full && python scripts/results.py bundle runs/full
```

Colab runtimes can be disconnected. `--resume` restarts at the first unfinished run, but not within a run, so copy `runs/full` to Drive after every run.

**Integration and analysis (local, CPU).**

```bash
python scripts/results.py publish runs/full.zip
unzip <eval bundle> -d .
python scripts/evaluate.py --config full --verify device=cpu
python scripts/audit.py --runs-root runs --studies full --out results/audit/audit_full.json
python scripts/plot_results.py --study results/full --out figures
python -m pytest -q
```

`audit.py --studies full` gives the low-variance loss and the corner-robust metrics of every run. Compare those losses with the lid-layer losses in `results/audit/audit.json` (F1) to see whether the upstream budget reaches the low-loss region at all.

## G2. Optimisation failure or loss degeneracy: PARTIAL

The pilot and R1 stopped before continuation and remain inconclusive. R1 amended the wall no-slip gate around the lid corners and projected C’s pressure target. B passed the amended gates and C failed again. The A/B-only R2 design was frozen after those two C failures. R2 compares a random start and an accurate reference start on matched collocation points at Re = 400, seed 0. See the [G2 study](G2_OPTIMIZATION_STUDY.md#9-g2-r2-execution-and-independent-cpu-verification).

G2-R3 replicated the A/B comparison with seed 3, a fresh collocation stream (seed 1003) and the same archived B, under the protocol frozen in [section 10](G2_OPTIMIZATION_STUDY.md#10-proposed-amendment-g2-r3-one-ab-replication-with-a-new-seed-protocol-cpu-validated-not-run). The independent CPU recomputation gives Reading B again: B reached 74.9% error while the paired loss fell by 3.9 standard errors and the distance to the lid-layer family fell from 0.80 to 0.29. B's own fitting was held fixed. See [section 11](G2_OPTIMIZATION_STUDY.md#11-g2-r3-execution-and-independent-cpu-verification).

G2-R4 refitted B with the pilot's procedure from a new seed (4) for the full 30 000 steps, gated it under the R1 amendment, and repeated the A/B comparison on a new stream (1004), under the protocol frozen in [section 12](G2_OPTIMIZATION_STUDY.md#12-proposed-amendment-g2-r4-an-independently-fitted-b-protocol-cpu-validated-not-run). The new B passed its gates at 2.0% error. The independent CPU recomputation gives Reading B again: B reached 84.2% error while the paired loss fell by 4.4 standard errors and the distance to the lid-layer family fell from 0.80 to 0.30. See [section 13](G2_OPTIMIZATION_STUDY.md#13-g2-r4-execution-and-independent-cpu-verification).

### Original design

**Question.** At Re = 100 and 400, is the exact solution reachable and stable under this loss with this network, or does training from it drift away?

**Design.**

1. Fit the network by supervised regression to the 513-node reference velocity. The reference has no pressure, so fit $p$ through the momentum residual, or add the pressure of G5.
2. Record the PINN loss of the fitted network with `diagnostics.sampled_loss`.
3. Continue training with the PINN loss of the example for 5000 steps, tracking the velocity error.

Interpretation:

- If the fitted network has a loss below the trained networks and stays near the reference, the failure is one of optimisation from a random start.
- If it drifts towards a lid-layer state, the loss landscape itself favours the degenerate fields at this Reynolds number.

**Cost.** 2 runs per Reynolds number at the reduced point counts; about 30 to 60 min of MPS each. It is a lightweight experiment, but it needs new code (a supervised fitting loop) and a decision on how to fit the pressure.

## G3. Causes in the recipe: NOT IMPLEMENTED (methodological changes, need approval)

F1 isolates one mechanism in the loss: the distance factor $d$ on the residuals with unit-weight boundary terms. Candidate changes, each a departure from the upstream recipe:

| Ablation | Change | What it tests |
|---|---|---|
| A1 | residuals unweighted ($d \to 1$), or weighted by $d / \sqrt{\mathbb{E}[d^2]}$ | whether the near-wall discount causes the lid-layer degeneracy |
| A2 | inputs scaled to $[-1, 1]$ (equivalently, training on the unit square with $\nu = 1/\mathrm{Re}$) | spectral bias from inputs in $[-0.05, 0.05]$ |
| A3 | balanced loss terms (fixed weights from the term magnitudes, or adaptive weighting) | the 1 : $4 \times 10^{-4}$ imbalance of boundary and residual weights |
| A4 | velocity from a streamfunction output, $u = \psi_y$, $v = -\psi_x$; hard no-slip by a distance factor | exact continuity and boundary conditions |
| A5 | Reynolds-number continuation (initialise Re = 100 from Re = 10, Re = 400 from Re = 100) | whether a good initial state avoids the degenerate states |

Cost per ablation at the upstream budget: the same as G1, 3 to 10 GPU hours for 3 Re × 3 seeds. A first pass of A1 and A2 at the reduced budget is affordable locally: 9 runs at 0.35 s per step × 5000 steps, about 4.5 h of MPS each, when the machine is free.

## G4. Frequency of the collapse: PENDING

**Question.** How often does a run collapse to the constant field (F2), and does it depend on Re or on the budget?

Run more seeds at the reduced budget, for example seeds 3 to 9 at Re = 100:

```bash
uv run python scripts/train.py --config local name=local_collapse study.reynolds=[100] study.seeds=[3,4,5,6,7,8,9] device=mps
```

Cost: 7 × 30 min of MPS. Each run also writes a checkpoint, and `audit.py`'s `network_state` reports whether its last hidden layer is saturated. To capture the event itself, save checkpoints every 100 steps around the collapse (not implemented).

## G5. Pressure: NOT IMPLEMENTED

Recover the reference pressure from $\psi$ by solving $\Delta p = 2(u_x v_y - u_y v_x)$ with Neumann data $\partial_n p$ from the momentum equation at the walls, fix the mean, and compare $p - \bar p$ with the network.

Cost: one sparse solve per Reynolds number on CPU, seconds to minutes. The wall Neumann data are singular at the lid corners and need care.

## G6. A second reference at Re = 10 and 400: NOT IMPLEMENTED

At Re = 10 and 400 the reference is checked by grid convergence and by its agreement with benchmarks at neighbouring Re, not by an independent solver. Options:

- a finer grid, 1025 nodes: about $2 \times 10^6$ unknowns; the sparse LU needs several GB and minutes per Newton step, so check the memory first;
- a spectral or finite-element solver.

The network errors are at least 60 times the estimated reference error, so this gap cannot change any conclusion. It matters only if the network errors fall below a few percent.

## G7. Is the trained field a lid layer: DONE

**Outcome.** All 19 checkpoints (9 reduced, 9 upstream budget, the example at its own settings) were fitted on CPU, with bounded least squares over $(\delta, \varepsilon)$ from 24 starts, profile intervals, synthetic, reference and constant-field controls, and grid and lid-corner sensitivity. Report: [LID_LAYER_STUDY.md](LID_LAYER_STUDY.md); records: `results/audit/lid_layer_fits.json` and `.csv`. At Re = 100 and 400 every non-collapsed network is 0.13 to 0.28 from its closest lid-layer field, against 0.66 to 1.08 from the reference, while the reference flow itself is 0.72 to 0.80 from the family. The networks are not members of the family: 13% to 28% of $u$ remains, and the core is not described. $\delta$ is identified in all 18 non-constant fits; $\varepsilon$ is below the grid resolution in 8. The fit measures similarity only and does not establish why training ends there (that is G2). The text below is the original plan, with the first grid-search result.


For the upstream-budget networks, `scripts/analyse_full.py` finds the closest lid-layer field on a $16 \times 8$ grid of $(\delta, \varepsilon)$: relative distance 0.21 to 0.30 at Re = 100 and 400 ($\delta = 0.015L$ to $0.056L$), and at least 0.46 at Re = 10 (`results/full/analysis.json`, `nearest_lid_layer`). The higher-Re networks are closer to the lid-layer family than to the reference (errors 0.66 to 0.90), but not equal to any member of it. The reduced-study networks have not been analysed this way.

**Question.** Are the trained Re = 100 and 400 networks close to the analytic lid-layer family of F1?

Fit $(\delta, \varepsilon)$ of `diagnostics.LidLayer` to each network's $u$ on the reference grid by least squares and report the residual. The checkpoints exist, and the computation takes minutes on CPU. It quantifies the README's qualitative description, "a thin layer below the lid in which $u$ drops from the lid speed to about zero, above an interior at rest".

## G8. Device

All runs used Apple MPS in float32. G1 adds CUDA. Neither result is bitwise reproducible on the other device. The stored errors recompute on CPU to $2.4 \times 10^{-5}$ relative (F3), which covers evaluation only, not training.

## G9. Device variation: PENDING

The same configuration and seed ends at 0.383 on MPS and 0.350 on CUDA. Repeating one configuration several times per device, with the same seed, would separate device from seed effects. Cost: one upstream-budget run is about 53 min on a T4.

## G10. Final-iterate sensitivity: PENDING, CPU only for the analysis

The recipe keeps the last iterate. `full/re0010_seed2` ends on a loss spike (error 0.30 at step 9000, 0.50 at step 10 000). Saving checkpoints every 1000 steps, or ending with a lower learning rate, would show how much of the reported spread comes from where spikes fall. This changes the recipe's outputs, not its training, if done by extra checkpoints only.

## Order of work

1. G1: done and verified.
2. G7 is complete. G2-R2, R3 and R4 cover objective reduction from two independently fitted accurate starts at one Reynolds number, under three continuation streams. Other Reynolds numbers, other fitting methods and the C-specific questions remain open.
3. G3 (A1, A2 first): tests the cause, after approval of the methodological change.
4. G4, G5, G6: strengthen secondary points.
