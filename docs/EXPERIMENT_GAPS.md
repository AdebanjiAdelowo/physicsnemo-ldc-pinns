# Experiment gaps and execution plan

What the evidence in this repository does not yet cover, ordered by how much each gap limits the conclusions. Findings F1 to F17 refer to [SCIENTIFIC_AUDIT.md](SCIENTIFIC_AUDIT.md).

Status: **DONE** means run and reported. **PENDING** means fully specified, with commands that exist in this repository. **NOT IMPLEMENTED** means a design only, with no code. G1 ([FULL_BUDGET_STUDY.md](FULL_BUDGET_STUDY.md)), G5 ([PRESSURE_STUDY.md](PRESSURE_STUDY.md)), G7 ([LID_LAYER_STUDY.md](LID_LAYER_STUDY.md)) and G10 are complete. G6 has its feasibility estimate done and the memory-bound solve left PENDING. G2 includes a completed A/B comparison and unresolved C-specific questions.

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

**Evidence from G10 (2026-12-13).** The collapse also occurs at the upstream budget, on CUDA and at Re = 400: `g10/re0400_seed1` becomes the constant field $u = 0.333\,U$, $v = 0$ between steps 2100 and 2200 and stays there to step 10 000 (details in G10). Counting G1 and G10 together, 1 of 18 CUDA runs at this budget collapsed, a per-run probability with a 95% Clopper-Pearson interval of 0.001 to 0.27. The interval pools three Reynolds numbers and reuses three seeds, so it is a rough bound. The dependence on Re, budget and device remains open.

The criteria used so far miss this event: `analyse_full.collapsed` asks for more than half of a hidden layer to be identically zero (here 155 of 512 neurons of the last layer), and its history scan asks for every residual to be below $10^{-20}$ (here `momentum_y` ends at $3 \times 10^{-20}$). `scripts/g10_final_states.py` tests the spread of the predicted velocity instead. G1's result of 0 of 9 does not depend on the threshold: no neuron of its final networks is constant.

Run more seeds at the reduced budget, for example seeds 3 to 9 at Re = 100:

```bash
uv run python scripts/train.py --config local name=local_collapse study.reynolds=[100] study.seeds=[3,4,5,6,7,8,9] device=mps
```

Cost: 7 × 30 min of MPS. Each run also writes a checkpoint, and `audit.py`'s `network_state` reports whether its last hidden layer is saturated. To capture the event itself, save checkpoints every 100 steps around the collapse (not implemented).

## G5. Pressure: DONE

**Outcome.** The reference pressure was recovered on CPU at Re = 10, 100 and 400 from the stored 513-node stream function. Report: [PRESSURE_STUDY.md](PRESSURE_STUDY.md); records: `results/audit/pressure_reference.json`, `pressure_networks.json`, `pressure_fields.npz`; code: `src/pinn_cavity/pressure.py`, `scripts/pressure_study.py`; tests: `tests/test_pressure.py`.

- The Neumann problem $\Delta p = 2(u_x v_y - u_y v_x)$, $\partial_n p = \mathbf n\cdot g$ (momentum equation at the walls), mean zero, is solved in its weak form (least-squares projection of $g$ onto gradients). The singular Stokes pressure of each lid corner is subtracted analytically and added back.
- Validation: second order on Kovasznay flow (manufactured, known pressure); 257 against 513 nodes differs by 0.14% to 0.61% at least 0.1 L from the lid corners (observed order 1.2 to 2.1); $\nabla p$ matches the momentum target to 0.28% to 0.34% there; the corner treatment (exclusion radius 0.01 to 0.05 L, with or without subtraction) changes $p$ by at most 0.7% at least 0.05 L from the corners.
- Negative result: the strong form with nodal Neumann data from the wall vorticity is second order on smooth data but diverges on the cavity, by a left-right tilt of order $1/h$ caused by the lid-corner wall data. It is reported, not used.
- Networks (19 checkpoints, as in G7): at Re = 10 the pressure pattern is right (core correlation 0.97 to 1.00) with 43% to 82% of the amplitude, relative error 0.20 to 0.60 in the core. At Re = 100 and 400, 10 of 12 networks carry at most 7% of the reference pressure amplitude in the core (error about 1, as for a constant); the two best upstream-budget networks at Re = 100 keep about a quarter.

The original plan was: recover the reference pressure from $\psi$ by solving $\Delta p = 2(u_x v_y - u_y v_x)$ with Neumann data $\partial_n p$ from the momentum equation at the walls, fix the mean, and compare $p - \bar p$ with the network; one sparse solve per Reynolds number on CPU; the wall Neumann data are singular at the lid corners and need care.

## G6. A second reference at Re = 10 and 400: feasibility estimated, solve PENDING

At Re = 10 and 400 the reference is checked by grid convergence and by its agreement with benchmarks at neighbouring Re, not by an independent solver. Options:

- a finer grid, 1025 nodes: about $2 \times 10^6$ unknowns; the sparse LU needs several GB and minutes per Newton step, so check the memory first;
- a spectral or finite-element solver.

The network errors are at least 60 times the estimated reference error, so this gap cannot change any conclusion. It matters only if the network errors fall below a few percent.

**Feasibility of the 1025-node solve (2026-12-06, CPU, not run).** `scripts/estimate_g6_cost.py` assembles the solver's Newton Jacobian at a converged Re = 100 solution and factorises it with the solver's own `splu` call, each grid in a fresh process (record: `results/audit/g6_feasibility.json`, tests: `tests/test_g6_feasibility.py`). Measured on the Apple M3 Pro:

| Nodes per side | Unknowns | LU nonzeros | Factorisation | Peak memory of the process |
|---|---|---|---|---|
| 65 | 8 450 | $9.2 \times 10^5$ | 0.02 s | 0.33 GiB |
| 129 | 33 282 | $5.2 \times 10^6$ | 0.13 s | 0.48 GiB |
| 257 | 132 098 | $2.8 \times 10^7$ | 0.82 s | 0.69 GiB |
| 513 | 526 338 | $1.4 \times 10^8$ | 6.5 s | 2.19 GiB |
| 1025 (extrapolated) | 2 101 250 | $7.2 \times 10^8$ | about 50 s | about 11 GB |

The extrapolation is a power law in the number of unknowns through 257 and 513 nodes (LU fill exponent 1.17, time exponent 1.47). Memory is projected from the LU storage (12 bytes per nonzero, $8.7$ GB) times the largest measured ratio of peak memory to LU storage (1.2 to 1.3), plus the process baseline. A full solve with continuation needs 4 (Re = 10), 5 (Re = 100) and 10 (Re = 400, through Re = 100) factorisations, so the factorisations take about 3, 4 and 9 minutes. On 513 nodes the whole solve took about four times its factorisation time (104 s at Re = 10 in the `full` study metadata), so a 1025-node solve should take roughly 15 min (Re = 10) to 40 min (Re = 400) of CPU.

**Decision.** Time is affordable; memory is the constraint. About 11 GB is more than half of this machine's 18 GB while other sessions run, so the solve is left PENDING. Run it only when the machine is otherwise idle (check `memory_pressure` first) or on a CPU machine with at least 32 GB:

```bash
PYTHONPATH=src uv run --frozen --offline python -c "from pinn_cavity import reference as r; [r.load_or_solve(float(re), 1025, 0.1, 0.1, 1.0, 'data') for re in (10, 400)]"
```

This writes `data/reference_re10_n1025_*.npz` and `data/reference_re400_n1025_*.npz` (about 25 MB each, not tracked). That script is `scripts/compare_g6.py` (tests: `tests/test_compare_g6.py`, on synthetic nested fields). Once both solutions exist, it writes `results/audit/g6_comparison.json`. The record holds the successive-grid differences and orders, the error of the 513-node solution predicted from the coarser grids and measured against 1025 nodes, the centreline extrema, the recovered pressure on both grids, and the change in each network's velocity error against the finer reference. It does not start a solve:

```bash
uv run --frozen --offline python scripts/compare_g6.py --out results/audit/g6_comparison.json
```

**Attempt (2026-12-14, not completed).** The solve was started once on this machine while other work was running. It held about 6 GB in memory and spent most of its time in swap (14 GB). It stopped before writing either solution, without a recorded cause.

## G7. Is the trained field a lid layer: DONE

**Outcome.** All 19 checkpoints (9 reduced, 9 upstream budget, the example at its own settings) were fitted on CPU, with bounded least squares over $(\delta, \varepsilon)$ from 24 starts, profile intervals, synthetic, reference and constant-field controls, and grid and lid-corner sensitivity. Report: [LID_LAYER_STUDY.md](LID_LAYER_STUDY.md); records: `results/audit/lid_layer_fits.json` and `.csv`. At Re = 100 and 400 every non-collapsed network is 0.13 to 0.28 from its closest lid-layer field, against 0.66 to 1.08 from the reference, while the reference flow itself is 0.72 to 0.80 from the family. The networks are not members of the family: 13% to 28% of $u$ remains, and the core is not described. $\delta$ is identified in all 18 non-constant fits; $\varepsilon$ is below the grid resolution in 8. The fit measures similarity only and does not establish why training ends there (that is G2). The text below is the original plan, with the first grid-search result.


For the upstream-budget networks, `scripts/analyse_full.py` finds the closest lid-layer field on a $16 \times 8$ grid of $(\delta, \varepsilon)$: relative distance 0.21 to 0.30 at Re = 100 and 400 ($\delta = 0.015L$ to $0.056L$), and at least 0.46 at Re = 10 (`results/full/analysis.json`, `nearest_lid_layer`). The higher-Re networks are closer to the lid-layer family than to the reference (errors 0.66 to 0.90), but not equal to any member of it. The reduced-study networks have not been analysed this way.

**Question.** Are the trained Re = 100 and 400 networks close to the analytic lid-layer family of F1?

Fit $(\delta, \varepsilon)$ of `diagnostics.LidLayer` to each network's $u$ on the reference grid by least squares and report the residual. The checkpoints exist, and the computation takes minutes on CPU. It quantifies the README's qualitative description, "a thin layer below the lid in which $u$ drops from the lid speed to about zero, above an interior at rest".

## G8. Device

All runs used Apple MPS in float32. G1 adds CUDA. Neither result is bitwise reproducible on the other device. The stored errors recompute on CPU to $2.4 \times 10^{-5}$ relative (F3), which covers evaluation only, not training.

## G9. Device variation: PENDING

The same configuration and seed ends at 0.383 on MPS and 0.350 on CUDA. Repeating one configuration several times per device, with the same seed, would separate device from seed effects. Cost: one upstream-budget run is about 53 min on a T4.

## G10. Final-iterate sensitivity: DONE

The recipe keeps the last iterate. `full/re0010_seed2` ends on a loss spike (error 0.30 at step 9000, 0.50 at step 10 000). Saving snapshots every 1000 steps shows how much of the reported spread comes from where spikes fall. This changes the recipe's outputs, not its training.

**Implemented (CPU).**

- `training.checkpoint_every` (absent by default, so every existing config and record is unchanged) saves model-only snapshots to `runs/<study>/<run>/iterates/model_step*.pt`. A snapshot draws no random number and does not touch the optimiser; a test confirms that a run with snapshots ends with exactly the loss of the same run without them, and that the last snapshot equals the final checkpoint. `configs/g10.yaml` is `configs/full.yaml` with `checkpoint_every: 1000`.
- `src/pinn_cavity/iterate_spread.py` summarises each run's final value against its window of late iterates (median, range, rank of the final value), and compares, across seeds, the spread of the final values with that of the window medians.
- `scripts/analyse_iterates.py --source iterates` recomputes for every snapshot the velocity error (full 513-node grid and core), the pressure error against G5's reference, and the loss of the example on fixed collocation draws. `--source histories` uses the velocity error that training already recorded.
- `scripts/results.py iterates` archives the snapshots, and `kaggle/prepare_kernel.py --config g10` writes a kernel that runs step B with `configs/g10.yaml` and saves that archive. The tracked notebook is not modified.
- Tests: `tests/test_iterate_spread.py` (synthetic trajectories, a 20-step CPU study with snapshots every 5 steps, the kernel and the archive).

**Result from the recorded histories (no new run).** The velocity error recorded during training (every 1000 steps in `full`, every 500 in `local`, on every 4th node of the reference grid), window = second half of training (6 iterates per run). Records: `results/audit/iterate_spread_full_history.json`, `iterate_spread_local_history.json`.

| Study | Re | range of final errors over seeds | range of window medians | mean shift of a final from its window median | runs whose final is the worst of its window |
|---|---|---|---|---|---|
| full | 10 | 0.153 | 0.057 | 0.068 | `re0010_seed2` |
| full | 100 | 0.178 | 0.095 | 0.083 | none |
| full | 400 | 0.042 | 0.010 | 0.015 | `re0400_seed0` |
| local | 10 | 0.017 | 0.055 | 0.040 | none |
| local | 100 | 0.797 | 0.029 | 0.265 | `re0100_seed2` (the constant-field collapse) |
| local | 400 | 0.205 | 0.075 | 0.045 | none |

At the upstream budget the seed range of the reported final errors is 1.9 to 4.2 times the range of the window medians, so where the last step falls widens the reported spread substantially; at Re = 10 the final iterate of seed 2 is its worst late iterate. The effect runs both ways: at Re = 100 the finals of seeds 1 and 2 (0.655 and 0.642) lie 0.07 and 0.18 below their window medians, so the two best reported Re = 100 errors are partly a favourable last step. The conclusions of G1 do not change: at Re = 100 and 400 every window median is 0.72 or more. These numbers come from the tracked error on a 129-node subgrid and from iterates that were never saved, so they cannot be extended to the core error, the pressure or the loss. That needs the snapshot run below.

**Snapshot run at Re = 10 (done, 2026-12-07).** One Kaggle session (kernel `adebanjiadelowo/physicsnemo-ldc-pinns-g10-re10-eca3d98`, commit `eca3d98`, Tesla T4): 184 tests passed on the GPU, three runs of `configs/g10.yaml` at Re = 10, 306 ms per step, 2.70 h for the session. The CPU re-evaluation of the final checkpoints matches the GPU evaluation to $6 \times 10^{-8}$ relative. `scripts/analyse_iterates.py --source iterates` analysed the 30 snapshots in 3 min of CPU. Record: `results/audit/iterate_spread_g10.json`; run directories and the downloaded archives are in `runs/g10` and `runs/archives/g10-eca3d98` (not tracked).

Velocity error on the 513-node grid over the window (steps 5000 to 10 000, six snapshots):

| Run | window range | window median | final | rank of the final (1 = best of 6) |
|---|---|---|---|---|
| `re0010_seed0` | 0.306 to 0.482 | 0.334 | 0.315 | 2 |
| `re0010_seed1` | 0.330 to 0.441 | 0.410 | 0.441 | 6 |
| `re0010_seed2` | 0.314 to 0.440 | 0.395 | 0.314 | 1 |

Across the three seeds:

| Metric | range of finals | range of window medians | ratio | mean shift of a final from its median |
|---|---|---|---|---|
| velocity error | 0.127 | 0.077 | 1.7 | 0.044 |
| velocity error, core | 0.193 | 0.094 | 2.1 | 0.058 |
| pressure error, $r \ge 0.1$ (G5 reference) | 0.118 | 0.041 | 2.9 | 0.041 |
| loss of the example, 5 fixed draws | 0.0018 | 0.0006 | 2.9 | 0.0008 |

- Within one run the velocity error moves by 0.11 to 0.18 over the second half of training, so the last iterate is one draw from that band.
- Stopping at the last step widens the seed spread of every metric by a factor of 1.7 to 2.9. Seed 1 ends on its worst snapshot for the velocity, core and pressure errors.
- In G1 the seed that ended on a spike was seed 2 (0.505); here it is seed 1 (0.441). CUDA training is not bitwise reproducible, so which run ends badly is a matter of chance, not a property of the seed.
- The new Re = 10 finals (0.315, 0.441, 0.314; mean 0.357) are consistent with G1's (0.350, 0.349, 0.505; mean 0.401). The Re = 10 conclusions of G1 do not change; a fair single number per run is the window median (0.334 to 0.410).
- The loss on fixed points does not track the error: seed 1's highest-loss snapshot (step 8000) is not its highest-error one (step 10 000). Choosing the iterate by its training loss would therefore not reliably choose the best field.

**Snapshot runs at Re = 100 and 400 (done, 2026-12-12).** Two Kaggle sessions (kernels `adebanjiadelowo/physicsnemo-ldc-pinns-g10-re100-eca3d98` and `-re400-eca3d98`, the commit of the Re = 10 run, Tesla T4): 184 tests passed on each, 0.29 to 0.30 s per step, 2.6 and 2.7 h per session. The CPU re-evaluation of all nine final checkpoints matches the GPU evaluation to $3 \times 10^{-5}$ relative. `results/audit/iterate_spread_g10.json` now covers all nine runs (90 snapshots, 7 min of CPU); its Re = 10 entries are identical to the earlier record. Final states and the collapse scan: `results/audit/g10_final_states.json`, from `scripts/g10_final_states.py` (tests: `tests/test_g10_final_states.py`).

Velocity error on the 513-node grid over the window (steps 5000 to 10 000, six snapshots):

| Run | window range | window median | final | rank of the final (1 = best of 6) | end state |
|---|---|---|---|---|---|
| `re0100_seed0` | 0.790 to 1.224 | 0.834 | 0.792 | 2 | no recirculation |
| `re0100_seed1` | 0.495 to 0.842 | 0.756 | 0.495 | 1 | partial vortex, error still falling |
| `re0100_seed2` | 0.808 to 1.458 | 0.910 | 1.458 | 6 | ends on a loss spike |
| `re0400_seed0` | 0.832 to 1.143 | 0.920 | 0.832 | 1 | no recirculation ($v$ error 1.000) |
| `re0400_seed1` | 1.530 to 1.534 | 1.532 | 1.531 | 2 | constant field since step 2200 |
| `re0400_seed2` | 0.849 to 1.182 | 0.901 | 0.849 | 1 | no recirculation ($v$ error 1.000) |

Across the three seeds:

| Metric | Re | range of finals | range of window medians | ratio | mean shift of a final from its median |
|---|---|---|---|---|---|
| velocity error | 100 | 0.963 | 0.154 | 6.2 | 0.284 |
| velocity error, core | 100 | 1.348 | 0.175 | 7.7 | 0.391 |
| pressure error, $r \ge 0.1$ | 100 | 0.361 | 0.126 | 2.9 | 0.096 |
| velocity error | 400 | 0.698 | 0.631 | 1.1 | 0.047 |
| velocity error, core | 400 | 0.824 | 0.793 | 1.0 | 0.019 |
| pressure error, $r \ge 0.1$ | 400 | 0.008 | 0.014 | 0.6 | 0.007 |

- **Re = 100: the last step decides the reported number.** The window medians lie within 0.154 of each other, the finals within 0.963. Seed 2 has a tracked error of 0.84 at step 9000 and ends at 1.46, because its loss jumps from 0.010 at step 9800 to 0.31 at step 9900 and is still 0.13 at step 10 000. Its residuals do not vanish and no neuron is dead, so this is a spike and not a collapse.
- **Re = 400: the spread is set by the collapsed seed, not by the last step.** That run is constant over the whole window. Without it the finals differ by 0.016 and the medians by 0.019, from two runs only.
- **One run at Re = 100 is further along than any in G1.** Seed 1 ends at 0.495 (G1: 0.655 to 0.837) with a vortex of 38% of the reference strength, $0.04L$ from the reference centre (G1: at most 19%, at least $0.18L$ away). Its tracked error falls from 0.82 to 0.49 over the last 3000 steps, with no sign of levelling off. It does not recover the flow: the $v$ error is 0.72. Whether it would with more steps is not known. Its window median (0.756) averages over this change, so for this run the median describes the past rather than the end state.
- **What stands of G1.** No run at Re = 100 or 400 recovers the cavity flow at this budget (now 0 of 12), and the lid-layer field still scores a lower loss than each of them (the six new finals are 1.8 to 3500 times above it). The range of errors and the limits on the vortex stated in [FULL_BUDGET_STUDY.md](FULL_BUDGET_STUDY.md) describe its nine runs and are too narrow as statements about the recipe, and the collapse it did not see does occur.
- **Recommendation.** Report the window median and range together with the final value, and report a collapse separately instead of averaging it.

**Procedure and cost basis (as planned before the runs).** The commands below were used, one session at a time; for Re = 100 and 400 only the three zip archives of each session were downloaded (about 206 MB per session).

Cost basis: G1 trained the same nine runs in 7.8 GPU-hours on a T4 (0.87 h per run), plus 0.09 to 0.16 h of setup, tests, probe and packaging per session. Saving ten 5 MB snapshots per run adds seconds. Estimate: 3 sessions, about 2.8 h each, 8.1 to 8.3 GPU-hours in total; Re = 10 alone, where the spike was seen, is one session of about 2.8 h. Outputs: about 160 MB of snapshots and 50 MB of final checkpoints per session, 0.6 GB for all three (19 GB of local disk are free). CUDA training is not bitwise reproducible, so the new runs will not repeat G1's numbers exactly; the spread is measured within the new runs and compared with G1 statistically.

```bash
# after "commit and push" of the commit to run:
SHA=$(git rev-parse HEAD)
for RE in 10 100 400; do
  uv run --frozen --offline python kaggle/prepare_kernel.py --ref $SHA --reynolds $RE --run-full --config g10 --budget-hours 4 --out /tmp/kernel-g10-re$RE
  /opt/anaconda3/bin/kaggle kernels push -p /tmp/kernel-g10-re$RE      # kernel adebanjiadelowo/physicsnemo-ldc-pinns-g10-re$RE-${SHA:0:7}
done
# when each session has finished:
for RE in 10 100 400; do
  /opt/anaconda3/bin/kaggle kernels output adebanjiadelowo/physicsnemo-ldc-pinns-g10-re$RE-${SHA:0:7} -p runs/archives/g10-${SHA:0:7}/re$RE
done
uv run --frozen --offline python scripts/results.py merge runs/g10 runs/archives/g10-${SHA:0:7}/re10 runs/archives/g10-${SHA:0:7}/re100 runs/archives/g10-${SHA:0:7}/re400
uv run --frozen --offline python scripts/evaluate.py --config g10 device=cpu
uv run --frozen --offline python scripts/analyse_iterates.py --source iterates --study g10 --out results/audit/iterate_spread_g10.json
```

The CPU analysis takes about 10 s per snapshot (measured on a `full` checkpoint), so about 15 min for 90 snapshots. That is above the 10-minute threshold, so check `memory_pressure` and ask before running it, or pass `--loss-batches 2` to shorten it. For one Reynolds number, add `"study.reynolds=[10]"` to the last three commands.

## Order of work

1. G1: done and verified.
2. G7 is complete. G2-R2, R3 and R4 cover objective reduction from two independently fitted accurate starts at one Reynolds number, under three continuation streams. Other Reynolds numbers, other fitting methods and the C-specific questions remain open.
3. G3 (A1, A2 first): tests the cause, after approval of the methodological change.
4. G5 and G10 are complete. G4 (now with one collapse at the upstream budget) and G6 (1025-node solve, memory-bound) strengthen secondary points.
