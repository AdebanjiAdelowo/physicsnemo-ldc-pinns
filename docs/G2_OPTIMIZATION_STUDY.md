# G2: optimisation failure or loss degeneracy (pilot)

Gap G2 of [EXPERIMENT_GAPS.md](EXPERIMENT_GAPS.md). Status labels follow [the audit's classification](SCIENTIFIC_AUDIT.md#classification).

**Question.** At Re = 400 the trained networks end near the lid-layer family and far from the cavity flow (G1, G7). Is that because training from a random start does not reach the flow (an optimisation failure), or because the PINN loss of the example moves even an accurate network towards such states (a degeneracy of the loss)? Both may contribute.

Sections 1 and 2 were written and committed before any G2 run. Later sections report the runs.

## 1. Design

**Research questions.**

1. Can the network of the example (6 × 512, SiLU) represent the reference flow, with its derivatives and a consistent pressure?
2. Does the PINN loss keep a network that starts at the reference accurate?
3. Does training move such a network towards a lid-layer state?
4. Can training leave a network that starts at a lid-layer state?
5. How do these trajectories differ from the one from a random start?

**Three initialisations, one continuation.** All three runs use the same network, domain, Reynolds number (400), loss, optimiser and learning-rate schedule, the same 5000 steps with 1000 interior and 500 boundary points per step (the reduced budget, `configs/local.yaml`), the same seed (0), and the same sequence of collocation points. They differ only in the weights at step 0.

| Strategy | Weights at step 0 of the continuation |
|---|---|
| A, `random` | the initial weights of `engine.train_run` for seed 0 |
| B, `reference` | the same weights after supervised training on the 513-node finite-difference reference |
| C, `lid_layer` | the same weights after supervised training on one analytic lid-layer field |

**Supervised initialisation** (`g2.pretrain`). At random nodes of the reference grid (8192 per step), the loss is

$$L_{\mathrm{sup}} = \frac{\overline{|(u,v) - (u,v)^\ast|^2}}{U^2} + w_g\,\overline{|\nabla(u,v) - \nabla(u,v)^\ast|^2}\,\frac{L^2}{U^2} + w_p\,\overline{|\nabla p - g^\ast|^2}\,\frac{L^2}{U^4},\qquad g^\ast = -(u^\ast\cdot\nabla)u^\ast + \nu\,\Delta u^\ast,$$

with $w_g = w_p = 1$. $g^\ast$ is the pressure gradient that makes the target satisfy the momentum equations. The pressure is therefore initialised through the momentum residual, without a pressure solver (G5). For the reference, the targets are central differences on its grid. For the lid layer they are closed-form derivatives. Its $g^\ast$ has a curl ($\partial_y g^\ast_x \ne 0 = \partial_x g^\ast_y$), so no pressure satisfies both momentum equations for a lid-layer velocity. The least-squares pressure is used, and the residual is reported. Gradient and pressure terms leave out the wall nodes and the nodes within $0.02L$ of a lid corner, where the reference derivatives are singular. Adam, learning rate $10^{-3}$ decaying exponentially to $10^{-5}$ over at most 40 000 steps. The gates are checked every 5000 steps, and pretraining stops at the first check that passes.

**Continuation** (`g2.continue_pinn`). The loop of `engine.train_run`, unchanged. A test shows that, without the re-seeding, it reproduces `engine.train_run` bit for bit. The optimiser and scheduler are new, so pretraining momentum does not carry over. All random number generators are re-seeded with the seed before step 1, so the three strategies draw identical points (tested). Checkpoints: model weights every 250 steps to step 1000, then every 500 steps. Model, optimiser, scheduler and RNG states at steps 0, 2500 and 5000.

**Device.** One Kaggle Tesla T4 per session, `uv.lock` environment. The MPS runs of the reduced study are not used as the random-start control: A is run on CUDA with the same points as B and C.

**What is not done.** No change to the network, loss, optimiser, schedule or sampling. No G3 ablation. Only Re = 400, seed 0. No resumption inside a run (a run takes minutes): an interrupted stage restarts from its beginning, and finished stages are skipped after their checksums verify.

## 2. Pre-registration

### 2.1 Lid-layer target of strategy C

Rule (`g2.select_lid_layer_target`): the medians over the G7 fits of every non-constant trained network at Re = 400 (six networks, both budgets).

- $\delta$ is the median of the fitted values.
- $\varepsilon$ is the median of the upper ends of the 1% intervals: the smoothest member within each interval, because the best-fit $\varepsilon$ lies on the bound of the search for most of these networks (G7, section 4).

Result: $\delta/L = 0.026404$, $\varepsilon/L = 0.003004$. These values are written in `configs/g2_pilot.yaml`; the run refuses to start if they differ from the rule applied to `results/audit/lid_layer_fits.json`.

### 2.2 Initialisation gates

Evaluated on the final pretrained network, before any continuation. If either B or C fails a gate, no continuation is run, and the outcome is an investigation of the failure, not evidence about the loss.

Reference initialisation (B). Velocities on the 513-node grid; derivatives on every second node at least $0.05L$ from every wall:

| Gate | Threshold |
|---|---|
| Relative $L^2$ velocity error, whole cavity | ≤ 0.05 |
| The same in the core (at least $0.1L$ from the walls) | ≤ 0.05 |
| RMS error of $u$ and of $v$ on the centrelines | ≤ $0.02U$ each |
| Primary vortex: $\lvert\psi_{\min}/\psi_{\min,\mathrm{ref}} - 1\rvert$ | ≤ 0.05 |
| Vortex centre distance | ≤ $0.02L$ |
| Wall no-slip RMS, lid-corner nodes excluded | ≤ $0.02U$ |
| Lid RMS, lid-corner nodes excluded | ≤ $0.05U$ |
| Relative $L^2$ error of $(u_x, u_y, v_x, v_y)$ against the reference differences | ≤ 0.10 |
| Continuity: RMS of $\nabla\cdot u$ over the RMS of $\lvert\nabla u_{\mathrm{ref}}\rvert$ | ≤ 0.05 |
| Momentum: RMS of the network's momentum residual over the RMS of its own $(u\cdot\nabla)u - \nu\Delta u$ | ≤ 0.10 |
| Pressure gradient: relative $L^2$ error of $\nabla p$ against $g^\ast$ of the reference | ≤ 0.15 |

Lid-layer initialisation (C):

| Gate | Threshold |
|---|---|
| Relative $L^2$ error of the velocity vector against the analytic target | ≤ 0.05 |
| G7 fit of the initialised network: $\lvert\delta/\delta_{\mathrm{target}} - 1\rvert$ | ≤ 0.10 |
| Share of $v$ in the velocity norm | ≤ 0.02 |
| Recirculation: $\lvert\psi_{\min}/\psi_{\min,\mathrm{ref}}\rvert$ | ≤ 0.02 |

Reported for C without a gate: the PINN loss of the initialised network and of the analytic field, the momentum residual ratio (expected far from zero, since no pressure balances the lid layer), and $\varepsilon$ of the fit (expected below the grid resolution).

### 2.3 Diagnostics

Computed offline on CPU from the checkpoints, on fixed points. For every saved checkpoint:

- the velocity error against the reference (whole cavity and core);
- the distance to the closest lid-layer field, and its $\delta$ and $\varepsilon$, from a 24-start fit on every fourth node without profiles (the "cheap fit");
- $\psi_{\min}$ ratio and vortex centre;
- the share of $v$;
- the loss of the example (25 draws of 4000 / 2000 points, seed 3000) and its terms;
- the unweighted residuals on the 128 × 128 cell centres;
- the boundary errors.

During training, every 50 steps, the minibatch loss, its terms and the gradient norm are recorded. At steps 0, 1000, 2500 and 5000 the full G7 fit (513 nodes, profiles) is run as well. The cheap fit is accepted if it agrees with the full fit at those steps to 5% in $\delta$ and 0.01 in distance; otherwise the full fit is used at every checkpoint.

### 2.4 Interpretation rules

Notation, at continuation step $t$:

- $E(t)$: the velocity error against the reference;
- $D(t)$: the distance to the closest lid-layer field;
- $\Psi(t)$: the $\psi_{\min}$ ratio;
- $\mathcal{L}(t)$: the sampled loss.

"Final" is step 5000.

| Outcome | Rule |
|---|---|
| **A. B stays accurate** | $E_B(\mathrm{final}) \le 0.15$ and $\Psi_B(\mathrm{final}) \ge 0.8$ |
| **B. B moves to a lid layer** | $E_B(\mathrm{final}) \ge 0.30$, $D_B(\mathrm{final}) \le D_B(0)/2$, $D_B(\mathrm{final}) < E_B(\mathrm{final})$, and $\mathcal{L}_B(\mathrm{final}) < \mathcal{L}_B(0)$ |
| B otherwise | intermediate: reported, not classified as A or B |
| **C. C escapes** | $E_C(\mathrm{final}) \le 0.30$ and $\Psi_C(\mathrm{final}) \ge 0.5$ |
| **D. C persists** | $D_C(\mathrm{final}) \le 0.15$ and $E_C(\mathrm{final}) \ge 0.6$ |
| C otherwise | intermediate |

Readings:

- **A with $E_A(\mathrm{final}) \ge 0.6$** supports an optimisation or initialisation explanation under these training conditions. It does not show that the loss is well posed globally.
- **B** supports the hypothesis that the loss can favour physically inaccurate fields. It does not show that the lid-layer family contains the global minimiser.
- **C** suggests the lid-layer state is not stable under these dynamics.
- **D** is evidence of persistence under this optimiser and budget, not of stability or local optimality.
- **E. Inconclusive** if a gate failed, a run did not finish or was not finite, the B and C rules both land in "intermediate", or the result depends on a difference smaller than the device variation seen in G1 (0.03 in velocity error).

With one seed, every reading is at most SUPPORTED BUT LIMITED.

### 2.5 GPU budget

At most 3 GPU-hours for the session, including setup, tests, the probe, pretraining, continuation, evaluation and packaging. The notebook measures the step times first. If the worst case (both pretrainings to 40 000 steps, three continuations, 0.35 h overhead) does not fit, it starts nothing. Before each continuation it checks again that the measured time of one run fits the remaining budget. Nothing is shortened to fit.

### 2.6 Amendment 1 (2026-11-29, before any pretraining or continuation)

Two Kaggle sessions refused the pilot because the worst case of section 2.5 exceeded the budget (section 4). The worst case is set by pretraining both targets to the 40 000-step limit. With approval, the limit is lowered:

- `g2.pretrain.max_steps`: 40 000 → **30 000**. Gates are still checked every 5000 steps, now at most six times.
- New `g2.pretrain.decay_steps: 40000`. The learning rate keeps the pre-registered per-step decay ($10^{-3}$ to $10^{-5}$ over 40 000 steps) and reaches $3.16 \times 10^{-5}$ at step 30 000. Up to step 30 000, pretraining is therefore identical to the original plan, and the amendment only moves the last check from step 40 000 to step 30 000 (tested).
- Budget: at most 4.2 GPU-hours in total, approved, including the two refused sessions. The new session gets 3.7 h. The worst case on the slower of the two measured T4s is 3.36 h.

Everything else in sections 1 and 2 is unchanged: gates, thresholds, target, continuation, diagnostics and interpretation rules. A start that does not pass its gates by step 30 000 is a gate failure (section 2.2). It is not evidence about the loss, and it means the pilot cannot say whether pretraining to 40 000 steps would have passed.

## 3. Running it

```bash
# on Kaggle, from a pushed commit
python kaggle/prepare_g2_kernel.py --ref <SHA> --mode PILOT --budget-hours 3 --out <dir> && kaggle kernels push -p <dir>
kaggle kernels output <user>/<kernel> -p <session dir>

# locally, CPU: unpack the archives into the repository root, then
python scripts/analyse_g2.py
```

The notebook [`kaggle/run_g2.ipynb`](../kaggle/run_g2.ipynb) runs, in order:

1. the tests;
2. a CUDA smoke run of all stages with a tiny network;
3. the probe;
4. `scripts/run_g2.py --stage init`;
5. `--stage continuation` per strategy.

It packs `g2-init.zip` and one `g2-<strategy>.zip` per continuation into `/kaggle/working`, with `g2-SHA256SUMS.txt`.

## 4. Status

**Pilot stopped at the initialisation gates (section 2.2).** Both supervised initialisations failed their gates after 30 000 pretraining steps (amendment 1), so no continuation was run, as pre-registered. Per section 2.2, this is an initialisation failure. It is not evidence about the PINN loss, and no G2 question of section 1 is answered. Section 5 reports the runs and the diagnosis of the failure.

### 4.1 Kaggle sessions

| Session | Commit | Budget | Outcome | Notebook time |
|---|---|---|---|---|
| 2026-11-28, kernel `…-g2-pilot-df6358b` v2 | `df6358b` | 3.0 h | refused by the budget check: worst case 3.95 h | 0.13 h |
| 2026-11-29, same kernel v3 | `df6358b` | 4.0 h | refused by the budget check: worst case 4.23 h on a slower T4 | 0.17 h |
| 2026-11-29 21:34 UTC, kernel `…-g2-pilot-0f0dd30` | `0f0dd30` (amendment 1) | 3.7 h | **both gates failed**, no continuation | 2.76 h |

In every session, the tests of the commit (96 or 101) and the CUDA smoke run of every stage passed. The probes are in `results/g2/pilot/probe_kaggle_*.json`. The third session's probe measured 140.5 ms/step for pretraining and 74.2 ms/step for the continuation, and projected a worst case of 3.11 h. The pretraining itself ran at 155 ms/step, with peak GPU memory 11.6 GB, against 2.2 GB in the probe (the cause of the difference was not isolated). Total notebook time over the three sessions was 3.06 h, within the approved 4.2 GPU-hours.

The single archive `g2-init.zip` (SHA-256 `89b03f00…71b4`) and every file of both stage manifests verified after download. The weights are kept outside Git in `runs/g2_pilot/` and `~/Backups/physicsnemo-ldc-pinns/`. The gate records and pretraining histories are in `results/g2/pilot/init/`.


## 5. Initialisation results and diagnosis

### 5.1 Gates at step 30 000

Values from `gates.json` (GPU). The CPU recomputation by `scripts/diagnose_g2_init.py` agrees: 0.029242 against 0.029242 for the no-slip error of B, and 0.112280 against 0.112282 for the target error of C.

| Reference initialisation (B) | Value | Threshold | |
|---|---|---|---|
| Velocity error, whole cavity / core | 0.018 / 0.012 | ≤ 0.05 | pass |
| Centreline RMS, $u$ / $v$ | 0.0018 / 0.0027 $U$ | ≤ 0.02 $U$ | pass |
| $\psi_{\min}$ ratio | 1.006 | within 0.05 of 1 | pass |
| Vortex centre distance | 0.0039 $L$ | ≤ 0.02 $L$ | pass |
| **Wall no-slip RMS** | **0.0292 $U$** | ≤ 0.02 $U$ | **fail** |
| Lid RMS | 0.016 $U$ | ≤ 0.05 $U$ | pass |
| Gradient error | 0.018 | ≤ 0.10 | pass |
| Continuity ratio | 0.009 | ≤ 0.05 | pass |
| Momentum ratio | 0.035 | ≤ 0.10 | pass |
| Pressure-gradient error | 0.029 | ≤ 0.15 | pass |

| Lid-layer initialisation (C) | Value | Threshold | |
|---|---|---|---|
| **Velocity error against the analytic target** | **0.112** | ≤ 0.05 | **fail** |
| Fitted $\delta$ / target | 0.02608 / 0.02640 $L$ (−1.2%) | within 10% | pass |
| Share of $v$ | 0.006 | ≤ 0.02 | pass |
| **Recirculation $\lvert\psi_{\min}/\psi_{\min,\mathrm{ref}}\rvert$** | **0.116** | ≤ 0.02 | **fail** |

At the six checks (every 5000 steps), B improved steadily. Its velocity error went from 0.109 to 0.018, and its no-slip error fell from 0.059 to 0.029 by step 25 000 and then stayed there (0.0293, 0.0292). C's velocity error against the reference stayed at 0.86 to 0.89. Its recirculation ratio went 0.41, 0.09, about 0, about 0, about 0, 0.12: it passed at steps 15 000 to 25 000, but never at the same check as the target error. The C pretraining loss did not settle. It spiked to 12.4 at step 6000 and was 1.06 at step 30 000, with the pressure term at 0.2 to 0.5 and the velocity term near $4 \times 10^{-5}$ throughout.

### 5.2 Diagnosis (post hoc, on CPU)

The analyses below were chosen after the gates were seen. They explain the failures and change no pre-registered rule.

**B: the wall error comes from the singular lid corners.** 97% of the squared wall error lies on the 20 side-wall nodes within $0.02L$ of the two lid corners. There the boundary velocity jumps from $U$ to 0, and the network still has $0.49U$ one node below the left corner. Without those nodes, the no-slip RMS is $0.0049U$, and on the bottom wall it is $0.0048U$. The gate leaves out only the two corner nodes, whereas the pretraining loss and the derivative gates leave out the nodes within $0.02L$ of a lid corner. The network represents the reference flow, its derivatives and a consistent pressure to within every other gate. The failure is a mismatch between the no-slip gate and the corner singularity, and the plateau from step 25 000 suggests that more steps would not have removed it.

**C: the pressure term of the supervised loss cannot be satisfied and dominates it.** Section 1 noted that the lid layer's $g^\ast$ has a curl, so no pressure satisfies both momentum equations. The size of that part was not estimated before the run. Least squares on the masked nodes gives the smallest value of the pressure term any pressure can reach: 0.096 on 129 nodes per side and 0.112 on 257, rising with resolution. That is 83% and 65% of the norm of $g^\ast$. The term is therefore bounded below by about 0.1, compared with a velocity term near $4 \times 10^{-5}$, so the gradient of the loss is mostly the gradient of a term that cannot go to zero. The network's errors against its target are consistent with this:

- $u$ is 1% to 1.5% too large across the layer;
- there is residual motion below the layer (RMS $0.012U$, minimum $-0.021U$), where the target is zero. This motion is the recirculation the gate detects;
- 61% of the squared error lies more than $1.5\delta$ below the lid, and 38% within $0.05L$ of the lid corners. Without those corners, the error is still 0.092.

Whether C would pass with a satisfiable pressure target was not tested.

### 5.3 What this does and does not show

- The network of the example can be fitted to the reference flow at Re = 400 to 1.8% in velocity, 1.8% in velocity gradient and 2.9% in pressure gradient, with a momentum residual of 3.5% (research question 1, SUPPORTED BUT LIMITED: one seed, and one gate failed).
- Questions 2 to 5 are not answered, because no continuation was run. Outcome E of section 2.4 (inconclusive) applies.
- Nothing here bears on whether the PINN loss is degenerate.

### 5.4 Options, none adopted

Each would be a further amendment, committed before any run.

1. **No-slip gate.** Leave out the side-wall nodes within $0.02L$ of a lid corner, the radius the pretraining already uses. B would then pass, but this change was chosen after seeing the result, and it would have to be reported as such. The existing B weights could then be continued without new pretraining.
2. **C target.** Replace $g^\ast$ by its curl-free (least-squares) part, so that the pressure target is satisfiable. Alternatively, set $w_p = 0$ for C, because no pressure is consistent with a lid layer. Either needs a new C pretraining run of about 1.3 GPU-hours.
3. **C gates.** Express the C velocity gate in absolute terms ($U$) rather than relative to the small norm of the target.

## 6. Amendment G2-R1: repaired initialisations (protocol, frozen before any R1 run)

**Status of the pilot.** Sections 1 to 5 are unchanged, and so are the pilot's checkpoints (`runs/g2_pilot/`), records (`results/g2/pilot/`), gate outcomes and conclusions. The pilot stays a correctly executed, inconclusive experiment. It is not reclassified by R1.

**Provenance of the amendments.** Both amendments below were chosen **after** the pilot's gates had failed, from the diagnosis in section 5.2. They are not independent pre-experimental decisions, and any result that depends on them is reported with that qualification. R1 has its own configuration (`configs/g2_r1.yaml`), output directory (`runs/g2_r1/`), records (`results/g2/r1/`), Kaggle notebook (`kaggle/run_g2_r1.ipynb`) and archives (`g2r1-*.zip`).

### 6.1 R1-a: the no-slip gate of B leaves out the lid-corner regions

The wall no-slip RMS of gate B is computed without the side-wall nodes within $0.02L$ of a lid corner, the radius `g2.pretrain.corner_exclusion` that the pretraining targets already use (`g2.no_slip_value`, `g2.no_slip_split`). The threshold ($0.02U$) and every other B threshold are unchanged.

*Justification.* The boundary data of the cavity are discontinuous at the two lid corners: $u = U$ on the lid and $u = 0$ on the side walls, which meet there. Any continuous approximation (the network, or an interpolant of the reference) must pass from $U$ to 0 somewhere near each corner. Its error on the nodes nearest the corner is therefore of order $U$, over a distance set by the approximation's own resolution rather than by how well it fits the flow. The vorticity and pressure of the true flow are unbounded there as well, which is why the gradient and pressure targets of the pretraining, and the derivative gates, already leave out the nodes within $0.02L$ of a lid corner (section 1). With the gate measured the same way, it measures what the other gates measure: the fit away from the singularity. The excluded region is 20 of the 1535 wall nodes the gate uses, and its error is reported separately, not discarded.

*B is not pretrained again.* The pilot's checkpoint (`init.pt`, SHA-256 `999b91f6…44b7`) is copied after its manifest and this checksum verify (`run_g2.py`, `reuse_stage`), and its gates are recomputed. The original gate record is kept beside the new one as `gates_original_protocol.json`.

*CPU recomputation, done before any R1 GPU run* (`results/g2/r1/reference_gates_amended_cpu.json`). Every metric of the eleven gates agrees with the GPU record of the pilot to a relative $4 \times 10^{-5}$ or better. The sampled PINN loss is not a gate; it agrees to 1.1%, about 0.15 of its standard error, since CPU and CUDA draw different points.

| B wall error | Value |
|---|---|
| Original gate (two corner nodes excluded) | 0.0292 $U$ (fail) |
| **Amended gate** (side-wall nodes within $0.02L$ of a lid corner also excluded) | **0.0049 $U$ (pass, ≤ 0.02 $U$)** |
| Lid-corner regions: 20 nodes, RMS | 0.253 $U$, 97.3% of the squared wall error |

All eleven amended B gates pass on CPU.

### 6.2 R1-b: the pressure target of C is the realisable part of $g^\ast$

**Continuous formulation.** For the analytic lid-layer velocity $u^\ast$ (unchanged) with $v^\ast = 0$, the pilot's pressure target was $g^\ast = -(u^\ast\cdot\nabla)u^\ast + \nu\Delta u^\ast = (-u^\ast u^\ast_x + \nu\Delta u^\ast,\ 0)$. Its curl is not zero, so no pressure has $\nabla p = g^\ast$. R1 replaces it by the gradient of the pressure closest to it in $L^2$ over the cavity $\Omega$:

$$\hat p = \arg\min_p \int_\Omega |\nabla p - g^\ast|^2\,dA, \qquad \hat g = \nabla\hat p .$$

The Euler-Lagrange equations are the Neumann problem

$$\Delta\hat p = \nabla\cdot g^\ast \ \text{in}\ \Omega, \qquad \partial_n\hat p = g^\ast\cdot n \ \text{on}\ \partial\Omega,$$

and the boundary condition is the natural condition of the functional, not an extra assumption. It is solvable for every $g^\ast$, because $\int_\Omega \nabla\cdot g^\ast = \oint g^\ast\cdot n$. **Gauge:** $\hat p$ is unique up to a constant, fixed by $\overline{\hat p} = 0$. $\hat g$ does not depend on it, and the pretraining uses only $\hat g$. **Components:** $g^\ast = \hat g + r$ is the Helmholtz-Hodge decomposition. The solvable part is $\hat g$. The incompatible part $r$ has $\nabla\cdot r = 0$ in $\Omega$, $r\cdot n = 0$ on $\partial\Omega$, and $\int_\Omega r\cdot\nabla q = 0$ for every $q$, so no pressure can represent any of it.

**Discretisation** (`pinn_cavity.pressure_projection`). Pressure on the nodes of a uniform grid four times finer than the reference grid (2049 nodes per side, $h = L/2048$, about $\varepsilon/6$). Its gradient is taken on the edges by two-point differences, $(Dp)_{i+1/2,j} = (p_{i+1,j} - p_{i,j})/h$, with $g^\ast$ in closed form at the edge midpoints. Minimising $\sum_{\text{edges}} |Dp - g^\ast|^2$ gives $D^\top D\,p = D^\top g^\ast$. $D^\top D$ is the five-point Laplacian with the discrete natural Neumann condition, whose null space holds only the constants, with no odd-even modes. The type-II discrete cosine transform diagonalises it exactly, so the solve has no iteration error. $\hat g$ at a node is the mean of its two adjacent edges, and it is sampled at the 513-node reference grid, where the pretraining uses it on the same nodes as before.

**Projection residual and verification** (`scripts/verify_g2_r1_projection.py`, `results/g2/r1/projection_verification.json`; tests in `tests/test_pressure_projection.py`):

| Check | Result |
|---|---|
| Gradient field $\nabla\phi$ (non-zero normal flux): incompatible share, 33 / 65 / 129 / 257 nodes | $7.3, 1.8, 0.44, 0.11 \times 10^{-5}$: second order |
| Divergence-free field without normal flux: realisable share | $1.9 \times 10^{-3}$ to $3.1 \times 10^{-5}$ ($\to 0$ at second order) |
| $\nabla\phi$ + divergence-free field: each part recovered | to < 0.2% on 129 and 257 nodes |
| Orthogonality $\langle r, Dp\rangle / \lVert g\rVert^2$; mean of $p$ | < $10^{-12}$; 0 |
| Agreement with an independent sparse least-squares solve; gauge | same $p$ up to a constant, same $Dp$ for any added constant (test) |
| Lid layer, $g^\ast$ over the cavity: realisable / incompatible share of the norm | 0.975 / 0.220 (refinement 4); 0.976 / 0.218 (refinement 8) |
| Change of $\hat g$ on the pretraining nodes, refinement 1 / 2 / 4 against 8 | 6.3% / 1.8% / **0.48%** |
| $\lVert g^\ast - \hat g\rVert / \lVert g^\ast\rVert$ on the pretraining nodes | 0.52 |
| **Attainability**: smallest pressure term any pressure reaches (central differences on the pretraining nodes, 257 per side), original / projected target | **0.112 / $6.2 \times 10^{-5}$** |

The pilot's floor of section 5.2 (65% to 83% unrealisable) was computed for a different problem: least squares on the masked nodes only, with central differences, whose gradient operator has odd-even null modes. Posed on the whole cavity, 22% of the norm of $g^\ast$ is incompatible. Most of that norm sits in the thin side-wall layers of width $\varepsilon$, so on the pretraining nodes the projection changes the target by 52% of its norm there. With the projected target, the pressure term can be brought to $6 \times 10^{-5}$ instead of 0.11.

### 6.3 Unchanged

- **C gates:** the four thresholds of section 2.2, including the relative velocity error against the analytic target ≤ 0.05 and the recirculation $\lvert\psi_{\min}/\psi_{\min,\mathrm{ref}}\rvert$ ≤ 0.02. The absolute RMS error of C against its target is reported as a diagnostic only. Option 3 of section 5.4 is not adopted.
- **The C velocity target:** the analytic lid layer with $\delta/L = 0.026404$, $\varepsilon/L = 0.003004$.
- **Pretraining:** at most 30 000 steps, the schedule of amendment 1, and $w_g = w_p = 1$.
- **Everything else:** network, continuation loss, optimiser and schedule (reset before step 1), 5000 continuation steps with 1000 interior and 500 boundary points, Re = 400, seed 0, matched collocation points, checkpoints, diagnostics (section 2.3) and interpretation rules (section 2.4).
- **Execution rule:** no continuation unless both B and C pass their gates (section 2.2, `run_g2.py`).

### 6.4 GPU budget

At most 2.5 additional GPU-hours, approved, for one Kaggle session. Projected from the pilot's measurements on T4s:

| Item | Hours |
|---|---|
| C pretraining, 30 000 steps at the slowest measured 164 ms/step (the pilot's run: 155 ms/step) | 1.37 |
| Gate checks of C (6 quick, 1 full) and the re-gating of B | 0.02 |
| Three continuations, 5000 steps at 80.3 ms/step, +15% for tracking | 0.39 |
| Setup, tests, smoke run, probe, packaging (allowance) | 0.35 |
| **Worst case** | **2.12** |

The session budget is 2.4 h, leaving 0.1 h for the container start, which the notebook's clock does not see. As before, the notebook measures step times first and starts nothing if the worst case does not fit. It checks again before each continuation, and nothing is shortened. It writes the wall time of every step to `g2r1-timing.json`, so notebook time and active GPU time can be reported separately.

## 7. G2-R1 results

**Outcome: C failed its gates again, so no continuation was run. G2-R1 is INCONCLUSIVE (outcome E).** As in the pilot, this is an initialisation failure. It is not evidence about the PINN loss.

### 7.1 Session

Kernel `physicsnemo-ldc-pinns-g2-r1-r1-65f9d4d` (commit `65f9d4d`), 2026-11-30, one Tesla T4. The pilot kernel's output was attached as input, and B was taken from it after the archive's SHA-256 matched.

| Step | Wall time (`g2r1-timing.json`) |
|---|---|
| Clone, environment | 1.2 min |
| Tests (118 passed) | 1.5 min |
| CUDA smoke run | 0.2 min |
| Probe (C pretraining 138.0 ms/step, continuation 71.5 ms/step; projection 1.97 h) | 11.2 min |
| Init: reuse and re-gating of B, C pretraining 30 000 steps (150.4 ms/step, 75.4 min), gates | 76.4 min |
| **Notebook total** | **1.51 h** |
| Kaggle quota charged for the session | 1.52 h |

Active GPU computation was the C pretraining (75.4 min) plus the probe's timed steps and the gate checks. No continuation ran. The archive `g2r1-init.zip` (SHA-256 `753d4dad…c733`) and both stage manifests (13 files) verified after download. The records are in `results/g2/r1/`, and the weights are outside Git in `runs/g2_r1/` and `~/Backups/physicsnemo-ldc-pinns/`.

### 7.2 Gates

Recomputed on CPU by `scripts/analyse_g2.py --config g2_r1` (`results/g2/r1/g2_r1.json`). The worst relative difference from the GPU record is $3.7 \times 10^{-5}$ for B and $5.0 \times 10^{-4}$ for C, and the pass/fail outcomes are identical.

**B (reused, amended no-slip gate): PASS, all eleven.** On the GPU the amended no-slip RMS is $0.0049U$, the original-protocol value is still $0.0292U$, and the other ten metrics are those of section 5.1.

**C (projected pressure target): FAIL.**

| Gate | Pilot | **R1** | Threshold |
|---|---|---|---|
| Velocity error against the analytic target | 0.112 | **0.106** | ≤ 0.05 (fail) |
| Fitted $\delta$ / target | −1.2% | −1.5% | within 10% (pass) |
| Share of $v$ | 0.006 | 0.0007 | ≤ 0.02 (pass) |
| Recirculation $\lvert\psi_{\min}/\psi_{\min,\mathrm{ref}}\rvert$ | 0.116 | **0.091** | ≤ 0.02 (fail) |
| *Diagnostic:* absolute RMS error against the target | – | $0.0125U$ | no gate |
| *Diagnostic:* $\nabla p$ against the projected / original target | – / – | 0.39 / 1.81 | no gate |

At the six checks the recirculation ratio was 0.000, 0.082, 0.079, 0.060, 0.044, 0.091, and the target error never passed. The supervised loss did not settle (0.30 to 0.96 over the last 10 000 steps).

### 7.3 Diagnosis (post hoc, CPU; `scripts/diagnose_g2_r1_c.py`, `results/g2/r1/c_loss_decomposition.json`)

The projection removed the unrealisable part of the pressure target, but not the obstacle. The supervised loss of the trained C network, split by region over the pretraining nodes:

| Region | Share of nodes | Velocity term | Gradient term | Pressure term | Squared target gradient |
|---|---|---|---|---|---|
| Within $3\varepsilon$ of a side wall | 1.5% | 4% | **98%** | **95%** | 3% |
| Within $3\delta$ of the lid, elsewhere | 7.7% | 35% | 2% | 4% | 97% |
| Rest of the cavity | 90.8% | 60% | 0.5% | 0.6% | 0.3% |

The target's side-wall layers have width $\varepsilon = 0.0030L$, and the reference grid spacing is $0.65\varepsilon$, so each layer is sampled by about one and a half nodes. The network does not fit $u_x \sim U/\varepsilon$ across them, and almost all of the gradient and pressure error sits on those few nodes. Over batches of 8192 nodes the gradient term has mean 0.46 and standard deviation 0.38, with the 95th percentile 3.5 times the median: the sampled loss is heavy-tailed, as was the loss of lid-layer fields with unresolved $\varepsilon$ in G7. The velocity error that fails the gate sits mostly in the interior (60%) and the lid band (35%). Its interior part is the residual motion that forms the recirculation.

The value of $\varepsilon$ comes from the pre-registered rule (section 2.1): the smoothest member consistent with the G7 fits of networks whose own side-wall layers were below the grid resolution. **The C target as defined is not resolved on the grid the pretraining uses.** This was not foreseen in section 1, and the projection of R1-b does not address it.

### 7.4 What G2-R1 shows

- The repaired B initialisation passes every gate of the amended protocol, on GPU and CPU (finding F25 stands).
- The projection of $g^\ast$ is correct and verified. It reduces the attainable floor of the pressure term from 0.112 to $6 \times 10^{-5}$, but a network trained 30 000 steps on the projected target still fails the C gates.
- Research questions 2 to 5 remain unanswered, and nothing here bears on whether the PINN loss is degenerate.

## 8. Amendment G2-R2: continuations of A and B only (protocol, frozen before the R2 run)

**Status of the earlier experiments.** The pilot (sections 1 to 5) and G2-R1 (sections 6 and 7) are unchanged, together with their protocols, checkpoints, gate records, projection code, timings, classifications and conclusions. Both remain inconclusive.

**Provenance.** The decision to run A and B without C was made **after** C had failed its gates twice (pilot, R1). The section 2.2 rule that every continuation waits for both gates is lifted for R2 only. R2 has its own configuration (`configs/g2_r2.yaml`), output directory (`runs/g2_r2/`), records (`results/g2/r2/`), notebook (`kaggle/run_g2_r2.ipynb`) and archives (`g2r2-*.zip`).

**Research question.** Does the PINN objective of the example preserve a sufficiently accurate reference-initialised network, and how does that trajectory compare with a matched randomly initialised one? Whether training escapes from, or persists near, a lid-layer initialisation (research question 4, outcomes C and D of section 2.4) remains untested.

### 8.1 Initialisation B

The pilot's checkpoint is reused without new pretraining: `init.pt`, SHA-256 `999b91f6…44b7`, verified against its manifest and this value before use (`reuse_stage`). Its eleven gates, with the R1 no-slip amendment and unchanged thresholds, were recomputed on CPU under the R2 configuration before the run (`results/g2/r2/reference_gates_amended_cpu.json`), and all pass:

- wall no-slip: 0.0049 $U$ amended, 0.0292 $U$ by the original protocol; the 20 corner-region nodes: 0.253 $U$, 97.3% of the squared wall error;
- pressure gradient against $g^\ast$ of the reference: 0.029; momentum ratio 0.035; continuity ratio 0.009; gradient error 0.018;
- velocity error 0.018 (whole cavity) and 0.012 (core).

The GPU session verifies the checksum and recomputes the gates again before any continuation, and stops if any gate fails.

### 8.2 Continuations

There are exactly two runs: **A** (`random`, the initial weights of `engine.train_run` for seed 0) and **B** (`reference`). Both use Re = 400, seed 0, the 6 × 512 SiLU network, 5000 steps of 1000 interior and 500 boundary points, the PINN loss, optimiser and learning-rate schedule of the example (new Adam and scheduler before step 1), and the 513-node reference. One Kaggle T4.

**Independent random streams, matched points.** The initial weights come from the CPU generator, seeded with the seed when the network is built. The collocation points come from the generators re-seeded with seed + 1000 before step 1, identically for A and B (the pilot used seed + 0). The sampling distribution is unchanged. The continuation keeps a running SHA-256 of the float32 coordinates of every step's points and records it at every checkpoint (`collocation_hashes.json`). Hashing only reads the points, and a test shows it leaves the trajectory bit-identical. The analysis requires the A and B digests to be identical at every checkpoint.

**Records.** Model, optimiser, scheduler and RNG states at steps 0 (before any update), 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000 and 5000. The minibatch loss, its seven terms and the parameter-gradient norm are logged every 50 steps, and the velocity error on a 129-node subgrid every 250 steps (on GPU, inexpensive). Runtime and peak memory are recorded per run.

**CPU analysis** (`scripts/analyse_g2.py --config g2_r2`), on fixed points, at every checkpoint:

- velocity error, whole cavity and core;
- distance to the closest lid-layer field (cheap fit, section 2.3);
- $\psi_{\min}$ ratio, vortex centre, share and RMS of $v$;
- the PINN loss and its terms on 25 fixed draws (seed 3000);
- unweighted residuals on the 128 × 128 cell centres;
- wall and lid errors, with and without the lid-corner regions.

At steps 0, 1000, 3000 and 5000 it also runs the full G7 fit and computes the derivative metrics against the reference: pressure gradient against $g^\ast$, the momentum and continuity ratios.

### 8.3 Interpretation rules (registered before the run; `g2.r2_rules`, `analyse_g2.classify_r2`)

Notation as in section 2.4; "final" is step 5000. The thresholds are those of section 2.4 wherever they exist.

- **B accurate:** $E_B \le 0.15$ and $\Psi_B \ge 0.8$. **A accurate:** the same for A. **A failed:** $E_A \ge 0.6$.
- **Sustained deterioration of B:** $E_B \ge 0.30$ at both steps 4000 and 5000. A higher error at an earlier step alone is reported as transient.
- **B approaches a lid layer:** $D_B(5000) \le D_B(0)/2$ and $D_B(5000) < E_B(5000)$.
- **The loss of B decreased:** on the same 100 draws of 4000 interior and 2000 boundary points (seed 3000), the paired mean of $\mathcal{L}_B(5000) - \mathcal{L}_B(0)$ is negative and larger in magnitude than twice its standard error. The single-batch training records are not used for this.

| Reading | Rule |
|---|---|
| **A**: B stays accurate, A fails | B accurate and A failed |
| **B**: B deteriorates towards a lid layer | sustained, approaches a lid layer, and the loss decreased |
| **C**: B deteriorates without approaching a lid layer | sustained, and not reading B. The loss terms, the pressure adjustment and the corner regions are examined, and this is not classed as lid-layer attraction |
| **D**: both accurate | B accurate and A accurate |
| **E**: inconclusive | otherwise; or a check failed (gate, checksum, incomplete or non-finite run, non-identical points); or the reading depends on a velocity error within 0.03 (the device variation of G1) of its threshold |

Readings: A supports an optimisation or initialisation explanation under these conditions, but does not show that the loss is well posed or free of degeneracy. B supports that the objective and these dynamics can favour physically inaccurate states, but shows no global optimality or stability. With one seed, every reading is at most SUPPORTED BUT LIMITED. The C-specific questions remain untested whatever A and B show.

The analysis also separates the following effects, without changing the reading:

- **Stochastic fluctuations:** minibatch history against the fixed-point loss.
- **Corner effects:** wall error with and without the corner regions, and the lid term.
- **Pressure adjustment:** pressure-gradient error and momentum ratio at the principal steps.
- **Changes in individual loss terms:** the paired difference per term.
- **Movement towards a lid layer:** $D$, $\delta$, $\varepsilon$ and the share of $v$.

### 8.4 GPU budget

At most 0.75 additional GPU-hours, approved, for one Kaggle session with a 0.65 h notebook budget, leaving 0.1 h for the container start. Projected from the measured continuation step times (71.5 to 80.3 ms/step on T4s):

| Item | Hours |
|---|---|
| Two continuations, 5000 steps at 80.3 ms/step, +15% for tracking, hashing and checkpoints | 0.26 |
| Setup, tests, smoke run, probe, re-gating of B, initial gates of A, packaging (R1 measured 2.9 min of setup) | 0.15 |
| **Projected notebook total** | **0.41** |
| Container start, not seen by the notebook | about 0.05 to 0.1 |

The notebook measures step times first and does not start if the two continuations do not fit. It checks again before each run, never shortens a run, and writes the wall time of every step to `g2r2-timing.json`.

## 9. G2-R2 execution and independent CPU verification

The Kaggle worker ran the frozen commit `4b850cd22c10a5a4fbe13f88d1d018f2234c25fb` on 2026-11-30. Its execution log records all eleven B gates passing before either continuation. The two continuation commands took 397.3 s (B) and 401.9 s (A), and the notebook timing record reports 1282.6 s (0.356 h). The log reaches “G2 RUN COMPLETE” at about 1283 s and prints the packaging summary at about 1292 s. The notebook record measures wall time inside the notebook. The container start and account quota charge have different boundaries. See [execution excerpts](../results/g2/r2/kaggle_execution.json) and [timing record](../results/g2/r2/g2r2-timing.json).

The CPU verifier hashes each outer zip, compares every archived member against the extracted local copy, and checks the four internal manifests before loading checkpoint tensors. Each arm has the same 11 registered checkpoints, ends at exactly step 5000 and has matching cumulative collocation hashes at steps 10 through 5000. The step-zero tensors match the recorded initialization and the states contain a fresh Adam optimizer and a fresh LambdaLR scheduler with the registered decay. R2 inherits the 6 × 512 SiLU model, initial learning rate and per-step decay from the example. Both the continuation and the CPU reevaluation use the original seven-term loss in `engine.loss_terms`, with the signed-distance weighting on PDE residuals and the original lid weighting. The independently recomputed B gates use the R1 corner amendment. The original wall-error record remains available alongside them.

### 9.1 Reproduction

Restore the three zip archives and the outer checksum manifest. Verify the outer checksums, then extract the archives at the repository root so they populate the ignored `runs/g2_r2/` directory. From the repository root, using the locked Python environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/verify_g2_r2.py --archives "$ARCHIVE_DIR" --threads 2
python scripts/plot_g2_r2.py
pytest -q
```

The verifier is CPU-only. Its `weights_only=True` loader uses the existing restricted NumPy allowlist for the checkpoint RNG state. [Checkpoint metrics](../results/g2/r2/verified_checkpoints.csv), [paired draws](../results/g2/r2/paired_draws.csv), [profiles and verification](../results/g2/r2/independent_verification.json), and [plot fields](../results/g2/r2/verified_fields.npz) retain inputs to every figure. The original R2 analysis remains in [g2_r2.json](../results/g2/r2/g2_r2.json). Figure fields use a regular stride-four subset of the reference grid and full-resolution centerlines. The fits and numerical metrics use the full grid where specified.

### 9.2 Fitting and paired sampling

The supplementary fits use the G7 analytical field and its bounded least-squares objective in log-parameters, 24 starts, profile intervals and the original identifiability labels. The equal-weight horizontal fit includes every node of the 513 × 513 grid, as in the main G7 comparison. The fit score includes both horizontal mismatch and the entire vertical component because the analytical field has zero vertical velocity. Corner masking for the B wall gate is a distinct calculation. The trajectory CSV includes both the registered inexpensive fit and the full G7 fit, along with the component discrepancies, vortex diagnostics and pressure-gradient and residual comparisons.

For the loss comparison, both B checkpoints receive the same sampled tensors of 4000 interior and 2000 boundary points in each of 100 CPU draws. A and B endpoints are also evaluated on the registered draws. The uncertainty unit is one whole draw. This preserves the within-draw dependence from the geometry sampler and boundary normalization, and avoids treating points within a draw as independent replicates. The reported SE is the sample standard deviation of paired differences divided by the square root of the number of draws, under the sampling design that uses successive pseudorandom draws. The leave-one-draw-out range and lag-one correlation check sensitivity to individual draws and serial dependence. Seed 3001 provides a fresh set of evaluation draws with the same checkpoints. This checks Monte Carlo reproducibility while leaving training-seed variability unresolved. The SE is used for the protocol's descriptive decision rule.

### 9.3 Results and registered reading

| Arm | Step | Reference error | Registered distance | G7 distance | Recirculation / reference | Vertical RMS / U | Loss (25 draws) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 1 | 88.62 | 88.62 | 0.0005005 | 3.282e-05 | 0.5049 |
| A | 10 | 1.196 | 0.4013 | 0.4013 | -0.004067 | 0.0009025 | 0.2736 |
| A | 50 | 1.381 | 0.2542 | 0.2516 | 0.07131 | 0.001971 | 0.1415 |
| A | 100 | 0.9356 | 0.8694 | 0.8666 | 1.452 | 0.0706 | 0.1429 |
| A | 250 | 0.8825 | 0.2374 | 0.2374 | 0.1263 | 0.01083 | 0.03415 |
| A | 500 | 0.9525 | 0.3495 | 0.3495 | -0.0009916 | 0.003036 | 0.02866 |
| A | 1000 | 0.8429 | 0.2616 | 0.2603 | 0.204 | 0.003299 | 0.03365 |
| A | 2000 | 0.817 | 0.4234 | 0.4225 | 0.5527 | 0.003099 | 0.03445 |
| A | 3000 | 0.8884 | 0.2058 | 0.2058 | -1.444e-05 | 0.001628 | 0.01158 |
| A | 4000 | 0.8951 | 0.1696 | 0.1696 | -2.37e-05 | 0.002913 | 0.00779 |
| A | 5000 | 0.8968 | 0.2546 | 0.2546 | -0.0005945 | 0.002811 | 0.01836 |
| B | 0 | 0.01815 | 0.8044 | 0.8043 | 1.006 | 0.1876 | 0.001595 |
| B | 10 | 2.963 | 0.8214 | 0.8214 | 0.00416 | 0.6773 | 0.8822 |
| B | 50 | 1.236 | 0.1878 | 0.1878 | 0.1486 | 0.03626 | 0.04004 |
| B | 100 | 0.9899 | 0.1897 | 0.1897 | 0.03826 | 0.02014 | 0.01764 |
| B | 250 | 0.8865 | 0.2099 | 0.2099 | 0.01257 | 0.01644 | 0.01005 |
| B | 500 | 0.8701 | 0.2477 | 0.2477 | -3.568e-05 | 0.01588 | 0.007647 |
| B | 1000 | 0.8468 | 0.2354 | 0.2354 | 0.001354 | 0.01362 | 0.003523 |
| B | 2000 | 0.8342 | 0.2483 | 0.2482 | 0.09676 | 0.01445 | 0.001953 |
| B | 3000 | 0.8164 | 0.2565 | 0.2565 | 0.06371 | 0.01765 | 0.001285 |
| B | 4000 | 0.7976 | 0.2738 | 0.2737 | 0.2056 | 0.01842 | 0.001084 |
| B | 5000 | 0.8067 | 0.254 | 0.2538 | 0.09574 | 0.02224 | 0.001009 |

The independent recomputation gives **Reading B** under section 8.3. B rose from 1.81% error to 79.76% at step 4000 and 80.67% at step 5000. Both deciding errors exceed 0.30 by more than the 0.03 margin. B’s registered distance falls from 0.8044 to 0.254, less than half its initial distance and below its final reference error. Its loss reduction clears the registered decision rule. The largest absolute difference from the original CPU record across the endpoint criteria and paired loss statistics is 0.

The supplementary G7 scores for B are 0.8043 initially and 0.2538 finally. The two fitting procedures agree on the direction and approximate magnitude of the change in resemblance. The maximum absolute cheap-versus-full score discrepancies are 0.002749 for A and 0.0001657 for B. Fit parameters can be more sensitive than distance. The profile labels across all 22 fits are delta at bound (1), delta identified (21), eps at bound (6), eps identified (12), eps unbounded (4). Fits with unsuccessful convergence: none. Bound-limited and unresolved optima are marked in the parameter plot and recorded with profile ranges in the JSON file.

B deteriorates by the first saved post-update checkpoint, step 10. Its velocity error reaches 2.963 and vertical RMS reaches 0.6773 U. The first update's parameter-gradient norm is 7.53 for B and 1.32 for A. The exact onset within steps 1–9 is unresolved. The step-10 overshoot subsides, while the error remains above threshold at both deciding checkpoints. By step 50 the full-grid layer discrepancy reaches 0.1878. Subsequent adjustment is nonmonotone.

B’s pressure-gradient error grows from 0.02946 to 0.9138, and its momentum imbalance ratio grows from 0.03488 to 0.8932. Unweighted B residual RMS on cell centers changes from 0.3277 to 0.8164 for continuity, 0.4638 to 0.5394 for horizontal momentum, and 0.3699 to 0.09801 for vertical momentum. B’s wall error outside the lid-corner regions changes from 0.004874 to 0.01589 U. Lid horizontal RMS rises from 0.01585 to 0.1162 U. The gradient norms and minibatch losses are sampled histories. The checkpoint loss series uses fixed reevaluation points.

Both final fields have a thin lid-driven region, weak core motion, and a G7 discrepancy around 0.25, consistent with the earlier Re = 400 G7 fits. A’s final recirculation ratio is -0.0005945 and B’s is 0.09574. The slightly negative A ratio reflects a numerical minimum with effectively absent recirculation. On identical 100-draw evaluation points, A changes from 0.500313 to 0.0185422 and ends at 17.7 times B’s loss. Vertical RMS at the endpoints is 0.002811 U for A and 0.02224 U for B. Comparable layer distances describe resemblance to the same family and allow differences in the fields and fitted parameters.

### 9.4 Paired endpoint loss and figures

| Weighted term | B initial | B final | Change |
|---|---:|---:|---:|
| loss | 0.001523267 | 0.001048016 | -0.0004752507 |
| continuity | 1.267423e-05 | 0.000108699 | +9.602478e-05 |
| momentum_x | 6.065533e-06 | 5.986625e-05 | +5.380072e-05 |
| momentum_y | 3.876188e-06 | 5.636465e-06 | +1.760276e-06 |
| u_no_slip | 0.00110502 | 0.0004366821 | -0.0006683374 |
| v_no_slip | 0.0001092234 | 0.0001069192 | -2.304217e-06 |
| u_lid | 7.93653e-06 | 0.0003208065 | +0.00031287 |
| v_lid | 0.0002784712 | 9.406347e-06 | -0.0002690648 |

The paired B loss change is -0.0004752507 (SE 5.28081e-05, -31.20%). It is negative on 82 of 100 draws. The leave-one-draw-out mean runs from -0.000484672 to -0.000459175. The lag-one correlation is -0.092. Seed 3001 gives -0.0006212822 (SE 5.31046e-05). Improvements in horizontal no-slip and vertical lid loss drive the net reduction, with a much smaller improvement in vertical no-slip. Horizontal lid mismatch and all three weighted PDE residual terms increase. The direction is robust to dropping any one draw. These uncertainty estimates describe evaluation sampling conditional on the trained checkpoints.

- [Reference velocity error](../figures/g2/r2/reference_error.png)
- [Lid-layer distance](../figures/g2/r2/lid_layer_distance.png)
- [Objective](../figures/g2/r2/objective.png)
- [Loss components](../figures/g2/r2/loss_components.png)
- [Recirculation](../figures/g2/r2/recirculation.png)
- [Vertical velocity](../figures/g2/r2/vertical_velocity.png)
- [Velocity fields](../figures/g2/r2/velocity_fields.png)
- [Streamlines](../figures/g2/r2/streamlines.png)
- [Centerlines](../figures/g2/r2/centerlines.png)
- [Fit parameters](../figures/g2/r2/fit_parameters.png)
- [Paired loss](../figures/g2/r2/paired_loss.png)
- [G1 and G7 comparison](../figures/g2/r2/g1_g7_comparison.png)

For the tested Re = 400 architecture, initialization, Adam schedule and 5,000-step budget, optimization of the original objective can lower the loss while sharply degrading physical accuracy. The supervised start documents representability. A’s trajectory documents one random-start failure. B supplies evidence of objective reduction with deterioration from an accurate start and movement toward the analytical family. The data cover one seed. Optimization failure can coexist with this behavior. Stability, attraction, global optimality, and the C escape and persistence questions remain unresolved.

### 9.5 Follow-up experiments

The recommended next experiment is one Re = 400 A/B replication with a new random-start seed and a new matched collocation stream. Reuse the same archived B checkpoint and reapply its 11 gates. This isolates sensitivity to A's initial weights and the continuation sampling. An independently fitted B would address sensitivity to the supervised initialization and requires a separate budget. Keep the 5,000-step checkpoints and decision thresholds fixed for the replication.

| Candidate | Scientific question | Cost basis |
|---|---|---|
| Second seed, Re = 400 | Does the A/B result recur with a fresh collocation stream and random start? | Closest measured analog: 0.356 h notebook wall time, including approximately 0.222 h for the two continuation commands. A 0.45 h session estimate allows about 0.09 h for startup and variation. |
| A/B at Re = 100 | Does the deterioration occur where G1 showed stronger, though still weak, recirculation? | Approximately 0.36 h for the two arms and R2-style overhead plus supervised fitting and gates for a qualified B. The Re = 100 gate-passing cost is unmeasured. At the R1 measured 150.4 ms/step, 30,000 supervised steps would add about 1.25 h. |
| A/B at Re = 10 | Does the original objective preserve a good start in the low-Re control where it penalizes the analytical layer more strongly? | Same continuation analog. The Re = 10 supervised gate-passing cost is unmeasured. |
| Repair C initialization | Can an independently qualified near-layer start leave that family under the original recipe? | R1 used 75.4 minutes of C fitting without passing. The cost of reaching a passing C is unknown. A third 5,000-step arm at observed R2 rates adds about 0.11 h after gates pass. |
| G3-A1 | Does changing PDE residual weighting alter the observed trade-off? | One matched-budget arm would use roughly 0.11 h of continuation command time if the step cost is similar. At the full budget, G1 measured 0.85–0.88 h of training per arm. The modified objective's cost is unmeasured. |

Only the R2, R1 and G1 analogs in the table are measurements. No follow-up was run.

## 10. Proposed amendment G2-R3: one A/B replication with a new seed (protocol, CPU-validated, not run)

**Status: PENDING APPROVAL.** Written and validated on CPU on 2026-12-05. No GPU time is authorised for it, no Kaggle kernel has been prepared or submitted, and no network has been trained for it. The protocol is frozen at the pushed commit that an approval names, before any R3 session. Sections 1 to 9 are unchanged. They contain the pilot and R1 protocols and records (both inconclusive), the frozen R2 protocol (section 8) and the R2 evidence (section 9).

**Question.** Does Reading B of R2 (section 9.3) recur with a new random start for A and a new collocation stream shared by both arms?

**What R3 tests and what it holds fixed.** B is the same archived supervised initialisation as in R2: `runs/g2_pilot/re0400_seed0/reference/init/init.pt`, SHA-256 `999b91f6…44b7`, fitted once from the seed-0 initial weights. It is reused, re-verified and re-gated, not refitted. **Reusing B tests replication under new continuation sampling, with the supervised B initialisation held fixed.** R3 says nothing about sensitivity to B's own supervised fit. That needs an independently fitted B and a separate budget (section 9.5). For A, R3 also tests a new random start.

### 10.1 The single change: seed 0 → 3

`configs/g2_r3.yaml` inherits `configs/g2_r2.yaml` and sets only `study.seeds: [3]`, the name `g2_r3` (output directory `runs/g2_r3/`), `g2.amendment: R3`, the proposed budget, and a `g2.replication` record of the R2 stream. The test `test_r3_changes_only_the_seed_the_names_and_the_budget` asserts that nothing else differs. The code (`run_g2.initial_model`, `g2.continue_pinn`) derives the two random streams from the seed exactly as in R2:

| | R2 | R3 |
|---|---|---|
| A initial weights | CPU generator, seed 0 | CPU generator, seed 3 (G1 used 0, 1, 2; the pilot, R1 and R2 used 0) |
| Collocation stream, both arms | generators re-seeded with 0 + 1000 = 1000 before step 1 | 3 + 1000 = **1003** (no earlier run drew from it) |
| B initial weights | `init.pt` `999b91f6…44b7` | the same file |
| Run directory | `runs/g2_r2/re0400_seed0/` | `runs/g2_r3/re0400_seed3/` |

The CUDA sampler draws on the GPU, so the R3 digests cannot be predicted on CPU. Freshness is checked after the run. The analysis requires R3's collocation seed to differ from 1000, and none of its eleven running digests may equal any R2 digest (R2 final digest `eefdd9aa…c456`).

### 10.2 Preserved from R2 (section 8)

These are unchanged: the 6 × 512 SiLU network; the seven-term PINN loss of `engine.loss_terms` (signed-distance weighting, original lid weighting); a new Adam optimiser with the example's initial learning rate and a new LambdaLR per-step decay before step 1; 5000 continuation steps of 1000 interior and 500 boundary points; the matched, hashed collocation points; checkpoints with full states at steps 0, 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000 and 5000; logging every 50 steps and the 129-node velocity error every 250 steps; the eleven B gates with the R1 corner amendment and unchanged thresholds; the CPU diagnostics of section 8.2; the paired evaluation on 100 draws of 4000 / 2000 points (seed 3000, repeat seed 3001); and every threshold in `g2.r2_rules`. The execution order is B, then A, on one Kaggle T4.

### 10.3 Re-gating B (CPU, before any session)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/run_g2.py --config g2_r3 --stage reuse device=cpu output_dir=runs/g2_r3_cpu_check
```

The manifest and the SHA-256 of `init.pt` verified. All eleven gates pass under the R3 configuration (`results/g2/r3/reference_gates_amended_cpu.json`), in 197 s on one CPU thread. Every gate metric agrees with the R2 pre-run CPU record (`results/g2/r2/reference_gates_amended_cpu.json`) to a relative difference of at most about $5 \times 10^{-7}$, which is float32 summation-order noise. The values are those of section 8.1: velocity error 0.0181 (core 0.0120); no-slip error 0.0049 $U$ amended and 0.0292 $U$ by the original protocol; pressure gradient 0.029; momentum ratio 0.035; continuity ratio 0.009; gradient error 0.018. The Kaggle session re-verifies the checksum and recomputes the gates again before either continuation.

### 10.4 Interpretation (registered before the run)

R3 is classified on its own by the unchanged rules of section 8.3 (`analyse_g2.classify_r2`), including the 0.03 device-variation margin. One validity condition is added: a collocation stream that repeats R2's stream makes R3 inconclusive (Reading E). The two sessions are reported side by side and are not pooled.

| R3 reading | Reported as |
|---|---|
| B | Reading B replicated under a second continuation sampling stream and a second random start, with B's initialisation fixed |
| A, C or D | Reading B not replicated. Both readings are reported. R2 is not reclassified |
| E | Replication inconclusive (gate, checksum, incomplete or non-finite run, non-identical or repeated points, or a deciding error within 0.03 of its threshold) |

Whatever the outcome, the evidence covers one supervised B, one Reynolds number and two continuation streams. Every reading is at most SUPPORTED BUT LIMITED. The C-specific questions remain open and G2 remains PARTIAL.

### 10.5 Session: configuration, launch, artefacts and stop conditions

**Configuration:** `configs/g2_r3.yaml`. **Launcher:** [`kaggle/run_g2_r3.ipynb`](../kaggle/run_g2_r3.ipynb). Its code is the R2 notebook with only the R3 names, run directory and mode changed and the notebook budget guard set to 0.50 h (`test_r3_notebook_is_the_r2_notebook_with_r3_names_only`). The attached input is the pilot kernel output, as in R2. Its `g2-init.zip` is selected by SHA-256 `89b03f00…71b4`.

**Launch, only after approval** of the GPU time and of pushing the protocol commit (Kaggle clones the commit from GitHub):

```sh
SHA=$(git rev-parse HEAD)     # the pushed commit that contains this section
uv run python kaggle/prepare_g2_kernel.py --ref "$SHA" --notebook run_g2_r3.ipynb --mode R3 --budget-hours 0.50 \
    --kernel-source adebanjiadelowo/physicsnemo-ldc-pinns-g2-pilot-0f0dd30 --out /tmp/kernel-g2-r3
kaggle kernels push -p /tmp/kernel-g2-r3                     # kernel adebanjiadelowo/physicsnemo-ldc-pinns-g2-r3-r3-<SHA[:7]>
kaggle kernels output adebanjiadelowo/physicsnemo-ldc-pinns-g2-r3-r3-<SHA[:7]> -p runs/archives/g2-r3-<SHA[:7]>
```

In order, the session runs: the clone and a clean-tree check, `uv sync --frozen`, the test suite, a CUDA smoke run, the timing probe, then `run_g2.py --config g2_r3 --stage init` (reuse and re-gating of B, the seed-3 random initialisation A), and `--stage continuation` for `reference`, then `random`.

**Expected artefacts** in `/kaggle/working` (outside Git; `*.zip` and `runs/` are ignored). Sizes are from R2:

| File | Content |
|---|---|
| `g2r3-init.zip` (~19 MB) | `runs/g2_r3/re0400_seed3/{reference,random}/init/` with `init.pt`, `gates.json`, `gates_original_protocol.json`, `reuse.json`, manifests; `metadata_*.json` |
| `g2r3-reference.zip` (~146 MB) | `runs/g2_r3/re0400_seed3/reference/continuation/`: 11 checkpoints, `history.csv`, `collocation_hashes.json`, `continuation.json`, `SHA256SUMS`, `DONE` |
| `g2r3-random.zip` (~144 MB) | the same for `random` |
| `g2r3-SHA256SUMS.txt`, `g2r3-timing.json`, `g2r3-probe.json`, `nvidia-smi.txt`, `pip-freeze.txt` | outer checksums, per-step wall time, probe, environment |

**Stop conditions.** None of them reduces the run.

1. `REF` is not a 40-character SHA, the checked-out commit differs, or the tree is dirty: abort.
2. CUDA is not available: abort (no CPU fallback).
3. Any test fails, or the smoke run fails or modifies the clone: abort.
4. `g2-init.zip` with SHA-256 `89b03f00…71b4` is not under `/kaggle/input`: abort.
5. The reused manifest or `init.pt` SHA-256 (`999b91f6…44b7`) does not verify: `SystemExit`.
6. Any of the eleven B gates fails: exit status 2, `STATUS: gates failed`, no continuation.
7. The projected continuation time exceeds the time left: `R3 NOT STARTED`.
8. Before each arm, `1.15 × 5000 × (s/step) + 0.05 h` exceeds the time left: that arm does not start, and the earlier stages stay packed.
9. A non-finite training loss: `RuntimeError`.

After the run, any of these makes the reading E: identical A/B digests missing at any checkpoint; a stream that repeats R2's; an incomplete checkpoint list; or a mismatch in a checksum or initial state. A stop at condition 6, 7 or 8 ends the session. Any further session (for example `RESUME`) needs a new approval.

**CPU analysis after download** (repository root, CPU only; verify the outer checksums, then extract the three archives at the root):

```sh
(cd runs/archives/g2-r3-<SHA7> && shasum -a 256 -c g2r3-SHA256SUMS.txt)
for z in init reference random; do unzip -o runs/archives/g2-r3-<SHA7>/g2r3-$z.zip; done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/analyse_g2.py --config g2_r3 --archives runs/archives/g2-r3-<SHA7> --out results/g2/r3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/verify_g2_r2.py --config g2_r3 --archives runs/archives/g2-r3-<SHA7> --threads 2
uv run python scripts/plot_g2_r2.py --records results/g2/r3 --out figures/g2/r3
uv run pytest -q
```

Expected records are `results/g2/r3/{g2_r3.json, trajectories.csv, fields.npz, verified_checkpoints.csv, paired_draws.csv, independent_verification.json, verified_fields.npz}` and the twelve figures in `figures/g2/r3/`. Checkpoints stay out of Git.

### 10.6 GPU budget (proposed, not authorised)

| Item | Hours | Basis |
|---|---|---|
| R2 notebook wall time | 0.356 | **measured** (`g2r2-timing.json`: 1282.6 s) |
| of which the two continuation commands | 0.222 | measured (397.3 s + 401.9 s) |
| Container start and variation | about 0.09 | estimate |
| **Expected session** | **about 0.45** | **estimate**, not a measurement |
| Notebook guard `BUDGET_HOURS` | 0.50 | limit, set in the launcher |
| **Upper bound of the quota charge** | **about 0.55 to 0.6** | 0.50 h guard plus the container start (estimate) |

The notebook guard `BUDGET_HOURS = 0.50` limits notebook wall time. The container start is outside it, so the quota charge can exceed the notebook time by that start. The guard sets the upper bound and does not lengthen the run: the expected session remains about 0.45 h (estimate). In R2, A started about 0.24 h into the notebook. With 0.50 h, about 0.26 h would remain at that point against the guard's 0.16 h, a margin of about 0.09 h (roughly 5.5 min). A 0.45 h guard would have left about 0.04 h (2.5 min), so a slower T4 or slower setup could have stopped the session before A. The approval should cover the upper bound, about 0.6 GPU-hours.

### 10.7 CPU validation done for this protocol

- `tests/test_g2_r3.py` (9 tests) checks the following:
  - The configuration differs from R2 only in the seed, names and budget.
  - Seed 3 and stream 1003 were not used before.
  - The R3 B gate record passes and matches R2's.
  - A tiny CPU run of the full R3 pipeline from one verified B produces identical A/B digests at seed 1003. Its B checksum equals the R2 pipeline's, its A weights equal seed 3's and differ from seed 0's, and no digest equals the R2 pipeline's.
  - The analysis flags a repeated stream.
  - The archive verifier accepts `g2r3-*` archives and keeps R2 as its default.
  - The notebook and kernel preparation work for R3.
- The B re-gating of section 10.3.
- The full test suite.

## 11. G2-R3 execution and independent CPU verification

Section 10 is the protocol. It was frozen at commit `cc3dd3655b4fdf947124fe5f77966a8e2f56622b` and is not changed here. On 2026-12-05 the R3 session was approved at 0.6 GPU-hours, the upper bound of section 10.6. The kernel `adebanjiadelowo/physicsnemo-ldc-pinns-g2-r3-r3-cc3dd36` was pushed at 20:38 UTC with `REF` set to that commit, `MODE = "R3"` and `BUDGET_HOURS = 0.5`. These three settings are the only differences from the tracked notebook. The later lint commit `552a20c` was not run.

The worker checked out `cc3dd36` on a Tesla T4, and its 144 tests and the CUDA smoke run passed. The probe measured 71.6 ms per continuation step (R2: 70.8 ms) and projected 0.38 h against 0.44 h left. B was unpacked from the pilot kernel output and its manifest and `init.pt` verified. All eleven amended gates passed. The two continuation commands took 390.2 s (B) and 391.5 s (A). A started 898.6 s (0.25 h) into the notebook. The notebook ended with `STATUS: complete` and its timing record reports 1275.1 s (0.354 h; R2: 0.356 h). Kaggle reported COMPLETE about 22 minutes after the push. None of the stop conditions of section 10.5 fired. See [execution excerpts](../results/g2/r3/kaggle_execution.json), [timing](../results/g2/r3/g2r3-timing.json) and [probe](../results/g2/r3/g2r3-probe.json).

### 11.1 Integrity and reproduction

The three archives match the outer manifest [`g2r3-SHA256SUMS.txt`](../results/g2/r3/g2r3-SHA256SUMS.txt) and were extracted at the repository root into the ignored `runs/g2_r3/`. The CPU commands of section 10.5 were run as written: `analyse_g2.py --config g2_r3`, `verify_g2_r2.py --config g2_r3 --threads 2`, `plot_g2_r2.py --records results/g2/r3` and `pytest -q` (144 passed). The checks give the following results:

- Every member of the three archives matches the extracted copy and the four internal manifests.
- Each arm has the 11 registered checkpoints, ends at step 5000, and has identical A/B cumulative collocation digests at steps 10 to 5000, drawn from seed 1003.
- No R3 digest equals an R2 digest. The flag `collocation stream repeats the replicated run` is false.
- The A weight matrices at step 0 equal the seed-3 initialisation and differ from seed 0's.
- The B step-0 state equals the archived `init.pt`. The B0 paired-loss estimate on the registered draws equals R2's to the last digit (0.001523267), as it must for an unchanged B and unchanged evaluation draws.
- The GPU B gate record agrees with the CPU re-gating record [`reference_gates_amended_cpu.json`](../results/g2/r3/reference_gates_amended_cpu.json) to within 1e-4 relative on every field, derivative and wall metric. Only the informational sampled-loss estimates differ (up to 19% for the small `v_no_slip` term), because the GPU sampler draws different points.
- The original analysis and the independent recomputation agree exactly: the largest absolute difference across the classification quantities is 0.
- Rerunning the plot script reproduces all twelve figures byte for byte.

### 11.2 Results and registered reading

| Arm | Step | Reference error | Registered distance | G7 distance | Recirculation / reference | Vertical RMS / U | Loss (25 draws) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 1 | 69.38 | 69.38 | 0.0003353 | 3.323e-05 | 0.505 |
| A | 10 | 1.17 | 0.4013 | 0.4013 | -0.002534 | 0.002664 | 0.2467 |
| A | 50 | 1.391 | 0.2493 | 0.2466 | 0.06218 | 0.0005245 | 0.1415 |
| A | 100 | 0.8886 | 0.5841 | 0.5841 | 0.9571 | 0.05433 | 0.0668 |
| A | 250 | 0.9067 | 0.2895 | 0.2895 | 0.03566 | 0.001992 | 0.02762 |
| A | 500 | 0.869 | 0.2449 | 0.2434 | 0.03476 | 0.001996 | 0.02804 |
| A | 1000 | 0.8981 | 0.2807 | 0.2807 | 0.07482 | 0.001514 | 0.01215 |
| A | 2000 | 0.8319 | 0.4019 | 0.4008 | 0.4696 | 0.04347 | 0.05607 |
| A | 3000 | 0.8667 | 0.2566 | 0.2566 | 0.1595 | 0.003567 | 0.02518 |
| A | 4000 | 0.8929 | 0.2689 | 0.2689 | -0.0008557 | 0.005501 | 0.0193 |
| A | 5000 | 1.532 | 0.3989 | 0.3989 | -0.0107 | 0.008847 | 0.3099 |
| B | 0 | 0.01815 | 0.8044 | 0.8043 | 1.006 | 0.1876 | 0.001595 |
| B | 10 | 2.989 | 0.7798 | 0.7796 | -0.004505 | 0.6578 | 1.028 |
| B | 50 | 1.283 | 0.1963 | 0.1963 | 0.1297 | 0.03535 | 0.03997 |
| B | 100 | 1.048 | 0.2374 | 0.2374 | 0.1708 | 0.03411 | 0.02039 |
| B | 250 | 0.9467 | 0.2306 | 0.2306 | -0.0001673 | 0.02165 | 0.01229 |
| B | 500 | 0.8336 | 0.2505 | 0.2505 | 0.146 | 0.0195 | 0.007595 |
| B | 1000 | 0.7982 | 0.3075 | 0.3075 | 0.2574 | 0.02447 | 0.005269 |
| B | 2000 | 0.7729 | 0.3657 | 0.3657 | 0.4243 | 0.01998 | 0.006717 |
| B | 3000 | 0.7787 | 0.2578 | 0.2578 | 0.03354 | 0.02693 | 0.002462 |
| B | 4000 | 0.7305 | 0.3298 | 0.3297 | 0.2725 | 0.03492 | 0.002511 |
| B | 5000 | 0.7488 | 0.2929 | 0.2928 | 0.1457 | 0.03525 | 0.001266 |

R3 is classified on its own by the unchanged rules of section 8.3, as registered in section 10.4. The independent recomputation gives **Reading B**:

- **Sustained deterioration.** B rose from 1.81% error to 73.05% at step 4000 and 74.88% at step 5000. Both deciding errors exceed 0.30 by more than the 0.03 margin.
- **Approach to the lid layer.** B's registered distance falls from 0.8044 to 0.2929, below half its initial distance (0.4022) and below its final reference error.
- **Loss decrease.** The paired B loss change is -0.0002240 with SE 5.682e-05. Its magnitude is 3.9 standard errors, above the registered 2.
- **A failed.** A ends at 153.2% error, above the 0.6 failure threshold. No deciding quantity lies within 0.03 of its threshold.

Under the table of section 10.4, **Reading B is replicated under a second continuation sampling stream and a second random start, with B's initialisation fixed.**

| Quantity | R2 (seed 0, stream 1000) | R3 (seed 3, stream 1003) |
|---|---:|---:|
| B error at steps 4000 / 5000 | 0.7976 / 0.8067 | 0.7305 / 0.7488 |
| B peak error (step 10) | 2.963 | 2.989 |
| B registered distance, initial → final | 0.8044 → 0.254 | 0.8044 → 0.2929 |
| B recirculation / reference, final | 0.09574 | 0.1457 |
| Paired B loss change (seed 3000) | -0.0004753 (SE 5.28e-05, -31.2%) | -0.0002240 (SE 5.68e-05, -14.7%) |
| Draws with a negative change | 82 of 100 | 65 of 100 |
| Paired B loss change (seed 3001) | -0.0006213 (SE 5.31e-05) | -0.0003720 (SE 5.74e-05) |
| A error at step 5000 | 0.8968 | 1.532 |
| Continuation commands B / A | 397.3 s / 401.9 s | 390.2 s / 391.5 s |

The qualitative course of B recurs. B deteriorates by the first saved checkpoint: at step 10 its error is 2.989 and its vertical RMS is 0.6578 U. By step 50 it lies about 0.2 from the lid-layer family, and the error stays between 0.73 and 1.05 from step 100 to step 5000. The R3 loss reduction is about half of R2's. It is negative on fewer draws, and its leave-one-draw-out range (-0.0002341 to -0.0002049) excludes zero. It still clears the registered rule.

The pattern of B's diagnostics also recurs:

- Pressure-gradient error grows from 0.02946 to 0.861 (R2: 0.9138), and the momentum imbalance ratio from 0.03488 to 0.6861 (R2: 0.8932).
- The wall error away from the lid corners rises from 0.004874 to 0.02126 U, and the lid horizontal RMS from 0.01585 to 0.1249 U.
- As in R2, the net loss reduction comes from horizontal no-slip (-0.0009432) and vertical lid (-0.0001248). Horizontal lid (+0.0004266), all three weighted PDE terms and, unlike R2, vertical no-slip (+0.0002630) increase.

A's final checkpoint lies on a late excursion of the loss. Its 25-draw loss rises from 0.0193 at step 4000 to 0.3099 at step 5000, and the last logged minibatch loss is 0.3355. A was above the failure threshold at every checkpoint from step 10 onwards. A's step-5000 G7 fit is not a lid layer ($\delta$/width 4.40). This affects A's endpoint description only and no B criterion.

The full G7 fits converged at all 22 checkpoints. Profile labels are delta identified (20), at bound (1), unbounded (1), and eps identified (12), at bound (6), unbounded (4). The maximum cheap-versus-full score discrepancies are 0.002679 for A and 0.0002019 for B.

### 11.3 Records and figures

[Checkpoint metrics](../results/g2/r3/verified_checkpoints.csv), [paired draws](../results/g2/r3/paired_draws.csv), [profiles and verification](../results/g2/r3/independent_verification.json), [plot fields](../results/g2/r3/verified_fields.npz), [analysis record](../results/g2/r3/g2_r3.json), [trajectories](../results/g2/r3/trajectories.csv) and [fields](../results/g2/r3/fields.npz). The figures use the R2 plotting script:

- [Reference velocity error](../figures/g2/r3/reference_error.png)
- [Lid-layer distance](../figures/g2/r3/lid_layer_distance.png)
- [Objective](../figures/g2/r3/objective.png)
- [Loss components](../figures/g2/r3/loss_components.png)
- [Recirculation](../figures/g2/r3/recirculation.png)
- [Vertical velocity](../figures/g2/r3/vertical_velocity.png)
- [Velocity fields](../figures/g2/r3/velocity_fields.png)
- [Streamlines](../figures/g2/r3/streamlines.png)
- [Centerlines](../figures/g2/r3/centerlines.png)
- [Fit parameters](../figures/g2/r3/fit_parameters.png)
- [Paired loss](../figures/g2/r3/paired_loss.png)
- [G1 and G7 comparison](../figures/g2/r3/g1_g7_comparison.png)

The checkpoints are kept outside Git in `runs/archives/g2-r3-cc3dd36/` and `runs/g2_r3/`.

### 11.4 Scope

R2 and R3 are reported side by side and are not pooled. Together they show the B behaviour under two continuation sampling streams. A had two random starts, but B came from one supervised initialisation (fitted from seed 0) at one Reynolds number, with one architecture, one Adam schedule and a 5000-step budget. Sensitivity to B's own fitting is not tested. The reading remains SUPPORTED BUT LIMITED. The C-specific questions remain open, and G2 remains PARTIAL. No further GPU time is approved.

## 12. Proposed amendment G2-R4: an independently fitted B (protocol, CPU-validated, not run)

R2 and R3 continued the same supervised B (`init.pt` `999b91f6…44b7`, fitted from seed 0 in the pilot). Reading B recurred under a second random start and a second collocation stream (section 11), but sensitivity to B's own fitting is untested. R4 fits a new B with the pilot's supervised procedure and a new seed, gates it under the R1 amendment, and runs the R2 A/B comparison from it. This section was written after R2 and R3 had been analysed. It is registered before any R4 run, and none of its choices depends on R4 data.

### 12.1 What changes

Configuration: [`configs/g2_r4.yaml`](../configs/g2_r4.yaml), inheriting from `g2_r2`.

| Element | R2 | R3 | R4 |
|---|---|---|---|
| Seed | 0 | 3 | 4 |
| B | pilot fit (seed 0), reused | same, reused | **new fit from the seed-4 initial weights** |
| B pretraining points | CUDA generator seeded 1000 (pilot) | (reused) | CUDA generator seeded 1004 |
| B gates | 11, R1 amendment | same | same, checked at step 30 000 only |
| A start | seed 0 | seed 3 | seed 4 |
| Continuation stream, shared by A and B | 1000 | 1003 | 1004 |

No earlier run used seed 4 (G1 and the local study: 0, 1, 2; pilot, R1 and R2: 0; R3: 3). As in R2, B is fitted from the same initial weights from which A starts. The pretraining generator is a separate CUDA `torch.Generator`. The continuation re-seeds the global generators. These are distinct streams, so the shared number 1004 creates no overlap.

**One pretraining setting changes:** `g2.pretrain.check_every` goes from 5000 to 30 000. The pilot checked the gates every 5000 steps under the original no-slip gate. It never passed, so the archived B was trained for the full 30 000 steps (`results/g2/pilot/init/reference/pretrain.json`). From step 15 000 the only failing check was the original no-slip gate, which the R1 amendment relaxes. Under the R1 gates, a check at 15 000 steps could therefore stop a seed-4 B at about 4.7% velocity error, against the 1.8% of the archived B. That would confound "a different fit" with "a shorter fit". Checking only at step 30 000 reproduces the procedure that actually produced the archived B. The checks only evaluate the network and do not draw from the pretraining generator, so fewer checks do not change the trained weights (`test_gate_checks_do_not_change_the_fitted_b`).

### 12.2 What is preserved

Everything else is inherited unchanged from R2 and its parents:
- the 6 × 512 SiLU network;
- the supervised loss with its weights, 8192 points per step, learning rate 1e-3 decaying towards 1e-5 over 40 000 steps, at most 30 000 steps, and the 0.02 L corner exclusion;
- the eleven B gate thresholds with the R1 no-slip amendment;
- the seven-term PINN loss, and a new Adam optimiser and LambdaLR schedule before continuation step 1;
- 5000 continuation steps of 1000 interior and 500 boundary points, and the eleven checkpoints with full states;
- the paired evaluation draws (seeds 3000 and 3001), every `r2_rules` threshold, and the 0.03 device-variation margin.

The pilot, R1, R2 and R3 records and classifications are not changed.

### 12.3 Interpretation (registered before the run)

R4 is classified on its own by the unchanged rules of section 8.3. Two validity conditions are added, and either one makes R4 inconclusive (Reading E):
- a collocation stream that repeats R2's or R3's;
- a B equal to the archived B, or one not fitted for the full 30 000 steps with a single gate check at step 30 000.

R2, R3 and R4 are reported side by side and are not pooled.

| R4 outcome | Reported as |
|---|---|
| B gates fail at step 30 000 | The fitting procedure did not qualify a second B. This is an initialisation result, as in the pilot, and not evidence about the objective. No continuation runs, and R2 and R3 stand |
| Reading B | Reading B recurs from an independently fitted B, with a third random start and a third continuation stream |
| Reading A, C or D | Reading B not replicated from a second B. All three readings are reported. R3 changed A and the stream without changing the reading, which points to B's fit, but R4 also changes A and the stream, so the cause is not isolated |
| Reading E | Inconclusive (gate, checksum, incomplete or non-finite run, non-identical or repeated points, a repeated or short B, or a deciding error within 0.03 of its threshold) |

Descriptive only, not part of the reading: the initial errors of the two Bs (archived: 1.81%), and the relative L2 distance between their initial velocity fields on the stride-four grid (`B_0_u`, `B_0_v` in `verified_fields.npz` of R2 and R4).

Whatever the outcome, the evidence covers one Reynolds number, one architecture, one Adam schedule and one 5000-step budget. Every reading is at most SUPPORTED BUT LIMITED. The C-specific questions remain open and G2 remains PARTIAL.

### 12.4 Session: launch, artefacts and stop conditions

**Launcher:** [`kaggle/run_g2_r4.ipynb`](../kaggle/run_g2_r4.ipynb). It is the R3 notebook with the R4 names and three changes, checked by `test_r4_notebook_is_the_r3_notebook_without_the_reused_b`:
- the notebook budget guard is 2.0 h;
- the block that unpacks the pilot's B from an attached kernel output is removed, together with its checksum constant;
- the smoke run no longer deletes `g2.reuse_init`, which is null in R4.

No kernel output is attached.

**Launch, only after approval** of the GPU time and of pushing the protocol commit:

```sh
SHA=<full SHA of the pushed commit that contains this section>
uv run python kaggle/prepare_g2_kernel.py --ref "$SHA" --notebook run_g2_r4.ipynb --mode R4 --budget-hours 2.0 --out /tmp/kernel-g2-r4
kaggle kernels push -p /tmp/kernel-g2-r4                     # kernel adebanjiadelowo/physicsnemo-ldc-pinns-g2-r4-r4-<SHA[:7]>
kaggle kernels output adebanjiadelowo/physicsnemo-ldc-pinns-g2-r4-r4-<SHA[:7]> -p runs/archives/g2-r4-<SHA[:7]> \
    --file-pattern '^(g2r4-|nvidia-smi|pip-freeze)'          # the archives and records, not the repository clone
```

In order, the session runs:
1. the clone and a clean-tree check, `uv sync --frozen`, the test suite and a CUDA smoke run;
2. the timing probe: 200 pretraining steps, one quick and one full gate check, and 200 continuation steps;
3. `run_g2.py --config g2_r4 --stage init`: the 30 000-step pretraining of B, its eleven gates at step 30 000, and the seed-4 random initialisation A;
4. `--stage continuation` for `reference`, then `random`.

**Expected artefacts** in `/kaggle/working` (sizes from R3):

| File | Content |
|---|---|
| `g2r4-init.zip` (~19 MB) | `runs/g2_r4/re0400_seed4/{reference,random}/init/`: `init.pt`, `gates.json`, `pretrain.json`, `pretrain_history.csv`, manifests; `metadata_*.json` |
| `g2r4-reference.zip` (~146 MB) | `runs/g2_r4/re0400_seed4/reference/continuation/`: 11 checkpoints, `history.csv`, `collocation_hashes.json`, `continuation.json`, `SHA256SUMS`, `DONE` |
| `g2r4-random.zip` (~144 MB) | the same for `random` |
| `g2r4-SHA256SUMS.txt`, `g2r4-timing.json`, `g2r4-probe.json`, `nvidia-smi.txt`, `pip-freeze.txt` | outer checksums, per-step wall time, probe, environment |

**Stop conditions.** None of them reduces the run.

1. `REF` is not a 40-character SHA, the checked-out commit differs, or the tree is dirty: abort.
2. CUDA is not available: abort.
3. Any test fails, or the smoke run fails or modifies the clone: abort.
4. The probe's projected pretraining and continuations exceed the time left: `R4 NOT STARTED`.
5. A non-finite supervised loss during pretraining: `RuntimeError`.
6. Any of the eleven B gates fails at step 30 000: exit status 2, `STATUS: gates failed`, `g2r4-init.zip` is packed, and no continuation runs.
7. Before each arm, `1.15 × 5000 × (s/step) + 0.05 h` exceeds the time left: that arm does not start, and the earlier stages stay packed.
8. A non-finite training loss in a continuation: `RuntimeError`.

The guard is checked before the init stage and before each continuation, not inside the pretraining. A pretraining far slower than the probe's projection would therefore run to its end before the guard stops the continuations (section 12.5). A stop at condition 4, 6 or 7 ends the session. Any further session (for example `RESUME`, which skips a verified init stage) needs a new approval.

**CPU analysis after download** (repository root, CPU only):

```sh
(cd runs/archives/g2-r4-<SHA7> && shasum -a 256 -c g2r4-SHA256SUMS.txt)
for z in init reference random; do unzip -o runs/archives/g2-r4-<SHA7>/g2r4-$z.zip; done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/analyse_g2.py --config g2_r4 --archives runs/archives/g2-r4-<SHA7> --out results/g2/r4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/verify_g2_r2.py --config g2_r4 --archives runs/archives/g2-r4-<SHA7> --threads 2
uv run python scripts/plot_g2_r2.py --records results/g2/r4 --out figures/g2/r4
uv run pytest -q
```

Without `g2.reuse_init`, the verifier checks B differently. It requires a pretraining record of exactly 30 000 steps with a single passing gate check at step 30 000, and an `init.pt` checksum different from the archived B's. It also recomputes the eleven gates on CPU. The analysis adds the flag `B repeats the initialisation of a replicated run`. If the gates fail on the GPU, the init archive is analysed alone (`analyse_g2.py --config g2_r4`, gates and pretraining record only).

### 12.5 GPU budget (proposed, not authorised)

| Item | Hours | Basis |
|---|---|---|
| B pretraining, 30 000 steps | 1.297 | **measured** in the pilot session `0f0dd30` on a T4: 4669.8 s, 155.4 ms/step, peak memory 11.6 GB |
| Setup, tests, smoke run, continuation probe | 0.13 | **measured** in R3 (466 s) |
| Pretraining part of the probe, final full gates, random init | about 0.02 | estimate (200 steps at 155 ms, plus the 16 s R3 init stage) |
| Two continuations with packaging | 0.23 | **measured** in R3 (390.2 s + 391.5 s, plus packing) |
| **Notebook time** | **about 1.67** | sum of the above; an estimate |
| Container start and variation | about 0.1 | estimate |
| **Expected session** | **about 1.8** | **estimate**, not a measurement |
| Notebook guard `BUDGET_HOURS` | 2.0 | limit, set in the launcher |
| **Upper bound of the quota charge** | **about 2.1** | 2.0 h guard plus the container start (estimate) |

A would start about 1.56 h into the notebook and needs about 0.16 h (`CONT_HOURS`), leaving about 0.27 h of margin under the 2.0 h guard. Pretraining could run about 20% slower than in the pilot before A is refused. The pilot's probe measured 140.5 ms/step against 155.4 ms/step in the actual pretraining, so the probe can under-project by about 10%. The guard cannot stop the pretraining itself. A pretraining more than about 40% slower than the pilot's would carry the notebook past 2.0 h before the guard stops the continuations. The approval should cover the upper bound, about 2.1 GPU-hours.

### 12.6 CPU validation done for this protocol

- `tests/test_g2_r4.py` (11 tests) checks the following:
  - The configuration differs from R2 only in the seed, names, budget, the replicated runs and the B fit. Within the B fit, only `pretrain.check_every` differs.
  - Seed 4 and stream 1004 were not used before. The R2 and R3 digests and B checksums in the configuration match their verification records.
  - The pilot's B was trained for the full 30 000 steps and failed only the original no-slip gate from step 15 000.
  - A tiny CPU run of the full R4 pipeline fits B with one gate check at the last step and reuses nothing. It gives identical A/B digests at stream 1004 and starts A from seed 4's weights.
  - Checking the gates every 20 steps or only at the end trains identical weights.
  - The verifier rejects a short B, a B equal to a replicated run's, and a reused-B configuration without the frozen checksum.
  - The analysis flags a repeated stream and a repeated B.
  - The archive verifier accepts `g2r4-*` archives.
  - The notebook and kernel preparation work for R4.
- The modified analysis and verifier, run again on the R3 archives, reproduce the committed R3 records.
- The full test suite.

The new B cannot be fitted on CPU at full size: 30 000 steps at the pilot's GPU rate take 1.3 h. Its gates are therefore first evaluated in the session itself, as in the pilot.

## 13. G2-R4 execution and independent CPU verification

Section 12 is the protocol. It was frozen at commit `77bd164c4d1668fffd7a7ab7110e9b7b3d6796f0` and is not changed here. The session was approved at 2.1 GPU-hours, the upper bound of section 12.5. The kernel `adebanjiadelowo/physicsnemo-ldc-pinns-g2-r4-r4-77bd164` was pushed on 2026-12-05 at 23:36 UTC, with `REF` set to that commit and `MODE = "R4"`; these are the only differences from the tracked notebook. It waited in Kaggle's queue and started at 02:03:43 UTC on 2026-12-06.

The worker checked out `77bd164` on a Tesla T4, and its tests and the CUDA smoke run passed. The probe measured 142.4 ms per pretraining step and 71.8 ms per continuation step, and projected 1.57 h of pretraining, continuations and overhead against 1.85 h left. B was pretrained for 30 000 steps in 4708.1 s: 156.9 ms per step against the pilot's 155.4 ms, with the same 11.6 GB peak memory. Its single gate check at step 30 000 passed all eleven gates. The two continuation commands took 394.7 s (B) and 394.5 s (A). The notebook ended with `STATUS: complete`, and its timing record reports 6051.5 s (1.681 h; section 12.5 estimated about 1.67 h). None of the stop conditions of section 12.4 fired. See [execution excerpts](../results/g2/r4/kaggle_execution.json), [timing](../results/g2/r4/g2r4-timing.json) and [probe](../results/g2/r4/g2r4-probe.json).

### 13.1 Integrity and reproduction

The download fetched only the `g2r4-*` files and the environment records (309 MB). The three archives match the outer manifest [`g2r4-SHA256SUMS.txt`](../results/g2/r4/g2r4-SHA256SUMS.txt) and were extracted into the ignored `runs/g2_r4/`. The CPU commands of section 12.4 were run as written, and `pytest -q` passed 155 tests. The checks give the following results:

- Every member of the three archives matches the extracted copy and the internal manifests.
- B's pretraining record has 30 000 steps, `passed_at` 30 000, and a single gate check at step 30 000. B's `init.pt` (`ac987e28…4492`) differs from the archived B (`999b91f6…44b7`). The flag `B repeats the initialisation of a replicated run` is false.
- The CPU recomputation of B's gates passes all eleven checks. It agrees with the GPU record within 2.5e-5 relative on every field and derivative metric.
- Each arm has the 11 registered checkpoints, ends at step 5000, and has identical A/B cumulative collocation digests at steps 10 to 5000, drawn from seed 1004. No digest equals an R2 or R3 digest.
- A's weight matrices at step 0 equal the seed-4 initialisation and differ from seeds 0 and 3.
- The original analysis and the independent recomputation agree exactly: the largest absolute difference across the classification quantities is 0.
- Rerunning the plot script reproduces all twelve figures byte for byte.

### 13.2 The new B

| Quantity at step 0 | Archived B (R2, R3) | New B (R4) | Gate |
|---|---:|---:|---:|
| Velocity error | 0.01815 | 0.01985 | 0.05 |
| Core velocity error | 0.0120 | 0.01172 | 0.05 |
| No-slip RMS away from the lid corners / U | 0.004874 | 0.005638 | 0.02 |
| Original no-slip RMS (pilot gate) / U | 0.02924 | 0.03582 | 0.02 |
| Pressure-gradient error | 0.02946 | 0.05864 | 0.15 |
| Momentum imbalance ratio | 0.03488 | 0.06895 | 0.10 |
| Registered lid-layer distance | 0.8044 | 0.8038 | |
| Paired loss on the registered draws | 0.001523 | 0.002107 | |

Like the archived B, the new B would have failed the original no-slip gate, and passes under the R1 amendment. Its derivative metrics are about twice the archived B's but well inside their gates. The two initial velocity fields differ by 0.0233 relative to the reference, on the stride-four grid. At step 5000 the two continued Bs differ by 0.0912. Both differences are small next to each B's distance from the reference (about 0.8). These comparisons are descriptive (section 12.3).

### 13.3 Results and registered reading

| Arm | Step | Reference error | Registered distance | G7 distance | Recirculation / reference | Vertical RMS / U | Loss (25 draws) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 1 | 77.59 | 77.59 | 0.0008363 | 2.895e-05 | 0.5049 |
| A | 10 | 1.127 | 0.4036 | 0.4036 | -0.002995 | 0.001108 | 0.2878 |
| A | 50 | 1.462 | 0.2278 | 0.2257 | 0.1209 | 0.0008224 | 0.1433 |
| A | 100 | 1.255 | 0.2308 | 0.2284 | 0.1399 | 0.001801 | 0.1158 |
| A | 250 | 0.869 | 0.6145 | 0.6145 | 0.9664 | 0.006327 | 0.04866 |
| A | 500 | 0.8661 | 0.2538 | 0.2538 | 0.1291 | 0.002318 | 0.01913 |
| A | 1000 | 0.8588 | 0.3024 | 0.3024 | 0.2425 | 0.01402 | 0.02759 |
| A | 2000 | 0.883 | 0.2919 | 0.2919 | 0.1951 | 0.01021 | 0.01399 |
| A | 3000 | 0.9007 | 0.1959 | 0.1959 | -0.0001734 | 0.001975 | 0.008072 |
| A | 4000 | 0.8965 | 0.2373 | 0.236 | 0.03672 | 0.002212 | 0.01478 |
| A | 5000 | 0.8906 | 0.1896 | 0.1896 | 0.05335 | 0.005412 | 0.00781 |
| B | 0 | 0.01985 | 0.8038 | 0.8036 | 1.005 | 0.1874 | 0.002323 |
| B | 10 | 3.993 | 0.9532 | 0.9532 | 0.4552 | 1.093 | 2.418 |
| B | 50 | 1.23 | 0.4714 | 0.4714 | 0.2689 | 0.1792 | 0.07515 |
| B | 100 | 1.215 | 0.2511 | 0.2511 | 0.05872 | 0.07441 | 0.03411 |
| B | 250 | 1.011 | 0.1994 | 0.1994 | 0.1452 | 0.03871 | 0.01602 |
| B | 500 | 0.8684 | 0.2547 | 0.2547 | 0.2152 | 0.0379 | 0.006494 |
| B | 1000 | 0.8255 | 0.2901 | 0.2901 | 0.3091 | 0.03277 | 0.00296 |
| B | 2000 | 0.8418 | 0.3262 | 0.3261 | 0.323 | 0.02307 | 0.001614 |
| B | 3000 | 0.858 | 0.3058 | 0.3058 | 0.2488 | 0.01885 | 0.001416 |
| B | 4000 | 0.8556 | 0.2913 | 0.2912 | 0.189 | 0.02032 | 0.001149 |
| B | 5000 | 0.8423 | 0.2951 | 0.295 | 0.1141 | 0.03126 | 0.001712 |

R4 is classified on its own by the unchanged rules of section 8.3, as registered in section 12.3. The independent recomputation gives **Reading B**:

- **Sustained deterioration.** B rose from 1.99% error to 85.56% at step 4000 and 84.23% at step 5000. Both deciding errors exceed 0.30 by more than the 0.03 margin.
- **Approach to the lid layer.** B's registered distance falls from 0.8038 to 0.2951, below half its initial distance (0.4019) and below its final reference error.
- **Loss decrease.** The paired B loss change is -0.0003565 with SE 8.030e-05. Its magnitude is 4.4 standard errors, above the registered 2.
- **A failed.** A ends at 89.06% error, above the 0.6 failure threshold. No deciding quantity lies within 0.03 of its threshold.

Under the table of section 12.3, **Reading B recurs from an independently fitted B, with a third random start and a third continuation stream.**

| Quantity | R2 | R3 | R4 |
|---|---:|---:|---:|
| B | archived (seed 0) | archived (seed 0) | new (seed 4) |
| A start / continuation stream | 0 / 1000 | 3 / 1003 | 4 / 1004 |
| B error at step 0 | 0.01815 | 0.01815 | 0.01985 |
| B error at steps 4000 / 5000 | 0.7976 / 0.8067 | 0.7305 / 0.7488 | 0.8556 / 0.8423 |
| B peak error (step 10) | 2.963 | 2.989 | 3.993 |
| B registered distance, initial → final | 0.8044 → 0.254 | 0.8044 → 0.2929 | 0.8038 → 0.2951 |
| B recirculation / reference, final | 0.09574 | 0.1457 | 0.1141 |
| Paired B loss change (seed 3000) | -0.0004753 (9.0 SE, -31.2%) | -0.0002240 (3.9 SE, -14.7%) | -0.0003565 (4.4 SE, -16.9%) |
| Draws with a negative change | 82 of 100 | 65 of 100 | 65 of 100 |
| Paired B loss change (seed 3001) | -0.0006213 (SE 5.31e-05) | -0.0003720 (SE 5.74e-05) | -0.0005978 (SE 8.39e-05) |
| A error at step 5000 | 0.8968 | 1.532 | 0.8906 |

The course of B recurs. B deteriorates by the first saved checkpoint: at step 10 its error is 3.993 and its vertical RMS 1.093 U, the largest transient of the three runs. By step 250 it lies about 0.2 from the lid-layer family. From step 500 to step 5000 its error stays between 0.82 and 0.87. The R4 loss reduction lies between R2's and R3's. Its leave-one-draw-out range (-0.0003712 to -0.0003341) excludes zero.

The pattern of B's diagnostics also recurs:

- Pressure-gradient error grows from 0.05864 to 0.9243, and the momentum imbalance ratio from 0.06895 to 0.9618. The core velocity error reaches 0.9977.
- The wall error away from the lid corners rises from 0.005638 to 0.02124 U, and the lid horizontal RMS from 0.00787 to 0.1643 U.
- As in R2 and R3, the net loss reduction comes from horizontal no-slip (-0.001314) and vertical lid (-0.00008013). Horizontal lid (+0.0008313), continuity (+0.0001327), horizontal momentum (+0.00004599) and vertical no-slip (+0.00002993) increase. Vertical momentum decreases slightly (-0.000002684).

The full G7 fits converged at all 22 checkpoints. Profile labels are delta identified (21), at bound (1), and eps identified (12), at bound (8), unbounded (2). The maximum cheap-versus-full score discrepancies are 0.002432 for A and 0.0001657 for B.

### 13.4 Records and figures

[Checkpoint metrics](../results/g2/r4/verified_checkpoints.csv), [paired draws](../results/g2/r4/paired_draws.csv), [profiles and verification](../results/g2/r4/independent_verification.json), [plot fields](../results/g2/r4/verified_fields.npz), [analysis record](../results/g2/r4/g2_r4.json), [trajectories](../results/g2/r4/trajectories.csv) and [fields](../results/g2/r4/fields.npz). The figures use the R2 plotting script:

- [Reference velocity error](../figures/g2/r4/reference_error.png)
- [Lid-layer distance](../figures/g2/r4/lid_layer_distance.png)
- [Objective](../figures/g2/r4/objective.png)
- [Loss components](../figures/g2/r4/loss_components.png)
- [Recirculation](../figures/g2/r4/recirculation.png)
- [Vertical velocity](../figures/g2/r4/vertical_velocity.png)
- [Velocity fields](../figures/g2/r4/velocity_fields.png)
- [Streamlines](../figures/g2/r4/streamlines.png)
- [Centerlines](../figures/g2/r4/centerlines.png)
- [Fit parameters](../figures/g2/r4/fit_parameters.png)
- [Paired loss](../figures/g2/r4/paired_loss.png)
- [G1 and G7 comparison](../figures/g2/r4/g1_g7_comparison.png)

The checkpoints, including the new B, are kept outside Git in `runs/archives/g2-r4-77bd164/` and `runs/g2_r4/`.

### 13.5 Scope

R2, R3 and R4 are reported side by side and are not pooled. Together they show Reading B from two independently fitted supervised starts, three random starts and three continuation streams. The two Bs come from the same fitting procedure and start 0.023 apart, so they cover sampling variation of the fit, not a different fitting method. The evidence remains one Reynolds number, one architecture, one Adam schedule and one 5000-step budget. The reading remains SUPPORTED BUT LIMITED. The C-specific questions remain open, and G2 remains PARTIAL. No further GPU time is approved.
