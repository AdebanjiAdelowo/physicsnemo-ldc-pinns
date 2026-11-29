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

**PENDING: the pilot was refused by its own budget check.** No G2 result exists.

The kernel `adebanjiadelowo/physicsnemo-ldc-pinns-g2-pilot-df6358b` (commit `df6358b`, `MODE = PILOT`, budget 3 GPU-hours) started on 2026-11-28 at about 21:59 UTC on a Kaggle session with two Tesla T4s, and ran for 0.13 h. In that session:

- the test suite of `df6358b` passed (96 tests);
- the CUDA smoke run of every stage completed;
- the probe measured the step times below and projected the worst case at 3.95 h, above the budget. The notebook therefore started neither the pretraining nor any continuation, as pre-registered (section 2.5).

Probe on one Tesla T4 (`results/g2/pilot/probe_kaggle_df6358b.json`, SHA-256 `e45cc179…9190`):

| Quantity | Measured |
|---|---|
| Pretraining, reference target | 141.3 ms/step, peak 2173 MB |
| Pretraining, lid-layer target | 148.6 ms/step, peak 2183 MB |
| Gate check every 5000 steps, reference / lid layer | 1.3 s / 2.0 s |
| Full gate report, reference / lid layer | 3.9 s / 43.3 s |
| Continuation (the loop of the example) | 74.0 ms/step, peak 919 MB |

| Projection | Hours |
|---|---|
| Pretraining, both targets to the 40 000-step limit | 3.24 |
| Three continuations of 5000 steps | 0.35 |
| Overhead (pre-registered allowance) | 0.35 |
| **Worst case** | **3.95** |

A second session (kernel version 3, same commit, budget raised to 4.0 h with approval) started on 2026-11-29 at 20:28 UTC and ran for 0.17 h. The tests (96) and the smoke run passed again. Its T4 was slower: 148.9 ms/step (reference) and 164.0 ms/step (lid layer) for pretraining, 80.3 ms/step for the continuation (`results/g2/pilot/probe_kaggle_df6358b_v3.json`, SHA-256 `b59809ef…eb1b`). The worst case rose to 4.23 h. Without the overhead allowance it needed 3.88 h, with 3.83 h left, so the pilot was again not started. Step times therefore vary by about 5% to 10% between T4 sessions, which a budget has to allow for.

The worst case is set almost entirely by the pre-registered pretraining limit. Pretraining stops at the first gate check that passes, so the actual cost may be lower, but that is not known before the run. Running the pilot needs either more GPU time or an amendment to the pre-registration, made and committed before any further run.

