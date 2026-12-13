# How close are the trained networks to the analytic lid-layer field?

This document reports gap G7 of [EXPERIMENT_GAPS.md](EXPERIMENT_GAPS.md). Status labels follow [the audit's classification](SCIENTIFIC_AUDIT.md#classification). Records: [`results/audit/lid_layer_fits.json`](../results/audit/lid_layer_fits.json), with the summary [`lid_layer_fits.csv`](../results/audit/lid_layer_fits.csv) and the plotted fields `lid_layer_fields.npz`. Code: [`src/pinn_cavity/lid_layer_fit.py`](../src/pinn_cavity/lid_layer_fit.py), [`scripts/fit_lid_layer.py`](../scripts/fit_lid_layer.py), [`scripts/plot_lid_layer.py`](../scripts/plot_lid_layer.py).

**Question.** Audit F1 constructed a two-parameter family of fields with no recirculation, a shear layer under the lid above fluid at rest, whose training loss matches or beats the trained networks at Re = 100 and 400. Are those networks themselves close to that family, and how close?

**Short answer.**

- At Re = 100 and 400, every network that did not collapse is much closer to its best-fitting lid-layer field than to the cavity flow. The relative distance is 0.13 to 0.28 against errors of 0.66 to 1.08, a factor of 2.6 to 8.3.
- The cavity flow itself is 0.72 to 0.80 from the family, so the family does not describe the true solution, and the closeness is a property of the networks.
- The networks share the defining features of the family: almost no vertical velocity (1% to 18% of the velocity norm, against 57% to 66% in the reference) and at most 19% of the reference recirculation.
- At Re = 400 each network's loss is 43 to 372 times that of a lid-layer field within 1% of its closest member: the networks are near this family in field space but far above it in loss.
- They are not members of the family. 13% to 28% of $u$ is left unexplained, mostly in a thin band under the lid and at the lid corners, and the slow motion in the core of the cavity is described neither by the family nor by the reference.
- At Re = 10, the control, the networks are about as far from the family as from the reference (0.41 to 0.48 against 0.35 to 0.51), and the fitted thickness is of the same order as the one fitted to the reference solution ($\delta/L$ = 0.090 to 0.106 against 0.075): there the family does not discriminate.

None of this identifies why training ends in these states. It is a measurement of where they end.

## 1. Fitting problem

**Family.** The field of `diagnostics.LidLayer`, unchanged, on the cavity $[-L/2, L/2]^2$:

$$u_{LL}(x, y) = U\, g(x)\, e^{-(L/2 - y)/\delta}, \qquad g(x) = \big(1 - e^{-(L/2 - x)/\varepsilon}\big)\big(1 - e^{-(L/2 + x)/\varepsilon}\big), \qquad v_{LL} = p_{LL} = 0.$$

$\delta$ is the thickness of the layer under the lid and $\varepsilon$ the length over which $u$ rises from zero at a side wall. `lid_layer_fit.lid_layer_u` evaluates it with NumPy; a test checks it against the PyTorch module to $10^{-12}$.

**Data.** The network's $u$ on the $513 \times 513$ nodes of the validated reference grid, evaluated on CPU from the checkpoint.

**Objective.** With equal node weights, over the nodes kept by a mask $M$ (all nodes unless stated),

$$R(\delta, \varepsilon) = \frac{\lVert u_{LL} - u \rVert_M}{\lVert u \rVert_M}.$$

Because $v_{LL} = 0$, the distance of the velocity vector, $D = \sqrt{\lVert u_{LL} - u\rVert^2 + \lVert v \rVert^2} / \lVert (u, v) \rVert$, is minimised by the same $(\delta, \varepsilon)$. The fit of $u$ is therefore also the closest member in the vector sense. This is the distance that `analyse_full.py` minimised on a $16 \times 8$ grid, and a test checks that the continuous fit is never worse than that grid search (it improves on it by up to 0.024).

**Solver.** `scipy.optimize.least_squares`, trust-region reflective, with the analytic Jacobian, in the variables $\theta = (\ln \delta/L, \ln \varepsilon/L)$.

| Setting | Value |
|---|---|
| Bounds | $10^{-4} \le \delta/L \le 10$, $10^{-4} \le \varepsilon/L \le 1$ |
| Starting points | $\log_{10}\delta/L \in \{-3, -2, -1.5, -1, -0.5, 0\}$ × $\log_{10}\varepsilon/L \in \{-3, -2, -1, -0.5\}$: 24 starts |
| Tolerances | `ftol = xtol = gtol = 1e-12`, at most 2000 evaluations |
| Same minimum | both parameters agree to $10^{-3}$ in $\log_{10}$ |
| Grid spacing | $h = L/512 = 0.00195L$ |

**Identifiability.** For each parameter, the profile of $R$, with the other parameter re-optimised, is computed on 161 points across the bounds. The **1% interval** is the connected set of values whose profiled residual is within 1% of the minimum, with its ends located by bisection. Each parameter receives the first label that applies:

| Label | Meaning |
|---|---|
| `at_bound` | the optimum is on a bound of the search box |
| `non_unique` | another local minimum, or a disconnected part of the profile, is within 1% |
| `unbounded` | the 1% interval reaches a bound: the data do not limit the parameter on that side |
| `below_grid_spacing` | the value is below $h$ and only an upper bound is resolved |
| `identified` | none of the above |

A fit is called **interpretable** when it converged, the field is not constant, and both parameters are `identified` or `below_grid_spacing`. This rule was fixed before the networks were fitted and is applied as written (section 4 discusses its outcome).

**Further quantities per checkpoint.** Error against the reference over the whole cavity and the core (at least $0.1L$ from every wall), the share of $v$ in the velocity norm, the strength of the primary vortex ($\psi_{\min}$ over the reference value, from `diagnostics.streamfunction`), and the loss of the example for the network and for its fitted lid-layer field. The two losses use the same 25 draws of 4000 interior and 2000 boundary points (seed $3000 + $ seed), so their ratio is a paired comparison. Where $\varepsilon$ is not resolved (section 4), the best-fit $\varepsilon$ is set by the lower bound, and the loss of that field is dominated by the rare points that fall within $\varepsilon$ of a side wall (standard error 48% to 68% over the 25 draws). For those fits the loss is also computed for the **smoothest member within the 1% interval**: $\varepsilon$ at the upper end of its interval and $\delta$ re-fitted for it, whose residual is within 1% of the best fit (`lid_layer_fit.refit_delta`). Its standard error is 3.6% to 7.9%, and it is the value used in the findings.

## 2. Controls

**Synthetic fields with known parameters.** Six pairs $(\delta, \varepsilon)/L$ from $(0.005, 0.002)$ to $(0.3, 0.1)$ on the 513-node grid, clean and with Gaussian noise of standard deviation $0.01U$ at every node.

| $\delta/L$ | $\varepsilon/L$ | Noise / $U$ | Fitted $\delta/L$ | Fitted $\varepsilon/L$ | Relative error, $\delta$ | Relative error, $\varepsilon$ | Identifiability (noisy cases) |
|---|---|---|---|---|---|---|---|
| 0.005 | 0.002 | 0.0 | 0.005 | 0.002 | 4.4e-16 | 2.2e-16 | not computed (no noise) |
| 0.005 | 0.002 | 0.01 | 0.00499985 | 0.00199684 | 3.0e-05 | 1.6e-03 | identified / identified |
| 0.015 | 0.005 | 0.0 | 0.015 | 0.005 | 1.1e-16 | 5.6e-16 | not computed (no noise) |
| 0.015 | 0.005 | 0.01 | 0.0150021 | 0.00496475 | 1.4e-04 | 7.1e-03 | identified / identified |
| 0.03 | 0.02 | 0.0 | 0.03 | 0.02 | 1.1e-16 | 0.0e+00 | not computed (no noise) |
| 0.03 | 0.02 | 0.01 | 0.0300054 | 0.0200184 | 1.8e-04 | 9.2e-04 | identified / identified |
| 0.06 | 0.01 | 0.0 | 0.06 | 0.01 | 0.0e+00 | 5.6e-16 | not computed (no noise) |
| 0.06 | 0.01 | 0.01 | 0.0599985 | 0.00999303 | 2.5e-05 | 7.0e-04 | identified / identified |
| 0.1 | 0.05 | 0.0 | 0.1 | 0.05 | 2.2e-16 | 2.2e-16 | not computed (no noise) |
| 0.1 | 0.05 | 0.01 | 0.100008 | 0.0499567 | 8.1e-05 | 8.7e-04 | identified / identified |
| 0.3 | 0.1 | 0.0 | 0.3 | 0.1 | 0.0e+00 | 2.2e-16 | not computed (no noise) |
| 0.3 | 0.1 | 0.01 | 0.299913 | 0.0999177 | 2.9e-04 | 8.2e-04 | identified / identified |

All 24 starts reach the same minimum in every case. The tests repeat the recovery on a 129-node grid, from parameters $(0.005, 0.002)$ to $(0.5, 0.2)$, and check the Jacobian against finite differences.

**Reference solution.** The finite-difference solution of each Reynolds number, fitted in the same way:

| Re | $\delta/L$ (1% interval) | $\varepsilon/L$ | $u$ residual | $v$ share | Distance: all / core | $\delta/L$ on 257 / 129 nodes | $\delta/L$ without lid corners, $r = 0.02, 0.05, 0.1$ |
|---|---|---|---|---|---|---|---|
| 10 | 0.0753 (0.0663 to 0.0850) | 0.0865 | 0.506 | 0.539 | 0.687 / 0.974 | 0.0750 / 0.0744 | 0.0753, 0.0756, 0.0762 |
| 100 | 0.0755 (0.0659 to 0.0862) | 0.0894 | 0.522 | 0.574 | 0.716 / 0.969 | 0.0752 / 0.0746 | 0.0756, 0.0760, 0.0767 |
| 400 | 0.0902 (0.0725 to 0.1109) | 0.1326 | 0.617 | 0.655 | 0.804 / 0.953 | 0.0892 / 0.0871 | 0.0904, 0.0911, 0.0929 |

The cavity flow is 0.69 to 0.80 from the family over the whole cavity and 0.95 to 0.97 in the core. Any network much closer than that has a structure the true flow does not have.

**Constant field.** $u = 0.3330\,U$, $v = 0$, the value of the collapsed network: $\delta$ runs to its upper bound ($\delta/L = 10$, `at_bound`) with $R = 0.400$. A constant field is not a lid layer, and the label flags it.

## 3. Results for every checkpoint

Nineteen checkpoints: nine of the reduced study (5000 steps, 1000 / 500 points, Apple MPS), nine of the upstream-budget study (10 000 steps, 4000 / 2000 points, Tesla T4), and, as a supplement, the example at its own settings (`official`, upstream budget, MPS). Every stored metric was recomputed from the checkpoint before fitting: largest relative difference $2.4 \times 10^{-5}$ for the MPS runs and $6 \times 10^{-12}$ for the CUDA runs.

| Re | Budget | Device | Seed | $\delta/L$ (1% interval) | $\varepsilon/L$ (1% interval) | Identifiability $\delta$ / $\varepsilon$ | $u$ residual, relative / RMS | $v$: share / RMS | Distance to lid layer: all / core | Error vs reference: all / core | $\psi_{\min}$ / ref. | Loss of network | Loss ratio, network / lid layer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | reduced | MPS | 0 | 0.1029 (0.09634 to 0.1098) | 0.0451 (0.0312 to 0.061) | identified / identified | 0.306 / 0.073 | 0.278 / 0.069 | 0.405 / 0.756 | 0.473 / 0.572 | 0.571 | $4.25 \times 10^{-3}$ | 0.215 |
| 10 | reduced | MPS | 1 | 0.106 (0.09866 to 0.1138) | 0.0445 (0.0299 to 0.0613) | identified / identified | 0.329 / 0.083 | 0.301 / 0.079 | 0.434 / 0.781 | 0.456 / 0.539 | 0.618 | $2.19 \times 10^{-3}$ | 0.112 |
| 10 | reduced | MPS | 2 | 0.1018 (0.09402 to 0.1099) | 0.0455 (0.0291 to 0.0647) | identified / identified | 0.364 / 0.088 | 0.282 / 0.071 | 0.448 / 0.800 | 0.456 / 0.552 | 0.805 | $3.00 \times 10^{-3}$ | 0.148 |
| 10 | upstream | CUDA | 0 | 0.09664 (0.0897 to 0.104) | 0.0655 (0.0487 to 0.0841) | identified / identified | 0.330 / 0.075 | 0.356 / 0.086 | 0.471 / 0.833 | 0.350 / 0.439 | 0.633 | $1.10 \times 10^{-3}$ | 0.0519 |
| 10 | upstream | CUDA | 1 | 0.09483 (0.08765 to 0.1024) | 0.0525 (0.0352 to 0.072) | identified / identified | 0.347 / 0.081 | 0.360 / 0.091 | 0.484 / 0.851 | 0.349 / 0.407 | 0.641 | $7.30 \times 10^{-4}$ | 0.0341 |
| 10 | upstream | CUDA | 2 | 0.08952 (0.0828 to 0.09673) | 0.0749 (0.053 to 0.0987) | identified / identified | 0.344 / 0.069 | 0.319 / 0.068 | 0.456 / 0.806 | 0.505 / 0.676 | 0.582 | $2.90 \times 10^{-2}$ | 1.22 |
| 10 | example | MPS | 0 | 0.1 (0.09316 to 0.1072) | 0.0568 (0.0412 to 0.0742) | identified / identified | 0.317 / 0.074 | 0.343 / 0.085 | 0.454 / 0.807 | 0.383 / 0.484 | 0.609 | $1.29 \times 10^{-3}$ | 0.0635 |
| 100 | reduced | MPS | 0 | 0.03593 (0.0343 to 0.03761) | 0.0001 (0.0001 to 0.00197) | identified / at_bound | 0.215 / 0.034 | 0.034 / 0.005 | 0.217 / 1.741 | 0.802 / 1.012 | 0.007 | $2.60 \times 10^{-2}$ | 23.3 (at the best-fit $\varepsilon$: 12.1) |
| 100 | reduced | MPS | 1 | 0.05173 (0.04924 to 0.05428) | 0.0001 (0.0001 to 0.00237) | identified / at_bound | 0.235 / 0.042 | 0.032 / 0.006 | 0.237 / 1.189 | 0.805 / 1.070 | -0.002 | $2.25 \times 10^{-2}$ | 21.9 (at the best-fit $\varepsilon$: 1.8) |
| 100 | reduced | MPS | 2 (constant field) | 10 (3.683 to 10) | 0.462 (0.423 to 0.488) | at_bound / identified | 0.400 / 0.133 | 0.000 / 0.000 | 0.400 / 0.229 | 1.607 / 2.154 | -0.013 | $3.33 \times 10^{-1}$ | 1.35 |
| 100 | upstream | CUDA | 0 | 0.02075 (0.01979 to 0.02176) | 0.0168 (0.00432 to 0.0303) | identified / identified | 0.206 / 0.022 | 0.065 / 0.007 | 0.215 / 0.900 | 0.837 / 0.994 | -0.000 | $1.02 \times 10^{-2}$ | 7.29 |
| 100 | upstream | CUDA | 1 | 0.06638 (0.06406 to 0.06877) | 0.0303 (0.024 to 0.0373) | identified / identified | 0.165 / 0.031 | 0.137 / 0.026 | 0.213 / 0.712 | 0.669 / 0.892 | 0.190 | $7.17 \times 10^{-4}$ | 0.484 |
| 100 | upstream | CUDA | 2 | 0.0589 (0.05662 to 0.06124) | 0.0352 (0.0279 to 0.0432) | identified / identified | 0.178 / 0.031 | 0.182 / 0.033 | 0.253 / 0.850 | 0.655 / 0.882 | 0.189 | $8.92 \times 10^{-4}$ | 0.508 |
| 400 | reduced | MPS | 0 | 0.2002 (0.1949 to 0.2055) | 0.000647 (0.0001 to 0.00176) | identified / unbounded | 0.129 / 0.040 | 0.010 / 0.003 | 0.130 / 0.173 | 1.078 / 1.179 | 0.013 | $6.25 \times 10^{-2}$ | 202 (at the best-fit $\varepsilon$: 135) |
| 400 | reduced | MPS | 1 | 0.03177 (0.0301 to 0.03349) | 0.0001 (0.0001 to 0.00228) | identified / at_bound | 0.246 / 0.038 | 0.042 / 0.006 | 0.249 / 1.395 | 0.871 / 1.001 | 0.020 | $2.11 \times 10^{-2}$ | 227 (at the best-fit $\varepsilon$: 46.6) |
| 400 | reduced | MPS | 2 | 0.02075 (0.01985 to 0.02166) | 0.000947 (0.0001 to 0.00354) | identified / unbounded | 0.232 / 0.023 | 0.027 / 0.003 | 0.234 / 1.111 | 0.889 / 1.003 | 0.008 | $3.85 \times 10^{-2}$ | 372 (at the best-fit $\varepsilon$: 422) |
| 400 | upstream | CUDA | 0 | 0.01614 (0.0155 to 0.0168) | 0.00126 (0.0001 to 0.00442) | identified / unbounded | 0.197 / 0.020 | 0.020 / 0.002 | 0.198 / 1.044 | 0.904 / 1.000 | 0.009 | $5.67 \times 10^{-3}$ | 43.3 (at the best-fit $\varepsilon$: 48.7) |
| 400 | upstream | CUDA | 1 | 0.02884 (0.02744 to 0.03028) | 0.0001 (0.0001 to 0.00247) | identified / at_bound | 0.232 / 0.033 | 0.016 / 0.002 | 0.233 / 1.366 | 0.881 / 1.012 | 0.031 | $1.44 \times 10^{-2}$ | 152 (at the best-fit $\varepsilon$: 35.1) |
| 400 | upstream | CUDA | 2 | 0.02397 (0.02264 to 0.02533) | 0.000779 (0.0001 to 0.00423) | identified / unbounded | 0.283 / 0.033 | 0.019 / 0.002 | 0.284 / 1.031 | 0.860 / 0.970 | 0.192 | $1.73 \times 10^{-2}$ | 166 (at the best-fit $\varepsilon$: 193) |

Distances and errors are relative $L^2$ norms; "core" is at least $0.1L$ from every wall. RMS values are in units of $U$. The 1% intervals come from the profiles. All fits converged, and in every case all 24 starts reached one and the same minimum.

![Network and fitted lid layer](../figures/lid_layer_fields.png)

*Upstream budget, seed 0. Columns: network $u$, its fitted lid-layer field, the difference, and the network's $v$ (zero in the lid layer). The colour range of the two right-hand columns is the 99.5th percentile of their absolute values; the lid-corner nodes exceed it. [`lid_layer_fields_reduced.png`](../figures/lid_layer_fields_reduced.png) shows the reduced budget.*

![Centrelines](../figures/lid_layer_centrelines.png)

*Upstream budget. Top: $u$ on the vertical centreline for the reference, each network and its fitted lid layer (dashed). Bottom: $v$ on the horizontal centreline; the lid layer has $v = 0$.*

![Layer thickness](../figures/lid_layer_thickness.png)

*Fitted $\delta/L$ with its 1% interval. Dashed: the fit to the reference solution. Hollow markers: $\varepsilon$ not resolved (section 4); $\delta$ is identified in every case shown.*

![Distance to the lid layer](../figures/lid_layer_discrepancy.png)

*Left: distance of each network to its fitted lid layer, with the reference solution as control (dashed). Right: the same distance against the error of the network; below the diagonal a network is closer to the lid layer than to the reference.*

![Loss](../figures/lid_layer_loss.png)

*Loss of the example for each network and its fitted lid-layer field, on the same points. Hollow: the constant field.*

## 4. Identifiability, sensitivity and the collapsed run

**$\delta$ is identified in all 18 fits of non-constant fields.** Its 1% interval spans at most ±9% of the value. Fitting on every 2nd or 4th node, or leaving out the nodes within $0.02L$, $0.05L$ or $0.1L$ of the lid corners, changes it by at most 6.9% (`full/re0100_seed0`, without the $0.1L$ corner region). For the reference solution the largest change is 3.4%.

| Re | Budget | Seed | $\delta/L$: 513 / 257 / 129 nodes | Without lid corners, $r = 0.02, 0.05, 0.1$ | Largest relative change |
|---|---|---|---|---|---|
| 10 | reduced | 0 | 0.1029 / 0.1028 / 0.1027 | 0.1031, 0.1037, 0.1050 | 2.0% |
| 10 | reduced | 1 | 0.1060 / 0.1059 / 0.1057 | 0.1061, 0.1068, 0.1082 | 2.1% |
| 10 | reduced | 2 | 0.1018 / 0.1017 / 0.1016 | 0.1018, 0.1023, 0.1033 | 1.6% |
| 10 | upstream | 0 | 0.0966 / 0.0965 / 0.0962 | 0.0967, 0.0973, 0.0984 | 1.8% |
| 10 | upstream | 1 | 0.0948 / 0.0946 / 0.0943 | 0.0949, 0.0959, 0.0976 | 2.9% |
| 10 | upstream | 2 | 0.0895 / 0.0896 / 0.0897 | 0.0898, 0.0909, 0.0925 | 3.3% |
| 10 | example | 0 | 0.1000 / 0.0998 / 0.0995 | 0.1001, 0.1009, 0.1022 | 2.2% |
| 100 | reduced | 0 | 0.0359 / 0.0359 / 0.0359 | 0.0359, 0.0358, 0.0356 | 0.9% |
| 100 | reduced | 1 | 0.0517 / 0.0517 / 0.0517 | 0.0517, 0.0515, 0.0513 | 0.8% |
| 100 | upstream | 0 | 0.0208 / 0.0208 / 0.0210 | 0.0213, 0.0218, 0.0222 | 6.9% |
| 100 | upstream | 1 | 0.0664 / 0.0663 / 0.0662 | 0.0665, 0.0673, 0.0685 | 3.2% |
| 100 | upstream | 2 | 0.0589 / 0.0588 / 0.0586 | 0.0590, 0.0598, 0.0610 | 3.6% |
| 400 | reduced | 0 | 0.2002 / 0.2002 / 0.2003 | 0.2002, 0.2002, 0.2006 | 0.2% |
| 400 | reduced | 1 | 0.0318 / 0.0318 / 0.0317 | 0.0317, 0.0316, 0.0316 | 0.7% |
| 400 | reduced | 2 | 0.0207 / 0.0208 / 0.0210 | 0.0208, 0.0211, 0.0218 | 5.2% |
| 400 | upstream | 0 | 0.0161 / 0.0162 / 0.0163 | 0.0164, 0.0166, 0.0168 | 4.1% |
| 400 | upstream | 1 | 0.0288 / 0.0288 / 0.0288 | 0.0288, 0.0288, 0.0289 | 0.3% |
| 400 | upstream | 2 | 0.0240 / 0.0240 / 0.0241 | 0.0240, 0.0242, 0.0243 | 1.5% |

**$\varepsilon$ is not resolved in 8 of the 11 non-constant fits at Re = 100 and 400.** It goes to the lower bound (`at_bound`, four runs) or its 1% interval reaches the lower bound (`unbounded`, four runs). The profiles bound it above by $0.0018L$ to $0.0044L$, about one to two grid spacings. The networks keep $u$ close to the lid value to within a grid spacing or two of the side walls, sharper than the grid resolves. These 8 fits are **not interpretable under the rule of section 1**. $\delta$ remains identified for them, because its profile re-optimises $\varepsilon$, and the statements below that concern $\delta$ and the distance include them. Statements about $\varepsilon$ do not.

| Group | Fits | Interpretable | $\varepsilon$ not resolved | Constant field |
|---|---|---|---|---|
| Re = 10 (reduced, upstream, example) | 7 | 7 | 0 | 0 |
| Re = 100 | 6 | 3 (upstream, seeds 0 to 2) | 2 (reduced, seeds 0, 1) | 1 (reduced, seed 2) |
| Re = 400 | 6 | 0 | 6 | 0 |

**The collapsed network** (`local/re0100_seed2`, audit F2) has $u = 0.3330\,U$ at every node and $v \approx 10^{-23}$. Its fit behaves like the constant control: $\delta$ at the upper bound, residual 0.400. It is reported for completeness and excluded from every statement about lid layers.

## 5. Findings

**G7-1. At Re = 100 and 400 the networks are much closer to the lid-layer family than to the cavity flow.** The whole-field distance to the fitted member is 0.13 to 0.28, while the error against the reference is 0.66 to 1.08 (11 of 11 non-constant networks, both budgets). The reference solution is 0.72 to 0.80 from the family. Status: VERIFIED (a measurement on these networks).

**G7-2. They share the family's defining features.** The vertical velocity carries 1.0% to 18% of the velocity norm (reference 57% to 66%), and the primary vortex has at most 19% of the reference strength. Status: VERIFIED.

**G7-3. They are not lid-layer fields.** 13% to 28% of $u$ is not explained by the closest member. The difference sits in a thin band under the lid, where the network's profile is not exponential, and at the lid corners. In the core the family describes them badly (core distance 0.71 to 1.74, except `local/re0400_seed0` at 0.17), because the networks keep a slow, non-zero motion there, which the reference does not have either (core errors 0.88 to 1.18). Status: VERIFIED.

**G7-4. The fitted thickness is smaller than any thickness that describes the cavity flow.** At Re = 100, $\delta/L$ = 0.021 to 0.066 (upstream budget) and 0.036, 0.052 (reduced); at Re = 400, 0.016 to 0.029 (upstream) and 0.021 to 0.20 (reduced). The fit to the reference gives 0.076 and 0.090. One reduced Re = 400 network (seed 0) is an outlier with a thick layer, $\delta/L = 0.20$, and is the closest to the family of all (distance 0.13). Within these three seeds per budget, $\delta$ shows no consistent change with the budget. Status: VERIFIED for these runs; no trend is claimed.

**G7-5. At Re = 400 every network has a far higher loss than a lid-layer field next to it.** On the same points, each network's loss is 43 to 372 times that of a lid-layer field within 1% of its closest member (the smoothest such member; section 1). At Re = 100 the ratio is 22 and 23 for the reduced networks, 7.3 for the upstream-budget network without a vortex, and 0.48 and 0.51 for the two upstream-budget networks with a weak vortex, the only networks at Re ≥ 100 whose loss is below that of their lid-layer neighbour. So a two-parameter field with the same qualitative structure as the network, and no recirculation, usually scores a much lower loss than the network itself. This extends F12 (the networks are not at a good minimum of their own loss) from the best lid-layer field to the one closest to each network. Status: VERIFIED. The ratios at the best-fit $\varepsilon$, which sits at the bound in four cases, are in the table of section 3 for completeness. They range from 1.8 to 422; the four with $\varepsilon$ on the bound have standard errors of 48% to 68% and depend on where the bound was placed, so they are not used.

**G7-6. At Re = 10 the family does not discriminate.** The networks are 0.41 to 0.48 from the family and 0.35 to 0.51 from the reference. Their fitted $\delta/L$ (0.090 to 0.106) is near the reference's (0.075). Their losses are 5 to 29 times below their fitted lid layer, except the seed that ends on a loss spike (ratio 1.2). Status: VERIFIED.

**What these findings do not show.** That training is attracted to the lid-layer family, that the loss formulation causes it, or that a different recipe would avoid it. A field can be near the family because the optimiser has not yet moved the core and the side walls, because the loss favours such fields (F1), or both. The fit cannot tell these apart. G2, which starts from the reference solution, is the test designed to do so.

## 6. Limitations

- Three seeds per Reynolds number and budget. The two budgets also differ in device (MPS and CUDA), so budget comparisons are not controlled.
- The family has two parameters and one functional form. A distance of 0.13 to 0.28 is a distance to this family; a richer family of fields without recirculation might come closer.
- Equal node weights, as in the evaluation of the studies. Trapezoidal weights would change the boundary contribution slightly; the corner-exclusion fits bound that effect for $\delta$.
- $\varepsilon$ is below the resolution of the 513-node grid for 8 networks. Resolving it would need evaluation on a finer grid near the side walls, which does not affect $\delta$ or the distance.
- The loss of each field is a Monte Carlo estimate over 25 draws, with its standard error recorded in the JSON: at most 3.7% for the networks, 1.6% for lid-layer fields with resolved $\varepsilon$, and 7.9% for the smoothest members. Lid-layer fields with $\varepsilon$ at the lower bound have heavy-tailed losses (standard error up to 68%), which is why they are not used for comparisons.
- Pressure is not compared here; the family has $p = 0$. The networks' pressure is compared with a recovered reference pressure in [PRESSURE_STUDY.md](PRESSURE_STUDY.md) (G5).

## 7. Reproduction and cost

```bash
uv run python scripts/fit_lid_layer.py              # runs/{local,full,official}/<run>/checkpoints, CPU, about 31 min
uv run python scripts/plot_lid_layer.py             # figures from the records alone
uv run python -m pytest -q tests/test_lid_layer_fit.py
```

No network was trained and no GPU was used. The first complete run took 31.0 minutes on an Apple M3 Pro with 4 CPU threads (49 to 128 s per checkpoint, 4.3 minutes of controls). The published records come from a second complete run, which added the smoothest-member losses and took 40.1 minutes because other jobs were sharing the machine.

**Reproducibility.** Every result line printed by the two runs (19 checkpoints, 12 synthetic fits, 4 controls: 35 lines of fitted parameters, distances, errors, loss ratios and stored-metric checks) is identical. The fit of `official/re0010_seed0` in a separate, earlier execution agrees with the records to all 17 digits ($\delta/L = 0.10000163008979535$, $\varepsilon/L = 0.05683454169920203$). The tests check that the CSV equals the JSON, that every distance is consistent with its components, that no full-budget fit is worse than the grid search of `analyse_full.py`, and that the figures render from the records alone.
