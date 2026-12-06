# Reference pressure (gap G5)

The finite-difference reference of this repository solves for the stream function and the vorticity, so until now no reference pressure existed and the networks' pressure output was never checked. This study recovers the pressure of the 513-node references at Re = 10, 100 and 400 on CPU, validates the procedure, and compares it with the pressure of the 19 trained checkpoints analysed in G7. No network is trained.

Code: `src/pinn_cavity/pressure.py`, `scripts/pressure_study.py`. Records: `results/audit/pressure_reference.json`, `results/audit/pressure_networks.json`, `results/audit/pressure_fields.npz` (every 4th node, float32). Tests: `tests/test_pressure.py` (11 tests, about 1 s). The full study runs in under a minute on CPU:

```bash
uv run --frozen --offline python scripts/pressure_study.py
```

## 1. Problem

In dimensionless form (unit square, unit lid speed, unit density) the steady momentum equation is

$$\nabla p = g, \qquad g = -(\mathbf u\cdot\nabla)\mathbf u + \tfrac{1}{\mathrm{Re}}\,(-\omega_y,\ \omega_x), \qquad \omega = v_x - u_y .$$

Its divergence, with continuity, and its normal component at the walls give the Neumann problem

$$\Delta p = 2\,(u_x v_y - u_y v_x) \ \text{in the cavity}, \qquad \partial_n p = \mathbf n\cdot g \ \text{on the walls}, \qquad \bar p = 0 .$$

On the cavity walls the convective part of $\mathbf n\cdot g$ vanishes and $\partial_n p = \pm\,\partial_s\omega/\mathrm{Re}$, a tangential derivative of the wall vorticity. The vorticity is rebuilt from the stored stream function exactly as the solver defines it (Thom's formula on the walls); it reproduces the solver's own vorticity to $5 \times 10^{-15}$ relative.

The network predicts the dimensional pressure with $\rho = 1$; it is divided by $U^2$ (here $U = 1$). The gauge of both fields is arbitrary, so every comparison first shifts each field to zero mean over the region being compared (the best constant alignment).

## 2. The lid corners

At $(0, 1)$ and $(1, 1)$ the velocity is discontinuous. Locally the flow is Stokes flow in the corner between a sliding and a fixed wall at a right angle. With the lid on $Y = 0$ moving along $+X$ away from the corner and the fixed wall on $X = 0$, its pressure is

$$p_c = \frac{1}{\mathrm{Re}}\,\frac{4}{4-\pi^2}\,\frac{\pi Y + 2X}{X^2+Y^2},$$

harmonic, of order $1/r$, with Neumann data of order $1/r^2$. The expression was derived symbolically and is checked by a test against the viscous term of the corner velocity. The left corner has suction and the right corner overpressure. The pressure is integrable, so its mean exists, but its L2 norm diverges logarithmically with refinement. Two regularisations are therefore provided and their effect is reported:

- **subtraction**: $\nabla p_c$ of both corners is removed from $g$, and $p_c$ is added back after the solve;
- **exclusion**: the remaining target is set to zero within $r_n = 0.01$, $0.02$ or $0.05\,L$ of a lid corner.

Comparisons are made on regions that leave out the lid corners: nodes at least $0.02$, $0.05$ or $0.1\,L$ from both, and the core $[0.1, 0.9]^2$.

## 3. Discretisation, and a negative result

Two discretisations of the same Neumann problem were implemented.

**Weak form (the reference).** The least-squares projection of $g$ onto gradients on the grid edges, solved exactly with the type-II cosine transform (`pressure_projection.project`, already used by G2-R1). Its Euler-Lagrange equations are $\Delta p = \nabla\cdot g$ with $\partial_n p = g\cdot\mathbf n$, and $\nabla\cdot g = 2(u_x v_y - u_y v_x)$ for a divergence-free field. The Neumann condition is imposed naturally, without pointwise wall data.

**Strong form.** Nodal source, nodal Neumann data, five-point Laplacian with mirror ghost nodes, solved with the type-I cosine transform. It is second-order accurate on a smooth manufactured flow (section 4), but **it does not converge on the cavity**. The side-wall Neumann data next to each lid corner carry a net flux that doubles with each refinement, with opposite signs on the left and right walls, and the lid data do not balance it locally. The global solvability defect stays small (0.06% to 1.8% of the summed absolute terms at 513 nodes), but the field acquires a left-right tilt of order $1/h$: its RMS difference from the reference is 28, 57 and 113 times the reference RMS on 129, 257 and 513 nodes at Re = 10. Subtracting $p_c$ does not help, because the imbalance lies in the discrete wall vorticity next to the corner, not in the continuous singularity. Dropping the Neumann data within $0.05\,L$ of the corners makes the strong form converge, but to a field that differs from the weak form by 6% (Re = 10) and 41% to 52% (Re = 100, 400) on $r \ge 0.1$, and whose gradient misses the momentum target by 3% to 28%. The nodal Neumann formulation is therefore unsuitable at these corners, and it is reported here only as part of the corner sensitivity.

## 4. Validation on a manufactured solution

Kovasznay flow is an exact steady Navier-Stokes solution with a known pressure. On $[-0.5, 0.5]^2$ it does not satisfy the cavity boundary conditions, so it exercises the general form $\mathbf n\cdot g$ of the Neumann data, including its convective part. Errors in the pressure (relative L2 over all nodes):

| Re | form | 33 | 65 | 129 | 257 | 513 | observed order |
|---|---|---|---|---|---|---|---|
| 10 | strong | 2.0e-2 | 4.8e-3 | 1.2e-3 | 2.9e-4 | 7.2e-5 | 2.08, 2.04, 2.02, 2.01 |
| 10 | weak | 1.2e-3 | 3.3e-4 | 8.8e-5 | 2.3e-5 | 5.7e-6 | 1.81, 1.91, 1.96, 1.98 |
| 40 | strong | 6.7e-3 | 1.2e-3 | 2.5e-4 | 5.7e-5 | 1.3e-5 | 2.45, 2.28, 2.16, 2.08 |
| 40 | weak | 3.7e-3 | 8.4e-4 | 2.0e-4 | 4.8e-5 | 1.2e-5 | 2.14, 2.07, 2.04, 2.02 |

Both forms are second-order accurate when the data are smooth. The failure of section 3 is caused by the corners, not by the solver.

## 5. The reference pressure

Weak form with the corner pressure subtracted, 513 nodes. "Momentum consistency" is $\|\nabla p - g\| / \|g\|$ at the inner nodes of the region: how far $g$ is from being the gradient of the recovered $p$. "Corner sensitivity" is the largest relative L2 difference from the reference among the variants with exclusion radii 0.01, 0.02 and 0.05 and without subtraction.

| Re | RMS of p, r ≥ 0.1 | p in the core | 129 vs 513, r ≥ 0.1 | 257 vs 513, r ≥ 0.1 | 257 vs 513, core | observed order (r ≥ 0.1, core) | momentum consistency (r ≥ 0.1, core) | corner sensitivity (r ≥ 0.05, r ≥ 0.1) |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.335 | -1.30 to 1.47 | 0.49% | 0.14% | 0.07% | 1.24, 1.34 | 0.28%, 0.16% | 0.70%, 0.47% |
| 100 | 0.044 | -0.077 to 0.225 | 1.8% | 0.39% | 0.24% | 1.85, 1.94 | 0.28%, 0.14% | 0.53%, 0.35% |
| 400 | 0.037 | -0.062 to 0.117 | 3.1% | 0.61% | 0.48% | 2.01, 2.05 | 0.34%, 0.13% | 0.51%, 0.29% |

Closer to the corners the sensitivity rises: on $r \ge 0.02$ it is 1.3% (Re = 10), 4.7% (Re = 100) and 8.0% (Re = 400), almost entirely from the $0.05\,L$ exclusion, whose excluded disc overlaps that region. Without that variant it stays below 1.3% there. Over the whole grid, including the corner nodes, 31% to 33% of the norm of $g$ is not a gradient; that share sits at the corner nodes, where the discrete $g$ is not resolved.

The 513-node pressure is therefore determined to about 0.5% away from the lid corners ($r \ge 0.05$), with the grid and the corner treatment contributing comparable amounts. Near the corners it is not a meaningful reference, and no comparison below uses $r < 0.02$.

**Not covered.** The repository holds no published pressure values at these Reynolds numbers, so the check is internal: a manufactured solution, grid convergence, two corner regularisations, and the momentum equation itself. The reference velocity has its own error, estimated in [REFERENCE_SOLVER_VALIDATION.md](REFERENCE_SOLVER_VALIDATION.md), and the pressure inherits it.

## 6. The networks' pressure

All 19 checkpoints of G7, evaluated on CPU on the 513-node grid. The recomputed velocity errors match the stored ones to $9 \times 10^{-8}$ relative. Columns: relative L2 difference of $p - \bar p$ from the reference on three regions; ratio of the network's RMS pressure to the reference's in the core; correlation in the core.

| Run | velocity error | p, r ≥ 0.02 | p, r ≥ 0.1 | p, core | RMS ratio, core | correlation, core |
|---|---|---|---|---|---|---|
| `local/re0010_seed0` | 0.473 | 0.70 | 0.42 | 0.33 | 0.688 | 0.99 |
| `local/re0010_seed1` | 0.456 | 0.68 | 0.36 | 0.27 | 0.763 | 0.99 |
| `local/re0010_seed2` | 0.456 | 0.73 | 0.45 | 0.36 | 0.667 | 0.99 |
| `local/re0100_seed0` | 0.802 | 1.00 | 1.02 | 1.05 | 0.074 | -0.63 |
| `local/re0100_seed1` | 0.805 | 1.00 | 0.99 | 0.97 | 0.036 | 0.73 |
| `local/re0100_seed2` (constant field) | 1.607 | 1.00 | 1.00 | 1.00 | 0.000 | -0.05 |
| `local/re0400_seed0` | 1.078 | 1.00 | 1.00 | 1.00 | 0.006 | 0.58 |
| `local/re0400_seed1` | 0.871 | 1.01 | 1.03 | 1.03 | 0.048 | -0.64 |
| `local/re0400_seed2` | 0.889 | 0.99 | 0.98 | 0.98 | 0.039 | 0.64 |
| `full/re0010_seed0` | 0.350 | 0.55 | 0.30 | 0.24 | 0.772 | 1.00 |
| `full/re0010_seed1` | 0.349 | 0.57 | 0.25 | 0.20 | 0.816 | 1.00 |
| `full/re0010_seed2` | 0.505 | 0.80 | 0.65 | 0.60 | 0.426 | 0.97 |
| `full/re0100_seed0` | 0.837 | 1.00 | 1.00 | 1.01 | 0.019 | -0.48 |
| `full/re0100_seed1` | 0.669 | 0.80 | 0.80 | 0.93 | 0.268 | 0.38 |
| `full/re0100_seed2` | 0.655 | 0.78 | 0.79 | 0.90 | 0.251 | 0.51 |
| `full/re0400_seed0` | 0.904 | 1.00 | 1.00 | 1.00 | 0.009 | -0.11 |
| `full/re0400_seed1` | 0.881 | 0.99 | 1.00 | 1.00 | 0.016 | -0.07 |
| `full/re0400_seed2` | 0.860 | 1.00 | 0.99 | 0.99 | 0.018 | 0.29 |
| `official/re0010_seed0` | 0.383 | 0.58 | 0.34 | 0.30 | 0.713 | 1.00 |

**Re = 10.** The networks have the right pressure pattern (core correlation 0.97 to 1.00) at too small an amplitude (43% to 82% of the reference RMS). The pressure error, 0.20 to 0.60 in the core, is about as large as the velocity error. It grows towards the lid corners (0.55 to 0.80 on $r \ge 0.02$), where the reference pressure peaks and the networks do not follow it.

**Re = 100 and 400.** Ten of the 12 networks have essentially no pressure: their RMS in the core is at most 7% of the reference (0 for the constant field), so the relative error is 0.97 to 1.05, the same as predicting a constant. The two upstream-budget networks at Re = 100 with the lowest velocity errors (seeds 1 and 2, 0.669 and 0.655) keep about a quarter of the reference amplitude, with weak correlation (0.38 and 0.51). A field at rest below a thin lid layer, as described in G7, needs no pressure gradient in the interior. The near-zero pressure is consistent with that description; it does not by itself establish it.

**Sensitivity.** Replacing the reference by any corner variant of section 5 changes every network's error on $r \ge 0.1$ by at most 0.001. The choice of comparison region matters far more at Re = 10 (0.25 to 0.65 on $r \ge 0.1$ against 0.55 to 0.80 on $r \ge 0.02$), so each number is reported with its region.

## 7. What this changes

- G5 is complete: a validated reference pressure exists at Re = 10, 100 and 400, with stated accuracy away from the lid corners.
- No earlier conclusion changes. The pressure confirms the velocity-based picture: the networks recover the Re = 10 pressure pattern with a reduced amplitude, and the Re = 100 and 400 networks carry almost no pressure in the core.
- G2 amendment R1 projected C's pressure target with the same weak-form operator. This study shows that this operator, unlike a nodal Neumann solve, converges on the cavity. The G2 records are unchanged.
