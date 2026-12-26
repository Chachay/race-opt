# Experiment B — fixed response-model selection vs a uniform prior

**Status:** completed bounded paired diagnostic. Model selection achieved
higher terminal scores in five of six pairs, but all runs failed.
All six selected interventions were the same direction. This does not
establish adaptive exploration, lap improvement or learning efficiency.

## Pre-execution design

Reuse the measured reference from [experiment A](experiment-a.md):
the seed-0 PPO checkpoint trained for 20,480 steps, with reference
failure at 23 steps and valid progress 8.3537%. No new training or new
reference interaction. Reproduce the original linear ridge fits using
only the 54 **training** probes (not the 18 withheld probes), and verify
their coefficients against the A model saved before withheld collection.

Six predeclared blocks: anchors 0.2, 0.4, 0.6 s, each with durations
0.2 and 0.4 s. Both selection methods receive the same eight previously
unmeasured directions at 22.5° + 45° k (throttle/steer plane, k=0..7),
with requested L2 amplitude 0.15. Duration and nominal input energy
are matched within each block.

- **Selected:** maximize predicted raw endpoint progress over the
  0.5 s local window subject to predicted window minimum center margin
  >= max(0, the reference-window minimum margin). If no candidate
  satisfies this predicted floor, maximize predicted margin instead.
  This is a local proxy rather than a full-task return or safety guarantee.
- **Uniform:** one independent draw from the same eight directions in
  each block using fixed NumPy RNG seed 0. Include the model-selected
  direction in the prior. All choices/predictions are persisted before
  the first B rollout; no online updates or selection after outcomes.
- **Evaluation:** apply temporary residual during the declared window
  with the same frozen feedback policy, then continue the full one-lap
  episode until the existing terminal event or 30 s task deadline.
  Primary outcome: selected minus uniform **whole-task race score**.
  Incomplete laps receive their last valid normalized progress.
  Count all new steps including deterministic replay prefixes.
  Log residual clipping and full raw outcomes, with censoring never
  ranked as completed tasks.

Each rollout has a 600-step absolute cap, so 6 × 2 × 600 = 7,200
new steps maximum. The previously measured reference is reused in
history, not simulated again.

## Results

All twelve prefixes matched. No censored full-task outcomes.
All twelve episodes failed (zero valid laps), so the task score is
the last valid normalized progress, not lap time.

| Anchor (s) | Duration (s) | Selected valid progress | Uniform valid progress | Difference (percentage points) |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.2 | 8.5693% | 8.4996% | +0.0697 |
| 0.2 | 0.4 | 8.2430% | 8.4454% | -0.2023 |
| 0.4 | 0.2 | 8.5299% | 8.4471% | +0.0828 |
| 0.4 | 0.4 | 8.6674% | 6.9714% | +1.6960 |
| 0.6 | 0.2 | 8.5187% | 7.4293% | +1.0893 |
| 0.6 | 0.4 | 9.0309% | 7.6482% | +1.3826 |
| Mean | | **8.5932%** | **7.9068%** | **+0.6863** |

Selected wins 5, loses 1 compared to the particular uniform draws.
Compared to the reused unperturbed reference (8.3537%), selected
improved in 5/6 cases (mean +0.2395 points); uniform improved in 3/6
cases (mean -0.4469 points).

All six selected trials had a fully observed 0.5 s local window.
Five simultaneously improved raw progress and window minimum margin
(both changes greater than the A diagnostic threshold of 1e-5).
Four uniform trials had fully observed windows, with one simultaneous
local improvement. The other two uniform trials lack a complete
local window through early failure; they are **not** given artificial
endpoint changes. These are secondary descriptive observations, not the
primary whole-episode result.

### Important limitation: all selected directions were identical

Every selected block chose candidate index 7, angle 337.5°:
requested residual approximately (+0.13858 throttle, -0.05740 steer)
in normalized action units. The observed comparison is therefore
compatible with learning a single useful fixed directional bias.
A fixed prior that always chooses this same direction would reproduce
the selected interventions by construction; it was not separately run.
There is no evidence here that context-conditioned selection is
better than a suitable fixed directional prior.

Nominal residual energy was matched within each block, but clipping
changed actual residual energy: means 0.004629 and 0.006345 normalized
action² seconds for selected and uniform, respectively (selected about
27% lower). This comparison is **not** actual-energy-matched and does
not establish a causal efficiency improvement. The six blocks share
a single deterministic policy, reset and course; one uniform draw per
block, no statistical significance assessment.

The experiment supports the possibility that a locally estimated
response can select better interventions than these uniform draws,
within an extremely early/poor driving regime. It does not establish
discovery of a near-optimal line, a useful high-dimensional temporal
basis, transfer to another control context/policy, or improvement of
the subsequent exploration-free controller.

## Compute and reproducibility

- 271 additional physical steps (138 selected, 133 uniform),
  13.55 s simulated physical time.
- A + B unique interactions: 1,583; the A reference counts only once.
- B CLI wall time measured 2.082 s on CPU, including model load and
  report writing, excluding dependency setup and tests.
- Four new pure analysis/selection tests passed. No PPO retraining,
  controller update, response refit on B data, or further rollouts.

From the repository root, with the original seed-0 checkpoint and A
artifacts available:

```bash
OMP_NUM_THREADS=1 python -m agents.experimental.experiment_b \
  --ppo-run runs/ppo-pilot-seed0-20480 \
  --experiment-a-run runs/experiment-a-v1 \
  --output runs/experiment-b-v1
```

The [versioned report](experiment-b.json) contains the full pre-execution
candidate/decision plan, source hashes, and paired raw outcome metrics.
The local run directory retains plan, lossless history, pairs and
summary; raw histories and checkpoints remain uncommitted. Execution
used the staged source snapshot based on commit
`94da53ff0fb0acc5f7f2b89f34a91d014dfb463b` plus this implementation.

Follow-up: [exploration-to-control transfer diagnostic](experiment-transfer.md).
