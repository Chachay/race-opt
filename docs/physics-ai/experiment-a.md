# Experiment A — held-out local motion response

**Status:** fixed-policy diagnostic completed; the provisional local
predictability gate passed. No exploration-sampling or controller-update
result has been established. Experiment B was **not** executed.

## Design and compute budget

Use the existing seed-0 PPO actor after 20,480 training steps, copied only
for a fixed diagnostic. It still fails after 23 steps (1.15 s); it is
not a near-frontier controller or a teacher for future scratch learning.
Source checkpoint SHA-256:
`8156d61f1a40c696501d9357b9e3e68c74cc5d979d9d838684d8a31fec688ab6`.
The local staged source was based on
`981b720222ca01570ca157f28a7379b26a352a0c` plus this experiment.

- Anchors: 0.2, 0.4, 0.6 s (steps 4, 8, 12).
- Constant residual durations: 0.1, 0.2, 0.4 s (2, 4, 8 steps).
- Requested L2 amplitude: 0.15 normalized action units; eight equally spaced
  directions in the throttle/steering plane. Hold out the +/+ and -/-
  diagonals (indices 1 and 5) in each anchor/duration group.
- Reference limit: 23 steps; observation window: 10 steps (0.5 s) after
  each anchor, stopping earlier for a real terminal event.
- 54 training and 18 held-out trials. Fit before collecting held-out trials.
- Actual budget: **1,312** simulator steps (23 reference + 1,289 trial steps),
  below the registered cap of 1,607 and the tighter design bound of 1,319.
  One additional ten-step unit test of censoring was run separately.
  The experiment CLI measured 3.795 s wall time, including model load,
  collection, fitting and report writing, on CPU; dependency setup and
  tests excluded. No additional PPO or experimental policy training.
- All measured pre-intervention prefixes matched.
- Training status: 49 censored, 5 failure. Held-out: 15 censored, 3 failure.
  Censoring is not a task terminal outcome and has no terminal task score.

The independent variables for prediction are **requested** residuals;
realized residual after clipping is not available before a trial and
is not supplied to the model. Requested energy is equal across directions
within each duration, but differs between durations. For 28 of 72 trials
actual residual energy was over 1% lower than requested; the observed energy
ratio ranged from approximately 0.50 to 1.00. Thus this is not an
actual-energy-matched exploration comparison.

## Estimation

For each of the nine anchor/duration groups and each elapsed sample
time, fit a linear ridge model with no intercept, using the six training
directions and requested commands normalized by 0.15. Fit only available
rows with full-rank design. Ridge coefficient: 0.01. Predict the withheld
directions without using their realized action residuals or outcomes.
Fit a quadratic ridge model with features
`[x, y, x², xy, y²]` as a secondary diagnostic, without selecting it
using test results.

Response targets: planar position and body velocities in a single fixed
reference-anchor frame, heading and yaw-rate changes, raw observed
normalized progress and observed center-point constraint-margin change.
Use per-time masks after either trajectory terminates; do not invent
unobserved states. Exclude time zero (the matched anchor). Full-window
minimum-margin and endpoint-progress metrics use only windows with all
required samples. A real failure at the last sampled instant still has a
measured state; raw progress is not the last valid progress credited in
the separate task reward.

The predeclared descriptive gate required coverage of at least 80% of
the 180 possible held-out post-anchor samples and at least 25% RMSE
reduction in both position and margin against the zero-response
predictor. The gate is not a statistical significance test.

## Primary result: held-out linear prediction

178 of 180 possible post-anchor samples are scored (98.9% coverage).
The reference-only predictor assumes zero response and is evaluated
on the exact same sample rows as the fitted predictor.

| Response | Zero predicted response RMSE | Linear model RMSE | Reduction |
| --- | ---: | ---: | ---: |
| Planar position (Euclidean error) | 34.23 mm | 7.09 mm | 79.3% |
| Yaw | 0.07558 rad | 0.01840 rad | 75.7% |
| Raw observed progress | 0.1411 percentage points | 0.0282 percentage points | 80.0% |
| Center margin | 22.90 mm | 5.88 mm | 74.3% |

The provisional local-predictability gate passed.
Position RMSE improved for all nine anchor/duration groups (28.8–88.7%);
margin RMSE improved for all groups (27.9–86.3%). These groups share one
controller, one start and one course; they are not independent seeds.

The secondary quadratic model also has positive descriptive results
(position 6.00 mm vs 32.29 mm zero; margin 5.00 mm vs 21.54 mm zero),
but it scores 177 rather than 178 rows because of rank availability.
It is therefore not directly superior on a common test set, and
the primary model and gate remain the predeclared linear fit.

## Important distinction: response prediction vs task improvement

Among the 17 held-out trials with a fully observed and predicted
0.5 s endpoint, **none** improved both raw endpoint progress and the
window's minimum observed margin, using the predeclared positive-change
threshold of 1e-5 in each unit. Increasing both was not predicted either.
For example, at anchor 0.4 s and duration 0.4 s:

| Held-out intervention | Observed progress change | Observed minimum margin change | Linear predicted progress change | Linear predicted minimum margin change |
| --- | ---: | ---: | ---: | ---: |
| +Throttle / +Steer | +0.261 pp | -61.79 mm | +0.343 pp | -54.58 mm |
| -Throttle / -Steer | -0.399 pp | +46.05 mm | -0.343 pp | +51.85 mm |

The measured trade-off was predicted in this example, but neither action
proves a lap-performance gain. Post-hoc inspection of the **training**
trials (not new interactions) found 12 of 51 complete observation windows
with both raw progress and minimum margin increasing. Those are seen
directions, not held-out selection successes; one example at anchor
0.4 s, duration 0.4 s, +throttle/-steer (direction 7) increased raw
progress by 0.1195 points and minimum margin by 44.50 mm.
The two held-out diagonals are deliberately a narrow test, so zero
simultaneous improvements on them cannot establish that none exist
elsewhere in the input space.

This is evidence for local input-response predictability **within the
tested two-channel constant-residual subspace**, not a demonstration
of low-dimensionality, generalization to unseen anchors or durations,
performance-frontier learning, or sample-efficient exploration.
The subsequent acquisition/selection experiment should compare against
a fixed prior on matched budgets, while preserving raw episode outcomes.

## Reproduce and artifacts

With the original five-seed pilot checkpoint available:

```bash
OMP_NUM_THREADS=1 python -m agents.experimental.experiment_a \
  --ppo-run runs/ppo-pilot-seed0-20480 --output runs/experiment-a-v1
```

The [compact versioned report](experiment-a.json) contains the registered
plan, exact error metrics, results by group, and trial metadata.
The local run directory retains `plan.json`, lossless `history.json`,
pre-held-out `models.json`, `predictions.json` and `summary.json`.
Raw histories/checkpoint/model files are not committed. The history format
v2 adds observation limits and censored rollouts; v1 histories remain
readable. No old controller, environment or PPO updater was changed.

Subsequent experiment: [B — fixed response-model selection vs uniform prior](experiment-b.md).
