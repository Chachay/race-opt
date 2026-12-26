# Exploration-to-control transfer diagnostic

**Status:** bounded closed-update bridge completed. First evidence that
an intervention's immediate score improvement and the improvement of a
subsequent exploration-free actor need not coincide. No iterative
learning, frontier performance, or acquisition-efficiency claim.

## Design

Use all twelve matched measured trials from
[experiment B](experiment-b.md), and the same frozen PPO actor and
measured reference. Clone this actor independently for each trial.
All clones are fit before the first assessment. No external teacher,
no new exploration, and no selection of a best candidate as a deployable
policy. The source remains the early failing seed-0 actor after 20,480
PPO steps, not a controller learned from scratch with the proposal.

A single fixed, ungated updater is used for every clone:
full-batch Adam, learning rate 0.0003, 10 gradient steps per trial,
mean-squared own-action imitation plus baseline reference preservation
(weight 1). Use actual applied action, not commanded input. In the
unbounded actor-mean space, preserve the initial raw mean whenever
nominal and applied actions agree (including saturation); when they
differ, use the closest raw target producing the observed applied action.
This prevents artificial changes due solely to converting a saturated
mean to a clipped target.

The original research specification proposed positive-only self-imitation
as a pilot updater. This diagnostic intentionally does **not** gate on
immediate trial score, to allow a test of whether an apparently worse
trial can improve learning. The update choice is provisional and
predeclared, not tuned using deployment results. Learning value is
conditional on this common updater.

Let `S0` be the reused unperturbed reference score, and `U` this
fixed updater. For each B history:

- Immediate trial gain = `S(trial) - S0`
- Verified learning gain = `S(deploy(U(actor, trial))) - S0`

Deployment is deterministic, with no residual intervention, same reset,
course, raw outcome contract and 30 s maximum. Every updated assessment
has a 600-step cap. A censored task is not ranked; all assessed initial
states and conditions must match the reference. An exact unchanged
controller could reuse its measured score, but all twelve in this run
changed and were assessed in new rollouts.

## Results

Reference score 0.0835373 (8.3537% valid lap progress). **All 12 updated
actors failed to complete a lap**, so the score is still valid normalized
progress, not lap time. Of the twelve trial-to-controller transfers:

| Immediate trial improves vs reference | Updated deterministic actor improves | Count |
| --- | --- | ---: |
| Yes | Yes | 7 |
| Yes | No | 1 |
| No | Yes | 3 |
| No | No | 1 |

Immediate trial improves: 8/12. Verified actor improves: 10/12.
Mean immediate gain: -0.1037 percentage points; mean verified gain:
+0.1127 percentage points. Descriptive trial/verified gain correlation:
Pearson 0.638, Spearman 0.615. The 12 cases share one frozen actor, seed
and course and are not independent experimental replicates.

Examples (normalized valid progress difference in percentage points):

| Source B case | Immediate trial gain | Verified gain |
| --- | ---: | ---: |
| Block 0 uniform | +0.1459 | -0.0323 |
| Block 1 selected | -0.1107 | +0.1168 |
| Block 3 uniform | -1.3823 | +0.0804 |
| Block 5 uniform | -0.7055 | +0.0287 |

In the fixed updater and task used here, gating on positive immediate
gain would have discarded the three nonpositive trials that produced
positive verified learning gains.

## Compare the sources chosen in B

| Source | Mean immediate valid progress | Mean post-update valid progress | Verified gains vs reference |
| --- | ---: | ---: | ---: |
| Local response-model selected (6) | 8.5932% | 8.5543% | 6/6 |
| Uniform (6) | 7.9068% | 8.3785% | 4/6 |

The model-selected source had the better post-update score in 4/6
paired contexts (against the same particular uniform draws).
Mean paired post-update difference: +0.1759 points, considerably
smaller than B's immediate-trial difference of +0.6863 points.
One consistently selected direction underlies the model-selected
source (as noted in B); its actual residual energies also differed from
the uniform source. These data do not establish superiority over a
suitable fixed prior nor actual-energy-matched efficiency.

The useful distinction is verified in these traces: an immediate
score-improving intervention can teach a worse controller, and an
immediate score-degrading intervention can teach a better one.
A predictive acquisition function for verified learning gain has
**not** been fitted yet. No clone was chosen or used for another
training batch. No claim that the updater is generally effective,
or that the original exploration hypothesis is established.

## Resource use and reproduction

- New assessment-only interactions: 278 steps (139 per source method).
  Budget: 7,200. No new exploratory interactions.
- Unique A + B + transfer interactions: 1,861 (previous source PPO
  training is separate and must be counted in any corresponding
  end-to-end learning budget).
- CLI wall time: 2.336 s on CPU, including cloning, fitting, assessment
  and report writing; dependency setup and tests excluded.
- Five new no-simulator unit tests passed. The B reference was reused
  rather than measured again.

Run from the repository root with the original PPO and B run artifacts:

```bash
OMP_NUM_THREADS=1 python -m agents.experimental.experiment_transfer \
  --ppo-run runs/ppo-pilot-seed0-20480 \
  --experiment-b-run runs/experiment-b-v1 \
  --output runs/experiment-transfer-v1
```

[Versioned exact results and configurations](experiment-transfer.json).
Local artifacts include the registered plan, candidate weights,
update diagnostics, assessment history and scores. The raw histories
and checkpoints are not committed. This diagnostic was run against the
staged source snapshot based on commit
`38dcc4622d2b703cd4946a8785965a2e44ba6cd9` plus this implementation.

Follow-up: [blocked learning-gain prediction diagnostic](experiment-gain-prediction.md).
