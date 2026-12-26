# Learning-gain prediction — retrospective hold-out diagnostic

**Result: the provisional prospective-experiment gate did not pass.**
No new simulator interactions, candidate rollouts, or policy updates were
performed. The response features available before a B trial were not
sufficient for reliable prediction of its verified learning gain using
this small dataset and ridge model.

## Question

The [transfer diagnostic](experiment-transfer.md) established that
an immediate trial gain need not equal the subsequent controller's
verified learning gain. Can we use the information available
**before** a new intervention to predict that learning gain?

There are only twelve labels from six anchor/duration blocks, so this is
a small retrospective falsification/check, not a confirmatory experiment.
The labels were already observed before this analysis was proposed.

## Design

Use the B candidate predictions saved before B physical interaction,
joined to the twelve verified cloned-controller results. The learning-gain
target is assessment score minus the reused reference score. Do not use
the observed trial score, realized residual, or assessment data as
predictive features for the withheld candidate.

Leave an entire anchor/duration block (both candidates) out at a time;
fit on ten labeled cases and predict the two withheld labels.
A's earlier motion-response training probes at those contexts were
available, so this tests withheld learning-gain labels, not entirely
unseen physical contexts. The learner policy, deterministic reset and
course are the same across all blocks.

Three simple ridge predictors, fixed regularization 1 and train-fold-only
standardization:

- Direction only: requested throttle and steer (control for learning a fixed bias).
- Response only (primary): A-model predicted local raw progress and
  minimum center-margin change.
- Direction and response (secondary): all four features.

Baseline numeric prediction: mean training-fold gain. The existing
B local-response selection rule is the ranking comparator. Also report
the actual immediate trial-score ranking as a **post-exploration oracle**
for diagnosis only; its outcome is not available when selecting a trial.

Provisional gate: primary RMSE at least 10% below both the mean and
the direction-only control, and more correct pair rankings than the
B local-response rule. This threshold is descriptive, not a significance test.

## Results

| Predictor | Out-of-fold gain RMSE (percentage points) | Better verified trial ranked first, out of 6 |
| --- | ---: | ---: |
| Train-fold mean | 0.2047 | 0 correct / 6 tied predictions |
| Direction only | 0.2363 | 4 |
| **Response only (primary)** | **0.2360** | **3** |
| Direction and response | 0.2908 | 3 |
| Existing B local-response rule | — | 4 |
| Observed trial-score oracle (unavailable before trial) | — | 5 |

The primary response-only numeric predictor has 15.3% greater RMSE
than the simple training-fold mean, and is just 0.11% lower in RMSE
than the direction-only model. It ranks the better learning experience
correctly in three of six blocks, worse than the current B rule's four.
The gate therefore fails.

This does not establish that learning gain is unpredictable in general;
instead, the two physical-response summary features alone, with twelve
dependent labels and this provisional updater, did not add useful
predictive information beyond a static requested-direction control.
The B oracle can rank well once the trial has been executed, but cannot
act as a pre-trial acquisition function.

## Implication

A physical-response estimate is not automatically a learning-gain model.
The transfer target also depends on how the controller's update rule
maps experienced states and applied actions into policy change, and on
how that policy change affects subsequent closed-loop motion.
A useful next hypothesis is to represent this composition explicitly:
an intervention's physical response, the **induced controller update**
(or its predicted change in deterministic actions), and the downstream
task response. Merely adding more ridge features to twelve labels or
fitting a larger network is not justified by this result.

A predictive transfer model should eventually be validated prospectively
on new interventions/updated actors under a matched total interaction
budget; no such experiment is authorized by this analysis. A study of
the policy-update response can use existing candidate weights and
reference histories for an initial offline diagnostic. No new simulation
was used in this experiment.

## Reproduce

```bash
python -m agents.experimental.experiment_gain_prediction \
  --experiment-b-run runs/experiment-b-v1 \
  --transfer-run runs/experiment-transfer-v1 \
  --output runs/experiment-gain-prediction-v1
```

The [exact report](experiment-gain-prediction.json) preserves source
digests, fold design, out-of-fold predictions and gate result.
Four pure unit tests verify fold isolation, oracle exclusion, regression
and ties. The staged-source base is commit
`415bb7bdd930074a45a51d9603303412618756f4` plus this implementation.
