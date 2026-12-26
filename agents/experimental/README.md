# Experimental agents (WIP)

This package implements the Phase 0/1 **measurement foundation**, not the
learned-exploration algorithm. It uses the shared observations, task score,
and outcome/termination contract from `agents/common/`. No simulator
internals or teacher trajectories are supplied to the learner.

- `policy.py`: randomly initialized two-layer (64, 64) Tanh feedback actor;
  deterministic 50 ms control. The actor architecture matches the PPO
  baseline. A separate, explicit diagnostic can copy a compatible
  self-learned PPO checkpoint; it must never be used as initialization in a
  from-scratch learning comparison.
- `collector.py`: freeze a copy of the controller, reset through the public
  environment API, collect an exploration-free reference, and replay a
  matched initial condition with temporary residual input. Nominal feedback
  continues on the trial state. The collector checks policy/condition identity,
  bounds intervention support to the available reference prefix, logs actual
  rather than just commanded residuals after clipping, and checks observed
  prefix equality before the intervention.
- `history.py`: retain all state samples, actions, events, outcome components,
  policy/track identifiers, and reference/trial pairing. Store references once;
  count every collected physical transition, including failed and unmatched
  trials. Compute differences in a **single fixed reference-anchor frame**,
  aligned on elapsed control time. Missing samples after either termination
  are masked; failed lap times remain missing. Track identity is a signature
  of sampled public geometry, not a full track or simulator-model hash.
- `probe.py`: four signed, constant residual probes for debugging only.
  This is not a learned exploration prior or evidence of effective dimension.

## Run the collection demo

From the repository root (install the optional PPO/PyTorch requirements):

```bash
python -m agents.experimental.probe --output runs/probe-seed0
```

Optional fixed-controller diagnostic using an already trained PPO baseline:

```bash
python -m agents.experimental.probe --ppo-run runs/ppo-seed0 \
  --anchor-step 12 --duration 0.4 --amplitude 0.15 \
  --output runs/probe-ppo-seed0
```

The specified anchor must exist in the observed reference prefix. Each
run writes a policy checkpoint, lossless JSON history and a summary. The
default probe begins at one-quarter of the observed reference duration.
The collector implements deterministic matched-prefix validation; for
nondeterministic physical systems the pairing/identification scheme will
need further work. It also does not enforce a global interaction budget
yet; the calling experiment must do so before comparing learning algorithms.

## Next work

Add a multiscale time-intervention prior, energy-matched independent and
correlated sampling, held-out response identification and uncertainty tests.
Only then evaluate whether learned intervention sampling improves yield and
whether the improvement transfers to a new, exploration-free controller.
A local response estimator, bounded selection diagnostic and provisional
self-imitation transfer updater now exist; no adaptive exploration
distribution or iterative training loop exists yet.

See [specification](../../docs/physics-ai/spec.md) and
[experiment protocol](../../docs/physics-ai/experiment-protocol.md).

Initial descriptive results: [pilot](../../docs/physics-ai/pilot-20480.md).

## Bounded experiment A

See [experiment A results](../../docs/physics-ai/experiment-a.md). It fits
per-anchor/duration masked linear ridge responses on 54 training probes,
then predicts 18 withheld directions; the reference and local windows are
subject to an explicit physical-step cap. A bounded observation is marked
`censored` rather than assigning it a full-lap reward.
`response_model.py` implements the local fit, and `experiment_a.py` contains
the fixed design, fitting, scoring and budget checks.

## Bounded experiment B

[Experiment B results](../../docs/physics-ai/experiment-b.md) compares
a preselected response-model candidate with a uniform draw per paired
anchor/duration block, using previously unmeasured directions and
whole-task outcomes. The implementation reuses the A reference and A
training-only fit, locks every choice before B interactions, and caps
new physical interactions at 7,200. It is a fixed selection diagnostic,
not an adaptive exploration or controller-training algorithm.

## Exploration-to-control transfer

[Transfer diagnostic results](../../docs/physics-ai/experiment-transfer.md)
use all twelve measured B histories, independently cloned controllers,
one fixed ungated self-imitation update with reference preservation, and
a deterministic evaluation of each updated actor. The `policy_update.py`
module defines the common diagnostic update;
`experiment_transfer.py` runs the paired diagnostic with a hard cap on
new physical steps. This is not the iterative from-scratch algorithm:
no fitting of a learning-gain acquisition model and no best-clone
selection or subsequent learning was performed.

## Learning-gain prediction

[Retrospective gain-prediction diagnostic](../../docs/physics-ai/experiment-gain-prediction.md):
`learning_gain.py` and `experiment_gain_prediction.py` fit a small
pre-trial predictor with blocked validation on the twelve already
verified updates. The provisional gate failed. No new physical
interactions or adaptive acquisition/update loop was executed.
