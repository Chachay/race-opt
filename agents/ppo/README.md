# PPO baseline

Standard Stable-Baselines3 PPO (diagonal Gaussian exploration at each 50 ms
control step), randomly initialized, with no teacher or simulator internals.
It uses the shared body-frame observations and a one-lap reward adapter;
the original environment reward and all existing agents are unchanged.

Run from the repository root:

```bash
python -m pip install -r requirements-ppo.txt
python -m agents.ppo.train train --output runs/ppo-seed0 --seed 0 --steps 20480
python -m agents.ppo.train deploy --run runs/ppo-seed0 --output runs/ppo-seed0-deploy3 --laps 3
```

Install a CPU-only PyTorch wheel first if appropriate for your machine.
Other lap counts are supported (e.g., 1 or 10) without retraining. Deploy
is deterministic and does not fit the policy. A failed run reports the
number of valid completed laps and the failure/timeout; a fast preceding
lap is not evidence of a successful multi-lap run.

Pilot defaults: 30 s per lap, 9 fixed preview distances (0–2 m ahead),
two 64-unit Tanh layers per actor and critic, gamma=1 (undiscounted
progress-plus-completion-time score), standard SB3 update. A finite task deadline
is terminal for learning; the raw simulator termination flags are retained. These are
provisional, not tuned settings or evidence of optimal PPO performance.
Use the same observation/task config for experimental comparisons.

PPO optimizes complete rollout batches: the CLI requires the requested
step budget to be divisible by `--n-steps`; e.g. for 50,000 steps use
`--n-steps 500 --batch-size 50`. The run directory stores configuration,
dependency versions, commit identifier (if in a Git checkout), all
physical transitions, checkpoint hash and counted training interactions.
`policy_std.jsonl` stores the throttle/steer Gaussian standard deviations
at the start of each rollout and after the final update.
Deploy writes separate transition logs and metrics. Each deployment
reports its own interaction count; aggregate all separate assessments
if they are used for training decisions. The adapter logs the action
received from SB3 (already clipped by SB3), not its unbounded Gaussian
sample in the PPO rollout buffer.

Independent episodes use the current fixed simulator reset. The
consecutive-lap evaluation varies entering conditions endogenously;
it does not establish generalization to unseen tracks or initial states.

The research branch deliberately does not register these agents in the legacy
runner CLI yet: its timeout/termination semantics are not the research
evaluation contract.

Verified with the repository requirements satisfied: Python 3.12.16, NumPy 2.5.5,
SciPy 1.17.0, pandas 2.2.3, Gymnasium 1.2.3, Matplotlib 3.10.8,
SB3 2.7.1 and PyTorch 2.6.0+cpu. All 16 original tests passed, followed by a
64-step PPO training, checkpoint save/load and deterministic deployment smoke test.
The smoke test establishes interface operation only, not controller quality.

The first five-seed pilot is recorded in [pilot-20480.md](../../docs/physics-ai/pilot-20480.md).


## Live CLI progress

Training reports completed laps, terminal episodes, DNF/timeout counts,
the last 100 terminal episodes' completion rate, current and maximum valid
progress, last valid lap time, and best valid lap time. A first completed lap
or a new best lap is reported immediately. The default interval is 1,000
training steps; change it with `--progress-every 500` or set it to 0 to
disable these lines. These are exploratory training trajectories.
`train.jsonl` is flushed after every transition for live monitoring.

To also monitor the current deterministic policy, add
`--eval-every 5000 --eval-laps 1` to the training command. This evaluates
without exploration or parameter updates in a separate environment at the
first rollout boundary at or after each interval, and after the final update.
For PPO, intervals are rounded up to rollout boundaries; TD3 uses one-step
rollouts. Evaluation is off by default and adds physical interactions, which
are counted separately in `eval.jsonl` and `summary.json` (the training
wall-clock time includes evaluation). Each assessment reports completion,
valid progress and lap time. It never adds its transitions to training.
The fixed simulator reset does not measure initial-condition generalization.
