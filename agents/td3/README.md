# TD3 baseline

Standard Stable-Baselines3 TD3 with a deterministic actor, twin critics,
delayed policy updates, target policy smoothing and independent Gaussian
behavior action noise. It uses the same one-lap training task, body-frame
observations, 50 ms control period and frozen-policy evaluator as PPO.
No demonstrations, model-guided exploration or learned exploration directions
are used.

From the repository root:

```bash
python -m pip install -r requirements-td3.txt
python -m agents.td3.train train --output runs/td3-seed0 --seed 0 --steps 20480
python -m agents.td3.train deploy --run runs/td3-seed0 --output runs/td3-seed0-deploy3 --laps 3
```

Install a CPU-only PyTorch wheel first if appropriate for your machine.
The pilot defaults match PPO's observation, task, gamma=1, learning rate
3e-4, and two 64-unit Tanh hidden layers for each actor and critic.
TD3 uses a 100,000-transition replay buffer, 1,000 random-action warmup
steps (included in the training budget), batch size 256, one critic gradient
update per physical step after warmup, actor update delay 2, tau=0.005,
behavior noise sigma=0.1 per action, and target smoothing sigma=0.2
with clip=0.5. These settings are provisional and should be frozen and
reported for each comparison. The warmup uses SB3's random action sampling
(with the standard behavior noise and clipping); no actor updates occur then.

The CLI writes config.json, train.jsonl, a Monitor CSV, model.zip and
summary.json. The configuration records both behavior exploration and
independent target policy smoothing; the summary records gradient updates,
replay size, checkpoint hash and counted simulator interactions. The raw replay
transitions are logged; resuming a training run from full optimizer/replay state
is not provided by this CLI. Deploy reloads the checkpoint without exploration
or parameter updates, supports 1, 3, or 10 consecutive laps, and writes
deploy.jsonl and metrics.json. The same initial conditions and lap deadline
as PPO are used. As with PPO, the default simulator reset is fixed.

The primary research comparison is environment steps and frozen-policy
completion/progress/lap times. Gradient updates and wall time should also be
reported when comparing algorithms. These defaults are not a tuned benchmark.


## Live CLI progress

Training reports completed laps, terminal episodes, DNF/timeout counts,
the last 100 terminal episodes' completion rate, current and maximum valid
progress, last valid lap time, and best valid lap time. A first completed lap
or a new best lap is reported immediately. The default interval is 1,000
training steps; change it with `--progress-every 500` or set it to 0 to
disable these lines. These are exploratory training trajectories.
`train.jsonl` is flushed after every transition for live monitoring, unless
`--transition-log none` is selected.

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


## Parallel training and TensorBoard

```powershell
python -m pip install tensorboard
python -m agents.td3.train train --output runs/td3-4env-gpu --steps 102400 --n-envs 4 --device cuda --tensorboard --eval-every 5120
python -m tensorboard.main --logdir runs --port 6006
```

TD3 uses the same vector runtime, logs and TensorBoard metrics as [PPO](../ppo/README.md).
For exact aggregate budgets, training steps, warm-up steps and buffer capacity
must each be divisible by the number of environments. With four environments,
each vector step collects four transitions and performs four gradient
updates after warm-up, maintaining one gradient update per training transition.
This does not imply identical learning dynamics: transitions are collected
and updates are applied in groups, and SB3 uses independent action noise per
worker. `replay_buffer_size` reports SB3 vector entries;
`replay_buffer_transitions` reports the actual number of stored transitions.
Defaults preserve the original one-environment CPU configuration.

## Resume training

```bash
python -m agents.td3.train resume --run runs/td3-seed0 --output runs/td3-seed0-extended --additional-steps 2048000
```

Defaults to the final checkpoint; select a saved checkpoint directory with
`--checkpoint step_...` or `--checkpoint interrupted_...`. The original run
is unchanged. Model and optimizer state and cumulative SB3 steps are restored;
TD3 also requires its replay buffer. Environment and RNG state are not restored.
The new segment has its own TensorBoard run with cumulative x-axis, while
transition and progress counters are segment-local. Evaluation cost in the
summary follows the selected checkpoint lineage, not discarded later work.
Use the same simulator revision and dependencies as the original run.
