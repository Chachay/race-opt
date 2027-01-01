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
step budget and the minibatch size to align with the total rollout size
(`--n-steps * --n-envs`); for 50,000 steps with one environment use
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


## Parallel training, GPU and live graphs

Defaults are still one environment, CPU, full transition logging, no TensorBoard.
To keep the total PPO rollout size at 1,024 while using four independent
simulation processes and CUDA:

```powershell
python -m pip install tensorboard
python -m agents.ppo.train train --output runs/ppo-4env-gpu --steps 2048000 --n-envs 4 --n-steps 256 --device cuda --tensorboard --eval-every 5120
```

`--vec-env auto` chooses DummyVecEnv for one environment and spawn-based
SubprocVecEnv otherwise (Windows compatible). Use `--vec-env dummy` for
serial vectorized simulation. Each worker runs the same physics and task,
with independent SB3 seed offsets. GPU is used by the policy, not physics.
Per-environment horizon changes when splitting a fixed rollout, so the
learning behavior and sample efficiency can differ even with identical
aggregate rollout size. The fixed start state remains unchanged.

With `--tensorboard`, launch a separate terminal from the same environment:

```powershell
python -m tensorboard.main --logdir runs --port 6006
```

Open http://localhost:6006 in a browser. Racing progress, recent finish rate,
DNF and timeout counts, lap times (once available), evaluation progress,
and throughput are in `race/`, `eval/`, and `perf/`; SB3 logs its own
rollout and training scalars in the same run. Custom scalars are flushed
every `--tb-every 1024` aggregate steps and at training completion; the
standard losses follow the SB3 logging cadence. Evaluation uses the
separate budget and retains its own log. For LAN viewing, bind to the
PC's private network address and restrict the firewall to the trusted
local network; do not expose TensorBoard to the public internet.

Full transition logging remains the default, with one parent-owned
`train.jsonl` in global step order (within a vector step, environment
rank order). In a multi-environment run, `env_id` and `env_step` identify
the worker and its local counter, and `episode` is local to that worker.
`--transition-log none` avoids raw transition serialization and disk I/O;
CLI output, summaries, policy std, per-env monitor CSV, evaluation logs
and TensorBoard remain. Choose full logging for experiments requiring
trajectory-level analysis.

### Throughput benchmark

```powershell
python -m tools.benchmark_throughput --output runs/throughput01 --envs 1 2 4 8 --devices cpu cuda --steps 20480 --tensorboard
```

This sequentially compares CPU/GPU and vector sizes, with total rollout
size fixed to 1,024, identical aggregate training steps and no evaluation.
It defaults to `--transition-log none` for throughput testing; use
`--transition-log full` to measure the research logging overhead.
The table `throughput.csv` gives measured training steps/s and projected
training-only minutes for 2,048,000 steps. 1,138 steps/s is approximately
30 min; evaluation and setup add time. Choose the best configuration
on the target PC rather than assuming CUDA or more processes is faster.

## Resume training

```bash
python -m agents.ppo.train resume --run runs/ppo-seed0 --output runs/ppo-seed0-extended --additional-steps 2048000
```

Defaults to the final checkpoint; select a saved checkpoint directory with
`--checkpoint step_...` or `--checkpoint interrupted_...`. The original run
is unchanged. Model and optimizer state and cumulative SB3 steps are restored;
TD3 also requires its replay buffer. Environment and RNG state are not restored.
The new segment has its own TensorBoard run with cumulative x-axis, while
transition and progress counters are segment-local. Evaluation cost in the
summary follows the selected checkpoint lineage, not discarded later work.
Use the same simulator revision and dependencies as the original run.
