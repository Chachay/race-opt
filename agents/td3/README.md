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
