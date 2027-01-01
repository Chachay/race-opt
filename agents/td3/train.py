"""Train ordinary SB3 TD3 from scratch, or evaluate a saved frozen policy."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import time
from pathlib import Path

import numpy as np

from agents.common.checkpoint import add_checkpoint_args, checkpoint_control, save_checkpoint
from agents.common.evaluation import evaluate
from agents.common.observation import ObservationConfig
from agents.common.outcome import TaskConfig
from agents.common.progress import TrainingProgress, make_evaluation_callback
from agents.common.run import SCHEMA_VERSION, make_env, metadata, sha256, write_json
from agents.common.vector_training import (add_runtime_args, runtime_config, build_env,
                                           make_telemetry_callback, verify_budget)
from agents.td3.agent import TD3Agent


ALGORITHM = "SB3 TD3"


def train(args):
    if args.steps <= 0 or not 0 <= args.learning_starts < args.steps:
        raise ValueError("--steps must exceed nonnegative --learning-starts")
    if args.batch_size < 2 or args.buffer_size < args.batch_size:
        raise ValueError("--buffer-size must be at least --batch-size, which must be >= 2")
    if not 0 < args.gamma <= 1:
        raise ValueError("--gamma must be in (0, 1]")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be finite and positive")
    if not math.isfinite(args.action_noise) or args.action_noise < 0:
        raise ValueError("--action-noise must be finite and nonnegative")
    if args.n_steps < 1:
        raise ValueError("--n-steps must be positive")
    if args.seed < 0 or args.threads < 1:
        raise ValueError("seed must be nonnegative and threads positive")

    import torch
    from stable_baselines3 import TD3
    from stable_baselines3.common.noise import NormalActionNoise

    runtime = runtime_config(args)
    n_envs = runtime["n_envs"]
    if args.steps % n_envs or args.learning_starts % n_envs:
        raise ValueError("--steps and --learning-starts must be multiples of --n-envs")
    if args.buffer_size % n_envs:
        raise ValueError("--buffer-size must be a multiple of --n-envs")
    progress_every = getattr(args, "progress_every", 1000)
    eval_every = getattr(args, "eval_every", 0)
    eval_laps = getattr(args, "eval_laps", 1)
    if progress_every < 0 or eval_every < 0 or eval_laps < 1:
        raise ValueError("progress and eval intervals must be nonnegative, eval laps positive")
    progress = TrainingProgress(args.steps, progress_every)
    torch.set_num_threads(args.threads)
    observation = ObservationConfig()
    task = TaskConfig(args.lap_limit)
    run = Path(args.output)
    run.mkdir(parents=True, exist_ok=False)
    raw = make_env(task)
    hyperparams = dict(
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size, learning_starts=args.learning_starts,
        batch_size=args.batch_size, gamma=args.gamma, tau=0.005,
        n_steps=args.n_steps,
        train_freq=1, gradient_steps=n_envs, policy_delay=2,
        target_policy_noise=0.2, target_noise_clip=0.5,
    )
    policy = {"net_arch": {"pi": [64, 64], "qf": [64, 64]},
              "activation": "Tanh", "n_critics": 2}
    config = {
        **metadata(raw), "algorithm": ALGORITHM, "seed": args.seed,
        "observation": asdict(observation), "task": asdict(task),
        "policy": policy, "hyperparams": hyperparams,
        "exploration": {
            "kind": "independent_gaussian_action_noise",
            "sigma": {axis: args.action_noise for axis in raw.ACT_SCHEMA},
            "warmup": "uniform_random_action_plus_behavior_noise",
            "warmup_steps": args.learning_starts,
        },
        "requested_training_steps": args.steps,
        "device": args.device, "reward": "one_lap_progress_and_time_v1",
        "initial_conditions": "default reset",
        "runtime": runtime,
        "monitoring": {"progress_every": progress_every, "eval_every": eval_every,
                       "eval_laps": eval_laps, "eval_seed": args.seed},
    }
    write_json(run / "config.json", config)
    # In SB3, this is behavior noise in normalized action coordinates.
    # Target policy smoothing above is separate and remains unchanged.
    noise = NormalActionNoise(
        mean=np.zeros(raw.action_space.shape, dtype=np.float32),
        sigma=np.full(raw.action_space.shape, args.action_noise, dtype=np.float32),
    )
    dt = raw.dt
    raw.close()
    eval_callback = make_evaluation_callback(
        every=eval_every, laps=eval_laps, seed=args.seed, run=run,
        observation=observation, task=task, agent_class=TD3Agent,
        env_factory=make_env,
    )
    log_context = ((run / "train.jsonl").open("w", buffering=1)
                   if runtime["transition_log"] == "full" else nullcontext(None))
    with log_context as log:
        env = build_env(task, observation, run, "td3", runtime)
        telemetry = make_telemetry_callback(progress, log, runtime)
        model = None
        try:
            model = TD3(
                "MlpPolicy", env, seed=args.seed, device=args.device, verbose=1,
                tensorboard_log=str(run / "tensorboard") if runtime["tensorboard"] else None,
                action_noise=noise,
                policy_kwargs=dict(
                    net_arch=policy["net_arch"], activation_fn=torch.nn.Tanh,
                    n_critics=policy["n_critics"],
                ),
                **hyperparams,
            )
            initial_steps = 0
            if args.initial_history:
                from agents.common.experience import seed_replay
                history = seed_replay(model, args.initial_history, config)
                initial_steps = history["steps"]
                config["initial_history"] = {"path": str(args.initial_history), **history}
                write_json(run / "config.json", config)
            started = time.perf_counter()
            callbacks = [telemetry]
            if eval_callback is not None:
                callbacks.append(eval_callback)
            try:
                with checkpoint_control(run, args) as checkpoint:
                    model.learn(total_timesteps=args.steps, callback=[*callbacks, checkpoint])
            except KeyboardInterrupt:
                print("Training interrupted; see checkpoints directory.", flush=True)
                return
            elapsed = time.perf_counter() - started
            if runtime["tensorboard"]:
                telemetry.report()
                model.logger.dump(step=model.num_timesteps)
            steps, episodes = verify_budget(env, model, telemetry, args.steps)
            if model._n_updates <= 0:
                raise RuntimeError("No TD3 gradient updates were performed")
            model.save(str(run / "model"))
            save_checkpoint(model, run, "final", getattr(args, "keep_checkpoints", 3))
            summary = {
                "training_steps": steps,
                "training_physical_time_s": steps * dt,
                "training_wall_time_s": elapsed,
                "training_steps_per_s": steps / elapsed,
                "runtime": runtime,
                "episodes_started": episodes,
                **progress.summary(),
                "evaluation_steps": eval_callback.evaluation_steps if eval_callback else 0,
                "initial_history_steps": initial_steps,
                "total_interaction_steps": initial_steps + steps + (
                    eval_callback.evaluation_steps if eval_callback else 0),
                "gradient_updates": model._n_updates,
                "replay_buffer_size": model.replay_buffer.size(),
                "replay_buffer_transitions": model.replay_buffer.size() * n_envs,
                "checkpoint_sha256": sha256(run / "model.zip"),
                "device_used": str(model.device),
            }
            write_json(run / "summary.json", summary)
            print(json.dumps(summary, indent=2))
        finally:
            try:
                if model is not None and hasattr(model, "_logger"):
                    model.logger.close()
            finally:
                env.close()


def deploy(args):
    from stable_baselines3 import TD3

    run = Path(args.run)
    config = json.loads((run / "config.json").read_text())
    if config["schema_version"] != SCHEMA_VERSION or config["algorithm"] != ALGORITHM:
        raise ValueError("Unsupported saved policy configuration")
    checkpoint = run / "model.zip"
    digest = sha256(checkpoint)
    training_summary = json.loads((run / "summary.json").read_text())
    if digest != training_summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash does not match training summary")
    if args.laps < 1 or args.seed < 0:
        raise ValueError("laps must be positive and seed nonnegative")
    observation = ObservationConfig(**config["observation"])
    task = TaskConfig(**config["task"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    raw = make_env(task, args.laps)
    try:
        model = TD3.load(str(checkpoint), device=args.device)
        agent = TD3Agent(model, observation)
        with (output / "deploy.jsonl").open("w") as log:
            result = evaluate(
                raw, agent, laps=args.laps, seed=args.seed, config=task,
                observation=observation,
                on_transition=lambda item: log.write(json.dumps(item, allow_nan=False) + "\n"),
            )
        result.update({
            "checkpoint_sha256": digest, "algorithm": config["algorithm"],
            "observation": config["observation"], "task": config["task"],
            "training_steps": config["requested_training_steps"],
            "training_evaluation_steps": training_summary.get("evaluation_steps", 0),
            "total_interaction_steps_including_this_deploy":
                config["requested_training_steps"] + training_summary.get("evaluation_steps", 0) + result["steps"],
            "evaluation_environment": metadata(raw),
        })
        write_json(output / "metrics.json", result)
        print(json.dumps(result, indent=2))
    finally:
        raw.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--output", required=True)
    tr.add_argument("--steps", type=int, default=20480)
    tr.add_argument("--n-steps", type=int, default=1, help="n-step replay return horizon")
    tr.add_argument("--initial-history", type=Path, help="Seed replay from collected history")
    tr.add_argument("--learning-starts", type=int, default=1000)
    tr.add_argument("--buffer-size", type=int, default=100000)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--action-noise", type=float, default=0.1)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--lap-limit", type=float, default=30.0)
    tr.add_argument("--gamma", type=float, default=1.0)
    tr.add_argument("--learning-rate", type=float, default=3e-4)
    tr.add_argument("--device", default="cpu")
    tr.add_argument("--threads", type=int, default=1)
    tr.add_argument("--progress-every", type=int, default=1000,
                    help="training progress interval in steps; 0 disables live lines")
    tr.add_argument("--eval-every", type=int, default=0,
                    help="extra frozen-policy evaluation interval in training steps; 0 disables")
    tr.add_argument("--eval-laps", type=int, default=1,
                    help="consecutive laps requested per frozen-policy evaluation")
    add_runtime_args(tr)
    add_checkpoint_args(tr)
    from agents.common.resume import add_resume_args, resume
    add_resume_args(sub.add_parser("resume"))
    de = sub.add_parser("deploy")
    de.add_argument("--run", required=True)
    de.add_argument("--output", required=True)
    de.add_argument("--laps", type=int, default=1)
    de.add_argument("--seed", type=int, default=0)
    de.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.mode == "train":
        train(args)
    elif args.mode == "resume":
        resume(args)
    else:
        deploy(args)


if __name__ == "__main__":
    main()
