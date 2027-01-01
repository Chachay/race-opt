"""Continue a PPO or TD3 checkpoint into a new immutable run segment."""
import argparse
import json
import time
from pathlib import Path

from agents.common.checkpoint import add_checkpoint_args, checkpoint_control, save_checkpoint
from agents.common.observation import ObservationConfig
from agents.common.outcome import TaskConfig
from agents.common.progress import TrainingProgress, make_evaluation_callback
from agents.common.run import SCHEMA_VERSION, make_env, metadata, sha256, write_json
from agents.common.vector_training import build_env, make_telemetry_callback, verify_budget


def resume(args):
    import torch
    from stable_baselines3 import PPO, TD3
    from stable_baselines3.common.callbacks import BaseCallback
    from contextlib import nullcontext
    from agents.ppo.agent import PPOAgent
    from agents.td3.agent import TD3Agent

    parent = Path(args.run).resolve()
    source = parent / "checkpoints" / args.checkpoint
    config = json.loads((parent / "config.json").read_text())
    if config["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported configuration schema")
    algorithm = config["algorithm"]
    classes = {"SB3 PPO": (PPO, PPOAgent), "SB3 TD3": (TD3, TD3Agent)}
    cls, agent = classes[algorithm]
    legacy = (args.checkpoint == "final" and cls is PPO
              and not (source / "state.json").exists()
              and not (source / "model.zip").exists())
    if legacy:
        source = parent
        if not (source / "model.zip").is_file():
            raise FileNotFoundError("No final checkpoint or legacy model.zip found")
        summary = json.loads((parent / "summary.json").read_text())
        if sha256(source / "model.zip") != summary["checkpoint_sha256"]:
            raise ValueError("Legacy model hash mismatch")
        saved = PPO.load(str(source / "model.zip"), device="cpu")
        state = {"algorithm": "PPO", "training_steps": saved.num_timesteps,
                 "gradient_updates": saved._n_updates}
        del saved
        if state["training_steps"] != summary["training_steps"]:
            raise ValueError("Legacy model and summary step counts differ")
        print("[resume] Using legacy PPO model.zip", flush=True)
    else:
        state = json.loads((source / "state.json").read_text())
    if state["algorithm"] != cls.__name__:
        raise ValueError("Checkpoint algorithm mismatch")
    offset = int(state["training_steps"])
    runtime = config["runtime"]
    n = runtime["n_envs"]
    batch = n * config["hyperparams"]["n_steps"] if cls is PPO else n
    if args.additional_steps <= 0 or args.additional_steps % batch:
        raise ValueError(f"Additional steps must be a positive multiple of {batch}")
    if cls is TD3 and not (source / "replay_buffer.pkl").is_file():
        raise ValueError("TD3 resume requires the checkpoint replay buffer")
    digest = sha256(source / "model.zip")
    if args.checkpoint == "final":
        summary = json.loads((parent / "summary.json").read_text())
        if digest != summary["checkpoint_sha256"]:
            raise ValueError("Final checkpoint hash mismatch")
    device = args.device or config["device"]
    torch.set_num_threads(args.threads)
    observation = ObservationConfig(**config["observation"])
    task = TaskConfig(**config["task"])
    monitoring = config["monitoring"]
    run = Path(args.output).resolve()
    run.mkdir(parents=True, exist_ok=False)
    raw = make_env(task)
    try:
        dt, axes = raw.dt, raw.ACT_SCHEMA
        current_metadata = metadata(raw)
    finally:
        raw.close()
    prior_eval = config.get("resume", {}).get("prior_evaluation_steps", 0)
    if (parent / "eval.jsonl").exists():
        with (parent / "eval.jsonl").open() as stream:
            for line in stream:
                item = json.loads(line)
                if item["training_step"] <= offset:
                    prior_eval += item["steps"]
    target = offset + args.additional_steps
    config.update(current_metadata)
    config.update(device=device, requested_training_steps=target, resume={
        "parent_run": str(parent), "checkpoint": args.checkpoint,
        "checkpoint_format": "legacy_model" if legacy else "checkpoint_directory",
        "parent_checkpoint_sha256": digest, "start_step": offset,
        "additional_steps": args.additional_steps,
        "prior_evaluation_steps": prior_eval,
        "environment_state_restored": False, "rng_state_restored": False,
        "transition_step_scope": "segment_local",
    })
    write_json(run / "config.json", config)
    progress = TrainingProgress(args.additional_steps, monitoring["progress_every"])
    evaluation = make_evaluation_callback(
        every=monitoring["eval_every"], laps=monitoring["eval_laps"],
        seed=monitoring["eval_seed"], run=run, observation=observation,
        task=task, agent_class=agent, env_factory=make_env)
    if evaluation is not None:
        every = monitoring["eval_every"]
        evaluation.next_step = (offset // every + 1) * every

    class StdLogger(BaseCallback):
        def record(self, event):
            if cls is PPO:
                with (run / "policy_std.jsonl").open("a") as stream:
                    stream.write(json.dumps({
                        "event": event, "training_steps": self.model.num_timesteps,
                        "sigma": dict(zip(axes, self.model.policy.log_std.detach().exp().cpu().tolist()))
                    }, allow_nan=False) + "\n")

        def _on_rollout_start(self):
            self.record("rollout_start")

        def _on_step(self):
            return True

        def _on_training_end(self):
            self.record("training_end")

    context = ((run / "train.jsonl").open("w", buffering=1)
               if runtime["transition_log"] == "full" else nullcontext(None))
    with context as log:
        env = build_env(task, observation, run, cls.__name__.lower(), runtime)
        model = None
        try:
            model = cls.load(str(source / "model.zip"), env=env, device=device,
                             tensorboard_log=str(run / "tensorboard") if runtime["tensorboard"] else None)
            if model.num_timesteps != offset or model._n_updates != state["gradient_updates"]:
                raise ValueError("Checkpoint counters mismatch")
            if cls is TD3:
                model.load_replay_buffer(str(source / "replay_buffer.pkl"))
            telemetry = make_telemetry_callback(progress, log, runtime, step_offset=offset)
            callbacks = [telemetry, StdLogger()]
            if evaluation is not None:
                callbacks.append(evaluation)
            started = time.perf_counter()
            try:
                with checkpoint_control(run, args) as checkpoint:
                    if args.checkpoint_every:
                        checkpoint.next_step = (offset // args.checkpoint_every + 1) * args.checkpoint_every
                    model.learn(total_timesteps=args.additional_steps, reset_num_timesteps=False,
                                callback=[*callbacks, checkpoint])
            except KeyboardInterrupt:
                print("Training interrupted; see checkpoints directory.", flush=True)
                return
            elapsed = time.perf_counter() - started
            steps, episodes = verify_budget(env, model, telemetry, args.additional_steps, step_offset=offset)
            if runtime["tensorboard"]:
                telemetry.report()
                model.logger.dump(step=model.num_timesteps)
            model.save(str(run / "model"))
            save_checkpoint(model, run, "final", args.keep_checkpoints)
            eval_steps = evaluation.evaluation_steps if evaluation else 0
            result = {
                "training_steps": target, "segment_training_steps": steps,
                "training_physical_time_s": target * dt,
                "segment_training_wall_time_s": elapsed,
                "training_steps_per_s": steps / elapsed,
                "runtime": runtime, "segment_episodes_started": episodes,
                "segment_progress": progress.summary(),
                "evaluation_steps": prior_eval + eval_steps,
                "segment_evaluation_steps": eval_steps,
                "total_interaction_steps": target + prior_eval + eval_steps,
                "gradient_updates": model._n_updates,
                "checkpoint_sha256": sha256(run / "model.zip"),
                "device_used": str(model.device),
            }
            write_json(run / "summary.json", result)
            print(json.dumps(result, indent=2))
        finally:
            try:
                if model is not None and hasattr(model, "_logger"):
                    model.logger.close()
            finally:
                env.close()


def add_resume_args(parser):
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--additional-steps", type=int, required=True)
    parser.add_argument("--device")
    parser.add_argument("--threads", type=int, default=1)
    add_checkpoint_args(parser)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resume_args(parser)
    resume(parser.parse_args())


if __name__ == "__main__":
    main()
