"""Compare frozen controllers using the exact one-lap RL score."""
import argparse
import csv
import json
import io
import hashlib
from pathlib import Path
from dataclasses import asdict

from agents.common.evaluation import evaluate
from agents.common.outcome import RaceOutcome, TaskConfig
from agents.common.reward import race_score
from agents.common.observation import ObservationConfig
from agents.common.run import make_env, metadata, write_json


def score(metrics, task):
    outcome = RaceOutcome(1, lap_times=metrics["lap_times"],
                          status=metrics["status"],
                          valid_progress=metrics["valid_progress"])
    return race_score(outcome, task)


def load_snapshot(run, selector, name, cls):
    """Read a completed checkpoint into memory before retention can remove it."""
    root = run / "checkpoints"
    candidates = []
    if selector == "latest":
        for directory in root.glob("*"):
            label = directory.name
            if label == "final" or any(
                label.startswith(prefix) and label[len(prefix):].isdigit()
                for prefix in ("step_", "interrupted_")
            ):
                try:
                    state = json.loads((directory / "state.json").read_text())
                    candidates.append((int(state["training_steps"]), label == "final", label))
                except FileNotFoundError:
                    continue
        labels = [entry[2] for entry in sorted(candidates, reverse=True)]
        labels.append("final")
    else:
        if selector != "final" and not any(
            selector.startswith(prefix) and selector[len(prefix):].isdigit()
            for prefix in ("step_", "interrupted_")
        ):
            raise ValueError("Invalid checkpoint selector: " + selector)
        labels = [selector]
    for label in labels:
        directory = root / label
        try:
            if label == "final" and not (directory / "state.json").is_file():
                summary = json.loads((run / "summary.json").read_text())
                data = (run / "model.zip").read_bytes()
                state = {"algorithm": name.upper(), "training_steps": summary["training_steps"]}
                expected = summary["checkpoint_sha256"]
            else:
                state = json.loads((directory / "state.json").read_text())
                data = (directory / "model.zip").read_bytes()
                expected = state.get("checkpoint_sha256")
                if label == "final" and (run / "summary.json").is_file():
                    summary = json.loads((run / "summary.json").read_text())
                    expected = summary["checkpoint_sha256"]
        except FileNotFoundError:
            if selector == "latest":
                continue
            raise
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError("Checkpoint hash mismatch")
        if state["algorithm"] != name.upper():
            raise ValueError("Checkpoint algorithm mismatch")
        model = cls.load(io.BytesIO(data), device="cpu")
        if model.num_timesteps != state["training_steps"]:
            raise ValueError("Checkpoint step count mismatch")
        if "gradient_updates" in state and model._n_updates != state["gradient_updates"]:
            raise ValueError("Checkpoint update count mismatch")
        return model, {"checkpoint_sha256": digest, "checkpoint": label,
                       "training_steps": model.num_timesteps,
                       "checkpoint_hash_verified": expected is not None}
    raise FileNotFoundError(f"No completed checkpoint found in {run}")


def comparison_config(runs, lap_limit=None):
    """Use saved configurations, comparing normalized dataclasses, not JSON lists."""
    configs = [(name, json.loads((run / "config.json").read_text()))
               for name, run in runs if run is not None]
    if not configs:
        return TaskConfig(30.0 if lap_limit is None else lap_limit), ObservationConfig(), {}
    task = TaskConfig(**configs[0][1]["task"])
    observation = ObservationConfig(**configs[0][1]["observation"])
    if lap_limit is not None and TaskConfig(lap_limit) != task:
        raise ValueError(f"--lap-limit differs from saved task: {task}")
    for name, config in configs:
        if TaskConfig(**config["task"]) != task:
            raise ValueError(f"{name} task differs from comparison: {config['task']} vs {task}")
        if ObservationConfig(**config["observation"]) != observation:
            raise ValueError(f"{name} observation differs from comparison: {config['observation']} vs {observation}")
    return task, observation, dict(configs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--controllers", nargs="+", choices=["mpcc", "pure-pursuit"], default=["mpcc", "pure-pursuit"])
    p.add_argument("--ppo-run", type=Path)
    p.add_argument("--td3-run", type=Path)
    p.add_argument("--ppo-checkpoint", default="final", help="final, latest, step_..., interrupted_...")
    p.add_argument("--td3-checkpoint", default="final", help="final, latest, step_..., interrupted_...")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lap-limit", type=float, default=None)
    args = p.parse_args()
    runs = [("ppo", args.ppo_run), ("td3", args.td3_run)]
    task, observation, configs = comparison_config(runs, args.lap_limit)
    factories = {}
    if "mpcc" in args.controllers:
        from agents.mpcc.agent import CasadiMPCCAgent, MPCCConfig
        factories["mpcc"] = lambda: CasadiMPCCAgent(cfg=MPCCConfig())
    if "pure-pursuit" in args.controllers:
        from agents.pure_pursuit.agent import PurePursuitAgent, PurePursuitConfig
        factories["pure-pursuit"] = lambda: PurePursuitAgent(PurePursuitConfig(
            lookahead_m=.433, steer_gain=1.19, target_speed=1.85, speed_kp=.86))
    checkpoints = {}
    for name, run in runs:
        if run is None:
            continue
        config = configs[name]
        if config["algorithm"] != "SB3 " + name.upper():
            raise ValueError("Checkpoint algorithm mismatch")
        if config["hyperparams"]["gamma"] != 1.0:
            raise ValueError("Comparison requires undiscounted training objective")
        if name == "ppo":
            from stable_baselines3 import PPO
            from agents.ppo.agent import PPOAgent
            cls, agent_cls = PPO, PPOAgent
        else:
            from stable_baselines3 import TD3
            from agents.td3.agent import TD3Agent
            cls, agent_cls = TD3, TD3Agent
        model, checkpoints[name] = load_snapshot(run, getattr(args, name + "_checkpoint"), name, cls)
        factories[name] = lambda m=model, a=agent_cls: a(m, observation)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, factory in factories.items():
        env = make_env(task)
        try:
            agent = factory()
            previous = 0.0
            with (output / (name + ".jsonl")).open("w") as stream:
                def record(item):
                    nonlocal previous
                    current = score(item["outcome"], task)
                    item.update(task_score=current, reward=current-previous,
                                cumulative_reward=current, pseudo_cost=-current)
                    previous = current
                    stream.write(json.dumps(item, allow_nan=False) + "\n")
                result = evaluate(env, agent, seed=args.seed, config=task,
                                  observation=observation, on_transition=record)
            reward = score(result, task)
            row = dict(controller=name, status=result["status"],
                       lap_time_s=result["best_lap_time"], reward=reward,
                       pseudo_cost=-reward, min_margin_m=result["min_margin_m"],
                       valid_progress=result["valid_progress"], steps=result["steps"])
            rows.append(row)
            write_json(output / (name + "-metrics.json"), {
                **result, **row, "task": asdict(task), "observation": asdict(observation),
                **checkpoints.get(name, {"checkpoint_sha256": None}), "environment": metadata(env)})
            print(json.dumps(row), flush=True)
        finally:
            env.close()
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
