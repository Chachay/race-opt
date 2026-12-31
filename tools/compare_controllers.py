"""Compare frozen controllers using the exact one-lap RL score."""
import argparse
import csv
import json
from pathlib import Path
from dataclasses import asdict

from agents.common.evaluation import evaluate
from agents.common.outcome import RaceOutcome, TaskConfig
from agents.common.reward import race_score
from agents.common.observation import ObservationConfig
from agents.common.run import make_env, metadata, sha256, write_json


def score(metrics, task):
    outcome = RaceOutcome(1, lap_times=metrics["lap_times"],
                          status=metrics["status"],
                          valid_progress=metrics["valid_progress"])
    return race_score(outcome, task)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--controllers", nargs="+", choices=["mpcc", "pure-pursuit"], default=["mpcc", "pure-pursuit"])
    p.add_argument("--ppo-run", type=Path)
    p.add_argument("--td3-run", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lap-limit", type=float, default=30.0)
    args = p.parse_args()
    task = TaskConfig(args.lap_limit)
    observation = ObservationConfig()
    factories = {}
    if "mpcc" in args.controllers:
        from agents.mpcc.agent import CasadiMPCCAgent, MPCCConfig
        factories["mpcc"] = lambda: CasadiMPCCAgent(cfg=MPCCConfig())
    if "pure-pursuit" in args.controllers:
        from agents.pure_pursuit.agent import PurePursuitAgent, PurePursuitConfig
        factories["pure-pursuit"] = lambda: PurePursuitAgent(PurePursuitConfig(
            lookahead_m=.433, steer_gain=1.19, target_speed=1.85, speed_kp=.86))
    checkpoints = {}
    for name, run in [("ppo", args.ppo_run), ("td3", args.td3_run)]:
        if run is None:
            continue
        config = json.loads((run / "config.json").read_text())
        summary = json.loads((run / "summary.json").read_text())
        checkpoint = run / "model.zip"
        if sha256(checkpoint) != summary["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        if config["task"] != asdict(task) or config["observation"] != asdict(observation):
            raise ValueError("Checkpoint task or observation differs from comparison")
        if config["algorithm"] != "SB3 " + name.upper():
            raise ValueError("Checkpoint algorithm mismatch")
        if config["hyperparams"]["gamma"] != 1.0:
            raise ValueError("Comparison requires undiscounted training objective")
        if name == "ppo":
            from stable_baselines3 import PPO
            from agents.ppo.agent import PPOAgent
            factories[name] = lambda c=checkpoint: PPOAgent(PPO.load(str(c), device="cpu"), observation)
        else:
            from stable_baselines3 import TD3
            from agents.td3.agent import TD3Agent
            factories[name] = lambda c=checkpoint: TD3Agent(TD3.load(str(c), device="cpu"), observation)
        checkpoints[name] = summary["checkpoint_sha256"]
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
                "checkpoint_sha256": checkpoints.get(name), "environment": metadata(env)})
            print(json.dumps(row), flush=True)
        finally:
            env.close()
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
