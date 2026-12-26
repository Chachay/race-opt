"""Summarize completed PPO runs without taking additional environment steps."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


def summarize(run, deploy):
    from stable_baselines3 import PPO
    from .train import sha256

    run, deploy = Path(run), Path(deploy)
    config = json.loads((run / "config.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    metrics = json.loads((deploy / "metrics.json").read_text())
    checkpoint = run / "model.zip"
    digest = sha256(checkpoint)
    if digest != summary["checkpoint_sha256"] or digest != metrics["checkpoint_sha256"]:
        raise ValueError("Checkpoint, training summary and deploy do not match")
    completed = Counter()
    best_lap, max_valid_progress = None, 0.0
    steps = 0
    with (run / "train.jsonl").open() as stream:
        for line in stream:
            transition = json.loads(line)
            steps += 1
            outcome = transition["info"]["race_outcome"]
            if outcome["status"] != "running":
                completed[outcome["status"]] += 1
                max_valid_progress = max(max_valid_progress, outcome["valid_progress"])
                lap = outcome["best_lap_time"]
                if lap is not None:
                    best_lap = lap if best_lap is None else min(best_lap, lap)
    if steps != summary["training_steps"]:
        raise ValueError("Training step log does not match declared count")
    model = PPO.load(str(checkpoint), device="cpu")
    sigma = model.policy.log_std.detach().exp().cpu().tolist()
    exact_path = run / "policy_std.jsonl"
    stdout_path = run / "sb3.stdout.log"
    if exact_path.is_file():
        trajectory = {"kind": "exact_per_action",
                      "values": [json.loads(line) for line in exact_path.read_text().splitlines()]}
    elif stdout_path.is_file():
        # SB3's console statistic is rounded, aggregated and emitted with a
        # rollout logger clock; it is not the exact post-update per-axis scale.
        values, t = [], None
        for line in stdout_path.read_text().splitlines():
            match = re.search(r"\|\s*total_timesteps\s*\|\s*(\d+)\s*\|", line)
            if match:
                t = int(match[1])
            match = re.search(r"\|\s*std\s*\|\s*([0-9.eE+-]+)\s*\|", line)
            if match and t is not None:
                values.append({"logger_total_timesteps": t, "rounded_mean_std": float(match[1])})
        trajectory = {"kind": "rounded_sb3_console_mean", "values": values}
    else:
        trajectory = {"kind": "not_recorded", "values": []}
    return {
        "config": config,
        "checkpoint_sha256": digest,
        "training_steps": steps,
        "training_terminal_episode_counts": dict(completed),
        "training_best_valid_lap_time": best_lap,
        "training_max_terminal_valid_progress": max_valid_progress,
        "final_sigma": dict(zip(config["environment"]["action"], sigma)),
        "sigma_trajectory": trajectory,
        "deploy": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True,
                        metavar=("TRAIN_DIR", "DEPLOY_DIR"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-commit", help="Source snapshot identifier if run was not in a Git checkout")
    args = parser.parse_args()
    results = [summarize(train, deploy) for train, deploy in args.pair]
    report = {"source_snapshot": args.source_commit, "runs": results}
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
