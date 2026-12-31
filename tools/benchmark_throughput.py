"""Run sequential PPO throughput comparisons, holding the rollout budget fixed."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--envs", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=20480)
    parser.add_argument("--rollout-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--transition-log", choices=("full", "none"), default="none")
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args()
    if (args.rollout_size < 2 or args.steps <= 0 or args.steps % args.rollout_size
            or args.batch_size < 2 or args.rollout_size % args.batch_size
            or any(n < 1 or args.rollout_size % n for n in args.envs)):
        parser.error("steps must divide into rollouts; batch size and each env count must divide rollout size")
    if len(set(args.envs)) != len(args.envs) or len(set(args.devices)) != len(args.devices):
        parser.error("environment counts and devices must be unique")
    if "cuda" in args.devices:
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; use --devices cpu")
    run = Path(args.output).resolve()
    run.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    rows = []
    for n in args.envs:
        for device in args.devices:
            name = f"ppo-{n}env-{device}"
            output = run / name
            command = [
                sys.executable, "-m", "agents.ppo.train", "train", "--output", str(output),
                "--steps", str(args.steps), "--n-envs", str(n),
                "--n-steps", str(args.rollout_size // n),
                "--batch-size", str(args.batch_size), "--device", device,
                "--threads", str(args.threads), "--seed", str(args.seed),
                "--transition-log", args.transition_log, "--eval-every", "0",
                "--progress-every", "0",
            ]
            if args.tensorboard:
                command.append("--tensorboard")
            print(f"\n=== {name} ===", flush=True)
            subprocess.run(command, cwd=root, check=True)
            summary = json.loads((output / "summary.json").read_text())
            fps = summary["training_steps_per_s"]
            rows.append(dict(run=name, n_envs=n, device=summary["device_used"],
                             rollout_size=args.rollout_size, steps=args.steps,
                             seconds=summary["training_wall_time_s"], steps_per_s=fps,
                             projected_2048000_min=2048000 / fps / 60))
            with (run / "throughput.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print("\n=== Throughput ranking (training only; no evaluation) ===")
    for row in sorted(rows, key=lambda row: -row["steps_per_s"]):
        print(f"{row['run']:22s} {row['steps_per_s']:8.1f} steps/s"
              f" | projected 2,048,000 steps: {row['projected_2048000_min']:.1f} min")


if __name__ == "__main__":
    main()
