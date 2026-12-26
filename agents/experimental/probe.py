"""Small fixed-policy collection demo, not a learned exploration method."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
import torch

from agents.common.outcome import TaskConfig
from agents.common.observation import ObservationConfig
from envs.race_env import RacingEnvBase
from .collector import FixedPolicyCollector
from .history import Intervention
from .policy import FeedbackPolicy


def git_value(*args):
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[2]), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lap-limit", type=float)
    parser.add_argument("--ppo-run", help="Optional saved self-learned PPO run, diagnostic only")
    parser.add_argument("--anchor-step", type=int)
    parser.add_argument("--duration", type=float, default=0.4)
    parser.add_argument("--amplitude", type=float, default=0.15)
    args = parser.parse_args()
    if (not np.isfinite(args.duration) or args.duration <= 0 or
            not np.isfinite(args.amplitude) or not 0 < args.amplitude <= 1):
        raise ValueError("Use positive duration and amplitude in (0, 1]")
    torch.set_num_threads(1)
    source = {"type": "random_initialization", "policy_seed": args.policy_seed}
    if args.ppo_run:
        from stable_baselines3 import PPO
        from hashlib import sha256
        run = Path(args.ppo_run)
        config = json.loads((run / "config.json").read_text())
        summary = json.loads((run / "summary.json").read_text())
        checkpoint = run / "model.zip"
        digest = sha256(checkpoint.read_bytes()).hexdigest()
        if config["algorithm"] != "SB3 PPO" or digest != summary["checkpoint_sha256"]:
            raise ValueError("Invalid or mismatched PPO run")
        task = TaskConfig(**config["task"])
        if args.lap_limit is not None and args.lap_limit != task.lap_time_limit_s:
            raise ValueError("Use the source PPO's task time limit")
        observation = ObservationConfig(**config["observation"])
        policy = FeedbackPolicy.from_ppo(PPO.load(str(checkpoint), device="cpu"), observation)
        source = {"type": "ppo_checkpoint_diagnostic", "checkpoint_sha256": digest,
                  "training_steps": summary["training_steps"], "training_seed": config["seed"]}
    else:
        task = TaskConfig(args.lap_limit if args.lap_limit is not None else 30.0)
        policy = FeedbackPolicy(seed=args.policy_seed)
    env = RacingEnvBase(enable_record=False, dt=0.05,
                        max_episode_time=task.lap_time_limit_s + 0.05)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    try:
        collector = FixedPolicyCollector(env, policy, task=task)
        reference = collector.collect_reference(args.seed)
        anchor = reference.steps // 4 if args.anchor_step is None else args.anchor_step
        if not 0 <= anchor < reference.steps:
            raise ValueError("Anchor must be inside the observed reference prefix")
        requested = max(1, round(args.duration / env.dt))
        results = []
        collector.history.save(output / "history.json")
        for name, direction in (("throttle+", (1, 0)), ("throttle-", (-1, 0)),
                                ("steer+", (0, 1)), ("steer-", (0, -1))):
            # Simple signed axis probes for a collection smoke test. The
            # algorithmic multiscale exploration prior is not implemented here.
            residuals = np.tile(np.asarray(direction) * args.amplitude, (requested, 1))
            trial = collector.collect_trial(reference.rollout_id, Intervention(anchor, residuals, name))
            entry = {
                "trial_id": trial.rollout_id, "label": name,
                "prefix_matched": trial.prefix_matched,
                "status": trial.outcome["status"], "steps": trial.steps,
                "score": trial.task_score, "actual_residual_energy": trial.actual_residual_energy,
                "requested_steps": requested, "support_steps": trial.support_steps,
                "actual_intervention_steps": trial.actual_intervention_steps,
            }
            if trial.prefix_matched:
                response = collector.history.response(trial.rollout_id)
                mask = response.matched_mask
                entry.update(delta_score=response.delta_score,
                             delta_min_margin_m=response.delta_min_margin_m,
                             delta_lap_time_s=response.delta_lap_time_s,
                             matched_state_samples=int(mask.sum()),
                             last_matched_time_s=float(response.time_s[mask][-1]),
                             max_matched_displacement_m=float(np.max(
                                 np.linalg.norm(response.delta_states[mask, :2], axis=1))))
            results.append(entry)
            collector.history.save(output / "history.json")
        torch.save(policy.state_dict(), output / "policy.pt")
        summary = {
            "purpose": "fixed policy collection smoke test (not a performance comparison)",
            "policy_source": source, "reset_seed": args.seed,
            "policy_id": collector.policy_id, "track_id": collector.track_id,
            "environment_spec": collector.environment_spec, "dt": collector.dt,
            "observation": asdict(policy.observation_config), "task": asdict(task),
            "python": sys.version, "git_commit": git_value("rev-parse", "HEAD"),
            "git_branch": git_value("rev-parse", "--abbrev-ref", "HEAD"),
            "versions": {p: version(p) for p in ("numpy", "scipy", "gymnasium", "torch")},
            "reference_id": reference.rollout_id, "reference_steps": reference.steps,
            "reference_outcome": reference.outcome, "reference_score": reference.task_score,
            "anchor_step": anchor, "requested_duration_s": args.duration,
            "amplitude": args.amplitude, "trials": results,
            "total_physical_steps": collector.history.total_steps,
            "total_physical_time_s": collector.history.physical_time_s,
        }
        text = json.dumps(summary, indent=2, allow_nan=False)
        (output / "summary.json").write_text(text + "\n")
        print(text)
    finally:
        env.close()


if __name__ == "__main__":
    main()
