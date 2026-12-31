"""Regression tests for exact aggregate budgets and live racing metrics."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAS_SB3 = bool(importlib.util.find_spec("stable_baselines3")
               and importlib.util.find_spec("torch"))
HAS_TB = bool(importlib.util.find_spec("tensorboard"))


@unittest.skipUnless(HAS_SB3, "optional SB3 dependencies not installed")
class VectorTrainingTest(unittest.TestCase):
    def run_cli(self, algo, output, *args, check=True):
        result = subprocess.run(
            [sys.executable, "-m", f"agents.{algo}.train", "train",
             "--output", str(output), *args],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        if check:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return json.loads((output / "summary.json").read_text())
        return result

    def test_parallel_ppo_exact_budget_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "ppo"
            summary = self.run_cli(
                "ppo", run, "--steps", "32", "--n-envs", "2",
                "--n-steps", "8", "--batch-size", "4", "--lap-limit", ".2",
                "--eval-every", "16", "--progress-every", "3",
            )
            config = json.loads((run / "config.json").read_text())
            self.assertEqual(config["runtime"]["vec_env"], "subproc")
            self.assertEqual(config["rollout_size"], 16)
            self.assertEqual(summary["training_steps"], 32)
            rows = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in rows], list(range(1, 33)))
            for rank in (0, 1):
                local = [row for row in rows if row["env_id"] == rank]
                self.assertEqual([row["env_step"] for row in local], list(range(1, 17)))
            terminal = [row for row in rows if row["info"]["race_outcome"]["status"] != "running"]
            self.assertEqual(sum(summary["training_terminal_episode_counts"].values()), len(terminal))
            self.assertEqual(summary["episodes_started"], len(terminal) + 2)
            self.assertNotIn("_training_transition", rows[0]["info"])
            evals = [json.loads(line) for line in (run / "eval.jsonl").read_text().splitlines()]
            self.assertEqual([item["training_step"] for item in evals], [16, 32])
            self.assertEqual(summary["total_interaction_steps"], 32 + sum(item["steps"] for item in evals))

    @unittest.skipUnless(HAS_TB, "optional TensorBoard not installed")
    def test_tensorboard_no_transition_log(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "ppo"
            summary = self.run_cli(
                "ppo", run, "--steps", "32", "--n-envs", "2", "--vec-env", "dummy",
                "--n-steps", "8", "--batch-size", "4", "--lap-limit", ".2",
                "--eval-every", "16", "--tensorboard", "--tb-every", "8",
                "--transition-log", "none",
            )
            self.assertEqual(summary["training_steps"], 32)
            self.assertFalse((run / "train.jsonl").exists())
            events_path = next((run / "tensorboard").rglob("events.out.tfevents.*"))
            ev = EventAccumulator(str(events_path))
            ev.Reload()
            tags = ev.Tags()["scalars"]
            for tag in ("race/max_progress_pct", "race/recent_finish_pct",
                        "eval/progress_pct", "perf/steps_per_s", "train/value_loss"):
                self.assertIn(tag, tags)
            self.assertEqual([event.step for event in ev.Scalars("perf/steps_per_s")], [8, 16, 24, 32])
            self.assertEqual([event.step for event in ev.Scalars("eval/progress_pct")], [16, 32])

    def test_parallel_td3_preserves_update_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "td3"
            summary = self.run_cli(
                "td3", run, "--steps", "32", "--n-envs", "2",
                "--learning-starts", "8", "--buffer-size", "128",
                "--batch-size", "8", "--lap-limit", ".2",
                "--transition-log", "none",
            )
            self.assertEqual(summary["training_steps"], 32)
            self.assertEqual(summary["gradient_updates"], 24)
            self.assertEqual(summary["replay_buffer_transitions"], 32)

    def test_invalid_ppo_budget_rejected_before_run_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "invalid"
            result = self.run_cli("ppo", run, "--steps", "30", "--n-envs", "2",
                                  "--n-steps", "8", "--batch-size", "4", check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("exact budget", result.stderr)
            self.assertFalse(run.exists())


if __name__ == "__main__":
    unittest.main()
