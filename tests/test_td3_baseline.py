"""Tests of the TD3 baseline contract, not task performance."""

import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from agents.td3.agent import TD3Agent
from envs.race_env import RacingEnvBase


class TD3BaselineTest(unittest.TestCase):
    def test_agent_requests_deterministic_actions(self):
        env = RacingEnvBase(enable_record=False)
        self.addCleanup(env.close)
        obs, info = env.reset(seed=0)
        model = Mock()
        model.predict.return_value = (np.array([.2, -.1]), None)
        agent = TD3Agent(model)
        agent.reset(env)
        np.testing.assert_array_equal(agent.act(env, obs, info), [.2, -.1])
        self.assertTrue(model.predict.call_args.kwargs["deterministic"])

    @unittest.skipUnless(importlib.util.find_spec("stable_baselines3")
                         and importlib.util.find_spec("torch"),
                         "optional SB3 dependencies not installed")
    def test_train_checkpoint_deploy(self):
        from agents.td3.train import train, deploy

        def read_json(path):
            return json.loads(path.read_text())

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "train"
            args = argparse.Namespace(
                output=run, steps=32, learning_starts=8, buffer_size=128,
                batch_size=8, action_noise=.1, seed=0, lap_limit=.2, gamma=1.,
                learning_rate=3e-4, device="cpu", threads=1,
                progress_every=8, eval_every=16, eval_laps=1,
            )
            train(args)
            config = read_json(run / "config.json")
            summary = read_json(run / "summary.json")
            self.assertEqual(summary["training_steps"], 32)
            self.assertEqual(summary["gradient_updates"], 24)
            self.assertEqual(summary["replay_buffer_size"], 32)
            evaluations = [json.loads(line) for line in (run / "eval.jsonl").read_text().splitlines()]
            self.assertEqual([ev["training_step"] for ev in evaluations], [16, 32])
            self.assertEqual(summary["evaluation_steps"], sum(ev["steps"] for ev in evaluations))
            self.assertEqual(summary["total_interaction_steps"], 32 + summary["evaluation_steps"])
            self.assertEqual(config["exploration"]["warmup_steps"], 8)
            self.assertEqual(config["hyperparams"]["target_policy_noise"], .2)
            self.assertEqual(len((run / "train.jsonl").read_text().splitlines()), 32)
            results, transitions = [], []
            for i in range(2):
                output = Path(tmp) / f"deploy{i}"
                deploy(argparse.Namespace(run=run, output=output, laps=3,
                                          seed=0, device="cpu"))
                results.append(read_json(output / "metrics.json"))
                transitions.append((output / "deploy.jsonl").read_text())
            self.assertEqual(transitions[0], transitions[1])
            for result in results:
                self.assertEqual(result["requested_laps"], 3)
                self.assertEqual(result["checkpoint_sha256"], summary["checkpoint_sha256"])
                self.assertEqual(result["training_steps"], 32)
                self.assertIn(result["status"], ("failure", "timeout", "complete"))
                self.assertEqual(result["total_interaction_steps_including_this_deploy"],
                                 32 + summary["evaluation_steps"] + result["steps"])


if __name__ == "__main__":
    unittest.main()
