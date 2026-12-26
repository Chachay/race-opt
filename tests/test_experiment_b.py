import unittest

import numpy as np

from agents.experimental import experiment_a as a
from agents.experimental.experiment_b import (
    BLOCKS, BUDGET, CANDIDATE_COUNT, candidate_command, candidate_predictions,
    select_candidate, summarize_pairs,
)


class ExperimentBTest(unittest.TestCase):
    def test_new_directions_match_requested_energy_and_budget(self):
        self.assertEqual(len(BLOCKS) * 2 * 600, BUDGET)
        original = np.asarray([a.command(i) for i in range(8)])
        for i in range(CANDIDATE_COUNT):
            command = candidate_command(i)
            self.assertAlmostEqual(np.linalg.norm(command), a.AMPLITUDE)
            self.assertGreater(np.min(np.linalg.norm(original - command, axis=1)), .01)

    def test_select_progress_only_among_margin_admissible_candidates(self):
        candidates = [{"index": i, "predicted_progress_change": float(i),
                       "predicted_min_margin_m": .1 - .01 * i,
                       "predicted_admissible": i < 3} for i in range(8)]
        self.assertEqual(select_candidate(candidates), (2, "progress_under_margin_floor"))
        for c in candidates:
            c["predicted_admissible"] = False
        self.assertEqual(select_candidate(candidates), (0, "margin_fallback"))

    def test_prediction_uses_reference_and_command_only(self):
        class Model:
            def predict(self, command):
                result = np.zeros((a.HORIZON + 1, len(a.CHANNELS)))
                result[1:, 6] = command[0] * .01
                result[1:, 7] = command[1]
                return result
        candidates = candidate_predictions(Model(), np.full(a.HORIZON + 1, .1))
        for c in candidates:
            self.assertAlmostEqual(c["predicted_progress_change"], c["requested_command"][0] * .01)
            self.assertEqual(c["predicted_admissible"], c["requested_command"][1] >= 0)

    def test_paired_terminal_score_and_censor_rejection(self):
        def pair(selected, uniform):
            return {"selected_index": 1, "uniform_index": 2, "outcomes": {
                "selected": {"task_score": selected, "status": "failure", "steps": 20,
                             "actual_residual_energy": .004},
                "uniform": {"task_score": uniform, "status": "timeout", "steps": 600,
                            "actual_residual_energy": .004}}}
        results = summarize_pairs([pair(.2, .1), pair(.02, .12), pair(.3, .3)])
        self.assertEqual((results["selected_wins"], results["uniform_wins"], results["ties"]), (1, 1, 1))
        self.assertAlmostEqual(results["mean_selected_minus_uniform_score"], 0.)
        with self.assertRaisesRegex(ValueError, "Censored"):
            summarize_pairs([pair(None, .1)])


if __name__ == "__main__":
    unittest.main()
