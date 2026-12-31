import unittest

from agents.common.progress import TrainingProgress


def transition(step, episode, status, progress, time, lap=None):
    return {"step": step, "episode": episode, "info": {"race_outcome": {
        "status": status, "valid_progress": progress,
        "elapsed_s": time, "best_lap_time": lap,
    }}}


class TrainingProgressTest(unittest.TestCase):
    def test_reports_first_lap_and_improvement(self):
        lines = []
        monitor = TrainingProgress(10, every=4,
                                   emit=lambda msg, **kw: lines.append(msg))
        monitor.observe(transition(1, 1, "running", .5, 5))
        monitor.observe(transition(2, 1, "failure", .8, 8))
        self.assertEqual(lines, [])
        monitor.observe(transition(3, 2, "complete", 1, 12, 11.5))
        self.assertIn("FIRST LAP", lines[-1])
        self.assertIn("best lap=11.500s", lines[-1])
        monitor.observe(transition(4, 3, "timeout", .7, 30))
        self.assertIn("finish=1/3", lines[-1])
        self.assertIn("DNF=1 timeout=1", lines[-1])
        monitor.observe(transition(5, 4, "complete", 1, 13, 12.5))
        self.assertEqual(len(lines), 2)
        monitor.observe(transition(6, 5, "complete", 1, 11, 10.8))
        self.assertIn("NEW BEST", lines[-1])
        self.assertIn("best lap=10.800s", lines[-1])
        monitor.observe(transition(7, 6, "running", .1, 1))
        monitor.finish()
        self.assertIn("progress=10.0%", lines[-1])
        self.assertEqual(monitor.summary()["training_best_valid_lap_time"], 10.8)
        self.assertEqual(monitor.summary()["training_first_valid_lap_step"], 3)
        self.assertEqual(monitor.scalars()["race/recent_finish_pct"], 60.0)
        self.assertAlmostEqual(monitor.scalars()["race/recent_mean_lap_s"], (11.5 + 12.5 + 10.8) / 3)

    def test_quiet_mode_still_records_metrics(self):
        lines = []
        monitor = TrainingProgress(1, every=0,
                                   emit=lambda msg, **kw: lines.append(msg))
        monitor.observe(transition(1, 1, "complete", 1, 12, 11.5))
        monitor.finish()
        self.assertEqual(lines, [])
        self.assertEqual(monitor.summary()["training_best_valid_lap_time"], 11.5)


if __name__ == "__main__":
    unittest.main()
