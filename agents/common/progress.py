"""Live racing metrics, independent of the RL algorithm and reward scale."""

from collections import Counter, deque
import json


def lap_text(value):
    return "--" if value is None else f"{value:.3f}s"


class TrainingProgress:
    """Observe the transitions already collected for training, without extra steps."""

    def __init__(self, total_steps, every=1000, emit=print):
        if every < 0:
            raise ValueError("progress interval must be nonnegative")
        self.total_steps, self.every, self.emit = total_steps, every, emit
        self.counts = Counter()
        self.recent = deque(maxlen=100)
        self.best_lap = self.last_lap = None
        self.best_progress = 0.0
        self.latest = None
        self.last_printed = 0

    def observe(self, item):
        self.latest = item
        outcome = item["info"]["race_outcome"]
        status = outcome["status"]
        self.best_progress = max(self.best_progress, outcome["valid_progress"])
        event = None
        if status != "running":
            self.counts[status] += 1
            self.recent.append(status == "complete")
            if status == "complete":
                self.last_lap = outcome["best_lap_time"]
                if self.last_lap is not None and (
                    self.best_lap is None or self.last_lap < self.best_lap
                ):
                    event = "FIRST LAP" if self.best_lap is None else "NEW BEST"
                    self.best_lap = self.last_lap
        if self.every and (event or item["step"] % self.every == 0):
            self._print(event)

    def _print(self, event=None):
        item = self.latest
        outcome = item["info"]["race_outcome"]
        completed = self.counts["complete"]
        terminal = sum(self.counts.values())
        rate = f"{sum(self.recent) / len(self.recent):.0%}" if self.recent else "--"
        suffix = f" | {event}" if event else ""
        self.emit(
            f"[train] {item['step']:,}/{self.total_steps:,} steps"
            f" | ep={item['episode']} | finish={completed}/{terminal}"
            f" | DNF={self.counts['failure']} timeout={self.counts['timeout']}"
            f" | recent finish={rate} (n={len(self.recent)})"
            f" | progress={outcome['valid_progress']:.1%}"
            f" ({outcome['elapsed_s']:.2f}s, {outcome['status']})"
            f" | max progress={self.best_progress:.1%}"
            f" | last lap={lap_text(self.last_lap)} best lap={lap_text(self.best_lap)}"
            f"{suffix}",
            flush=True,
        )
        self.last_printed = item["step"]

    def finish(self):
        if self.every and self.latest and self.latest["step"] != self.last_printed:
            self._print()

    def summary(self):
        return {
            "training_terminal_episode_counts": dict(self.counts),
            "training_best_valid_lap_time": self.best_lap,
            "training_last_valid_lap_time": self.last_lap,
            "training_max_valid_progress": self.best_progress,
        }


def make_evaluation_callback(*, every, laps, seed, run, observation, task,
                             agent_class, env_factory):
    """Optional frozen-policy evaluations at completed training rollout boundaries.

    Evaluate at the first boundary at or after the requested interval, and at
    training end. Evaluation has its own environment and physical-step budget.
    """
    if every < 0 or laps < 1:
        raise ValueError("evaluation interval must be nonnegative and laps positive")
    if not every:
        return None

    from stable_baselines3.common.callbacks import BaseCallback
    from agents.common.evaluation import evaluate

    class RaceEvaluationCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_step = every
            self.last_step = None
            self.evaluation_steps = 0
            self.best_lap = None

        def assess(self):
            step = int(self.num_timesteps)
            if self.last_step == step:
                return
            raw = env_factory(task, laps)
            try:
                result = evaluate(raw, agent_class(self.model, observation),
                                  laps=laps, seed=seed, config=task,
                                  observation=observation)
            finally:
                raw.close()
            self.evaluation_steps += result["steps"]
            lap = result["best_lap_time"]
            if lap is not None and (self.best_lap is None or lap < self.best_lap):
                self.best_lap = lap
            record = {
                **result, "training_step": step,
                "cumulative_evaluation_steps": self.evaluation_steps,
                "best_lap_across_evaluations": self.best_lap,
            }
            with (run / "eval.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print(
                f"[eval]  {step:,} training steps | {result['status']}"
                f" | laps={result['completed_laps']}/{laps}"
                f" | progress={result['valid_progress'] / laps:.1%}"
                f" | lap={lap_text(lap)} eval best={lap_text(self.best_lap)}"
                f" | evaluation steps={self.evaluation_steps:,}",
                flush=True,
            )
            self.last_step = step

        def _on_rollout_start(self):
            if self.num_timesteps >= self.next_step:
                self.assess()
                self.next_step = (self.num_timesteps // every + 1) * every

        def _on_step(self):
            return True

        def _on_training_end(self):
            self.assess()

    return RaceEvaluationCallback()
