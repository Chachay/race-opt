"""Shared checkpointing at completed SB3 update boundaries."""
import json
import signal
import shutil
from pathlib import Path
from contextlib import contextmanager


def add_checkpoint_args(parser):
    parser.add_argument("--checkpoint-every", type=int, default=50000)
    parser.add_argument("--keep-checkpoints", type=int, default=3)


def save_checkpoint(model, run, label, keep=3):
    root = Path(run) / "checkpoints"
    root.mkdir(exist_ok=True)
    dest = root / label
    if dest.exists():
        return dest
    tmp = root / (label + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    model.save(str(tmp / "model.zip"))
    if hasattr(model, "save_replay_buffer"):
        model.save_replay_buffer(str(tmp / "replay_buffer.pkl"))
    (tmp / "state.json").write_text(json.dumps({
        "training_steps": model.num_timesteps,
        "gradient_updates": model._n_updates,
        "algorithm": type(model).__name__,
        "environment_state_restored": False,
    }, indent=2))
    tmp.rename(dest)
    if label.startswith("step_"):
        old = sorted((p for p in root.glob("step_*") if p.is_dir()
                      and p.name[5:].isdigit()), key=lambda p: int(p.name[5:]))
        for p in old[:-keep]:
            shutil.rmtree(p)
    print(f"[checkpoint] {dest}", flush=True)
    return dest


@contextmanager
def checkpoint_control(run, args):
    """Defer Ctrl+C until a completed update boundary."""
    from stable_baselines3.common.callbacks import BaseCallback
    every = getattr(args, "checkpoint_every", 50000)
    keep = getattr(args, "keep_checkpoints", 3)
    if every < 0 or keep < 1:
        raise ValueError("checkpoint interval must be nonnegative and retention positive")
    stopped = False
    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
    class Callback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_step = every
        def _on_rollout_start(self):
            step = self.model.num_timesteps
            if stopped:
                save_checkpoint(self.model, run, f"interrupted_{step:012d}", keep)
                raise KeyboardInterrupt
            if every and step >= self.next_step:
                save_checkpoint(self.model, run, f"step_{step:012d}", keep)
                self.next_step = (step // every + 1) * every
        def _on_step(self):
            return True
    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        yield Callback()
    finally:
        signal.signal(signal.SIGINT, previous)
