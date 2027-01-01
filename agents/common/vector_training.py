"""Shared SB3 vector environment, transition collection, and live scalar logging."""

from functools import partial
import importlib.util
import json
import os
import time

from agents.common.run import make_env
from agents.common.training_env import OneLapTrainingEnv


def add_runtime_args(parser):
    parser.add_argument("--start-mode", choices=("fixed", "random", "random-speed", "random-offset"), default="fixed")
    parser.add_argument("--n-envs", type=int, default=1,
                        help="number of independent training environments")
    parser.add_argument("--vec-env", choices=("auto", "dummy", "subproc"), default="auto",
                        help="auto: dummy for one environment, spawn subprocesses otherwise")
    parser.add_argument("--transition-log", choices=("full", "none"), default="full",
                        help="full transition JSONL (default), or omit for speed benchmarks")
    parser.add_argument("--tensorboard", action="store_true",
                        help="enable SB3 and racing-specific TensorBoard scalars")
    parser.add_argument("--tb-every", type=int, default=1024,
                        help="racing scalar interval in aggregate environment steps")


def runtime_config(args):
    n_envs = getattr(args, "n_envs", 1)
    vec_env = getattr(args, "vec_env", "auto")
    transition_log = getattr(args, "transition_log", "full")
    tensorboard = getattr(args, "tensorboard", False)
    tb_every = getattr(args, "tb_every", 1024)
    if n_envs < 1 or tb_every < 1:
        raise ValueError("--n-envs and --tb-every must be positive")
    if vec_env == "auto":
        vec_env = "dummy" if n_envs == 1 else "subproc"
    if vec_env not in ("dummy", "subproc") or transition_log not in ("full", "none"):
        raise ValueError("Invalid vector environment or transition log mode")
    if tensorboard and importlib.util.find_spec("tensorboard") is None:
        raise ValueError("--tensorboard requires: python -m pip install tensorboard")
    if str(args.device).startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but PyTorch CUDA is not available")
    return dict(start_mode=getattr(args, "start_mode", "fixed"), n_envs=n_envs, vec_env=vec_env, transition_log=transition_log,
                tensorboard=tensorboard, tb_every=tb_every,
                worker_blas_threads=1 if vec_env == "subproc" else None)


def _worker(task, observation, monitor_path, full_log, start_mode="fixed"):
    # Construct the simulator in the worker, not in the parent process.
    from stable_baselines3.common.monitor import Monitor
    return Monitor(OneLapTrainingEnv(make_env(task), observation, task,
                                     return_transition=full_log, start_mode=start_mode),
                   filename=str(monitor_path))


def build_env(task, observation, run, algorithm, runtime):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    n = runtime["n_envs"]
    factories = [
        partial(_worker, task, observation,
                run / (algorithm if n == 1 else f"{algorithm}-{rank}"),
                runtime["transition_log"] == "full", runtime.get("start_mode", "fixed"))
        for rank in range(n)
    ]
    if runtime["vec_env"] == "dummy":
        return DummyVecEnv(factories)
    # Spawn works on Windows and does not fork an initialized CUDA context.
    # Limit BLAS oversubscription in children before they import NumPy.
    variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS")
    previous = {key: os.environ.get(key) for key in variables}
    try:
        for key in variables:
            os.environ[key] = "1"
        return SubprocVecEnv(factories, start_method="spawn")
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def write_tb_scalars(model, values, step):
    """Use SB3's writer so custom and standard metrics share one TensorBoard run."""
    from stable_baselines3.common.logger import TensorBoardOutputFormat
    for output in model.logger.output_formats:
        if isinstance(output, TensorBoardOutputFormat):
            for name, value in values.items():
                output.writer.add_scalar(name, value, step)
            output.writer.flush()


def make_telemetry_callback(progress, log, runtime, step_offset=0):
    from stable_baselines3.common.callbacks import BaseCallback

    class TelemetryCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.steps = 0
            self.episodes = [1] * runtime["n_envs"]
            self.next_tb = runtime["tb_every"]

        def _on_training_start(self):
            self.started = time.perf_counter()

        def report(self):
            elapsed = time.perf_counter() - self.started
            write_tb_scalars(self.model, {
                **progress.scalars(),
                "race/episodes_started": sum(self.episodes),
                "perf/steps_per_s": self.steps / max(elapsed, 1e-9),
                "perf/wall_time_s": elapsed,
            }, self.steps + step_offset)

        def _on_step(self):
            infos = self.locals["infos"]
            for rank, info in enumerate(infos):
                self.steps += 1
                transition = info.pop("_training_transition", None)
                episode = self.episodes[rank]
                if log is not None:
                    if transition is None:
                        raise RuntimeError("Missing physical transition from environment")
                    if len(infos) > 1:
                        transition["env_step"] = transition["step"]
                        transition["env_id"] = rank
                    transition["step"] = self.steps
                    log.write(json.dumps(transition, allow_nan=False) + "\n")
                item = {"step": self.steps, "episode": episode, "info": info}
                if len(infos) > 1:
                    item.update(env_id=rank, episodes_started=sum(self.episodes))
                progress.observe(item)
                if info["race_outcome"]["status"] != "running":
                    self.episodes[rank] += 1  # vec env has already reset
            if self.steps + step_offset != self.num_timesteps:
                raise RuntimeError("Training telemetry and SB3 interaction counts differ")
            if runtime["tensorboard"] and self.steps >= self.next_tb and self.steps < progress.total_steps:
                self.report()
                self.next_tb = (self.steps // runtime["tb_every"] + 1) * runtime["tb_every"]
            return True

        def _on_training_end(self):
            progress.finish()

    return TelemetryCallback()


def verify_budget(env, model, telemetry, requested_steps, step_offset=0):
    steps = sum(env.get_attr("total_steps"))
    episodes = sum(env.get_attr("episodes"))
    if not steps == model.num_timesteps - step_offset == telemetry.steps == requested_steps:
        raise RuntimeError("Physical interaction count does not match the declared budget")
    if episodes != sum(telemetry.episodes):
        raise RuntimeError("Physical episode counts and telemetry differ")
    return steps, episodes
