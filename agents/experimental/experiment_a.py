"""Bounded, fixed-policy experiment A: predict two held-out input directions.

No additional PPO learning, no learned sampling, no full task-score inference
from censored windows. Use only the predeclared intervention grid below.
"""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .history import Intervention
from .response_model import fit_local_response


DT = 0.05
ANCHORS = (4, 8, 12)
DURATIONS = (2, 4, 8)
HORIZON = 10
REFERENCE_MAX = 23
BUDGET = 1607
AMPLITUDE = 0.15
RIDGE = 0.01
HELD_OUT = (1, 5)  # +/+ and -/- diagonals, excluded from every fit
TRAIN = tuple(i for i in range(8) if i not in HELD_OUT)
CHANNELS = ("dx_m", "dy_m", "dyaw_rad", "dvx_m_s", "dvy_m_s",
            "dyaw_rate_rad_s", "dprogress", "dmargin_m")


def command(direction):
    angle = np.pi * direction / 4
    return AMPLITUDE * np.array([np.cos(angle), np.sin(angle)])


def jsonable(value):
    """Missing predictions/targets become JSON null, never artificial zero."""
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, value):
    path.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False) + "\n")


def git_value(*args):
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[2]), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def response_data(history, reference, trial):
    response = history.response(trial.rollout_id, horizon_steps=HORIZON)
    anchor = trial.intervention.start_step
    ref_margin = np.asarray([s.margin_m for s in reference.samples[anchor:anchor + HORIZON + 1]])
    trial_margin = np.full(HORIZON + 1, np.nan)
    observed = [s.margin_m for s in trial.samples[anchor:anchor + HORIZON + 1]]
    trial_margin[:len(observed)] = observed
    targets = np.column_stack((response.delta_states, trial_margin - ref_margin))
    targets[~response.matched_mask] = np.nan
    return targets, ref_margin


def rms(error):
    return float(np.sqrt(np.mean(np.square(error)))) if len(error) else None


def metrics(records, key):
    """Compare against no intervention (zero response) on identical masks."""
    actual, predicted = [], []
    endpoint_actual, endpoint_predicted = [], []
    win_actual, win_predicted = [], []
    observed, possible = 0, len(records) * HORIZON
    for row in records:
        y, p = row["targets"], row[key]
        # The anchor sample is identically zero by construction: exclude it.
        observed_mask = np.isfinite(y[1:]).all(axis=1)
        observed += int(observed_mask.sum())
        common = observed_mask & np.isfinite(p[1:]).all(axis=1)
        actual.extend(y[1:][common])
        predicted.extend(p[1:][common])
        if common.all():
            # Only full measured/predicted windows have fixed-window outcomes.
            margin_ref = row["reference_margin"]
            da = float(np.min(margin_ref + y[:, 7]) - np.min(margin_ref))
            dp = float(np.min(margin_ref + p[:, 7]) - np.min(margin_ref))
            endpoint_actual.append((y[-1, 6], da))
            endpoint_predicted.append((p[-1, 6], dp))
            # An illustrative local sign test, not a lap-performance target.
            win_actual.append(y[-1, 6] > 1e-5 and da > 1e-5)
            win_predicted.append(p[-1, 6] > 1e-5 and dp > 1e-5)
    a = np.asarray(actual).reshape(-1, len(CHANNELS))
    p = np.asarray(predicted).reshape(-1, len(CHANNELS))
    e = p - a
    ea = np.asarray(endpoint_actual).reshape(-1, 2)
    ep = np.asarray(endpoint_predicted).reshape(-1, 2)

    def errors(e):
        return {
            "position_rmse_m": rms(np.linalg.norm(e[:, :2], axis=1)),
            "yaw_rmse_rad": rms(e[:, 2]),
            "progress_rmse": rms(e[:, 6]),
            "margin_rmse_m": rms(e[:, 7]),
        }

    model, zero = errors(e), errors(a)
    reductions = {k: (1 - model[k] / zero[k] if zero[k] is not None and zero[k] > 0 else None)
                  for k in model}
    return {"possible_post_anchor_samples": possible, "observed_samples": observed,
            "scored_samples": len(a), "coverage": len(a) / possible if possible else 0,
            "model": model, "zero_response": zero, "relative_error_reduction": reductions,
            "full_windows_scored": len(ea),
            "endpoint": {
                "progress_rmse": rms((ep - ea)[:, 0]),
                "zero_progress_rmse": rms(ea[:, 0]),
                "minimum_margin_rmse_m": rms((ep - ea)[:, 1]),
                "zero_minimum_margin_rmse_m": rms(ea[:, 1]),
                "both_locally_positive_actual": int(sum(win_actual)),
                "both_locally_positive_predicted": int(sum(win_predicted)),
                "both_locally_positive_correct": int(sum(a and p for a, p in zip(win_actual, win_predicted))),
            }}


def main():
    import torch
    from stable_baselines3 import PPO
    from agents.common.observation import ObservationConfig
    from agents.common.outcome import TaskConfig
    from envs.race_env import RacingEnvBase
    from .collector import FixedPolicyCollector
    from .policy import FeedbackPolicy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    run, output = Path(args.ppo_run), Path(args.output)
    config = json.loads((run / "config.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    checkpoint = run / "model.zip"
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    if (config["algorithm"] != "SB3 PPO" or digest != summary["checkpoint_sha256"]
            or config["seed"] != 0 or summary["training_steps"] != 20480
            or config["dt"] != DT):
        raise ValueError("This registered experiment requires the seed-0 20,480-step PPO run")
    task = TaskConfig(**config["task"])
    observation = ObservationConfig(**config["observation"])
    policy = FeedbackPolicy.from_ppo(PPO.load(str(checkpoint), device="cpu"), observation)
    env = RacingEnvBase(enable_record=False, dt=DT, max_episode_time=task.lap_time_limit_s + DT)
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "name": "bounded experiment A v1", "checkpoint_sha256": digest,
        "source_training_steps": summary["training_steps"], "policy_id": policy.fingerprint(),
        "seed": 0, "dt": DT, "anchors_steps": ANCHORS, "duration_steps": DURATIONS,
        "horizon_steps": HORIZON, "reference_step_limit": REFERENCE_MAX,
        "budget_steps": BUDGET,
        "design_max_steps": REFERENCE_MAX + sum((a + HORIZON) * len(DURATIONS) * 8 for a in ANCHORS),
        "amplitude_l2": AMPLITUDE, "train_directions": TRAIN, "held_out_directions": HELD_OUT,
        "direction_angle_rule": "index * pi/4; 0=positive throttle, 2=positive steer",
        "primary": "linear ridge by anchor/duration/time, lambda=0.01; compare zero response on same rows",
        "secondary": "quadratic ridge, no model selection on test set",
        "targets": CHANNELS,
        "provisional_signal_gate": {"minimum_coverage": 0.8, "minimum_error_reduction_position_and_margin": 0.25},
        "observation": config["observation"], "task": config["task"],
        "git_commit": git_value("rev-parse", "HEAD"), "git_branch": git_value("rev-parse", "--abbrev-ref", "HEAD"),
        "versions": {k: version(k) for k in ("numpy", "scipy", "gymnasium", "torch", "stable-baselines3")},
    }
    if plan["design_max_steps"] > BUDGET:
        raise RuntimeError("Registered design exceeds the budget")
    write_json(output / "plan.json", plan)  # split, hyperparameters, and gate frozen before simulation
    collector = FixedPolicyCollector(env, policy, task=task)
    history = collector.history

    def require_budget(max_steps):
        if history.total_steps + max_steps > BUDGET:
            raise RuntimeError("Physical interaction budget reached; stop without further simulation")

    def trial(anchor, duration, direction, split):
        require_budget(anchor + HORIZON)
        v = command(direction)
        intervention = Intervention(anchor, np.tile(v, (duration, 1)),
                                    f"{split}:a{anchor}:L{duration}:d{direction}")
        rollout = collector.collect_trial(reference.rollout_id, intervention, horizon_steps=HORIZON)
        if not rollout.prefix_matched:
            history.save(output / "history.json")
            raise RuntimeError("Observed prefix mismatch; no counterfactual fit")
        targets, ref_margin = response_data(history, reference, rollout)
        return {"rollout_id": rollout.rollout_id, "anchor_step": anchor, "duration_steps": duration,
                "direction": direction, "split": split, "command": v,
                "status": rollout.outcome["status"], "steps": rollout.steps,
                "actual_intervention_steps": rollout.actual_intervention_steps,
                "requested_energy": duration * DT * float(v @ v),
                "actual_energy": rollout.actual_residual_energy,
                "targets": targets, "reference_margin": ref_margin}

    try:
        require_budget(REFERENCE_MAX)
        reference = collector.collect_reference(seed=0, max_steps=REFERENCE_MAX)
        history.save(output / "history.json")
        if (reference.steps != REFERENCE_MAX or reference.outcome["status"] != "failure"
                or reference.steps * DT < (max(ANCHORS) + HORIZON) * DT):
            raise RuntimeError("Previously observed reference failure not reproduced; stop and review")
        records, models = [], {}
        groups = [(a, d) for a in ANCHORS for d in DURATIONS]
        for anchor, duration in groups:
            rows = [trial(anchor, duration, i, "train") for i in TRAIN]
            records.extend(rows)
            models[anchor, duration] = {
                name: fit_local_response([r["command"] for r in rows], [r["targets"] for r in rows],
                                         command_scale=AMPLITUDE, degree=degree, ridge=RIDGE)
                for name, degree in (("linear", 1), ("quadratic", 2))}
        history.save(output / "history.json")
        # Persist the fitted map before collecting any withheld trial.
        write_json(output / "models.json", [
            {"anchor_step": a, "duration_steps": d,
             **{name: {"coefficients": m.coefficients, "fitted_mask": m.fitted_mask,
                       "training_samples": m.training_samples, "ranks": m.ranks}
                for name, m in models[a, d].items()}} for a, d in groups])

        test = []
        for anchor, duration in groups:
            for direction in HELD_OUT:
                row = trial(anchor, duration, direction, "held_out")
                for name, model in models[anchor, duration].items():
                    row[name] = model.predict(row["command"])
                test.append(row)
        history.save(output / "history.json")
        write_json(output / "predictions.json", test)
        results = {name: metrics(test, name) for name in ("linear", "quadratic")}
        primary = results["linear"]
        errors = primary["relative_error_reduction"]
        signal = (primary["coverage"] >= 0.8 and (errors["position_rmse_m"] or 0) >= 0.25
                  and (errors["margin_rmse_m"] or 0) >= 0.25)
        group_results = []
        for a, d in groups:
            rows = [r for r in test if (r["anchor_step"], r["duration_steps"]) == (a, d)]
            group_results.append({"anchor_step": a, "duration_steps": d,
                                  **{name: metrics(rows, name) for name in ("linear", "quadratic")}})
        def scalar_record(row):
            return {k: v for k, v in row.items() if k not in ("targets", "reference_margin", "linear", "quadratic")}
        summary = {
            "plan": plan, "reference_outcome": reference.outcome,
            "reference_steps": reference.steps,
            "training_trial_count": len(records), "held_out_trial_count": len(test),
            "training_status_counts": dict(Counter(r["status"] for r in records)),
            "held_out_status_counts": dict(Counter(r["status"] for r in test)),
            "total_physical_steps": history.total_steps, "total_physical_time_s": history.physical_time_s,
            "wall_seconds": time.perf_counter() - start, "all_prefixes_matched": True,
            "results": results, "group_results": group_results,
            "trial_metadata": [scalar_record(r) for r in records + test],
            "provisional_local_predictability_signal": signal,
            "limitations": ["one fixed poorly performing policy and one deterministic reset/course",
                            "only unobserved input directions, not unseen anchors, durations, or policies",
                            "requested energy matched within duration; actual energy may differ from clipping",
                            "censored/failed trajectories have masked future samples; endpoint metrics use complete windows only",
                            "no evidence of lap improvement or learned exploration efficiency; experiment B not executed"],
        }
        write_json(output / "summary.json", summary)
        print(json.dumps(jsonable({k: summary[k] for k in ("training_status_counts", "held_out_status_counts",
                          "total_physical_steps", "wall_seconds", "results",
                          "provisional_local_predictability_signal")}), indent=2))
    finally:
        if history.rollouts:
            history.save(output / "history.json")
        env.close()


if __name__ == "__main__":
    main()
