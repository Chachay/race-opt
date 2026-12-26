"""Experiment B: frozen local-model selection versus a uniform candidate prior.

Reuse Experiment A's measured reference and its six TRAIN directions per
context. All B candidate angles are new. Predeclare six paired contexts and
both choices before any B rollout; evaluate the existing terminal race score.
No exploration model or controller is updated during the comparison.
"""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, median
import time

import numpy as np

from . import experiment_a as a
from .history import History, Intervention
from .response_model import fit_local_response


BLOCKS = tuple((anchor, duration) for anchor in a.ANCHORS for duration in (4, 8))
BUDGET = 7200
PRIOR_SEED = 0
CANDIDATE_COUNT = 8
TIE_TOL = 1e-12


def candidate_command(index):
    """Offset directions 22.5° + 45° k, not measured in experiment A."""
    if not isinstance(index, int) or not 0 <= index < CANDIDATE_COUNT:
        raise ValueError("Invalid candidate index")
    angle = np.pi * (index + 0.5) / 4
    return a.AMPLITUDE * np.array([np.cos(angle), np.sin(angle)])


def candidate_predictions(model, reference_margin):
    """Only pre-execution requested commands and the measured reference."""
    margin = np.asarray(reference_margin, dtype=float)
    if margin.shape != (a.HORIZON + 1,) or not np.isfinite(margin).all():
        raise ValueError("A full reference observation window is required")
    baseline_min = float(margin.min())
    floor = max(0.0, baseline_min)
    candidates = []
    for index in range(CANDIDATE_COUNT):
        command = candidate_command(index)
        prediction = model.predict(command)
        if prediction.shape != (a.HORIZON + 1, len(a.CHANNELS)) or not np.isfinite(prediction).all():
            raise ValueError("A full predicted window is required before selecting candidates")
        predicted_min = float(np.min(margin + prediction[:, 7]))
        candidates.append({
            "index": index, "requested_command": command,
            "predicted_progress_change": float(prediction[-1, 6]),
            "predicted_min_margin_m": predicted_min,
            "predicted_min_margin_change_m": predicted_min - baseline_min,
            "predicted_admissible": predicted_min >= floor - TIE_TOL,
        })
    return candidates


def select_candidate(candidates):
    """Conservative local criterion fixed before any full-task trial.

    Maximize predicted endpoint progress subject to predicted local minimum
    margin >= max(0, the measured reference-window minimum). When the
    predicted feasible set is empty, maximize predicted minimum margin instead.
    This is a proxy, not a safe or lap-optimal control guarantee.
    """
    if len(candidates) != CANDIDATE_COUNT:
        raise ValueError("Expected the entire registered candidate family")
    feasible = [c for c in candidates if c["predicted_admissible"]]
    if feasible:
        choice = max(feasible, key=lambda c: (
            c["predicted_progress_change"], c["predicted_min_margin_m"], -c["index"]))
        return choice["index"], "progress_under_margin_floor"
    choice = max(candidates, key=lambda c: (
        c["predicted_min_margin_m"], c["predicted_progress_change"], -c["index"]))
    return choice["index"], "margin_fallback"


def load_training_models(history, reference, source_plan):
    """Reproduce only the registered A training fit; no test-outcome fitting."""
    if (source_plan["name"] != "bounded experiment A v1"
            or source_plan["anchors_steps"] != list(a.ANCHORS)
            or source_plan["duration_steps"] != list(a.DURATIONS)
            or source_plan["horizon_steps"] != a.HORIZON
            or source_plan["amplitude_l2"] != a.AMPLITUDE
            or source_plan["train_directions"] != list(a.TRAIN)
            or source_plan["held_out_directions"] != list(a.HELD_OUT)):
        raise ValueError("A design differs from the registered local fit")
    training = {}
    for rollout in history.rollouts:
        if rollout.reference_id is None:
            continue
        label = rollout.intervention.label
        split, anchor, duration, direction = label.split(":")
        # Held-out measured outcomes have no role in the selection model.
        if split != "train":
            continue
        key = (int(anchor[1:]), int(duration[1:]))
        direction = int(direction[1:])
        if direction not in a.TRAIN or key not in [(x, y) for x in a.ANCHORS for y in a.DURATIONS]:
            raise ValueError("Unexpected A training trial")
        if rollout.reference_id != reference.rollout_id:
            raise ValueError("Reference mismatch")
        if (rollout.intervention.start_step != key[0]
                or rollout.intervention.requested_steps != key[1]
                or not np.allclose(rollout.intervention.residuals, a.command(direction), atol=1e-12, rtol=0)):
            raise ValueError("Unexpected requested intervention in source history")
        if direction in training.setdefault(key, {}):
            raise ValueError("Duplicate training direction")
        targets, _ = a.response_data(history, reference, rollout)
        training[key][direction] = targets
    if len(training) != 9 or any(set(group) != set(a.TRAIN) for group in training.values()):
        raise ValueError("All 54 original train directions are required")
    return {key: fit_local_response(
        [a.command(i) for i in a.TRAIN], [training[key][i] for i in a.TRAIN],
        command_scale=a.AMPLITUDE, degree=1, ridge=a.RIDGE)
        for key in BLOCKS}


def summarize_pairs(pairs):
    differences = []
    for pair in pairs:
        selected, uniform = pair["outcomes"]["selected"], pair["outcomes"]["uniform"]
        if selected["task_score"] is None or uniform["task_score"] is None:
            raise ValueError("Censored task outcomes must not be ranked as completed episodes")
        differences.append(float(selected["task_score"] - uniform["task_score"]))
    return {
        "pair_count": len(differences), "selected_wins": sum(d > TIE_TOL for d in differences),
        "uniform_wins": sum(d < -TIE_TOL for d in differences),
        "ties": sum(abs(d) <= TIE_TOL for d in differences),
        "mean_selected_minus_uniform_score": mean(differences),
        "median_selected_minus_uniform_score": median(differences),
        "task_score_differences": differences,
        "by_method": {method: {
            "mean_terminal_score": mean(p["outcomes"][method]["task_score"] for p in pairs),
            "status_counts": dict(Counter(p["outcomes"][method]["status"] for p in pairs)),
            "total_steps": sum(p["outcomes"][method]["steps"] for p in pairs),
            "mean_actual_residual_energy": mean(p["outcomes"][method]["actual_residual_energy"] for p in pairs),
        } for method in ("selected", "uniform")},
        "identical_candidate_pairs": sum(p["selected_index"] == p["uniform_index"] for p in pairs),
    }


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
    parser.add_argument("--experiment-a-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(1)
    run, source, output = Path(args.ppo_run), Path(args.experiment_a_run), Path(args.output)
    config = json.loads((run / "config.json").read_text())
    source_plan = json.loads((source / "plan.json").read_text())
    source_summary = json.loads((source / "summary.json").read_text())
    checkpoint = run / "model.zip"
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    if (config["algorithm"] != "SB3 PPO" or config["seed"] != 0
            or config["dt"] != a.DT or digest != source_plan["checkpoint_sha256"]
            or source_summary["provisional_local_predictability_signal"] is not True):
        raise ValueError("Use the same PPO source and successful registered A diagnostic")
    task = TaskConfig(**config["task"])
    if task.lap_time_limit_s != 30.0:
        raise ValueError("Expected the registered 30-second task")
    cap = int(round(task.lap_time_limit_s / a.DT))
    if cap * 2 * len(BLOCKS) != BUDGET:
        raise RuntimeError("Registered B design does not match the budget")
    obs_config = ObservationConfig(**config["observation"])
    policy = FeedbackPolicy.from_ppo(PPO.load(str(checkpoint), device="cpu"), obs_config)
    source_history = History.load(source / "history.json")
    reference = source_history.rollouts[0]
    if (reference.reference_id is not None or reference.steps != a.REFERENCE_MAX
            or reference.outcome["status"] != "failure" or reference.policy_id != policy.fingerprint()
            or source_history.total_steps != source_summary["total_physical_steps"]):
        raise ValueError("Reference/controller/physical history does not match experiment A")
    models = load_training_models(source_history, reference, source_plan)
    # Match the actual previously fitted A model, not a post-hoc refit with
    # altered feature scaling or training labels.
    saved = {(g["anchor_step"], g["duration_steps"]): g["linear"]
             for g in json.loads((source / "models.json").read_text())}
    for key, model in models.items():
        if not np.allclose(model.coefficients, np.asarray(saved[key]["coefficients"], dtype=float),
                           atol=1e-11, rtol=0, equal_nan=True):
            raise RuntimeError("A training fit is not reproduced")

    # Lock every choice and all candidate predictions before the first B step.
    rng = np.random.default_rng(PRIOR_SEED)
    decisions = []
    for i, (anchor, duration) in enumerate(BLOCKS):
        margin = [s.margin_m for s in reference.samples[anchor:anchor + a.HORIZON + 1]]
        candidates = candidate_predictions(models[anchor, duration], margin)
        selected, mode = select_candidate(candidates)
        uniform = int(rng.integers(CANDIDATE_COUNT))
        decisions.append({"block": i, "anchor_step": anchor, "duration_steps": duration,
                          "reference_window_min_margin_m": min(margin),
                          "selected_index": selected, "selection_mode": mode,
                          "uniform_index": uniform, "candidates": candidates})
    plan = {
        "name": "bounded experiment B v1", "source_checkpoint_sha256": digest,
        "source_A_history_sha256": sha256((source / "history.json").read_bytes()).hexdigest(),
        "source_A_models_sha256": sha256((source / "models.json").read_bytes()).hexdigest(),
        "source_A_total_steps": source_history.total_steps,
        "source_A_train_trial_count": source_summary["training_trial_count"],
        "policy_id": policy.fingerprint(), "reset_seed": reference.seed, "dt": a.DT,
        "task": config["task"], "observation": config["observation"],
        "budget_new_steps": BUDGET, "new_rollout_cap_steps": cap,
        "reused_reference_steps": reference.steps, "block_count": len(BLOCKS),
        "candidate_angle_rule": "pi/8 + index*pi/4, 8 new directions; no zero candidate",
        "requested_l2_amplitude": a.AMPLITUDE, "reference_local_horizon_steps": a.HORIZON,
        "selection_rule": "max predicted endpoint raw progress under predicted local margin >= max(0, reference-window minimum); else max predicted margin",
        "uniform_prior_seed": PRIOR_SEED, "uniform_prior": "one independent uniform draw from same eight candidates per block",
        "primary": "paired difference of existing whole-task race_score, selected minus uniform",
        "git_commit": a.git_value("rev-parse", "HEAD"), "git_branch": a.git_value("rev-parse", "--abbrev-ref", "HEAD"),
        "versions": {k: version(k) for k in ("numpy", "scipy", "gymnasium", "torch", "stable-baselines3")},
        "decisions": decisions,
    }
    output.mkdir(parents=True, exist_ok=False)
    a.write_json(output / "plan.json", plan)
    # Start a separate history containing the already measured reference.
    # The reused reference is not a new physical interaction in experiment B.
    history = History()
    history.append(reference)
    env = RacingEnvBase(enable_record=False, dt=a.DT, max_episode_time=task.lap_time_limit_s + a.DT)
    collector = FixedPolicyCollector(env, policy, history=history, task=task)
    pairs = []
    try:
        for decision in decisions:
            anchor, duration = decision["anchor_step"], decision["duration_steps"]
            pair = {k: v for k, v in decision.items() if k != "candidates"}
            pair["outcomes"] = {}
            for method in ("selected", "uniform"):
                if history.total_steps - reference.steps + cap > BUDGET:
                    raise RuntimeError("New physical interaction budget reached")
                index = decision[f"{method}_index"]
                command = candidate_command(index)
                intervention = Intervention(anchor, np.tile(command, (duration, 1)),
                                            f"B:{method}:a{anchor}:L{duration}:d{index}")
                trial = collector.collect_trial(reference.rollout_id, intervention,
                                                horizon_steps=cap - anchor)
                history.save(output / "history.json")
                if not trial.prefix_matched or trial.task_score is None:
                    raise RuntimeError("Prefix mismatch or censored whole-task observation; stop without ranking")
                targets, ref_margin = a.response_data(history, reference, trial)
                full_window = bool(np.isfinite(targets).all())
                margin_change = (float(np.min(ref_margin + targets[:, 7]) - np.min(ref_margin))
                                 if full_window else None)
                pair["outcomes"][method] = {
                    **trial.outcome, "task_score": trial.task_score, "rollout_id": trial.rollout_id,
                    "candidate_index": index, "requested_command": command,
                    "requested_energy": duration * a.DT * float(command @ command),
                    "actual_residual_energy": trial.actual_residual_energy,
                    "actual_intervention_steps": trial.actual_intervention_steps,
                    "observed_full_local_window": full_window,
                    "actual_local_progress_change": float(targets[-1, 6]) if full_window else None,
                    "actual_local_min_margin_change_m": margin_change,
                    "prefix_matched": trial.prefix_matched,
                }
            pairs.append(pair)
            a.write_json(output / "pairs.json", pairs)
        result = summarize_pairs(pairs)
        report = {
            "plan": plan, "reference_outcome": reference.outcome,
            "reference_score": reference.task_score,
            "new_physical_steps": history.total_steps - reference.steps,
            "new_physical_time_s": (history.total_steps - reference.steps) * a.DT,
            "unique_steps_A_and_B": source_history.total_steps + history.total_steps - reference.steps,
            "wall_seconds": time.perf_counter() - started,
            "paired_results": result, "pairs": pairs,
            "limitations": ["one fixed failing PPO controller, one deterministic course/reset",
                            "six anchor/duration pairs are not independent seeds; descriptive, not statistical evidence",
                            "proxy used local raw progress and center-point margin, not predicted whole-lap return",
                            "requested energy matched within context; actual residual energy may differ",
                            "one finite uniform-prior draw per context, including possible identical candidates",
                            "no independent-per-step comparison, no response update, no controller update, no claim of learning efficiency"],
        }
        a.write_json(output / "summary.json", report)
        print(json.dumps(a.jsonable({k: report[k] for k in ("new_physical_steps", "new_physical_time_s",
                          "wall_seconds", "paired_results")}), indent=2))
    finally:
        history.save(output / "history.json")
        env.close()


if __name__ == "__main__":
    main()
