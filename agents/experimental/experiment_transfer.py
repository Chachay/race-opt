"""Bridge diagnostic: does previously collected exploration teach a controller?

Use the 12 measured B trials, one independent cloned actor per trial and one
fixed ungated update rule. Evaluate the updated policies without exploration.
Do not fit an acquisition function to these results, select a new controller,
or collect additional exploratory experience in this experiment.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from . import experiment_a as a
from .history import History


BUDGET = 7200
TOL = 1e-12


def summarize(records, baseline_score):
    """Descriptive trial/verified gains, using all clones (not a selected best)."""
    from scipy.stats import rankdata

    trial = np.asarray([r["trial_score"] - baseline_score for r in records])
    gain = np.asarray([r["assessment_score"] - baseline_score for r in records])
    if not np.isfinite(trial).all() or not np.isfinite(gain).all():
        raise ValueError("Whole-task scores must be observed")
    def corr(x, y):
        return (float(np.corrcoef(x, y)[0, 1])
                if len(x) > 1 and np.std(x) > TOL and np.std(y) > TOL else None)

    methods = {}
    for method in ("selected", "uniform"):
        subset = [r for r in records if r["method"] == method]
        g = np.asarray([r["assessment_score"] - baseline_score for r in subset])
        methods[method] = {
            "trial_mean_score": float(np.mean([r["trial_score"] for r in subset])),
            "assessment_mean_score": float(np.mean([r["assessment_score"] for r in subset])),
            "mean_verified_gain": float(np.mean(g)), "verified_improvements": int(np.sum(g > TOL)),
            "assessment_status_counts": dict(Counter(r["assessment_outcome"]["status"] for r in subset)),
            "assessment_new_steps": sum(r["new_steps"] for r in subset),
        }
    blocks = sorted({r["block"] for r in records})
    diffs = []
    for block in blocks:
        pair = {r["method"]: r for r in records if r["block"] == block}
        if set(pair) != {"selected", "uniform"}:
            raise ValueError("Incomplete source comparison block")
        diffs.append(pair["selected"]["assessment_score"] - pair["uniform"]["assessment_score"])
    diffs = np.asarray(diffs)
    return {
        "trial_count": len(records), "trial_improvements": int(np.sum(trial > TOL)),
        "verified_improvements": int(np.sum(gain > TOL)),
        "trial_positive_verified_positive": int(np.sum((trial > TOL) & (gain > TOL))),
        "trial_positive_verified_nonpositive": int(np.sum((trial > TOL) & (gain <= TOL))),
        "trial_nonpositive_verified_positive": int(np.sum((trial <= TOL) & (gain > TOL))),
        "trial_mean_gain": float(np.mean(trial)), "verified_mean_gain": float(np.mean(gain)),
        "trial_verified_pearson": corr(trial, gain),
        "trial_verified_spearman": corr(rankdata(trial), rankdata(gain)),
        "by_source_selection": methods,
        "paired_verified_selected_wins": int(np.sum(diffs > TOL)),
        "paired_verified_uniform_wins": int(np.sum(diffs < -TOL)),
        "paired_verified_ties": int(np.sum(np.abs(diffs) <= TOL)),
        "paired_verified_mean_difference": float(np.mean(diffs)),
        "paired_verified_differences": diffs,
    }


def main():
    import torch
    from stable_baselines3 import PPO
    from agents.common.observation import ObservationConfig
    from agents.common.outcome import TaskConfig
    from envs.race_env import RacingEnvBase
    from .collector import FixedPolicyCollector
    from .policy import FeedbackPolicy
    from .policy_update import UpdateConfig, update_from_trial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo-run", required=True)
    parser.add_argument("--experiment-b-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(1)
    run, source, output = Path(args.ppo_run), Path(args.experiment_b_run), Path(args.output)
    config = json.loads((run / "config.json").read_text())
    source_result = json.loads((source / "summary.json").read_text())
    source_history = History.load(source / "history.json")
    checkpoint = run / "model.zip"
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    if (digest != source_result["plan"]["source_checkpoint_sha256"]
            or source_result["plan"]["name"] != "bounded experiment B v1"):
        raise ValueError("Source B history and checkpoint do not match")
    task = TaskConfig(**config["task"])
    if task.lap_time_limit_s != 30. or config["dt"] != a.DT:
        raise ValueError("Unexpected observation/deadline contract")
    obs_config = ObservationConfig(**config["observation"])
    policy = FeedbackPolicy.from_ppo(PPO.load(str(checkpoint), device="cpu"), obs_config)
    reference = source_history.rollouts[0]
    if (reference.reference_id is not None or reference.policy_id != policy.fingerprint()
            or reference.task_score != source_result["reference_score"]
            or source_history.total_steps - reference.steps != source_result["new_physical_steps"]):
        raise ValueError("Original reference differs from B")
    cases = []
    for pair in source_result["pairs"]:
        for method in ("selected", "uniform"):
            record = pair["outcomes"][method]
            trial = source_history.get(record["rollout_id"])
            if trial.task_score != record["task_score"] or trial.reference_id != reference.rollout_id:
                raise ValueError("Source trial metadata mismatch")
            cases.append({"block": pair["block"], "method": method, "trial_id": trial.rollout_id,
                          "trial_score": trial.task_score})
    if len(cases) != 12 or len({case["trial_id"] for case in cases}) != 12:
        raise ValueError("Expected all 12 distinct B histories")
    cap = int(round(task.lap_time_limit_s / a.DT))
    if cap * len(cases) != BUDGET:
        raise RuntimeError("Registered assessment budget differs from design")
    update_config = UpdateConfig()
    plan = {
        "name": "bounded exploration-to-control transfer diagnostic v1",
        "source_checkpoint_sha256": digest,
        "source_B_history_sha256": sha256((source / "history.json").read_bytes()).hexdigest(),
        "source_B_new_physical_steps": source_result["new_physical_steps"],
        "source_A_and_B_steps": source_result["unique_steps_A_and_B"],
        "reference_id": reference.rollout_id, "reference_score": reference.task_score,
        "reference_policy_id": reference.policy_id, "reference_previously_measured_steps": reference.steps,
        "seed": reference.seed, "dt": a.DT, "task": config["task"], "observation": config["observation"],
        "assessment_step_cap": cap, "budget_new_steps": BUDGET, "number_of_candidates": len(cases),
        "updater": "ungated full-batch self-imitation on actual applied actions; preserve base raw mean at zero residual and on reference states",
        "updater_config": asdict(update_config),
        "primary": "verified exploration-free task score minus reused reference score; compare with immediate trial gain",
        "secondary": "paired verified gain by B selection method; no update selection or post-hoc tuning",
        "cases": cases,
        "git_commit": a.git_value("rev-parse", "HEAD"), "git_branch": a.git_value("rev-parse", "--abbrev-ref", "HEAD"),
        "versions": {p: version(p) for p in ("numpy", "scipy", "gymnasium", "torch", "stable-baselines3")},
    }
    output.mkdir(parents=True, exist_ok=False)
    a.write_json(output / "plan.json", plan)

    # Fit all independent clones before any deployment assessment.
    candidates, updates = [], []
    weights = output / "candidate_weights"
    weights.mkdir()
    for case in cases:
        trial = source_history.get(case["trial_id"])
        candidate, update = update_from_trial(policy, reference, trial, config=update_config)
        candidates.append(candidate)
        updates.append(update)
        torch.save(candidate.state_dict(), weights / (case["trial_id"] + ".pt"))
    a.write_json(output / "updates.json", updates)
    if policy.fingerprint() != reference.policy_id:
        raise RuntimeError("Source actor was modified")
    assessment_history = History()
    assessment_history.append(reference)
    env = RacingEnvBase(enable_record=False, dt=a.DT, max_episode_time=task.lap_time_limit_s + a.DT)
    records = []
    try:
        for case, candidate, update in zip(cases, candidates, updates):
            if candidate.fingerprint() == reference.policy_id:
                # Exact zero update: identical deterministic controller and
                # initial condition, so reuse the already measured assessment.
                assessment = reference
                new_steps = 0
            else:
                used = assessment_history.total_steps - reference.steps
                if used + cap > BUDGET:
                    raise RuntimeError("Assessment budget reached")
                collector = FixedPolicyCollector(env, candidate, history=assessment_history, task=task)
                assessment = collector.collect_reference(seed=reference.seed, max_steps=cap)
                new_steps = assessment.steps
                assessment_history.save(output / "assessment_history.json")
            if (assessment.condition[1:] != reference.condition[1:]
                    or not np.allclose(assessment.samples[0].raw, reference.samples[0].raw, atol=1e-6, rtol=0.)
                    or not np.allclose(assessment.samples[0].canonical, reference.samples[0].canonical, atol=1e-6, rtol=0.)
                    or assessment.task_score is None):
                raise RuntimeError("Assessment condition changed or task was censored; do not rank")
            records.append({
                **case, "update": update, "assessment_id": assessment.rollout_id,
                "assessment_outcome": assessment.outcome, "assessment_score": assessment.task_score,
                "trial_gain": case["trial_score"] - reference.task_score,
                "verified_gain": assessment.task_score - reference.task_score,
                "new_steps": new_steps,
            })
            a.write_json(output / "assessments.json", records)
        result = summarize(records, reference.task_score)
        report = {
            "plan": plan, "reference_outcome": reference.outcome,
            "new_physical_steps": assessment_history.total_steps - reference.steps,
            "unique_A_B_and_assessment_steps": source_result["unique_steps_A_and_B"]
                                                + assessment_history.total_steps - reference.steps,
            "wall_seconds": time.perf_counter() - started,
            "results": result, "records": records,
            "limitations": [
                "fixed early failing PPO checkpoint; not from-scratch or limit-performance learning",
                "ungated provisional updater intentionally differs from the positive-only self-imitation proposal",
                "each candidate independently updated on exactly one B trajectory; no adaptive acquisition or iterative controller training",
                "one deterministic reset/course, 12 dependent cases; descriptive correlations, not significance",
                "learning value is conditional on this updater and evaluation task",
                "A/B past interactions reused, not free in total learning-budget comparisons"],
        }
        a.write_json(output / "summary.json", report)
        print(json.dumps(a.jsonable({k: report[k] for k in ("new_physical_steps",
                          "unique_A_B_and_assessment_steps", "wall_seconds", "results")}), indent=2))
    finally:
        assessment_history.save(output / "assessment_history.json")
        env.close()


if __name__ == "__main__":
    main()
