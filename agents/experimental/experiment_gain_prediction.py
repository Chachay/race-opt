"""Zero-physics-cost, blocked out-of-sample learning-gain diagnostic.

The 12 B intervention/assessment pairs were generated before this secondary
analysis was proposed. The gain labels are withheld by anchor/duration block.
Models use only requested commands and the A-based response predictions that
were recorded before B. No prospective selection or rollout is performed.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from .experiment_a import git_value, jsonable, write_json
from .learning_gain import fit_gain


RIDGE = 1.0
FEATURES = {
    "direction_only": ("throttle_request", "steer_request"),
    "response_only": ("predicted_progress_change", "predicted_min_margin_change_m"),
    "direction_and_response": ("throttle_request", "steer_request",
                               "predicted_progress_change", "predicted_min_margin_change_m"),
}
PRIMARY = "response_only"
TOL = 1e-12


def load_cases(b_plan, b_summary, transfer):
    """Link pre-execution B predictions to measured transfer outcomes."""
    if (b_plan["name"] != "bounded experiment B v1"
            or b_summary["plan"] != b_plan
            or transfer["plan"]["name"] != "bounded exploration-to-control transfer diagnostic v1"
            or transfer["plan"]["source_checkpoint_sha256"] != b_plan["source_checkpoint_sha256"]
            or transfer["plan"]["reference_policy_id"] != b_plan["policy_id"]
            or transfer["plan"]["reference_score"] != b_summary["reference_score"]):
        raise ValueError("Source reports do not describe the same policy/task")
    decisions = {d["block"]: d for d in b_plan["decisions"]}
    pairs = {p["block"]: p for p in b_summary["pairs"]}
    rows = []
    ref_score = transfer["plan"]["reference_score"]
    for record in transfer["records"]:
        block, method = record["block"], record["method"]
        if method not in ("selected", "uniform"):
            raise ValueError("Unexpected source method")
        decision = decisions[block]
        source = pairs[block]["outcomes"][method]
        index = decision[f"{method}_index"]
        candidate = next(c for c in decision["candidates"] if c["index"] == index)
        if (source["candidate_index"] != index or source["rollout_id"] != record["trial_id"]
                or source["task_score"] != record["trial_score"]
                or abs(record["verified_gain"] - (record["assessment_score"] - ref_score)) > TOL
                or not source["prefix_matched"]):
            raise ValueError("Source label/candidate mismatch")
        controls = candidate["requested_command"]
        rows.append({
            "block": block, "method": method, "candidate_index": index,
            "anchor_step": decision["anchor_step"], "duration_steps": decision["duration_steps"],
            "throttle_request": controls[0], "steer_request": controls[1],
            "predicted_progress_change": candidate["predicted_progress_change"],
            "predicted_min_margin_change_m": candidate["predicted_min_margin_change_m"],
            # Labels/diagnostic information only, never model inputs.
            "observed_trial_gain": record["trial_gain"],
            "observed_verified_gain": record["verified_gain"],
        })
    if (len(rows) != 12 or sorted({r["block"] for r in rows}) != list(range(6))
            or len({(r["block"], r["method"]) for r in rows}) != 12):
        raise ValueError("Expected exactly six complete paired blocks")
    return rows


def cross_validate(rows):
    """Leave BOTH candidate labels from each anchor/duration block out."""
    blocks = sorted({r["block"] for r in rows})
    predictions = {r["block"]: [] for r in rows}
    for block in blocks:
        train = [r for r in rows if r["block"] != block]
        test = [r for r in rows if r["block"] == block]
        if len(test) != 2:
            raise ValueError("Each held-out block must be a pair")
        labels = [r["observed_verified_gain"] for r in train]
        models = {name: fit_gain([[r[f] for f in keys] for r in train], labels, ridge=RIDGE)
                  for name, keys in FEATURES.items()}
        for row in test:
            pred = {"train_mean": float(np.mean(labels))}
            for name, model in models.items():
                pred[name] = float(model.predict([row[f] for f in FEATURES[name]]))
            predictions[block].append({**row, "predicted_gain": pred,
                                       "train_blocks": sorted({r["block"] for r in train})})
    return [row for group in predictions.values() for row in group]


def evaluate(rows):
    y = np.asarray([r["observed_verified_gain"] for r in rows])
    models = ("train_mean", *FEATURES)
    rmse = {name: float(np.sqrt(np.mean((np.asarray([r["predicted_gain"][name] for r in rows]) - y) ** 2)))
            for name in models}
    # Existing B selection vs gain-based ranking. Actual trial score is an
    # oracle diagnostic, unavailable until after paying for exploration.
    metrics = {name: {"wins": 0, "losses": 0, "ties": 0, "chosen_gains": []}
               for name in (*models, "B_local_response_rule", "observed_trial_score_oracle")}

    def compare(m, first, second, p_first, p_second):
        d = first["observed_verified_gain"] - second["observed_verified_gain"]
        p = p_first - p_second
        stat = metrics[m]
        if abs(p) <= TOL or abs(d) <= TOL:
            stat["ties"] += 1
        elif p * d > 0:
            stat["wins"] += 1
        else:
            stat["losses"] += 1
        # Expected gain of symmetric random tie-breaking; no extra randomness.
        stat["chosen_gains"].append((first["observed_verified_gain"] + second["observed_verified_gain"]) / 2
                                   if abs(p) <= TOL else first["observed_verified_gain"]
                                   if p > 0 else second["observed_verified_gain"])

    for block in sorted({r["block"] for r in rows}):
        pair = {r["method"]: r for r in rows if r["block"] == block}
        first, second = pair["selected"], pair["uniform"]
        for name in models:
            compare(name, first, second, first["predicted_gain"][name], second["predicted_gain"][name])
        compare("B_local_response_rule", first, second, 1., 0.)
        compare("observed_trial_score_oracle", first, second,
                first["observed_trial_gain"], second["observed_trial_gain"])
    for result in metrics.values():
        result["mean_chosen_verified_gain"] = float(np.mean(result["chosen_gains"]))
    reduction = {name: (1 - value / rmse["train_mean"] if rmse["train_mean"] else None)
                 for name, value in rmse.items()}
    direction_reduction = (1 - rmse[PRIMARY] / rmse["direction_only"]
                           if rmse["direction_only"] else None)
    # Strict descriptive gate: a response predictor should add value beyond
    # static directional bias AND beat the existing local selection rule.
    gate = bool(reduction[PRIMARY] is not None and reduction[PRIMARY] >= .10
                and direction_reduction is not None and direction_reduction >= .10
                and metrics[PRIMARY]["wins"] > metrics["B_local_response_rule"]["wins"])
    return {"rmse": rmse, "rmse_reduction_vs_train_mean": reduction,
            "primary_rmse_reduction_vs_direction_only": direction_reduction,
            "pair_rankings": metrics, "provisional_prospective_test_gate": gate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-b-run", required=True)
    parser.add_argument("--transfer-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    b, t, output = Path(args.experiment_b_run), Path(args.transfer_run), Path(args.output)
    files = {"B_plan": b / "plan.json", "B_summary": b / "summary.json",
             "transfer_summary": t / "summary.json"}
    source = {k: json.loads(path.read_text()) for k, path in files.items()}
    cases = load_cases(source["B_plan"], source["B_summary"], source["transfer_summary"])
    plan = {
        "name": "retrospective blocked learning-gain prediction v1",
        "source_sha256": {k: sha256(path.read_bytes()).hexdigest() for k, path in files.items()},
        "new_physical_budget": 0, "case_count": 12, "block_count": 6,
        "validation": "leave one entire anchor/duration block out (two learning-gain labels)",
        "features": FEATURES, "ridge": RIDGE, "normalization": "training fold mean and standard deviation",
        "primary": PRIMARY, "gate": "primary RMSE >=10% lower than both mean and direction-only; more pair-ranking wins than B local rule",
        "label": "post-update deterministic deployment score minus measured original reference",
        "observed_trial_score_oracle": "descriptive only; unavailable before the trial",
        "git_commit": git_value("rev-parse", "HEAD"), "git_branch": git_value("rev-parse", "--abbrev-ref", "HEAD"),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    predictions = cross_validate(cases)
    results = evaluate(predictions)
    report = {"plan": plan, "new_physical_steps": 0, "wall_seconds": time.perf_counter() - started,
              "results": results, "out_of_fold_predictions": predictions,
              "limitations": ["retrospective analysis proposed after 12 gain labels already existed",
                              "six blocks at the same failing actor and course/reset; A responses for all tested contexts were available",
                              "the B source choices were not uniform samples of every possible candidate",
                              "direction-only control is necessary because all B model-selected directions were identical",
                              "no prospective selection, unseen-controller generalization, or iterative learning-efficiency result"]}
    write_json(output / "summary.json", report)
    print(json.dumps(jsonable({"new_physical_steps": 0, "wall_seconds": report["wall_seconds"],
                               **results}), indent=2))


if __name__ == "__main__":
    main()
