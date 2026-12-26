"""The initial one-lap race score; deliberately separate from raw outcomes."""

def race_score(outcome, config):
    if outcome.requested_laps != 1:
        raise ValueError("The training score is defined for one lap only")
    if outcome.status == "complete":
        lap_time = outcome.lap_times[0]
        return 1.0 + max(0.0, (config.lap_time_limit_s - lap_time) / config.lap_time_limit_s)
    # Valid progress can never claim a finish without a validated crossing.
    return min(float(outcome.valid_progress), 1.0 - 1e-12)
