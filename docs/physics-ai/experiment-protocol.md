# Physics AI — Race PoC v0.1 experiment protocol

**Status:** proposed protocol, no experimental results. All thresholds, budgets, basis sizes and candidate selection settings are provisional pilot defaults, to be frozen in a versioned config before confirmatory comparisons. The research specification is [here](spec.md).

## A. Questions to test, in order

1. **Existence:** at a fixed closed-loop behavior, can a small number of coordinated, time-extended input directions explain significant *held-out* motion responses? Are some directions useful near task constraints?
2. **Acquisition:** can those directions and relevant intervention anchors/durations be inferred from the agent's own finite set of trials, rather than supplied by a controller/model or prescribed maneuver library?
3. **Utility:** under the same interaction budget, does history-dependent structured exploration yield better exploration-free control than independent noise and a fixed correlated prior?
4. **Generalization:** does the learned controller/exploration knowledge generalize across entering conditions, and can previous responses aid learning after policy updates?

These are distinct hypotheses. A large singular value or large trajectory displacement is not evidence of improved task performance. A method that works only from an existing competent controller does not establish learning from scratch.

## B. Phase 0 — Interface and measurement tests

Before training:
- Test one-lap outcome evaluation and reward adapter for stopped/timeout, short and long DNF, backward progress, valid completion, faster vs slower valid completion, and a step that signals both boundary failure and completion. Confirm the cumulative undiscounted step reward equals the specified episode score.
- Verify the same observation/action features, time limit and constraint definition for every learner; do not expose simulator internals. Keep the original environment reward separately available for regression/diagnostic experiments.
- Verify canonical observations and resulting actions match for a common rigid transformation of track and vehicle (90°, 180°, and translations), with numerical tolerances declared. Treat any projection/spline discrepancies as implementation issues.
- Verify both reference and trial collectors log applied actions, canonical/raw state, event times, actual residual, valid progress, minimum margin, lap-crossing timestamp and terminal flags. Do not assume that an ordinary one-step observation contains events beyond its time.
- Verify exploration disabled is exactly the frozen network output; verify model parameters do not change during Deploy.
- Verify requested consecutive lap counts 1, 3 and 10 (with no reset between laps) and early failure reporting; distinguish independent episodes from consecutive laps.
- Align environment termination, evaluator stopping and runner budgets. The existing default environment uses 420 s timeout, a fixed 0.14 m off-track threshold, and the runner can stop independently at lap count or max steps; a research evaluator must not silently mix these conditions.

## C. Phase 1 — Fixed-policy response experiment

Freeze a reference policy for each block. Include both early/poor and feasible/near-frontier reference behavior if available. Prefer self-learned checkpoints. An existing controller may be used only as a clearly labeled diagnostic for the response experiment; its demonstrations must not enter the from-scratch learning experiment. If no neural policy learns to complete the course, report that limitation and do not present a near-frontier learning result.

### C.1 Matched exploration conditions

| ID | Exploration |
|---|---|
| E0 | Independent per-step Gaussian residuals |
| E1 | Fixed multiscale, time-correlated residual prior |
| E2 | Learned selection/directions from the same prior and trial history |
| E3 (optional) | Scalar amplitude adaptation only, with the same history |
| E4 (diagnostic only) | Larger-budget response subspace or local-model reference |

All methods use the same fixed reference, initial condition distribution, course preview, action constraints and task outcome evaluator. Include an independent-noise variant restricted to the same intervention windows when isolating temporal correlation. E1 and E2 must have the same candidate family, amplitude/energy constraints and time scales; the learned method must not get an additional maneuver library or hidden trajectory optimizer. Equalize total physical interaction budget, not merely the number of successful rollouts.

### C.2 Test the geometric hypothesis separately

Collect reference/trial pairs at multiple anchors, durations and signed directions. Record the norm of actual applied residual and compare near-matched energy strata when clipping or premature termination prevents exact equality.

For small-response regimes, estimate a finite-dimensional response map using larger probe spaces than the initial 3-knot-per-actuator basis (e.g. nested multiscale bases with 8, 16 and 32 independent directions when supported by the window length). Use matched start conditions and held-out probes. Normalize input energy and physical output units explicitly before SVD; publish both the spectrum and prediction error as the probe dimension grows. Only infer effective dimensionality in the sampled subspace. An apparently small rank forced by too few trials is not a positive result.

Measure:
- Out-of-sample response prediction (trajectory or sector-aligned displacement, constraint margin, task score), with missing/terminated segments masked.
- Energy-normalized physical response and the probability of finding an improved feasible trial.
- Sensitivity to exploration start and duration, plus the latest *tested* successful corrective intervention. Do not call the latter the true point of no return.
- DNF, timeout, validity and task-progress distributions, not only successful results.

The initial pass criterion for a learned exploration structure is improvement over E1 on held-out useful responses or rates of feasible performance improvements at equal budget; mere smoother inputs or larger displacement is insufficient.

## D. Phase 2 — End-to-end learning from scratch

Initialize the same neural feedback architecture randomly, with matched seeds and without expert data. Use the same canonical observation and course preview. Start with empty research history for each seed.

| ID | Controller updater | Exploration |
|---|---|---|
| B0 | Shared self-generated trial imitation + assessment | Independent residuals |
| B1 | Same updater | Fixed multiscale correlated prior |
| B2 | Same updater | History-conditioned response-guided sampling |
| B3 | Standard PPO, properly configured/tuned | Standard PPO action distribution |
| B4 (optional) | PPO or another valid common updater with a consistent joint sampling likelihood | Fixed vs learned time-extended interventions |

B0/B1/B2 isolate the exploration procedure. B3 is an end-to-end benchmark, not a controlled comparison of exploration alone. B1 must use the same temporal basis, duration candidates, amplitude limits, evaluation comparator and control updater as B2. Include an ablation that uses current-policy data only versus recent context-matched history to evaluate knowledge persistence. Optional ablations isolate learned anchor selection, duration selection and input direction after a positive main result.

### D.1 Default pilot settings

- Default race-opt track, 50 ms control period, identical physics parameter configuration, same reward adapter and valid completion rule.
- Training interaction budget checkpoints: 20,480, 50,000 and 100,000 environment steps (includes all reference, trial and controller assessment interactions used for learning). These are pilot values rather than claimed optimal budgets.
- Use an explicitly configured one-lap task time limit; 30 s is an initial candidate on the default track, with a 60 s sensitivity run if early learning is time-limited. Verify consistency before freezing a comparison.
- Initial seeds: at least 5 matched seeds for a pilot, then at least 10 matched seeds or a predeclared sample-size justification for a confirmatory comparison. Fix seed lists, maximum interactions and evaluation schedules before seeing comparative results.
- Declare tuning budget separately, use an equal tuning policy across comparators, and retain negative results. Do not use the learned method's more costly tuning as uncounted physical trials.
- Include a reference-only control with the same update/assessment infrastructure where relevant. Every adaptation or reference query used for learning is charged. Final held-out evaluations are separate, equal-budget evaluations and never used to select an update.

At each checkpoint, evaluate frozen controllers without exploration on the same initial conditions. Record completion likelihood and progress, and report lap time only for valid completions (do not substitute a deceptively short failed elapsed time). Evaluate reliability at matched conditions before comparing time. Show full learning curves rather than only selecting the fastest lucky seed.

### D.2 Main metrics

- Steps/trials until first valid completion; failures reaching the evaluation budget remain censored, not discarded.
- Exploration-free best/mean/median valid lap times at matched deployment lap counts; all requested laps and DNF status.
- Valid completion rate and the physical interaction cost per unit performance improvement at fixed reliability.
- Area under a predeclared learning-score curve, with its meaning and normalization documented.
- Performance gap relative to a model-based reference under the same track, physics, initial conditions, control period and evaluation protocol. MPCC is an empirical comparison point, not a proof of the global optimum.
- Steps to enter a predeclared tolerance of the reference performance while meeting the declared completion criterion. Report seeds that never reach it.
- Actual simulator step count and physical simulated time, rollout count and wall-clock/compute cost. Use both steps and trials since trajectories have different lengths.

The repository README currently reports MPCC 9.249 s best of three consecutive laps on the default track (seed 0, 50 ms). Reproduce or remeasure this using the exact research evaluator before treating it as a reference; do not give this number or MPCC actions to the learner as training targets.

Report paired differences across seeds and confidence intervals (bootstrap over independent seeds or an appropriate paired analysis), including individual seed outcomes. A small pilot is descriptive, not proof of statistical significance. If the methods never reach the near-frontier regime, the results address bootstrapping, not frontier optimization.

## E. Phase 3 — Deployment and initial-condition generalization

Hold the learned controller fixed. Run 1, 3 and 10 consecutive laps as separate configurable evaluations, reporting each lap time, best, median, mean, dispersion, completed/requested count, DNF and timeout. Use the same lap count across methods when comparing best lap. A run failing before the requested count is an incomplete evaluation, even when an earlier lap was fast.

Also evaluate independent held-out starts (position, orientation relative to course, entering velocity) and unseen track geometry, using only public environment capabilities or an explicitly reviewed reset interface extension. Rotated/translated equivalents test the canonicalization implementation, not learned transfer. Distinct track shapes and different physical parameters test learning/generalization and must not be mixed with the exact invariance test.

Check whether exploration knowledge can be transferred to another controller checkpoint/condition with fewer additional trials than a reset of the exploration model. Prevent cross-test leakage and report any adaptation as training, not Deploy.

## F. Decision gates

- **Gate 0:** measurement and invariance tests pass. Do not interpret agent comparisons if reward/termination or information parity is broken.
- **Gate 1:** response geometry is predictive on unseen interventions and learned exploration improves useful response yield versus fixed correlation at equal budget. If not, revisit the structure hypothesis or model/identifiability assumptions.
- **Gate 2:** the complete method improves exploration-free performance versus the same-updater correlated baseline at matched interaction budget and reliability. If only PPO is beaten, updater changes may explain the result.
- **Gate 3:** near-frontier efficiency and transfer are demonstrated under predeclared evaluation conditions. A faster single lucky lap, higher noisy training reward, or greater trajectory variance alone does not pass.
- If a hypothesis is unsupported, retain the result and diagnose the specific failure; do not redefine favorable metrics post hoc.

No current result establishes these gates. None establishes real-world safe exploration; physical deployment requires additional independent safety analysis.

## G. Reproducibility record

Each run must record:
- Commit SHA, branch, experiment ID, config/schema version, dataset/track identifier and physics/environment identifiers.
- Observation/preview definition, starting conditions, reward, discount and task termination contract.
- Algorithm, network/updater settings, exploration prior, candidate sampling, actual intervention, response-model version, uncertainty and history settings.
- Seed, software dependencies, compute environment, steps/trial count, physical time, assessments and checkpoint hashes.
- Raw outcome and trajectory logs, including failed trials, and scripts/config to regenerate summary tables.

Do not treat synthetic illustrations in the specification as data. Keep the first PoC small enough for debugging and reproducible reruns; only expand after the measurement contract is verified.

## H. Extension to excavation (not part of racing PoC)

Maintain the same scalar-free outcome logging interface. A completed digging/dumping cycle provides time, fuel and payload, including effects of earlier or overlapping operations. Compare like payload/quality and feasible conditions, or explicitly model production and fuel per unit moved. Replace single lap-time frontier metrics with non-dominated performance coverage (e.g. fuel at fixed time targets, hypervolume with a fixed documented reference point) and trial budget. Do not assume human-labeled phases, independent cycles, or a stationary soil state. This is a future test of generality, not a required racing implementation.
