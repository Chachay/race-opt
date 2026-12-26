# Physics AI — Exploration Geometry (Race PoC v0.1)

**Status:** research specification; hypotheses are unverified. This document authorizes no change to the simulator or existing controllers. Implementation choices below are provisional and must be tracked separately from the scientific hypotheses.

## 1. Objective

Learn neural feedback control near the performance frontier of a constrained physical system with a limited number of interactions. The controller must learn from its own trials, without a supplied vehicle dynamics model, an optimal racing line, expert demonstrations, or a pre-trained teacher.

For racing, the primary task is to minimize valid lap time. For a future excavator task, the same learning framework should support a vector of cycle outcomes (e.g., elapsed time, fuel and payload), and discovery of non-dominated performance trade-offs under task and physical constraints.

The central hypothesis is that physically useful *changes in motion*, rather than individual instantaneous actuator samples, have learnable temporal and cross-actuator structure. The hypothesis is not that all feasible trajectories are a low-dimensional manifold, that PPO cannot eventually converge, or that the proposed method is already novel compared with safe RL, guided policy search, or latent exploration.

Definitions:
- Performance optimization: find a feasible controller with high task performance.
- Exploration optimization: reduce the number of interactions needed to obtain such a controller.
- Training: exploration and learning are enabled.
- Deploy/assessment: the learned controller is frozen, and exploration is disabled. The number of tasks or laps is a configurable evaluation parameter.

## 2. Mathematical framework

Let \(x_{t+1}=f(x_t,u_t)\), with unknown \(f\), and \(u_t=\pi_\theta(h_t)\), where \(h_t\) is the available observation and optional internal history. A policy and initial condition induce a closed-loop trajectory \(\tau=\mathcal T_f(\pi_\theta)\).

A temporary intervention \(z=(a,L,\xi)\) specifies an anchor/start condition \(a\), a duration \(L\), and a coordinated input perturbation \(\xi\). The corresponding modified behavior is \(\tau_z\). The local closed-loop response is

\[
\delta\tau=\tau_z-\tau_0 \approx \mathcal K_{\theta,c}v,
\]

where \(c\) denotes the intervention context, \(v\) is the residual input sequence, and \(\tau_0\) is a reference rollout under the same policy and matched initial conditions. For smooth continuous-time dynamics over a finite horizon, the linearized state response is an integral operator that is compact under appropriate regularity assumptions. This motivates measuring effective dimension, but does not establish that useful or constraint-feasible directions have low dimension.

Let \(g(\tau)\leq 0\) be task constraints and \(J(\tau)\) a task cost. Locally, \(Dg\,\mathcal K v\) and \(DJ\,\mathcal K v\) characterize constraint and performance responses. A direction may influence performance while leaving an active constraint unchanged to first order. Conversely, a large physical response can be useless or unsafe. No guarantee of finite-amplitude safety follows.

At a failure or near miss, the relevant intervention may precede the observed event substantially. Learn the effect of changing motion at different anchors and durations, rather than assuming failure time equals cause time. Repeated, matched interventions can estimate recoverability within the *tested* intervention family; failure to find a rescue does not establish physical inevitability.

## 3. Integration with race-opt

Preserve the public environment I/O:
- Observation: `[x,y,yaw,vx,vy,yaw_rate,progress]`.
- Action: normalized `[throttle,steer]`, clipped to the existing action range.
- Control period: 50 ms.
- Use public `track_view()`, `step()` and `reset()` only. The learned agent must not read private simulator state, dynamics parameters or future vehicle rollouts.
- The existing agent interface (`reset(env)` and `act(env,obs,info)`) remains compatible with Deploy. A training collector may additionally record transition outcomes and episode termination.
- Reward is defined by the agent/training adapter; the environment's default reward is not overwritten globally.

### 3.1 Canonicalization and preview

For vehicle pose \((p,\psi)\) and track preview points \(\gamma(s+\Delta s_j)\), use

\[
\tilde p_j=R(-\psi)[\gamma(s+\Delta s_j)-p].
\]

Body-frame velocities and yaw rate are already invariant under a common rigid transformation of vehicle and track. Use relative preview geometry (and curvature/width if required) together with body velocities in the controller. Absolute world position and yaw are not controller inputs. Unwrapped progress remains available for task evaluation and anchor management. Preview sampling distances and history size are configurable, fixed before each comparison, and identical for all learning baselines. Future geometry is known; future vehicle states are not.

For comparing motions, use a **fixed common frame at the intervention anchor**, not a different moving frame for each trajectory sample. Align using elapsed time from intervention for local response learning, or common course progress for sector/terminal outcomes. Mask samples unavailable after termination; do not invent a completed trajectory or lap time.

Known rigid-motion invariance is a shared preprocessing method, not a claimed advantage of the proposed exploration algorithm.

### 3.2 Outcome and reward

Record the raw outcome independently of reward:
- Valid completion flag; unwrapped progress and last valid normalized progress.
- Interpolated lap crossing time when a valid lap completes; otherwise lap time is missing.
- Minimum observed constraint margin, failure event, elapsed physical time, and environment steps.
- Observed and applied input sequences (including action clipping).

For the default track, use the same off-track criterion as the environment. A signed center-point margin is \(m=\min(w_L-e_y,w_R+e_y)\). This is not a vehicle-footprint clearance guarantee. Current environment code uses a fixed 0.14 m off-track threshold; arbitrary track widths must not silently produce inconsistent constraints. A step reporting both failure and completion will be treated as invalid in the initial research evaluator unless event ordering is resolved separately.

For a one-lap training task with declared time limit \(T_{\max}\), an initial scalar reward adapter is

\[
S(\tau)=
\begin{cases}
1+(T_{\max}-T_{\mathrm{lap}})/T_{\max}, & \text{valid completion},\\
p_{\mathrm{valid}}, & \text{otherwise}.
\end{cases}
\]

Progress is clipped to the task range, and an invalid crossing is not credited as a completed lap. A stepwise reward can use differences of valid credited progress, plus the completion-time bonus, to telescope to this score when undiscounted. A discount below one changes this exact objective and must be recorded. This score ranks individual outcomes; it does not impose a probabilistic safety guarantee. DNF progress is a provisional cold-start learning signal, not the ultimate objective.

Keep outcome components in history and response learning, so a future multi-objective task need not discard fuel/time/payload information through a prescribed weighted sum.

## 4. Minimum implementable learning loop

A batch holds the reference policy fixed. Start from a randomly initialized neural controller and empty trial history.

1. Obtain an exploration-free reference rollout.
2. Choose candidate intervention anchors from the observed reference prefix, including near failures, near constraints, and randomly selected opportunities. Initially include time scales of 0.1, 0.2, 0.4, 0.8, 1.6 and 3.2 seconds; clip support to available rollout time. No maneuver or manually segmented driving phase is assumed.
3. Sample a temporary residual sequence and execute a trial from the same declared initial condition with the feedback controller active. In deterministic simulations, replay from reset; do not assume arbitrary-state snapshots are available physically.
4. Record actual intervention, resulting observations, raw outcomes, reference and policy version. Use signed response targets relative to the matched reference and appropriate masks for missing results. A terminal failure is an outcome, not a positive safety example.
5. Update a response estimator from the available history, and use it to select the next intervention.
6. Train a candidate feedback controller on useful self-generated trials, then test the candidate without exploration. Accept/reject according to measured task performance. If initial conditions and policy are unchanged, the accepted evaluation can serve as the next reference. Count every physical interaction, including reference, rejected candidates and assessment.
7. Continue until the interaction budget is exhausted.

### 4.1 Residual parameterization (pilot choice)

Use \(u_t=\operatorname{clip}[\pi_\theta(\tilde h_t)+v_z(t)]\), with the residual zero outside its selected window. Within a window, generate a two-channel sequence from a small piecewise-linear temporal basis (initially three knots per control channel), with amplitude and total residual-energy limits. The initial prior samples anchors, duration, direction and amplitude broadly. The learned distribution selects and combines directions; no fixed brake/turn/acceleration sequence is prescribed. Record both commanded residual and the actual difference from the nominal action at the trial state after clipping.

A fixed small basis is an implementation convenience. It limits conclusions to its probed subspace; it must not be used as proof that the full input space is low-dimensional. An explicit larger-probe test is required for that hypothesis.

### 4.2 Response estimator (pilot choice)

Use a regularized local response model with uncertainty rather than assuming a complete vehicle model. One directly implementable option is kernel ridge regression on an intervention feature \((c,L,\xi)\), where \(c\) includes canonical starting state and available reference behavior (nearby canonical observations and nominal control). Use a context/duration similarity kernel multiplied by a linear-plus-quadratic coefficient kernel, so the predicted change is zero at zero intervention and cross-input interactions can be represented. Coefficient normalization, kernel widths, regularization and history cap must be declared in the experiment config.

For observed response matrix \(Y\), Gram matrix \(K\) and query kernel vector \(k_*\),

\[
\hat y_*=k_*^\top(K+\lambda I)^{-1}Y,\qquad
U_*^2=\max(0,k_{**}-k_*^\top(K+\lambda I)^{-1}k_*).
\]

Use separate/masked fits for trajectory differences and outcome components as necessary. Record score difference as an auxiliary scalar for initial racing acquisition; it is not a substitute for retaining raw outcomes. The uncertainty expression is an acquisition heuristic unless its probabilistic assumptions are established.

Context conditioning and policy-version metadata are essential: old responses may become invalid as the controller changes. Compare a current-policy-only fit against a context-conditioned, recent-history fit. Do not assume complete independence of exploration knowledge from the policy.

### 4.3 Exploration update (pilot choice)

Draw a finite candidate pool from the multiscale prior \(q_0\). For each candidate, estimate expected positive score improvement and an uncertainty/exploration term. Sample with a normalized softmax over their acquisition values and retain a nonzero prior sampling probability. This makes the relative probability of anchors, time scales and input directions depend on observations rather than merely changing one scalar noise amplitude. For simulation PoC, failures are allowed, logged and counted; no real-world safety certification is implied.

An exploration candidate is valuable ultimately if its collected experience improves the subsequent exploration-free controller within budget. Immediate trial benefit is an initial proxy. Later compare direct learning-progress credit, e.g. the verified change in assessment score after the batch, against this proxy.

### 4.4 Controller update (pilot choice)

Use self-imitation of better actual trials as a first implementation, not an external expert or an inferred “optimal” trajectory:
\[
\mathcal L_\pi=\sum_i[S_i-S_0]_+\sum_t \|\pi_\theta(\tilde h_{i,t})-u_{i,t}\|^2
+\lambda_\pi\mathcal L_{\rm preserve}.
\]
Use the actual applied actions as targets. The preserve term regularizes unnecessary changes to baseline behavior. A candidate's score is not assumed to survive distillation: verify by a fresh exploration-free rollout; reject if not improved on the declared assessment. The pilot may fail to bootstrap from random policies and may overfit one initial condition. These are testable limitations.

This changes the controller updater relative to standard PPO. Hold the updater fixed when comparing exploration methods, and include separately tuned PPO as an end-to-end benchmark. Do not use uncorrected PPO likelihood ratios for correlated latent interventions; a future PPO-compatible update must account for the actual sampling distribution.

## 5. Deploy and generalization

Deploy uses only the frozen control network and shared canonical observation adapter. No interventions, fitting, history-based learning, or policy updates are permitted. The evaluator accepts any positive desired lap count (e.g. 1, 3 or 10), preserves the state between consecutive laps, and reports individual valid lap times, best/mean/median, number completed, failure and timeout status. Incomplete requested runs are not silently counted as successful. Compare best lap only at matched lap counts and report reliability alongside it.

Consecutive laps test generalization to policy-induced entering conditions. They are not independent samples of externally varied initial conditions. Separate held-out initial-state/course tests are needed. Neither training objective nor neural architecture is hard-coded to a particular deployment lap count.

## 6. Research boundaries

Prior concepts overlap strongly with GPS under unknown dynamics (Levine & Abbeel, 2014), LASER, DADS, Lattice, Safe RL/ATACOM, and task-optimal exploration. The present specification is a falsifiable synthesis, not a claim of priority. Compare learned structure against fixed correlated exploration and local model/optimization alternatives before attributing any improvement to the proposed principle.

See [experiment protocol](experiment-protocol.md) for the initial tests and reporting requirements.
