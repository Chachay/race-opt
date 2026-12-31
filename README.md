# race-opt
## Overview
A research framework for autonomous racing focused on optimal control and reinforcement learning.
Built upon and significantly extending ideas from alexliniger/gym-racecar, with modern Gymnasium support, reproducible benchmarking, and real-time telemetry(planned).

![animation](assets/demo.gif)

## Quick start

### Run Samples
```
python examples/run_baseline.py --render matplotlib
python examples/run_mpc.py --render matplotlib
python tools/tune_pure_pursuit_optuna.py
```
## Dependencies
This repository currently includes:
- Environment (envs/) and Pure Pursuit baseline agent (agents/pure_pursuit/)
- Minimal LQR-based MPC agent (agents/mpc/)
- Optional MPC solvers (CasADi) (agents/mpc_casadi/)
- CasADi MPCC (agents/mpcc/)

### Minimal requirements
- Python 3.10+ (recommended)
- NumPy
- Gymnasium
- Matplotlib (only needed for --render matplotlib)

### Optional
- CasADi (for nonlinear MPC and MPCC)
- Optuna (for a parameter tuning)

## Implemented agents

Best of three consecutive laps on the default track (seed 0, 50 ms control period).
The simulator uses the corrected RK4 integrator. Finish times are linearly
interpolated between control steps using cumulative track progress.

| Controller | Best lap | Implementation |
| --- | ---: | --- |
| Pure Pursuit | 11.751 s | [agents/pure_pursuit](agents/pure_pursuit/) |
| LQR MPC | 17.169 s | [agents/mpc](agents/mpc/) |
| CasADi MPC | 11.091 s | [agents/mpc_casadi](agents/mpc_casadi/) |
| **CasADi MPCC** | **9.249 s** | [agents/mpcc](agents/mpcc/) |

Pure Pursuit used `lookahead_m=0.433`, `steer_gain=1.19`, `target_speed=1.85`
and `speed_kp=0.86`. The other controllers used their default configurations.

External reference: GP-augmented MPCC (L. Hewig et al., 2020) reported
9.61 s with noisy sensors. This result was obtained under different conditions
and is not directly comparable.

## Research branch: learning agents

- [PPO](agents/ppo/README.md): standard Stable-Baselines3 baseline with a separate training/deployment interface.
- [TD3](agents/td3/README.md): standard off-policy Stable-Baselines3 baseline with the same task and evaluation contract.
- [Experimental (WIP)](agents/experimental/README.md): planned structured-exploration agents.
- [Research specification](docs/physics-ai/spec.md) and [experiment protocol](docs/physics-ai/experiment-protocol.md).

The existing optimal-control agents and their benchmark table are unchanged.
The learning-agent defaults are provisional and no comparative performance result
has been established.

## Lineage and Acknowledgements
race-opt is heavily inspired by the pioneering work of Alexander Liniger(@alexliniger) to the gym-racecar project.

In particular, this repository builds upon:
- The formulation of autonomous racing as an optimal control problem
- The use of spline-based centerline representations

While race-opt is a ground-up re-architecture and not a direct fork, the conceptual foundations established in gym-racecar are essential to this work.
