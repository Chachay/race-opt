
"""
CasADi MPCC (Model Predictive Contouring Control) with a substepped bicycle-model predictor.

obs assumption: [x, y, yaw, vx, vy, rr, progress]
action: [throttle, steer_norm] in [-1, 1]

Key differences vs tracking MPC:
- optimize progress 's' explicitly, with control 'sdot'
- objective uses contouring/lag errors based on track tangent/normal
- trust-region on s to stabilize nonconvexity (use your params["s_trust_region"])
"""

from dataclasses import dataclass
import json
import math
import os
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

import numpy as np

try:
  import casadi as ca
except Exception:
  ca = None

base_path = Path(__file__).resolve().parent.parent.parent / "core" / "params"
def load_param(file_name):
  with open(os.path.join(base_path, file_name + ".json")) as json_file:
    return json.load(json_file)

def wrap_to_pi(a: float) -> float:
  return (a + math.pi) % (2.0 * math.pi) - math.pi

@dataclass
class MPCCConfig:
  N: int = 20
  dt: float = 0.05

  # bounds
  delta_max: float = 1.0
  throttle_min: float = -1.0
  throttle_max: float = 1.0
  sdot_min: float = 0.1
  sdot_max: float = 6.0

  # weights
  w_contour: float = 50.0
  w_lag: float = 5.0
  w_epsi: float = 1.0
  w_vx: float = 0.4
  w_u: float = 0.05
  w_du: float = 1.0
  w_progress: float = 0.3   # maximize progress => minimize(-w_progress*sdot)

  # reference speed shaping (optional)
  vx_ref: float = 5.0
  a_lat_max: float = 3.0     # curvature-based cap

  # solver
  ipopt_max_iter: int = 120
  ipopt_tol: float = 1e-3
  warm_start: bool = True
  rk4_substeps: int = 4

class CasadiMPCC:
  """
  Multiple shooting MPCC:
    State  X_k = [x, y, psi, vx, vy, r, s]
    Input  U_k = [thr, delta, sdot]
  """
  def __init__(self, params: Dict[str, float], cfg: MPCCConfig, track_view):
    if ca is None:
      raise RuntimeError("CasADi is not available. Install with: pip install casadi")
    self.p = load_param("model") if params is None else dict(params)
    self.cfg = cfg
    self.tv = track_view
    self.L = float(track_view.L)

    self._solver = None
    self._lbz = None
    self._ubz = None
    self._lbg = None
    self._ubg = None

    self._nX = 7 * (cfg.N + 1)
    self._nU = 3 * cfg.N
    self._nz = self._nX + self._nU

    self._z_prev: Optional[np.ndarray] = None
    self._u_prev: Optional[np.ndarray] = None

    self._last_plan: Optional[Dict[str, np.ndarray]] = None
    self._build_solver()

  @staticmethod
  def _smooth_sign(x, k=20.0):
    return ca.tanh(k * x)

  @staticmethod
  def _tire_lat(alpha, B, C, D):
    return D * ca.sin(C * ca.atan(B * alpha))

  @staticmethod
  def _yaw_err(a):
    return ca.atan2(ca.sin(a), ca.cos(a))

  def _build_solver(self) -> None:
    N = self.cfg.N
    dt = float(self.cfg.dt)

    if N < 1 or self.cfg.rk4_substeps < 1 or dt <= 0:
      raise ValueError("N, rk4_substeps and dt must be positive")
    # Optimize dimensionless coordinates; keep bounds and cached plans in SI.
    sx = np.array([2., 2., 1., 3., 1., 5., self.L])
    su = np.array([1., self.cfg.delta_max, 3.])
    self._scale = np.r_[np.tile(sx, N + 1), np.tile(su, N)]
    Z = ca.SX.sym("Z", self._nz)
    z = Z * self._scale
    X = ca.reshape(z[:self._nX], 7, N + 1)
    U = ca.reshape(z[self._nX:], 3, N)
    # Initial state, stage references, then previous physical input and validity.
    P = ca.SX.sym("P", 7 + 10 * (N + 1) + 3)

    # model params (match sim_model.py)
    m = float(self.p["m"])
    Iz = float(self.p["Iz"])
    lf = float(self.p["lf"])
    lr = float(self.p["lr"])
    Cm1 = float(self.p["Cm1"])
    Cm2 = float(self.p["Cm2"])
    Cr0 = float(self.p["Cr0"])
    Cr2 = float(self.p["Cr2"])
    Bf = float(self.p["Bf"])
    Cf = float(self.p["Cf"])
    Df = float(self.p["Df"])
    Br = float(self.p["Br"])
    Cr = float(self.p["Cr"])
    Dr = float(self.p["Dr"])

    def f(x, u):
      # x: [x,y,psi,vx,vy,r,s], u:[thr,delta,sdot]
      px, py, psi, vx, vy, rr, ss = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
      thr, delta, sdot = u[0], u[1], u[2]

      # Low-speed regularization for slip angles only.
      vx_eff = ca.fmax(vx, float(self.p["vx_zero"]))
      alpha_f = ca.atan2(vy + lf * rr, vx_eff) - delta
      alpha_r = ca.atan2(vy - lr * rr, vx_eff)

      # lateral forces with MINUS sign (matches sim_model.py)
      Ffy = -self._tire_lat(alpha_f, Bf, Cf, Df)
      Fry = -self._tire_lat(alpha_r, Br, Cr, Dr)

      # Smooth the longitudinal friction sign near zero speed.
      # Frx = Cm1*u - Cm2*u*vx - Cr0*sign(vx) - Cr2*vx^2
      sign_v = self._smooth_sign(vx)
      Frx = (Cm1 * thr) - (Cm2 * thr * vx) - (Cr0 * sign_v) - (Cr2 * vx * vx)

      # body dynamics (matches sim_model.py)
      vx_dot = (vy * rr) + (Frx - Ffy * ca.sin(delta)) / m
      vy_dot = (-vx * rr) + (Fry + Ffy * ca.cos(delta)) / m
      r_dot  = (Ffy * lf * ca.cos(delta) - Fry * lr) / Iz

      # world kinematics
      x_dot = vx * ca.cos(psi) - vy * ca.sin(psi)
      y_dot = vx * ca.sin(psi) + vy * ca.cos(psi)
      psi_dot = rr

      # progress
      s_dot = sdot

      return ca.vertcat(x_dot, y_dot, psi_dot, vx_dot, vy_dot, r_dot, s_dot)

    # Fixed input over the entire control interval. Reuse the same map
    # when extending a shifted solution or rolling out a cold start.
    x = ca.SX.sym("state", 7)
    u = ca.SX.sym("input", 3)
    h = dt / self.cfg.rk4_substeps
    y = x
    for _ in range(self.cfg.rk4_substeps):
      k1 = f(y, u)
      k2 = f(y + h*k1/2, u)
      k3 = f(y + h*k2/2, u)
      k4 = f(y + h*k3, u)
      y = y + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
    self._step = ca.Function("mpcc_step", [x, u], [y])

    # constraints and objective
    g = []
    obj = 0

    # initial state constraint
    x0 = P[0:7]
    g.append((X[:, 0] - x0) / sx)

    wC = float(self.cfg.w_contour)
    wL = float(self.cfg.w_lag)
    wE = float(self.cfg.w_epsi)
    wV = float(self.cfg.w_vx)
    wU = float(self.cfg.w_u)
    wDU = float(self.cfg.w_du)
    wP = float(self.cfg.w_progress)

    # ------------------------------------------------------------
    # Soft track boundary (approx) using contouring error eC
    # Similar intent to nmpc_sim.py inequality:
    #   (x-a)^2 + (y-b)^2 - R_in^2 <= 0  (distance from center bounded)
    # Here: penalize violation of |eC| <= w_half - margin
    # ------------------------------------------------------------
    w_wall = float(self.p.get("w_wall", 1000.0))
    w_half = float(self.p.get("track_half_width", min(self.p.get("R_in", 0.14), self.p.get("R_out", 0.14))))
    margin = float(self.p.get("track_margin", 0.01))
    eC_lim = max(1e-6, w_half - margin)

    for k in range(N):
      xk = X[:, k]
      uk = U[:, k]
      xk1 = X[:, k + 1]

      # ref from P: xr,yr,psir,tx,ty,nx,ny,vxr,sr,kappa
      base = 7 + 10 * k
      xr = P[base + 0]; yr = P[base + 1]; psir = P[base + 2]
      tx = P[base + 3]; ty = P[base + 4]
      nx = P[base + 5]; ny = P[base + 6]
      vxr = P[base + 7]
      sr = P[base + 8]; kappa = P[base + 9]

      # dynamics
      g.append((xk1 - self._step(xk, uk)) / sx)

      # contouring / lag error
      ds = (xk[6] - sr)
      x_virt = xr + tx * ds
      y_virt = yr + ty * ds
      phi_virt = psir + kappa * ds

      sin_phi = ca.sin(phi_virt)
      cos_phi = ca.cos(phi_virt)

      eC = -sin_phi * (x_virt - xk[0]) + cos_phi * (y_virt - xk[1])
      eL =  cos_phi * (x_virt - xk[0]) + sin_phi * (y_virt - xk[1])

      vwx = xk[3]*ca.cos(xk[2]) - xk[4]*ca.sin(xk[2])
      vwy = xk[3]*ca.sin(xk[2]) + xk[4]*ca.cos(xk[2])
      v_t = vwx*tx + vwy*ty

      w_vtheta = float(self.p.get("w_vtheta", 80.0)) # weight for velocity alignment with track tangent
      obj += w_vtheta * (uk[2] - v_t) * (uk[2] - v_t)

      epsi = self._yaw_err(xk[2] - psir)
      evx = xk[3] - vxr

      # soft boundary on contouring error (start penalizing BEFORE the limit)
      # ratio = |eC| / eC_lim
      # penalty activates around ratio > r0 (e.g., 0.85)
      r0 = float(self.p.get("wall_ratio_start", 0.85))
      ratio = ca.fabs(eC) / eC_lim
      # smooth hinge: max(0, ratio - r0)^2
      slack = ca.fmax(0.0, ratio - r0)
      obj += w_wall * (slack * slack) * (eC_lim * eC_lim)

      obj += wC * (eC * eC) + wL * (eL * eL) + wE * (epsi * epsi) + wV * (evx * evx)

      # input cost
      obj += wU * (uk[0] * uk[0] + uk[1] * uk[1])

      # progress reward: maximize sdot
      obj += -wP * uk[2]

      # smoothness
      if k == 0:
        # Only throttle and steering are applied to the physical car.
        obj += P[-1] * wDU * ca.sumsqr(uk[:2] - P[-3:-1])
      else:
        duk = uk - U[:, k - 1]
        obj += wDU * (duk[0]*duk[0] + duk[1]*duk[1] + 0.2*duk[2]*duk[2])

    # terminal cost
    baseN = 7 + 10 * N
    xrN = P[baseN + 0]; yrN = P[baseN + 1]; psirN = P[baseN + 2]
    txN = P[baseN + 3]; tyN = P[baseN + 4]
    nxN = P[baseN + 5]; nyN = P[baseN + 6]
    vxrN = P[baseN + 7]
    srN = P[baseN + 8]; kappaN = P[baseN + 9]

    dsN = (X[6, N] - srN)
    x_virtN = xrN + txN * dsN
    y_virtN = yrN + tyN * dsN
    phi_virtN = psirN + kappaN * dsN
    sin_phiN = ca.sin(phi_virtN)
    cos_phiN = ca.cos(phi_virtN)

    eCN = -sin_phiN * (x_virtN - X[0, N]) + cos_phiN * (y_virtN - X[1, N])
    eLN =  cos_phiN * (x_virtN - X[0, N]) + sin_phiN * (y_virtN - X[1, N])
    epsiN = self._yaw_err(X[2, N] - psirN)
    evxN = X[3, N] - vxrN

    # terminal soft boundary
    r0 = float(self.p.get("wall_ratio_start", 0.85))
    ratioN = ca.fabs(eCN) / eC_lim
    slackN = ca.fmax(0.0, ratioN - r0)
    obj += w_wall * (slackN * slackN) * (eC_lim * eC_lim)

    obj += wC*(eCN*eCN) + wL*(eLN*eLN) + wE*(epsiN*epsiN) + wV*(evxN*evxN)

    g = ca.vertcat(*g)

    nlp = {"x": Z, "f": obj, "g": g, "p": P}

    opts = {
      "ipopt.print_level": 0,
      "ipopt.sb": "yes",
      "print_time": 0,
      "ipopt.max_iter": int(self.cfg.ipopt_max_iter),
      "ipopt.tol": float(self.cfg.ipopt_tol),
    }
    self._solver = ca.nlpsol("solver", "ipopt", nlp, opts)

    # bounds
    lbz = np.full(self._nz, -np.inf, dtype=float)
    ubz = np.full(self._nz,  np.inf, dtype=float)

    # vx >= 0
    for k in range(N + 1):
      lbz[7 * k + 3] = 0.0


    # input bounds
    nX = self._nX
    for k in range(N):
      idx_thr = nX + 3 * k + 0
      idx_del = nX + 3 * k + 1
      idx_sdot = nX + 3 * k + 2
      lbz[idx_thr] = float(self.cfg.throttle_min)
      ubz[idx_thr] = float(self.cfg.throttle_max)
      lbz[idx_del] = -float(self.cfg.delta_max)
      ubz[idx_del] =  float(self.cfg.delta_max)
      lbz[idx_sdot] = float(self.cfg.sdot_min)
      ubz[idx_sdot] = float(self.cfg.sdot_max)

    lbg = np.zeros(7 + 7 * N, dtype=float)
    ubg = np.zeros(7 + 7 * N, dtype=float)

    self._lbz, self._ubz = lbz, ubz
    self._lbg, self._ubg = lbg, ubg

  def _vx_ref_from_curvature(self, kappa: float) -> float:
    # optional curvature-based speed cap
    v = float(self.cfg.vx_ref)
    kk = abs(float(kappa))
    if kk > 1e-9:
      v = min(v, math.sqrt(float(self.cfg.a_lat_max) / kk))
    return v

  def _pack_P(self, x0: np.ndarray, s_seq: np.ndarray) -> np.ndarray:
    N = self.cfg.N
    P = np.zeros(7 + 10 * (N + 1) + 3, dtype=float)
    if self._u_prev is not None:
      P[-3:-1] = self._u_prev[:2]
      P[-1] = 1.0
    P[0:7] = x0

    # sample_center returns tx,ty,nx,ny in your env
    c = self.tv.sample_center(s_seq)
    xr = np.asarray(c["x"], dtype=float).reshape(-1)
    yr = np.asarray(c["y"], dtype=float).reshape(-1)
    psir = np.unwrap(np.asarray(c["yaw"], dtype=float).reshape(-1))
    tx = np.asarray(c["tx"], dtype=float).reshape(-1)
    ty = np.asarray(c["ty"], dtype=float).reshape(-1)
    nx = np.asarray(c["nx"], dtype=float).reshape(-1)
    ny = np.asarray(c["ny"], dtype=float).reshape(-1)
    kappa = np.asarray(c["kappa"], dtype=float).reshape(-1)

    vxr = np.array([self._vx_ref_from_curvature(kappa[i]) for i in range(N + 1)], dtype=float)

    for k in range(N + 1):
      base = 7 + 10 * k
      P[base + 0] = xr[k]
      P[base + 1] = yr[k]
      P[base + 2] = psir[k]
      P[base + 3] = tx[k]
      P[base + 4] = ty[k]
      P[base + 5] = nx[k]
      P[base + 6] = ny[k]
      P[base + 7] = vxr[k]
      P[base + 8] = s_seq[k]
      P[base + 9] = kappa[k]

    return P

  def _initial_guess(self, x0):
    N = self.cfg.N
    if self.cfg.warm_start and self._z_prev is not None:
      old_x = self._z_prev[:self._nX].reshape(N + 1, 7)
      old_u = self._z_prev[self._nX:].reshape(N, 3)
      X = np.empty_like(old_x)
      U = np.vstack((old_u[1:], old_u[-1]))
      X[:-1] = old_x[1:]
      # Keep progress continuous across the finish line and anchor the
      # entire trust region to the measured progress, even after a jump.
      X[:-1, 6] += x0[6] - X[0, 6]
      X[:-1, 2] += 2*np.pi * round((x0[2] - X[0, 2]) / (2*np.pi))
      X[0] = x0
      X[-1] = self._step(X[-2], U[-1]).full().ravel()
    else:
      X = np.empty((N + 1, 7))
      X[0] = x0
      speed = np.clip(x0[3], self.cfg.sdot_min, self.cfg.sdot_max)
      U = np.tile([0.3, 0., speed], (N, 1))
      for k in range(N):
        X[k+1] = self._step(X[k], U[k]).full().ravel()
    return np.r_[X.ravel(), U.ravel()]

  def solve(self, x0: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    N = self.cfg.N
    tr = float(self.p.get("s_trust_region", 0.1))
    x0 = x0.copy()
    x0[3] = max(x0[3], 0.)
    guess = self._initial_guess(x0)
    s_seq = guess[6:self._nX:7]
    P = self._pack_P(x0, s_seq)
    lbz, ubz = self._lbz.copy(), self._ubz.copy()
    # X0 is already fixed by equality. Only constrain future progress.
    lbz[13:self._nX:7] = s_seq[1:] - tr
    ubz[13:self._nX:7] = s_seq[1:] + tr
    arg = {"p": P, "lbx": lbz / self._scale, "ubx": ubz / self._scale,
           "lbg": self._lbg, "ubg": self._ubg, "x0": guess / self._scale}

    sol = self._solver(**arg)
    stats = self._solver.stats()
    status = str(stats.get("return_status", "unknown"))
    iters = int(stats.get("iter_count", 0))
    ok = status in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
    if not ok:
      self._z_prev = None
      self._last_plan = None

      if self._u_prev is not None:
        return self._u_prev.copy(), {"ok": False, "status": status, "iters": iters, "reset": True}

      return np.array([0.0, 0.0, 0.0], dtype=float), {"ok": False, "status": status, "iters": iters, "reset": True}

    z = np.array(sol["x"]).reshape(-1) * self._scale
    self._z_prev = z.copy()

    # Predicted progress in meters
    s_pred = np.array([z[7 * k + 6] for k in range(N + 1)], dtype=float)

    # first control
    nX = self._nX
    thr0 = float(z[nX + 0])
    del0 = float(z[nX + 1])
    sdot0 = float(z[nX + 2])

    # --- DEBUG LOG (k=0) -------------------------------------------------
    # Print: eC, eL, delta0, sdot0, vx  (for diagnosing early-turn / off-track)
    if bool(self.p.get("debug_mpcc", False)):
      try:
        # Predicted state at k=0 from solution z
        x0_sol = float(z[0])
        y0_sol = float(z[1])
        psi0_sol = float(z[2])
        vx0_sol = float(z[3])
        vy0_sol = float(z[4])
        r0_sol  = float(z[5])
        s0_sol  = float(z[6])

        # Track reference at s0
        c0 = self.tv.sample_center(np.array([s0_sol], dtype=float))
        xr = float(np.asarray(c0["x"]).reshape(-1)[0])
        yr = float(np.asarray(c0["y"]).reshape(-1)[0])
        psir = float(np.asarray(c0["yaw"]).reshape(-1)[0])
        tx = float(np.asarray(c0["tx"]).reshape(-1)[0])
        ty = float(np.asarray(c0["ty"]).reshape(-1)[0])
        nx = float(np.asarray(c0["nx"]).reshape(-1)[0])
        ny = float(np.asarray(c0["ny"]).reshape(-1)[0])
        kappa = float(np.asarray(c0.get("kappa", 0.0)).reshape(-1)[0])

        sr = s0_sol
        ds = (s0_sol - sr)  # = 0.0

        x_virt = xr + tx * ds
        y_virt = yr + ty * ds
        phi_virt = psir + kappa * ds

        sin_phi = math.sin(phi_virt)
        cos_phi = math.cos(phi_virt)

        eC0 = -sin_phi * (x_virt - x0_sol) + cos_phi * (y_virt - y0_sol)
        eL0 =  cos_phi * (x_virt - x0_sol) + sin_phi * (y_virt - y0_sol)

        print(
          f"[MPCC k0] eC={eC0:+.4f} eL={eL0:+.4f} "
          f"delta0={del0:+.4f} sdot0={sdot0:+.3f} vx={vx0_sol:+.3f}"
        )
        print(f"[SOLVE] u0=({thr0:+.4f},{del0:+.4f},{sdot0:+.4f}) ok={ok} status={status} iters={iters}")
      except Exception as ex:
        print(f"[MPCC k0] debug failed: {ex}")
    # ---------------------------------------------------------------------
    Xflat = z[: self._nX]
    X = Xflat.reshape((7, N + 1), order="F")
    plan = {
        "x": X[0, 1:].copy(),
        "y": X[1, 1:].copy(),
    }
    self._last_plan = plan

    u0 = np.array([thr0, del0, sdot0], dtype=float)
    self._u_prev = u0.copy()

    return np.array([thr0, del0, sdot0], dtype=float), {"ok": True, "status": status, "iters": iters, "s_pred": s_pred}

class CasadiMPCCAgent:
  def __init__(self, params: Dict[str, float] = None, cfg: MPCCConfig = None):
    if ca is None:
      raise RuntimeError("CasADi is not available. Install with: pip install casadi")
    self.params = load_param("model") if params is None else dict(params)
    self.cfg = MPCCConfig() if cfg is None else cfg
    self._tv = None
    self._L = None
    self.last_diag = None
    self._mpcc: Optional[CasadiMPCC] = None

  def reset(self, env, obs=None, info=None):
    self.last_diag = None
    self._tv = env.track_view()
    self._L = float(self._tv.L)
    self._mpcc = CasadiMPCC(self.params, self.cfg, self._tv)

    def _draw_overlay(ax, ctx: Dict[str, Any]):
      plan = getattr(self._mpcc, "_last_plan", None)
      if not plan:
        return
      x = np.asarray(plan["x"])
      y = np.asarray(plan["y"])
      ax.plot(x, y, "g-", linewidth=2)
      #ax.plot(x, y, "o", markersize=3)

    if hasattr(env, "set_render_callback"):
      env.set_render_callback(_draw_overlay)

  def act(self, env, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
    if self._mpcc is None:
      self.reset(env, obs, info)

    # obs: [x, y, yaw, vx, vy, rr, progress] 
    x, y, yaw, vx, vy, rr, progress = map(float, obs)

    # initial s from progress
    s0 = progress * self._L

    x0 = np.array([x, y, yaw, vx, vy, rr, s0], dtype=float)
    u0, self.last_diag = self._mpcc.solve(x0)

    thr = float(np.clip(u0[0], self.cfg.throttle_min, self.cfg.throttle_max))
    delta = float(np.clip(u0[1], -self.cfg.delta_max, self.cfg.delta_max))

    steer = float(np.clip(delta / self.cfg.delta_max, -1.0, 1.0))
    return np.array([thr, steer], dtype=np.float32)

if __name__ == "__main__":
  import sys
  REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
  if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
  from envs.race_env import RacingEnvBase
  from tools.runner import run_episode, RunConfig

  env = RacingEnvBase()
  agent = CasadiMPCCAgent(None, MPCCConfig(N=20, dt=0.05))

  metrics = run_episode(env, agent, RunConfig(
    max_steps=5000,
    max_laps=3,
    render="matplotlib",
    seed=0,
    reset_on_done=False,
  ))
  print("best_lap_time:", metrics.get("best_lap_time"))
  env.close()
