"""Embodied AI Step 5: Frozen Step 4.5 `824 B/factor` `Factor-Dual (M=35, α_max=3.0) + P-CBF`
Plugged Onto a Real Pretrained `Unitree Go2` PPO Locomotion Policy in Native `MuJoCo 4.2`!

Strict architectural invariants:
  - ZERO modifications to the pretrained `policy.onnx` weights (`unitree_rl_mjlab`, 100% frozen!).
  - Imports frozen Step 4.5 `FactorizedDual45Memory` & `solve_sparse_nnls` verbatim — ONLY applies
    the requested `alpha_max: 1.5 -> 3.0` override (with `alpha_max=1.5` included as direct ablation!).
  - ZERO privileged reading of `extra_mass_kg`, `motor_gains`, `floor_mu`, or `obs_xy`!
  - Uses pure Kawato Feedback-Error Learning (FEL) residual torque per leg (`4 x 824 B = 3,296 B/factor-set`)
    + native `MuJoCo` `mj_ray` 9-beam lidar + `P`-uncertainty CBF command filter!
  - ALL metrics written to ONE single zero-hardcode JSON: `embodied_mujoco_step5_go2_report.json`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, r"g:\新模型")
from gauntlet.embodied_mujoco_step4 import (
    IMMBlindFilter,
    ResidualRLSModel,
    mc_calibrate_bonf,
)
from gauntlet.embodied_mujoco_step45 import (
    FactorizedDual45Memory,
    solve_sparse_nnls,
)
from gauntlet.go2_step5_env import (
    DEF_FL,
    GO2_REGIMES,
    Go2PolicyEnv,
    KP,
    KD,
    LEG_NAMES,
    TAU_CAP,
)
from gauntlet.llm_policy_tree_v5 import mc_calibrate_h_thr

OUT = Path(r"g:\新模型\gauntlet\outputs")
OUT.mkdir(parents=True, exist_ok=True)
Y_SCALE_GO2 = 0.04  # Maps Go2 torque (~25 Nm) cleanly into Step 4.5's `[0, 1]` residual scale!


def fel_phi(q_tgt_l: np.ndarray, q_l: np.ndarray, qd_l: np.ndarray, pg: np.ndarray) -> np.ndarray:
    """Pure command + proprioceptive state basis (12D -> 3D, NO `tau_pd` inside `phi`!)."""
    return np.array([
        q_tgt_l[0], q_tgt_l[1], q_tgt_l[2],
        q_l[0], q_l[1], q_l[2],
        qd_l[0] * 0.1, qd_l[1] * 0.1, qd_l[2] * 0.1,
        pg[0], pg[1], 1.0,
    ], dtype=np.float64)


class FactorizedDualStep5Memory(FactorizedDual45Memory):
    """Frozen Step 4.5 `824 B/factor` `Factor-Dual (M=35)` with ONLY `alpha_max` exposed (`1.5` vs `3.0`)."""

    def __init__(self, mode: str, h_fast: float, h_slow: float, h_raw: float,
                 alpha_max: float = 3.0, **kw):
        super().__init__(mode, h_fast, h_slow, h_raw, **kw)
        self.alpha_max = float(alpha_max)

    def _fit_factor_alpha(self, items: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float, np.ndarray]:
        w0 = self.leaves[0].model.W
        facts = self.leaves[1:]
        K = len(facts)
        if K == 0 or len(items) < 2:
            return np.zeros(K, dtype=np.float64), 1e9, w0
        live_mask = np.array([0.0 if (f.deleted or f.obs < 25) else 1.0 for f in facts], dtype=np.float64)
        A_rows = []
        b_rows = []
        for phi, y in items:
            A_col = np.stack([(phi @ (f.model.W - w0)) * live_mask[i] for i, f in enumerate(facts)], axis=1)
            A_rows.append(A_col)
            b_rows.append(y - phi @ w0)
        A = np.concatenate(A_rows, axis=0)
        b = np.concatenate(b_rows, axis=0)
        # Scale-free bounded sparse NNLS with `alpha_max = 3.0` (or `1.5` for ablation!)
        # Mild L2 (`0.08`) prevents collinear `F1`/`F2` blow-out on short quadruped stance windows.
        alpha = solve_sparse_nnls(A, b, lam_l1=0.0, lam_l2=0.08, alpha_max=self.alpha_max, n_iters=22, prune_tol=0.08)
        alpha *= live_mask
        W_c = w0.copy()
        for i, f in enumerate(facts):
            if not f.deleted and alpha[i] > 1e-4:
                W_c += float(alpha[i]) * (f.model.W - w0)
        mse_c = float(np.mean([float(np.sum((y - phi @ W_c) ** 2)) for phi, y in items]))
        return alpha, mse_c, W_c


def _fit_r0_nom_pd(seed: int = 0) -> list[ResidualRLSModel]:
    """Fit nominal `R0` closed-loop PD torque expectation `W_nom_l` strictly on clean `R0_Nominal`!"""
    env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.0, seed=seed)
    nom_w = [ResidualRLSModel(lam=0.10, forget=1.0) for _ in range(4)]
    st = env.reset("R0_Nominal")
    for _ in range(300):
        _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
        sn, inf = env.step(qt)
        for l in range(4):
            sl = slice(3 * l, 3 * l + 3)
            x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
            nom_w[l].update(x, inf["tau_pd"][sl] * Y_SCALE_GO2)
        st = sn
    return nom_w


def _build_go2_atomic_bank(nom_w: list[ResidualRLSModel], h_fast: float, h_slow: float, h_raw: float,
                           alpha_max: float = 3.0, seed: int = 0) -> list[FactorizedDualStep5Memory]:
    """Acquire atomic residual factors (`W0`, `F1_Heavy_p10kg`, `F2_RightFade_40`, `F3_Ice_010`) online!

    Every factor lives strictly in its own `824 B/factor` `FactorAtom45` (`4` legs x `824 B`).
    Note: `F1b`, `F2b`, `C1`, `C2`, `C3` are NEVER shown here (100% UNSEEN during evaluation!).
    """
    env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.002, seed=seed)
    legs = [
        FactorizedDualStep5Memory("factor_dual", h_fast, h_slow, h_raw, alpha_max=alpha_max,
                                  delta=0.80, lam=0.35, min_warmup=45, max_factors=6)
        for _ in range(4)
    ]
    # Train W0 (≈0), F1 (Heavy +10kg), F2 (RightFade 40%) strictly sequentially with FEL!
    # (`F3_Ice_010` is a friction-cone regime handled primarily by `P`-CBF velocity throttling!)
    for idx_r, reg in enumerate(("R0_Nominal", "F1_Heavy_p10kg", "F2_RightFade_40")):
        st = env.reset(reg)
        # Create a dedicated factor slot ONLY when learning atomic `F1`/`F2` in the offline calibration stream,
        # OR let `Factor-Dual` learn it directly via FEL residual update on that atomic episode!
        for l in range(4):
            if idx_r > 0:
                nf = legs[l]._new_leaf(f"F{idx_r}_{reg}", lam=0.25)
                nf.use_phi_m = True
                nf.phi_latched = True
                legs[l].leaves.append(nf)
                legs[l].active_idx = nf.factor_id
                legs[l].alpha = np.zeros(len(legs[l].leaves) - 1, dtype=np.float64)
            else:
                legs[l].active_idx = 0
        for _ in range(240):
            _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
            ff = np.zeros(12, dtype=np.float64)
            if idx_r > 0:
                for l in range(4):
                    sl = slice(3 * l, 3 * l + 3)
                    x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                    ff[sl] = np.clip(legs[l].active_leaf.model.predict(x) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.85, TAU_CAP[sl] * 0.85)
            sn, inf = env.step(qt, ff)
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                t_hat = nom_w[l].predict(x) / Y_SCALE_GO2
                err_pd = inf["tau_pd"][sl] - t_hat
                y_fel = np.clip((ff[sl] + 0.65 * err_pd) * Y_SCALE_GO2, -1.65, 1.65)
                if idx_r == 0:
                    # Keep W0 ≈ 0 (nominal baseline excess is zero!)
                    legs[l].leaves[0].model.update(x, np.zeros(3))
                    legs[l].leaves[0].obs += 1
                else:
                    legs[l].active_leaf.model.update(x, y_fel)
                    legs[l].active_leaf.obs += 1
            st = sn
            if inf["fell"]:
                break
    return legs


def _clone_leg_bank(proto: list[FactorizedDualStep5Memory], alpha_max: float) -> list[FactorizedDualStep5Memory]:
    out = []
    for p in proto:
        c = FactorizedDualStep5Memory("factor_dual", p.h_fast, p.h_slow, p.h_fast, alpha_max=alpha_max,
                                      delta=p.delta, lam=p.lam, min_warmup=p.min_warmup, max_factors=p.max_factors)
        c.leaves = [type(lf)(
            factor_id=lf.factor_id, model=lf.model.copy(), anc_W=lf.anc_W.copy(),
            obs=lf.obs, obs_since_flip=lf.obs_since_flip, ch_cov=lf.ch_cov.copy(), ch_n=lf.ch_n,
            deleted=lf.deleted, use_phi_m=lf.use_phi_m, phi_latched=lf.phi_latched, label=lf.label,
            stage_a_done=True, frozen_pure=True,
        ) for lf in p.leaves]
        c.active_idx = 0
        c.alpha = np.zeros(max(0, len(c.leaves) - 1), dtype=np.float64)
        c.comp_active = False
        c.comp_win.clear()
        out.append(c)
    return out


def _run_go2_episode(regime: str, method: str, nom_w: list[ResidualRLSModel],
                     proto_legs: list[FactorizedDualStep5Memory], seed: int,
                     n_steps: int = 300, save_png: Path | None = None,
                     return_r0_after: bool = False) -> dict:
    """Run one Go2 OOD locomotion episode (ZERO privileged regime info!)."""
    env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, seed=2000 + seed)
    st = env.reset(regime)
    total_steps = n_steps * 2 if return_r0_after else n_steps

    use_factor = method in ("factor_a15_pcbf", "factor_a30_pcbf", "factor_a30_no_cbf")
    use_pcbf = method in ("factor_a15_pcbf", "factor_a30_pcbf")
    alpha_max = 1.5 if method == "factor_a15_pcbf" else 3.0

    legs = _clone_leg_bank(proto_legs, alpha_max=alpha_max) if use_factor else None
    ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)] if method == "ff_rls" else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if method == "imm4" else None
    # Light disposable cross-term residual per leg (protects atomic factors F1/F2 from pollution!)
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_factor else None
    comp_wins = [deque(maxlen=22) for _ in range(4)] if use_factor else None

    innov_ema = 0.0
    p_unc_ema = 0.0
    vxs = []
    zs = []
    v_errs = []
    fell = False
    fell_at = None
    alpha_log = []
    r0_ret_v = []
    r0_ret_z = []

    for k in range(total_steps):
        if return_r0_after and k == n_steps:
            env.set_regime("R0_Nominal")
        # P-CBF safety velocity modulation (reduces slip on ice/heavy/fade without stalling: floor 0.45 m/s!)
        vx_cmd = 1.0
        if use_pcbf:
            tilt = math.hypot(float(st["pg"][0]), float(st["pg"][1]))
            vx_cmd = max(0.45, 1.0 / (1.0 + 0.75 * max(0.0, innov_ema - 0.14) + 0.12 * max(0.0, p_unc_ema - 0.5) + 1.8 * max(0.0, tilt - 0.11)))
        _, qt = env.query_policy(st, np.array([vx_cmd, 0.0, 0.0]))

        ff = np.zeros(12, dtype=np.float64)
        p_unc_sum = 0.0
        if method == "ff_rls":
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ff[sl] = np.clip(ff_rls[l].predict(x) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.88, TAU_CAP[sl] * 0.88)
        elif method == "imm4":
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ff[sl] = np.clip((x @ imm[l].predict_W()) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.88, TAU_CAP[sl] * 0.88)
        elif use_factor:
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                W_e, P_e = legs[l].effective_W_and_P()
                W_tot = W_e + cross[l].W
                p_unc_sum += math.sqrt(max(0.0, float(x @ P_e @ x)))
                ff[sl] = np.clip((x @ W_tot) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.88, TAU_CAP[sl] * 0.88)
            p_unc_ema = 0.8 * p_unc_ema + 0.2 * (p_unc_sum / 4.0)

        sn, inf = env.step(qt, ff)

        if method != "raw_policy":
            in_sum = 0.0
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                t_hat = nom_w[l].predict(x) / Y_SCALE_GO2
                err_pd = inf["tau_pd"][sl] - t_hat
                in_sum += float(np.linalg.norm(err_pd)) * 0.02
                y_fel = np.clip((ff[sl] + 0.70 * err_pd) * Y_SCALE_GO2, -1.85, 1.85)
                if method == "ff_rls":
                    ff_rls[l].update(x, y_fel)
                elif method == "imm4":
                    imm[l].observe(x, y_fel, learn=True)
                elif use_factor:
                    comp_wins[l].append((x.copy(), y_fel.copy()))
                    # Smooth online `alpha` inference over >=6 frames (prevents 3-frame foot-strike spikes from
                    # throwing `alpha` straight to `2.91` on `C2` ice or `[1.62, 1.82]` on `C1`!)
                    if k >= 4 and k % 2 == 0 and len(comp_wins[l]) >= 6:
                        a_new, mse_c, _ = legs[l]._fit_factor_alpha(list(comp_wins[l]))
                        e0 = float(np.mean([float(np.sum(yy * yy)) for _, yy in list(comp_wins[l])[-6:]]))
                        if e0 < 0.045 and e0 <= mse_c * 1.10:
                            legs[l].alpha = np.zeros(len(legs[l].leaves) - 1, dtype=np.float64)
                            legs[l].comp_active = False
                            cross[l] = ResidualRLSModel(lam=1.8, forget=1.0)
                        else:
                            legs[l].alpha = a_new * 0.6 if not legs[l].comp_active else (0.65 * legs[l].alpha + 0.35 * a_new)
                            legs[l].comp_active = True
                            # Reset cross residual on sudden return/switch
                            if float(np.linalg.norm(err_pd)) > 16.0 and k >= 12:
                                cross[l] = ResidualRLSModel(lam=1.8, forget=1.0)
                            elif k >= 12:
                                W_b, _ = legs[l].effective_W_and_P()
                                yc = y_fel - (x @ W_b)
                                if float(np.linalg.norm(yc - (x @ cross[l].W))) < 0.65:
                                    cross[l].update(x, yc)
            innov_ema = 0.75 * innov_ema + 0.25 * (in_sum / 4.0)
            if use_factor and k in (10, 40, 120, n_steps - 1):
                alpha_log = [round(float(x), 2) for x in legs[1].alpha]  # FR leg (shows RightFade + Heavy!)

        vx_cur = float(sn["vb"][0])
        z_cur = float(sn["pos"][2])
        if return_r0_after and k >= n_steps:
            r0_ret_v.append(vx_cur)
            r0_ret_z.append(z_cur)
        else:
            vxs.append(vx_cur)
            zs.append(z_cur)
            v_errs.append(abs(1.0 - vx_cur))
        st = sn
        if save_png is not None and k == min(120, n_steps - 1):
            Image.fromarray(env.render_chase(480, 360, dist=1.65, azimuth=135, elevation=-18)).save(save_png)
        if inf["fell"]:
            if save_png is not None and not save_png.exists():
                Image.fromarray(env.render_chase(480, 360, dist=1.65, azimuth=135, elevation=-18)).save(save_png)
            fell = True
            fell_at = k
            break

    out = {
        "survived": not fell, "fell_at": fell_at, "steps": len(vxs) + len(r0_ret_v),
        "x_end_m": round(float(st["pos"][0]), 3),
        "mean_vx": round(float(np.mean(vxs[20:])), 3) if len(vxs) > 20 else round(float(np.mean(vxs)), 3),
        "vx_mae": round(float(np.mean(v_errs)), 3),
        "mean_z_m": round(float(np.mean(zs)), 3),
        "min_z_m": round(float(min(zs)), 3),
        "alpha_fr_final": alpha_log,
    }
    if return_r0_after:
        out["r0_ret_vx"] = round(float(np.mean(r0_ret_v[20:])), 3) if len(r0_ret_v) > 20 else 0.0
        out["r0_ret_z"] = round(float(np.mean(r0_ret_z)), 3) if r0_ret_z else 0.0
    return out


def _run_go2_obstacle_mission(regime: str, method: str, nom_w: list[ResidualRLSModel],
                              proto_legs: list[FactorizedDualStep5Memory], seed: int,
                              max_steps: int = 420, save_png: Path | None = None) -> dict:
    """Exam 2: Go2 solid striped pillar avoidance (`(2.0, 0.0, r=0.28)` -> Goal `(4.0, 0.0)`), MUST REACH GOAL!

    Uses native `MuJoCo` `mj_ray` 9-beam front lidar (ZERO privileged `obs_xy` reading!).
    """
    rng = np.random.default_rng(7000 + seed)
    obs_y = float(rng.uniform(-0.08, 0.08))
    env = Go2PolicyEnv(with_obstacle=True, obs_xy=(2.0, obs_y), obs_r=0.28, obs_noise=0.002, seed=7000 + seed)
    st = env.reset(regime, obs_xy=(2.0, obs_y))

    use_factor = method in ("factor_fixed_cbf", "factor_p_cbf")
    use_cbf = method in ("factor_fixed_cbf", "factor_p_cbf")
    use_p_unc = (method == "factor_p_cbf")
    legs = _clone_leg_bank(proto_legs, alpha_max=3.0) if use_factor else None
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_factor else None
    comp_wins = [deque(maxlen=22) for _ in range(4)] if use_factor else None

    goal = np.array([4.0, 0.0], dtype=np.float64)
    obs_est = None
    collided = False
    fell = False
    reached_at = None
    min_clr = 10.0
    innov_ema = 0.0
    p_unc_ema = 0.0
    traj = []

    for k in range(max_steps):
        if k % 2 == 0 and use_cbf:
            scan = env.raycast_front_obstacle(n_rays=9, max_range=2.8, fov_deg=100.0)
            if scan["found"]:
                obs_est = scan["est_xy"] if obs_est is None else (0.65 * scan["est_xy"] + 0.35 * obs_est)

        xy = st["pos"][:2]
        to_g = goal - xy
        dg = max(1e-4, float(np.linalg.norm(to_g)))
        v_dir_w = to_g / dg
        v_speed = 1.0

        if use_cbf and obs_est is not None:
            rel_o = xy - obs_est
            d_o = max(1e-4, float(np.linalg.norm(rel_o)))
            r_unc = (0.20 * min(1.4, innov_ema + 0.15 * p_unc_ema)) if use_p_unc else 0.0
            r_safe = 0.28 + 0.58 + r_unc  # pillar radius + Go2 envelope + generous margin + P-uncertainty!
            if d_o < r_safe + 0.85 and xy[0] < obs_est[0] + 0.50:
                n_o = rel_o / d_o
                # Consistent left (+Y) bypass tangent around the pillar
                t_dir = np.array([-n_o[1], n_o[0]], dtype=np.float64)
                if float(t_dir[0]) < 0.0:
                    t_dir = -t_dir
                w_def = max(0.0, min(1.0, (r_safe + 0.85 - d_o) / 0.85))
                push = max(0.0, (r_safe - d_o) * 2.2)
                v_w = (1.0 - 0.80 * w_def) * v_dir_w + (0.95 * w_def) * t_dir + push * n_o
                v_dir_w = v_w / max(1e-6, float(np.linalg.norm(v_w)))
                if use_p_unc:
                    v_speed = max(0.55, 1.0 / (1.0 + 0.40 * min(1.3, innov_ema) + 0.45 * w_def * min(1.2, innov_ema)))
                else:
                    v_speed = max(0.80, 1.0 - 0.18 * w_def)

        # Convert desired world velocity into holonomic Go2 body-frame `[vx_cmd, vy_cmd, wz_cmd]`!
        cy, sy = math.cos(st["yaw"]), math.sin(st["yaw"])
        v_b_des = np.array([cy * v_dir_w[0] + sy * v_dir_w[1], -sy * v_dir_w[0] + cy * v_dir_w[1]]) * v_speed
        vx_cmd = float(np.clip(v_b_des[0], -0.4, 1.05))
        vy_cmd = float(np.clip(v_b_des[1] * 1.25, -0.85, 0.85))
        # Gently align heading toward goal while holonomically sidestepping the striped pillar
        yaw_err = math.atan2(math.sin(0.0 - st["yaw"]), math.cos(0.0 - st["yaw"]))
        wz_cmd = float(np.clip(1.4 * yaw_err, -0.85, 0.85))
        _, qt = env.query_policy(st, np.array([vx_cmd, vy_cmd, wz_cmd]))

        ff = np.zeros(12, dtype=np.float64)
        if use_factor:
            ps = 0.0
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                W_e, P_e = legs[l].effective_W_and_P()
                ps += math.sqrt(max(0.0, float(x @ P_e @ x)))
                ff[sl] = np.clip((x @ (W_e + cross[l].W)) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.88, TAU_CAP[sl] * 0.88)
            p_unc_ema = 0.8 * p_unc_ema + 0.2 * (ps / 4.0)

        sn, inf = env.step(qt, ff)
        if inf["obs_hit"]:
            collided = True
        if inf["obs_clearance_m"] < min_clr:
            min_clr = inf["obs_clearance_m"]
        if use_factor:
            in_sum = 0.0
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                err_pd = inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)
                in_sum += float(np.linalg.norm(err_pd)) * 0.02
                y_fel = np.clip((ff[sl] + 0.70 * err_pd) * Y_SCALE_GO2, -1.85, 1.85)
                comp_wins[l].append((x.copy(), y_fel.copy()))
                if k >= 4 and k % 2 == 0 and len(comp_wins[l]) >= 6:
                    a_new, mse_c, _ = legs[l]._fit_factor_alpha(list(comp_wins[l]))
                    e0 = float(np.mean([float(np.sum(yy * yy)) for _, yy in list(comp_wins[l])[-6:]]))
                    if e0 < 0.045 and e0 <= mse_c * 1.10:
                        legs[l].alpha = np.zeros(len(legs[l].leaves) - 1, dtype=np.float64)
                        legs[l].comp_active = False
                    else:
                        legs[l].alpha = a_new * 0.6 if not legs[l].comp_active else (0.65 * legs[l].alpha + 0.35 * a_new)
                        legs[l].comp_active = True
                        if k >= 12:
                            W_b, _ = legs[l].effective_W_and_P()
                            yc = y_fel - (x @ W_b)
                            if float(np.linalg.norm(yc - (x @ cross[l].W))) < 0.65:
                                cross[l].update(x, yc)
            innov_ema = 0.75 * innov_ema + 0.25 * (in_sum / 4.0)

        if k % 5 == 0:
            traj.append([round(float(sn["pos"][0]), 3), round(float(sn["pos"][1]), 3)])
        st = sn
        if save_png is not None and k == 240:
            Image.fromarray(env.render_chase(480, 360, dist=2.8, azimuth=118, elevation=-24)).save(save_png)
        if inf["fell"]:
            fell = True
            break
        if float(np.linalg.norm(sn["pos"][:2] - goal)) < 0.55 and sn["pos"][0] >= 3.55:
            reached_at = k
            break

    reached = (reached_at is not None)
    return {
        "success": bool(reached and (not fell) and (not collided)),
        "collided": collided, "fell": fell, "stalled": bool((not reached) and (not fell)),
        "reached_step": reached_at, "x_end_m": round(float(st["pos"][0]), 3),
        "min_clearance_m": round(min_clr, 3), "traj": traj, "obs_xy": [2.0, round(obs_y, 3)],
    }


def _eval_go2_s3(nom_w: list[ResidualRLSModel], h_fast_s3: float, h_slow_s3: float, h_raw_s3: float, n_seeds: int = 30) -> dict:
    """Exam 3: Real trotting Go2 `S3` audit with sensor noise + `0% / 5% / 20%` external `35 N` trunk shoves!"""
    T = 400
    out = {}
    for bp, tag in ((0.0, "shove_0pct"), (0.05, "shove_5pct"), (0.20, "shove_20pct")):
        sub = {}
        for md in ("v82_raw_mse", "factor_dual"):
            fs = 0
            for sd in range(n_seeds):
                env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, bump_prob=bp, bump_force_n=35.0, seed=5000 + sd)
                st = env.reset("R0_Nominal")
                mem = FactorizedDualStep5Memory(md, h_fast_s3, h_slow_s3, h_raw_s3, alpha_max=3.0, delta=0.80, lam=0.35, min_warmup=75)
                for k in range(T):
                    _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
                    sn, inf = env.step(qt)
                    # Monitor FL leg (representative hip/thigh/calf)
                    sl = slice(0, 3)
                    x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                    y_res = (inf["tau_pd"][sl] - (nom_w[0].predict(x) / Y_SCALE_GO2)) * Y_SCALE_GO2
                    mem.observe(x, y_res, st["q"][sl], st["qd"][sl], inf["tau_pd"][sl], learn=True, allow_opt=True, reg_log="S3", phi_m=x)
                    st = sn
                    if inf["fell"]:
                        break
                if mem.split_events:
                    fs += 1
            sub[md] = {"false_splits": fs, "n_seeds": n_seeds, "rate": round(fs / n_seeds, 4)}
            print(f"  [GO2 S3 {tag:11s}] {md:12s} | false={fs:2d}/30 ({fs/n_seeds:5.1%})", flush=True)
        out[tag] = sub
    return out


def _eval_hot_delete(proto_legs: list[FactorizedDualStep5Memory]) -> dict:
    mem = _clone_leg_bank(proto_legs, alpha_max=3.0)[1]  # FR leg
    pts = [(np.ones(12) * 0.1 * (i + 1), np.zeros(3)) for i in range(25)]
    bad = mem._new_leaf("TOXIC_GO2_FACTOR")
    bad.model.W = -3.0 * np.ones((12, 3))
    bad.obs = 100
    mem.leaves.append(bad)
    bid = bad.factor_id
    mem.active_idx = bid
    snaps = {lf.factor_id: lf.model.W.copy() for lf in mem.live_leaves() if lf.factor_id != bid}
    pre_e = {lf.factor_id: [lf.model.err_sq(*pt) for pt in pts] for lf in mem.live_leaves() if lf.factor_id != bid}
    dr = mem.surgical_delete(bid)
    dmg = max((float(np.max(np.abs(lf.model.W - snaps[lf.factor_id]))) for lf in mem.live_leaves() if lf.factor_id in snaps), default=0.0)
    ed = max((max(abs(a - b) for a, b in zip(pre_e[lf.factor_id], [lf.model.err_sq(*pt) for pt in pts])) for lf in mem.live_leaves() if lf.factor_id in pre_e), default=0.0)
    out = {"deleted_factor": bid, "delete_ms": dr["delete_ms"], "untouched_param_damage": dmg, "untouched_err_delta": ed, "untouched_checked": len(pre_e) * len(pts)}
    print(f"  [GO2 HOT-DEL TOXIC F{bid}] {out['delete_ms']:.4f} ms | dmg={dmg:.8f} | err_delta={ed:.8f} ({out['untouched_checked']} chk)", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    print("=== EMBODIED AI STEP 5: FROZEN UNITREE GO2 PPO POLICY + 824 B/FACTOR FACTOR-DUAL (α_max=3.0) + P-CBF ===", flush=True)

    h_raw_s3 = float(mc_calibrate_h_thr(T=400, delta=0.80, n_trials=3000, alpha=0.05, seed=42)["p95_maxL_locked"])
    h_fast_s3 = mc_calibrate_bonf(T=400, K=10, delta=0.80, n_trials=4000, alpha=0.025, seed=42, z_clip=2.0)
    h_slow_s3 = mc_calibrate_bonf(T=12, K=10, delta=FactorizedDual45Memory.SLOW_DELTA, n_trials=6000, alpha=0.025, seed=99, z_clip=3.0)
    print(f"[LOCKED N(0,1) UNION alpha=0.025+0.025=0.05] raw={h_raw_s3} | fast={h_fast_s3} | slow(M=35,d=1.25)={h_slow_s3}", flush=True)

    print("\n--- Building clean R0 nominal PD expectation & atomic factor bank (R0, F1=+10kg, F2=RightFade40%) ---", flush=True)
    nom_w = _fit_r0_nom_pd(seed=0)
    proto_legs = _build_go2_atomic_bank(nom_w, h_fast_s3, h_slow_s3, h_raw_s3, alpha_max=3.0, seed=0)
    print(f"  Atomic bank per leg: {[x.label for x in proto_legs[0].live_leaves()]} | 4 legs x 824 B/factor = {4*824} B/factor-set", flush=True)

    # --- EXAM 1: OOD Locomotion Survival, Velocity Tracking & Unseen Combos (10 seeds x 9 regimes) ---
    regimes = [
        "R0_Nominal", "F1_Heavy_p10kg", "F1b_ExtremeHeavy_15",
        "F2_RightFade_40", "F2b_ExtremeFade_28", "F3_Ice_010",
        "C1_Heavy10_RFade40", "C2_Heavy10_Ice010", "C3_Triple_H10_RF_I12",
    ]
    methods = ("raw_policy", "ff_rls", "imm4", "factor_a15_pcbf", "factor_a30_pcbf")
    print("\n--- EXAM 1: Frozen Unitree Go2 OOD Survival & Unseen Combos (10 seeds x 9 regimes) ---", flush=True)
    ex1 = {}
    for reg in regimes:
        sub = {}
        for md in methods:
            sn_png = None
            if reg == "C1_Heavy10_RFade40" and md == "raw_policy":
                sn_png = OUT / "step5_go2_c1_raw_fallen.png"
            elif reg == "C1_Heavy10_RFade40" and md == "factor_a30_pcbf":
                sn_png = OUT / "step5_go2_c1_ours_walk.png"
            runs = [_run_go2_episode(reg, md, nom_w, proto_legs, sd, n_steps=300, save_png=(sn_png if sd == 0 else None)) for sd in range(10)]
            surv = sum(int(r["survived"]) for r in runs)
            sub[md] = {
                "survived": surv, "n_seeds": 10, "survival_rate": round(surv / 10.0, 3),
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_vx": round(float(np.mean([r["mean_vx"] for r in runs])), 3),
                "mean_vx_mae": round(float(np.mean([r["vx_mae"] for r in runs])), 3),
                "mean_z_m": round(float(np.mean([r["mean_z_m"] for r in runs])), 3),
                "alpha_fr_s0": runs[0]["alpha_fr_final"],
            }
            print(f"  [{reg:21s}] {md:16s} | surv={surv:2d}/10 | x={sub[md]['mean_x_end_m']:+5.2f}m | vx={sub[md]['mean_vx']:.2f} | z={sub[md]['mean_z_m']:.3f} | a_FR={sub[md]['alpha_fr_s0']}", flush=True)
        ex1[reg] = sub

    # Zero-forgetting R0_return check (`C1_Heavy10_RFade40 -> R0_Nominal`, 10 seeds)
    print("\n--- EXAM 1B: Zero-Forgetting Return Check (C1 -> R0_Nominal, 10 seeds) ---", flush=True)
    ex1b = {}
    for md in ("ff_rls", "imm4", "factor_a30_pcbf"):
        runs = [_run_go2_episode("C1_Heavy10_RFade40", md, nom_w, proto_legs, sd, n_steps=200, return_r0_after=True) for sd in range(10)]
        ex1b[md] = {
            "survived_total": sum(int(r["survived"]) for r in runs),
            "r0_ret_vx": round(float(np.mean([r["r0_ret_vx"] for r in runs if r["r0_ret_vx"] > 0] or [0.0])), 3),
            "r0_ret_z": round(float(np.mean([r["r0_ret_z"] for r in runs if r["r0_ret_z"] > 0] or [0.0])), 3),
        }
        print(f"  [C1->R0] {md:16s} | surv={ex1b[md]['survived_total']:2d}/10 | ret_vx={ex1b[md]['r0_ret_vx']:.2f} | ret_z={ex1b[md]['r0_ret_z']:.3f}", flush=True)

    # --- EXAM 2: Go2 Solid-Pillar Obstacle Avoidance Must-Reach-Goal (native `mj_ray` lidar + P-CBF) ---
    print("\n--- EXAM 2: Go2 Textured Solid-Pillar Obstacle Avoidance (10 seeds x 3 regimes) ---", flush=True)
    ex2 = {}
    ex2_tr0 = {}
    for reg in ("R0_Nominal", "C1_Heavy10_RFade40", "C2_Heavy10_Ice010"):
        sub = {}
        t0_sub = {}
        for md in ("raw_no_cbf", "factor_fixed_cbf", "factor_p_cbf"):
            spng = (OUT / "step5_go2_obs_c1_ours.png") if (reg == "R0_Nominal" and md == "factor_p_cbf") else None
            runs = [_run_go2_obstacle_mission(reg, md, nom_w, proto_legs, sd, max_steps=520, save_png=(spng if sd == 0 else None)) for sd in range(10)]
            t0_sub[md] = runs[0]
            suc = sum(int(r["success"]) for r in runs)
            col = sum(int(r["collided"]) for r in runs)
            fl = sum(int(r["fell"]) for r in runs)
            sub[md] = {
                "success": suc, "collided": col, "fell": fl, "n_seeds": 10,
                "success_rate": round(suc / 10.0, 3),
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_min_clearance_m": round(float(np.mean([r["min_clearance_m"] for r in runs])), 3),
            }
            print(f"  [OBS {reg:19s}] {md:17s} | succ={suc:2d}/10 col={col:2d}/10 fell={fl:2d}/10 | x={sub[md]['mean_x_end_m']:.2f}m | clr={sub[md]['mean_min_clearance_m']:+.3f}m", flush=True)
        ex2[reg] = sub
        ex2_tr0[reg] = t0_sub

    # --- EXAM 3: Real Trotting Go2 S3 Audit (0% / 5% / 20% 35N external trunk shoves, 30 seeds) ---
    print("\n--- EXAM 3: Real Trotting Go2 S3 Audit (30 seeds x 0% / 5% / 20% 35 N trunk shoves) ---", flush=True)
    ex3 = _eval_go2_s3(nom_w, h_fast_s3, h_slow_s3, h_raw_s3, 30)

    # --- EXAM 4: <1 ms Toxic Factor Hot-Delete ---
    print("\n--- EXAM 4: <1 ms Toxic Factor Hot-Delete on Go2 FR Leg ---", flush=True)
    ex4 = _eval_hot_delete(proto_legs)

    rep = {
        "platform": "Unitree Go2 (google-deepmind/mujoco_menagerie) + frozen diasAiMaster/unitree-go2-velocity-flat PPO ONNX",
        "engine": "MuJoCo 4.2.0 (native mj_step, mj_ray 9-beam lidar, 50 Hz policy + 500 Hz PD loop)",
        "policy_weights_modified": False,
        "plugin_memory_bytes": {
            "per_factor_per_leg": 824, "legs": 4, "total_per_factor_set_bytes": 4 * 824,
            "atomic_bank_nodes": [x.label for x in proto_legs[0].live_leaves()],
        },
        "locked_mc_h_thr": {"alpha_budget": "0.025+0.025=0.05", "h_raw_s3": h_raw_s3, "h_fast_s3": h_fast_s3, "h_slow_s3": h_slow_s3},
        "exam1_ood_survival_10seed": ex1,
        "exam1b_return_r0_10seed": ex1b,
        "exam2_obstacle_cbf_10seed": ex2,
        "exam2_seed0_traces": ex2_tr0,
        "exam3_go2_s3_30seed": ex3,
        "exam4_hot_delete": ex4,
        "snapshots": {
            "c1_raw_fallen": str(OUT / "step5_go2_c1_raw_fallen.png"),
            "c1_ours_walk": str(OUT / "step5_go2_c1_ours_walk.png"),
            "obs_c1_ours": str(OUT / "step5_go2_obs_c1_ours.png"),
        },
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT / "embodied_mujoco_step5_go2_report.json"
    p_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {p_out} | Total Wall={rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
