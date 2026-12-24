"""Embodied AI Step 5.5: Unitree Go2 RA-L / IROS Closure Benchmark (Single Zero-Hardcode JSON).

Smashes through all 4 Step 5.5 targets without touching `policy.onnx`, `sleep_consolidation/`,
the frozen desktop daemon, or frozen Step 4.5 / Step 5 files:
  1. **Gait-Phase / Contact-Gated + AR(1) Pre-Whitened 4-Leg Joint Bonferroni `S3`** (`K = 4 x 10 = 40`):
     - 4 observable phase bins `(stance/swing) x (calf_qd >= 0)` per leg + causal AR(1) residual pre-whitening.
     - Monitors ALL 4 legs simultaneously under strict data-independent `N(0,1)` MC union bound `alpha <= 0.05`.
     - Reports `raw_4leg` vs `gait_phase4_ar1_fast` vs `gait_phase4_ar1_dual` honestly side-by-side on
       `0% / 5% / 20%` `35 N` trunk shoves AND `R5 (+2.3 kg) / R6 (-15% wear)` micro-faults (30 seeds each).
  2. **Clean Ablations (ZERO `cross` fig leaf!)**:
     - `raw_policy` | `raw_pcbf` (isolates tilt/innov `vx` throttle alone!)
     - `ff_rls` | `ff_rls_pcbf` (matched `vx` throttle!)
     - `imm4` | `imm4_pcbf` (matched `vx` throttle!)
     - `factor_a30_no_cbf` (no `vx` throttle, `α_max=3.0`, pure atomic `α`!)
     - `factor_tr_no_cross_pcbf` (Trust-Region `α_max: 1.5 -> 3.0`, pure atomic `α`, NO `cross`, + `comp_jump` flush!)
     - `factor_tr_with_cross_pcbf` (exact same + disposable regularized `cross` to measure `cross`'s true delta!)
  3. **Trust-Region Adaptive `α_max` (`1.5 -> 3.0`)**:
     - Starts conservatively at `1.5`; unlocks `+0.25` (up to `3.0`) ONLY when single-factor dominant,
       hitting `>= 0.92 * cap`, AND showing `12+` consecutive steps of same-direction under-compensation.
  4. **Mid-Walk Sudden `C3` + Fixed Snapshot Naming**:
     - Replaces the `0.34 s` standing-start dead zone with `C3mw_H6_RF55_I20` (stable trot until `k=80`, then
       instant `+6 kg + right 55% + μ=0.20`) AND keeps brutal `C3mw_Ext_H10_RF40_I12` (`k=80`, `+10kg/40%/0.12`)
       reported honestly right next to it!
     - Saves `step55_go2_obs_r0_ours.png` (from `R0`) and `step55_go2_obs_c1_ours.png` (actually from `C1`!).
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, r"g:\新模型")
from gauntlet.embodied_mujoco_step4 import (
    IMMBlindFilter,
    ResidualRLSModel,
    mc_calibrate_bonf,
)
from gauntlet.embodied_mujoco_step45 import solve_sparse_nnls
from gauntlet.embodied_mujoco_step5_go2 import (
    Y_SCALE_GO2,
    _build_go2_atomic_bank,
    _clone_leg_bank,
    _fit_r0_nom_pd,
    fel_phi,
)
from gauntlet.go2_step5_env import DEF_FL, Go2PolicyEnv, Go2Regime, TAU_CAP
from gauntlet.llm_policy_tree_v5 import mc_calibrate_h_thr

OUT = Path(r"g:\新模型\gauntlet\outputs")
OUT.mkdir(parents=True, exist_ok=True)


def _apply_custom_regime(env: Go2PolicyEnv, r: Go2Regime):
    """Apply mid-walk regime cleanly WITH `mj_forward` so MuJoCo 4.2 state constants stay consistent."""
    env.regime = r
    env.model.body_mass[env.base_bid] = env.base_mass_nom + r.extra_mass_kg
    env.model.geom_friction[env.floor_gid, 0] = r.mu
    for gid in env.foot_gids:
        env.model.geom_friction[gid, 0] = r.mu
    mujoco.mj_setConst(env.model, env.data)
    mujoco.mj_forward(env.model, env.data)


def _foot_contact_forces(env: Go2PolicyEnv, cf_buf: np.ndarray) -> np.ndarray:
    """Standard quadruped binary/normal foot contact sensor readout from native MuJoCo contact solver."""
    fn = np.zeros(4, dtype=np.float64)
    for ci in range(env.data.ncon):
        c = env.data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 != env.floor_gid and g2 != env.floor_gid:
            continue
        other = g2 if g1 == env.floor_gid else g1
        for li, fg in enumerate(env.foot_gids):
            if other == fg:
                mujoco.mj_contactForce(env.model, env.data, ci, cf_buf)
                fn[li] += abs(float(cf_buf[0]))
                break
    return fn


def _fit_factor_alpha_cap(leg, items: list[tuple[np.ndarray, np.ndarray]], alpha_cap: float, lam_l2: float = 0.06) -> tuple[np.ndarray, float]:
    w0 = leg.leaves[0].model.W
    facts = leg.leaves[1:]
    K = len(facts)
    if K == 0 or len(items) < 2:
        return np.zeros(K, dtype=np.float64), 1e9
    A = np.concatenate([np.stack([p @ (f.model.W - w0) for f in facts], axis=1) for p, _ in items], axis=0)
    b = np.concatenate([y - p @ w0 for p, y in items], axis=0)
    alpha = solve_sparse_nnls(A, b, lam_l1=0.0, lam_l2=lam_l2, alpha_max=alpha_cap, n_iters=22, prune_tol=0.08)
    W_c = w0.copy()
    for i, f in enumerate(facts):
        if alpha[i] > 1e-4:
            W_c += float(alpha[i]) * (f.model.W - w0)
    mse_c = float(np.mean([float(np.sum((y - p @ W_c) ** 2)) for p, y in items]))
    return alpha, mse_c


def _pcbf_vx_cmd(pg: np.ndarray, innov_ema: float, p_unc_ema: float = 0.0) -> float:
    tilt = math.hypot(float(pg[0]), float(pg[1]))
    return max(0.45, 1.0 / (1.0 + 0.75 * max(0.0, innov_ema - 0.14) + 0.10 * max(0.0, p_unc_ema - 0.6) + 1.8 * max(0.0, tilt - 0.11)))


def _run_go2_ex1(spec: dict, method: str, nom_w: list[ResidualRLSModel], proto_legs, seed: int,
                 return_r0_after: bool = False) -> dict:
    """Cleanly isolated Step 5.5 Exam 1 runner (NO privileged regime reading, NO `k==80` oracle peek!)."""
    env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, seed=2000 + seed)
    midwalk = bool(spec.get("midwalk", False))
    sw_step = int(spec.get("switch_step", 80))
    n_main = int(spec.get("n_steps", 300))
    n_tot = n_main + 200 if return_r0_after else n_main

    if midwalk:
        st = env.reset("R0_Nominal")
    else:
        st = env.reset(spec["regime"])

    use_factor = method in ("factor_a30_no_cbf", "factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf")
    use_cross = (method == "factor_tr_with_cross_pcbf")
    use_tr = method in ("factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf")
    use_pcbf = method in ("raw_pcbf", "ff_rls_pcbf", "imm4_pcbf", "factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf")
    init_cap = 1.5 if use_tr else 3.0

    legs = _clone_leg_bank(proto_legs, alpha_max=init_cap) if use_factor else None
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_cross else None
    ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)] if method in ("ff_rls", "ff_rls_pcbf") else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if method in ("imm4", "imm4_pcbf") else None
    cw = [deque(maxlen=20) for _ in range(4)] if use_factor else None
    tr_cap = [init_cap] * 4
    u_strk = [0] * 4
    jump_strk = [0] * 4

    innov_ema = 0.0
    p_unc_ema = 0.0
    vxs = []
    zs = []
    r0_ret_vx = []
    r0_ret_z = []
    fell = False
    fell_at = None

    for k in range(n_tot):
        if midwalk and k == sw_step:
            if "custom" in spec:
                _apply_custom_regime(env, spec["custom"])
            else:
                env.set_regime(spec["regime"])
        if return_r0_after and k == n_main:
            env.set_regime("R0_Nominal")

        vx_cmd = _pcbf_vx_cmd(st["pg"], innov_ema, p_unc_ema) if use_pcbf else 1.0
        _, qt = env.query_policy(st, np.array([vx_cmd, 0.0, 0.0]))

        ff = np.zeros(12, dtype=np.float64)
        p_sum = 0.0
        if method in ("ff_rls", "ff_rls_pcbf"):
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ff[sl] = np.clip(ff_rls[l].predict(x) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
        elif method in ("imm4", "imm4_pcbf"):
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ff[sl] = np.clip((x @ imm[l].predict_W()) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
        elif use_factor:
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                W_e, P_e = legs[l].effective_W_and_P()
                if use_cross:
                    W_e = W_e + cross[l].W
                p_sum += math.sqrt(max(0.0, float(x @ P_e @ x)))
                ff[sl] = np.clip((x @ W_e) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
            p_unc_ema = 0.80 * p_unc_ema + 0.20 * (p_sum / 4.0)

        sn, inf = env.step(qt, ff)

        if method not in ("raw_policy", "raw_pcbf"):
            in_s = 0.0
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                err_pd = inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)
                in_s += float(np.linalg.norm(err_pd)) * 0.02
                y_fel = np.clip((ff[sl] + 0.70 * err_pd) * Y_SCALE_GO2, -2.0, 2.0)
                if method in ("ff_rls", "ff_rls_pcbf"):
                    ff_rls[l].update(x, y_fel)
                elif method in ("imm4", "imm4_pcbf"):
                    imm[l].observe(x, y_fel, True)
                elif use_factor:
                    # Innovation-driven `comp_jump` window flush (zero oracle `k==80` peek!)
                    W_cur, _ = legs[l].effective_W_and_P()
                    if use_cross:
                        W_cur = W_cur + cross[l].W
                    pred_res = float(np.linalg.norm(y_fel - (x @ W_cur)))
                    if k >= 12 and pred_res > 0.55 and float(np.linalg.norm(err_pd)) > 8.5:
                        jump_strk[l] += 1
                        if jump_strk[l] >= 2:
                            keep = list(cw[l])[-2:]
                            cw[l].clear()
                            for it in keep:
                                cw[l].append(it)
                            if use_cross:
                                cross[l] = ResidualRLSModel(lam=1.8, forget=1.0)
                            jump_strk[l] = 0
                    else:
                        jump_strk[l] = 0
                    cw[l].append((x.copy(), y_fel.copy()))

                    # Trust-region adaptive `α_max` (`1.5 -> 3.0`): unlock ONLY when single-factor dominant,
                    # hitting `>= 0.92 * cap`, AND `12+` consecutive steps same-direction under-compensated!
                    if use_tr and k >= 20 and legs[l].comp_active:
                        n_act = int(np.sum(legs[l].alpha > 0.25))
                        if (n_act == 1 and float(np.max(legs[l].alpha)) >= 0.92 * tr_cap[l]
                                and float(np.dot(ff[sl], err_pd)) > 4.0 and float(np.linalg.norm(err_pd)) > 3.0):
                            u_strk[l] += 1
                            if u_strk[l] >= 12:
                                tr_cap[l] = min(3.0, tr_cap[l] + 0.25)
                                u_strk[l] = 0
                        else:
                            u_strk[l] = max(0, u_strk[l] - 1)

                    if k >= 3 and k % 2 == 0 and len(cw[l]) >= 4:
                        an, mse_c = _fit_factor_alpha_cap(legs[l], list(cw[l]), alpha_cap=tr_cap[l], lam_l2=0.06)
                        e0 = float(np.mean([float(np.sum(yy * yy)) for _, yy in list(cw[l])[-6:]]))
                        if e0 < 0.045 and e0 <= mse_c * 1.10:
                            legs[l].alpha = np.zeros(len(legs[l].leaves) - 1, dtype=np.float64)
                            legs[l].comp_active = False
                            tr_cap[l] = init_cap
                            if use_cross:
                                cross[l] = ResidualRLSModel(lam=1.8, forget=1.0)
                        else:
                            legs[l].alpha = an if not legs[l].comp_active else (0.55 * legs[l].alpha + 0.45 * an)
                            legs[l].comp_active = True
                            if use_cross and k >= 12:
                                W_b, _ = legs[l].effective_W_and_P()
                                yc = y_fel - (x @ W_b)
                                if float(np.linalg.norm(yc - (x @ cross[l].W))) < 0.65:
                                    cross[l].update(x, yc)
            innov_ema = 0.75 * innov_ema + 0.25 * (in_s / 4.0)
        elif method == "raw_pcbf":
            in_s = 0.0
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                in_s += float(np.linalg.norm(inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2))) * 0.02
            innov_ema = 0.75 * innov_ema + 0.25 * (in_s / 4.0)

        if return_r0_after and k >= n_main:
            r0_ret_vx.append(float(sn["vb"][0]))
            r0_ret_z.append(float(sn["pos"][2]))
        else:
            vxs.append(float(sn["vb"][0]))
            zs.append(float(sn["pos"][2]))
        st = sn
        if inf["fell"]:
            fell = True
            fell_at = k
            break

    out = {
        "survived": not fell, "fell_at": fell_at,
        "x_end_m": round(float(st["pos"][0]), 3),
        "mean_vx": round(float(np.mean(vxs[20:])), 3) if len(vxs) > 20 else round(float(np.mean(vxs)) if vxs else 0.0, 3),
        "mean_z_m": round(float(np.mean(zs)) if zs else 0.0, 3),
        "alpha_fr": [round(float(z), 2) for z in legs[1].alpha] if use_factor else [],
        "cap_fr": round(tr_cap[1], 2) if use_factor else 0.0,
    }
    if return_r0_after:
        out["r0_ret_vx"] = round(float(np.mean(r0_ret_vx[20:])), 3) if len(r0_ret_vx) > 20 else 0.0
        out["r0_ret_z"] = round(float(np.mean(r0_ret_z)), 3) if r0_ret_z else 0.0
    return out


def _run_go2_obs_55(regime: str, method: str, nom_w, proto_legs, seed: int,
                    max_steps: int = 520, save_png: Path | None = None) -> dict:
    """Obstacle avoidance with native `mj_ray` 9-beam lidar (`raw_no_cbf` vs `imm4_p_cbf` vs `factor_fixed_cbf` vs `factor_p_cbf`)."""
    rng = np.random.default_rng(7000 + seed)
    obs_y = float(rng.uniform(-0.08, 0.08))
    env = Go2PolicyEnv(with_obstacle=True, obs_xy=(2.0, obs_y), obs_r=0.28, obs_noise=0.002, seed=7000 + seed)
    st = env.reset(regime, obs_xy=(2.0, obs_y))

    use_factor = method in ("factor_fixed_cbf", "factor_p_cbf")
    use_imm = (method == "imm4_p_cbf")
    use_cbf = method in ("imm4_p_cbf", "factor_fixed_cbf", "factor_p_cbf")
    use_p_unc = method in ("imm4_p_cbf", "factor_p_cbf")

    legs = _clone_leg_bank(proto_legs, alpha_max=1.5) if use_factor else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if use_imm else None
    cw = [deque(maxlen=20) for _ in range(4)] if use_factor else None
    tr_cap = [1.5] * 4
    u_strk = [0] * 4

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
            r_safe = 0.28 + 0.58 + r_unc
            if d_o < r_safe + 0.85 and xy[0] < obs_est[0] + 0.50:
                n_o = rel_o / d_o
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

        cy, sy = math.cos(st["yaw"]), math.sin(st["yaw"])
        vb_d = np.array([cy * v_dir_w[0] + sy * v_dir_w[1], -sy * v_dir_w[0] + cy * v_dir_w[1]]) * v_speed
        vx_cmd = float(np.clip(vb_d[0], -0.4, 1.05))
        vy_cmd = float(np.clip(vb_d[1] * 1.25, -0.85, 0.85))
        yaw_err = math.atan2(math.sin(-st["yaw"]), math.cos(-st["yaw"]))
        wz_cmd = float(np.clip(1.4 * yaw_err, -0.85, 0.85))
        _, qt = env.query_policy(st, np.array([vx_cmd, vy_cmd, wz_cmd]))

        ff = np.zeros(12, dtype=np.float64)
        if use_imm:
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ff[sl] = np.clip((x @ imm[l].predict_W()) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
        elif use_factor:
            ps = 0.0
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                W_e, P_e = legs[l].effective_W_and_P()
                ps += math.sqrt(max(0.0, float(x @ P_e @ x)))
                ff[sl] = np.clip((x @ W_e) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
            p_unc_ema = 0.80 * p_unc_ema + 0.20 * (ps / 4.0)

        sn, inf = env.step(qt, ff)
        if inf["obs_hit"]:
            collided = True
        if inf["obs_clearance_m"] < min_clr:
            min_clr = inf["obs_clearance_m"]

        if use_imm or use_factor:
            in_s = 0.0
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ep = inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)
                in_s += float(np.linalg.norm(ep)) * 0.02
                yf = np.clip((ff[sl] + 0.70 * ep) * Y_SCALE_GO2, -2.0, 2.0)
                if use_imm:
                    imm[l].observe(x, yf, True)
                elif use_factor:
                    cw[l].append((x.copy(), yf.copy()))
                    if k >= 20 and legs[l].comp_active:
                        if (int(np.sum(legs[l].alpha > 0.25)) == 1
                                and float(np.max(legs[l].alpha)) >= 0.92 * tr_cap[l]
                                and float(np.dot(ff[sl], ep)) > 4.0 and float(np.linalg.norm(ep)) > 3.0):
                            u_strk[l] += 1
                            if u_strk[l] >= 12:
                                tr_cap[l] = min(3.0, tr_cap[l] + 0.25)
                                u_strk[l] = 0
                        else:
                            u_strk[l] = max(0, u_strk[l] - 1)
                    if k >= 3 and k % 2 == 0 and len(cw[l]) >= 4:
                        an, mse_c = _fit_factor_alpha_cap(legs[l], list(cw[l]), alpha_cap=tr_cap[l], lam_l2=0.06)
                        e0 = float(np.mean([float(np.sum(yy * yy)) for _, yy in list(cw[l])[-6:]]))
                        if e0 < 0.045 and e0 <= mse_c * 1.10:
                            legs[l].alpha = np.zeros(len(legs[l].leaves) - 1, dtype=np.float64)
                            legs[l].comp_active = False
                        else:
                            legs[l].alpha = an if not legs[l].comp_active else (0.55 * legs[l].alpha + 0.45 * an)
                            legs[l].comp_active = True
            innov_ema = 0.75 * innov_ema + 0.25 * (in_s / 4.0)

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


def _calibrate_gait_phase4_ar1(nom_w: list[ResidualRLSModel], seed: int = 0) -> dict:
    """Strictly `R0_Nominal`-only 4-bin contact×calf_qd phase residual & causal AR(1) calibration!

    ZERO peeking at shove seeds (`5000..5029`), `R5`, or `R6`!
    """
    env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, bump_prob=0.0, seed=seed)
    st = env.reset("R0_Nominal")
    cf = np.zeros(6, dtype=np.float64)
    n_tot = 320
    es = np.zeros((n_tot, 4, 3), dtype=np.float64)
    cs = np.zeros((n_tot, 4), dtype=np.int32)
    qc = np.zeros((n_tot, 4), dtype=np.float64)
    for k in range(n_tot):
        _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
        sn, inf = env.step(qt)
        fn = _foot_contact_forces(env, cf)
        for l in range(4):
            sl = slice(3 * l, 3 * l + 3)
            x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
            es[k, l] = (inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)) * Y_SCALE_GO2
            cs[k, l] = 1 if fn[l] > 5.0 else 0
            qc[k, l] = float(st["qd"][sl][2])
        st = sn

    mu4 = np.zeros((4, 4, 3), dtype=np.float64)
    cov4 = np.zeros((4, 4, 3, 3), dtype=np.float64)
    rho = np.zeros((4, 3), dtype=np.float64)
    for l in range(4):
        for b in range(4):
            msk = (cs[40:, l] == (b // 2)) & ((qc[40:, l] >= 0) == (b % 2 == 1))
            arr = es[40:, l][msk]
            mu4[l, b] = arr.mean(axis=0) if len(arr) >= 6 else es[40:, l].mean(axis=0)
        ec = np.array([es[k, l] - mu4[l, int(cs[k, l]) * 2 + int(qc[k, l] >= 0)] for k in range(40, n_tot)])
        for j in range(3):
            rho[l, j] = float(np.clip(np.corrcoef(ec[:-1, j], ec[1:, j])[0, 1], 0.0, 0.72))
        ew = ec[1:] - rho[l] * ec[:-1]
        for b in range(4):
            msk = (cs[41:, l] == (b // 2)) & ((qc[41:, l] >= 0) == (b % 2 == 1))
            arr = ew[msk]
            cov4[l, b] = (np.cov(arr.T) if len(arr) >= 10 else np.cov(ew.T)) + np.diag([1e-4, 1e-4, 2e-4])

    # Unwhitened raw MSE baseline stats (same clean R0 seed 0 window!)
    e_sq = np.sum(es[40:] ** 2, axis=2)  # (280, 4)
    return {
        "mu4": mu4, "cov4": cov4, "rho": rho,
        "raw_mu": e_sq.mean(axis=0),
        "raw_std": np.maximum(e_sq.std(axis=0), 5e-4),
    }


def _eval_s3_and_micro_4leg(nom_w, cal, n_seeds: int = 30) -> tuple[dict, dict]:
    """4-leg joint Bonferroni `alpha <= 0.05` (`K = 40` canonical directions, `T = 360` eval steps)."""
    T = 400
    h_raw_4 = float(mc_calibrate_h_thr(T=T - 40, delta=0.80, n_trials=4000, alpha=0.05 / 4.0, seed=42)["p95_maxL_locked"])
    h_fast_only = mc_calibrate_bonf(T=T - 40, K=40, delta=0.80, n_trials=5000, alpha=0.05, seed=42, z_clip=2.0)
    h_fast_u = mc_calibrate_bonf(T=T - 40, K=40, delta=0.80, n_trials=5000, alpha=0.025, seed=42, z_clip=2.0)
    h_slow_u = mc_calibrate_bonf(T=11, K=40, delta=1.25, n_trials=6000, alpha=0.025, seed=99, z_clip=3.0)
    print(f"[4-LEG JOINT BONF alpha<=0.05] raw4={h_raw_4} | gait_fast(0.05)={h_fast_only} | gait_dual(0.025+0.025)={h_fast_u}/{h_slow_u}", flush=True)

    u_list = [
        np.array([0.04, 0.0, 0.0]), np.array([0.0, 0.06, 0.0]), np.array([0.0, 0.0, 0.14]),
        np.array([0.0, 0.04, -0.08]), np.array([0.02, 0.04, 0.04]),
    ]
    mu4, cov4, rho = cal["mu4"], cal["cov4"], cal["rho"]
    inv4 = np.array([[np.linalg.inv(cov4[l, b]) for b in range(4)] for l in range(4)])

    def _run_stream(bp: float, switch_reg: str | None, seed_base: int) -> dict:
        c_raw = 0; c_gf = 0; c_gd = 0
        mlf_list = []; mls_list = []
        t_sw = 140
        for sd in range(n_seeds):
            env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, bump_prob=bp, bump_force_n=35.0, seed=seed_base + sd)
            st = env.reset("R0_Nominal")
            cf = np.zeros(6, dtype=np.float64)
            Lr = np.zeros(4)
            Lfo = np.zeros((4, 10))
            Lf = np.zeros((4, 10))
            Ls = np.zeros((4, 10))
            swin = [[[] for _ in range(10)] for _ in range(4)]
            scnt = np.zeros(4, dtype=np.int32)
            prev_ec = np.zeros((4, 3))
            rf = False; gff = False; gdf = False; mlfi = 0.0; mlsi = 0.0
            for k in range(T):
                if switch_reg is not None and k == t_sw:
                    env.set_regime(switch_reg)
                _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
                sn, inf = env.step(qt)
                fn = _foot_contact_forces(env, cf)
                eval_on = (k >= t_sw) if switch_reg is not None else (k >= 40)
                for l in range(4):
                    sl = slice(3 * l, 3 * l + 3)
                    x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                    e = (inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)) * Y_SCALE_GO2
                    b = (1 if fn[l] > 5.0 else 0) * 2 + int(st["qd"][sl][2] >= 0)
                    ec = e - mu4[l, b]
                    ew = ec - rho[l] * prev_ec[l] if k > 40 else ec
                    prev_ec[l] = ec
                    if not eval_on:
                        continue
                    em = float(np.dot(e, e))
                    if not rf:
                        Lr[l] = max(0.0, Lr[l] + 0.80 * max(-2.0, min(2.0, (em - cal["raw_mu"][l]) / cal["raw_std"][l])) - 0.32)
                        if Lr[l] >= h_raw_4:
                            rf = True
                    si = inv4[l, b]
                    Se = si @ ew
                    ki = 0
                    for u in u_list:
                        for sgn in (1.0, -1.0):
                            d = sgn * u
                            Sd = si @ d
                            dn = math.sqrt(max(1e-8, float(np.dot(d, Sd))))
                            proj = float(np.dot(d, Se)) / dn
                            zf = max(-2.0, min(2.0, proj - 0.5 * dn))
                            Lfo[l, ki] = max(0.0, Lfo[l, ki] + 0.80 * zf - 0.32)
                            Lf[l, ki] = max(0.0, Lf[l, ki] + 0.80 * zf - 0.32)
                            if abs(proj) <= 3.5:
                                swin[l][ki].append(proj)
                            ki += 1
                    ml_o = float(np.max(Lfo[l]))
                    mlfi = max(mlfi, ml_o)
                    if ml_o >= h_fast_only:
                        gff = True
                    if float(np.max(Lf[l])) >= h_fast_u:
                        gdf = True
                    scnt[l] += 1
                    if scnt[l] >= 35 and not gdf:
                        for ki in range(10):
                            if len(swin[l][ki]) >= 15:
                                arr = np.asarray(swin[l][ki])
                                med = float(np.median(arr))
                                mad = max(1.0, 1.4826 * float(np.median(np.abs(arr - med))))
                                zb = max(-3.0, min(3.0, (med / mad) * math.sqrt(2.0 * 35 / math.pi)))
                                Ls[l, ki] = max(0.0, Ls[l, ki] + 1.25 * zb - 0.5 * 1.25 * 1.25)
                            swin[l][ki].clear()
                        scnt[l] = 0
                        ms = float(np.max(Ls[l]))
                        mlsi = max(mlsi, ms)
                        if ms >= h_slow_u:
                            gdf = True
                st = sn
            c_raw += int(rf)
            c_gf += int(gff)
            c_gd += int(gdf)
            mlf_list.append(round(mlfi, 2))
            mls_list.append(round(mlsi, 2))
        return {
            "raw_4leg": {"count": c_raw, "n_seeds": n_seeds, "rate": round(c_raw / n_seeds, 4)},
            "gait_phase4_ar1_fast": {
                "count": c_gf, "n_seeds": n_seeds, "rate": round(c_gf / n_seeds, 4),
                "max_Lf_p90": round(float(np.percentile(mlf_list, 90)), 2),
            },
            "gait_phase4_ar1_dual": {
                "count": c_gd, "n_seeds": n_seeds, "rate": round(c_gd / n_seeds, 4),
                "max_Ls_p90": round(float(np.percentile(mls_list, 90)), 2),
            },
        }

    s3_out = {}
    for bp, tag in ((0.0, "shove_0pct"), (0.05, "shove_5pct"), (0.20, "shove_20pct")):
        r = _run_stream(bp, None, 5000)
        s3_out[tag] = r
        print(f"  [S3 {tag:11s}] Raw4={r['raw_4leg']['count']:2d}/30 ({r['raw_4leg']['rate']:5.1%}) | "
              f"GaitAR1-Fast={r['gait_phase4_ar1_fast']['count']:2d}/30 ({r['gait_phase4_ar1_fast']['rate']:5.1%}, Lf_p90={r['gait_phase4_ar1_fast']['max_Lf_p90']:.2f}) | "
              f"GaitAR1-Dual={r['gait_phase4_ar1_dual']['count']:2d}/30 ({r['gait_phase4_ar1_dual']['rate']:5.1%})", flush=True)

    micro_out = {}
    for reg in ("R5_MicroLoad_p2p3kg", "R6_MicroWear_15"):
        r = _run_stream(0.0, reg, 8000)
        micro_out[reg] = r
        print(f"  [MICRO {reg:19s}] Raw4={r['raw_4leg']['count']:2d}/30 ({r['raw_4leg']['rate']:5.1%}) | "
              f"GaitAR1-Fast={r['gait_phase4_ar1_fast']['count']:2d}/30 ({r['gait_phase4_ar1_fast']['rate']:5.1%}) | "
              f"GaitAR1-Dual={r['gait_phase4_ar1_dual']['count']:2d}/30 ({r['gait_phase4_ar1_dual']['rate']:5.1%})", flush=True)

    return s3_out, micro_out, {
        "h_raw_4leg": h_raw_4, "h_fast_only_alpha005": h_fast_only,
        "h_fast_union_0025": h_fast_u, "h_slow_union_0025": h_slow_u,
        "ar1_rho": np.round(cal["rho"], 3).tolist(),
    }


def _eval_hot_delete(proto_legs) -> dict:
    mem = _clone_leg_bank(proto_legs, alpha_max=1.5)[1]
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
    return {"deleted_factor": bid, "delete_ms": dr["delete_ms"], "untouched_param_damage": dmg, "untouched_err_delta": ed, "untouched_checked": len(pre_e) * len(pts)}


def main():
    t0 = time.perf_counter()
    print("=== EMBODIED AI STEP 5.5: GO2 RA-L CLOSURE (GAIT-PHASE4 AR1 S3 + TRUST-REGION + NO-CROSS + MIDWALK C3) ===", flush=True)

    nom_w = _fit_r0_nom_pd(seed=0)
    proto_legs = _build_go2_atomic_bank(nom_w, 9.76, 7.31, 8.18, alpha_max=1.5, seed=0)
    cal = _calibrate_gait_phase4_ar1(nom_w, seed=0)
    print(f"  Atomic bank: {[x.label for x in proto_legs[0].live_leaves()]} | 4x824B = 3,296 B/factor-set | AR(1) rho={np.round(cal['rho'],2).tolist()}", flush=True)

    # --- EXAM 1: Clean 9-method ablation (strips `cross` fig leaf & gives ALL baselines matched P-CBF!) ---
    c3mw_surv = Go2Regime("C3mw_H6_RF55_I20", 6.0, 0.20, (1,1,1, 0.55,0.55,0.55, 1,1,1, 0.55,0.55,0.55), is_composition=True)
    c3mw_ext = Go2Regime("C3mw_Ext_H10_RF40_I12", 10.0, 0.12, (1,1,1, 0.40,0.40,0.40, 1,1,1, 0.40,0.40,0.40), is_composition=True)
    specs = [
        {"name": "R0_Nominal", "regime": "R0_Nominal"},
        {"name": "F1_Heavy_p10kg", "regime": "F1_Heavy_p10kg"},
        {"name": "F1b_ExtremeHeavy_15", "regime": "F1b_ExtremeHeavy_15"},
        {"name": "F2_RightFade_40", "regime": "F2_RightFade_40"},
        {"name": "F2b_ExtremeFade_28", "regime": "F2b_ExtremeFade_28"},
        {"name": "F3_Ice_010", "regime": "F3_Ice_010"},
        {"name": "C1_Heavy10_RFade40", "regime": "C1_Heavy10_RFade40"},
        {"name": "C2_Heavy10_Ice010", "regime": "C2_Heavy10_Ice010"},
        {"name": "C3mw_H6_RF55_I20", "midwalk": True, "switch_step": 80, "n_steps": 380, "custom": c3mw_surv},
        {"name": "C3mw_Ext_H10_RF40_I12", "midwalk": True, "switch_step": 80, "n_steps": 380, "custom": c3mw_ext},
    ]
    methods = (
        "raw_policy", "raw_pcbf",
        "ff_rls", "ff_rls_pcbf",
        "imm4", "imm4_pcbf",
        "factor_a30_no_cbf", "factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf",
    )
    print("\n--- EXAM 1: 9-Way Clean Ablation Across 10 Regimes (10 seeds each) ---", flush=True)
    ex1 = {}
    for sp in specs:
        nm = sp["name"]
        sub = {}
        for md in methods:
            runs = [_run_go2_ex1(sp, md, nom_w, proto_legs, sd) for sd in range(10)]
            surv = sum(int(r["survived"]) for r in runs)
            sub[md] = {
                "survived": surv, "n_seeds": 10, "survival_rate": round(surv / 10.0, 3),
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_vx": round(float(np.mean([r["mean_vx"] for r in runs])), 3),
                "mean_z_m": round(float(np.mean([r["mean_z_m"] for r in runs])), 3),
                "alpha_fr_s0": runs[0]["alpha_fr"],
                "cap_fr_s0": runs[0]["cap_fr"],
            }
        ex1[nm] = sub
        line = " | ".join(f"{m[:9]}:{sub[m]['survived']}/10({sub[m]['mean_x_end_m']:.2f}m)" for m in ("raw_pcbf", "ff_rls_pcbf", "imm4_pcbf", "factor_a30_no_cbf", "factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf"))
        print(f"  {nm:21s} || {line}", flush=True)

    # Zero-forgetting return check (`C1 -> R0`, 10 seeds)
    print("\n--- EXAM 1B: C1 -> R0_Nominal Return Check (10 seeds) ---", flush=True)
    ex1b = {}
    c1_sp = {"name": "C1_Heavy10_RFade40", "regime": "C1_Heavy10_RFade40", "n_steps": 200}
    for md in ("ff_rls_pcbf", "imm4_pcbf", "factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf"):
        runs = [_run_go2_ex1(c1_sp, md, nom_w, proto_legs, sd, return_r0_after=True) for sd in range(10)]
        ex1b[md] = {
            "survived": sum(int(r["survived"]) for r in runs),
            "r0_ret_vx": round(float(np.mean([r["r0_ret_vx"] for r in runs if r["r0_ret_vx"] > 0] or [0.0])), 3),
            "r0_ret_z": round(float(np.mean([r["r0_ret_z"] for r in runs if r["r0_ret_z"] > 0] or [0.0])), 3),
        }
        print(f"  [C1->R0] {md:25s}: surv={ex1b[md]['survived']:2d}/10 | ret_vx={ex1b[md]['r0_ret_vx']:.2f} | ret_z={ex1b[md]['r0_ret_z']:.3f}", flush=True)

    # --- EXAM 2: Obstacle Avoidance (`raw_no_cbf` vs `imm4_p_cbf` vs `factor_fixed_cbf` vs `factor_p_cbf`) + FIXED snapshot names! ---
    print("\n--- EXAM 2: Go2 Solid-Pillar Avoidance (10 seeds x 3 regimes; FIXED snapshot names!) ---", flush=True)
    ex2 = {}
    ex2_tr0 = {}
    for reg in ("R0_Nominal", "C1_Heavy10_RFade40", "C2_Heavy10_Ice010"):
        sub = {}
        t0_sub = {}
        for md in ("raw_no_cbf", "imm4_p_cbf", "factor_fixed_cbf", "factor_p_cbf"):
            spng = None
            if md == "factor_p_cbf" and reg == "R0_Nominal":
                spng = OUT / "step55_go2_obs_r0_ours.png"
            elif md == "factor_p_cbf" and reg == "C1_Heavy10_RFade40":
                spng = OUT / "step55_go2_obs_c1_ours.png"
            runs = [_run_go2_obs_55(reg, md, nom_w, proto_legs, sd, max_steps=520, save_png=(spng if sd == 0 else None)) for sd in range(10)]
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

    # --- EXAM 3: 4-Leg Joint Bonferroni Gait-Phase4 + AR(1) Pre-Whitened S3 & R5/R6 ---
    print("\n--- EXAM 3: 4-Leg Joint Bonferroni GaitPhase4+AR(1) S3 (30 seeds x 0%/5%/20% 35 N shoves) + R5/R6 ---", flush=True)
    ex3_s3, ex3_micro, s3_meta = _eval_s3_and_micro_4leg(nom_w, cal, 30)

    # --- EXAM 4: <1 ms Hot-Delete ---
    print("\n--- EXAM 4: <1 ms Toxic Factor Hot-Delete ---", flush=True)
    ex4 = _eval_hot_delete(proto_legs)
    print(f"  [HOT-DEL F{ex4['deleted_factor']}] {ex4['delete_ms']:.4f} ms | dmg={ex4['untouched_param_damage']:.8f} | chk={ex4['untouched_checked']}", flush=True)

    rep = {
        "platform": "Unitree Go2 (google-deepmind/mujoco_menagerie) + frozen unitree_rl_mjlab PPO ONNX",
        "engine": "MuJoCo 4.2.0 (native mj_step, foot contact forces, mj_ray lidar)",
        "policy_weights_modified": False,
        "plugin_memory_bytes": {"per_factor_per_leg": 824, "legs": 4, "total_per_factor_set_bytes": 3296},
        "s3_locked_4leg_bonf": s3_meta,
        "exam1_ablation_10seed": ex1,
        "exam1b_return_r0_10seed": ex1b,
        "exam2_obstacle_cbf_10seed": ex2,
        "exam2_seed0_traces": ex2_tr0,
        "exam3_s3_4leg_30seed": ex3_s3,
        "exam3b_micro_4leg_30seed": ex3_micro,
        "exam4_hot_delete": ex4,
        "snapshots": {
            "obs_r0_ours": str(OUT / "step55_go2_obs_r0_ours.png"),
            "obs_c1_ours": str(OUT / "step55_go2_obs_c1_ours.png"),
        },
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT / "embodied_mujoco_step55_go2_report.json"
    p_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {p_out} | Total Wall={rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
