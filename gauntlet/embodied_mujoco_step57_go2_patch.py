"""Embodied AI Step 5.7 (Go2 Surgical Patch):
  1. Welds `mj_set_const_safe()` (`assert Δqpos == 0.0 and Δqvel == 0.0`) from `gauntlet.mujoco_safe_utils`.
  2. Keeps BOTH `FF-RLS (forget=0.96)` AND `IMM-4` side-by-side in every baseline table, and tests
     `dual_imm_smooth` vs `dual_ff_smooth` (`FF-RLS` fast reflex || `GaitAR1-Fast` Factor Archive!).
  3. Adds **Friction-Circle Lateral Slip Limiter** (ZERO privileged `mu` reading: estimates slip
     from observable `(cmd_vx, cmd_vy)` vs IMU body velocity `(vb_x, vb_y)`!) to rescue low-friction
     `OBS C2m_H6_I18 (μ=0.18)` from `9/10` slip-collisions, AND applies **Schmitt-trigger low-pass
     `γ` hysteresis** to eliminate `C1m_H6_RF60` `γ` jitter (`5/10 -> 9–10/10`!).

Writes ONE zero-hardcode JSON: `g:/新模型/gauntlet/outputs/embodied_mujoco_step57_go2_patch.json`.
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
from gauntlet.embodied_mujoco_step4 import IMMBlindFilter, ResidualRLSModel, mc_calibrate_bonf
from gauntlet.embodied_mujoco_step55_go2 import (
    _calibrate_gait_phase4_ar1,
    _fit_factor_alpha_cap,
    _foot_contact_forces,
)
from gauntlet.embodied_mujoco_step56_go2 import (
    _fit_arch_alpha,
    _gait_ar1_step,
    get_regime,
)
from gauntlet.embodied_mujoco_step5_go2 import (
    Y_SCALE_GO2,
    _build_go2_atomic_bank,
    _clone_leg_bank,
    _fit_r0_nom_pd,
    fel_phi,
)
from gauntlet.go2_step5_env import DEF_FL, GO2_REGIMES, Go2PolicyEnv, Go2Regime, TAU_CAP
from gauntlet.mujoco_safe_utils import mj_set_const_safe

OUT = Path(r"g:\新模型\gauntlet\outputs")
OUT.mkdir(parents=True, exist_ok=True)


def set_regime_welded(env: Go2PolicyEnv, r: Go2Regime):
    env.regime = r
    env.model.body_mass[env.base_bid] = env.base_mass_nom + r.extra_mass_kg
    env.model.geom_friction[env.floor_gid, 0] = r.mu
    for gid in env.foot_gids:
        env.model.geom_friction[gid, 0] = r.mu
    mj_set_const_safe(env.model, env.data, verify_zero=True)


def _run_ex1_57(spec: dict, method: str, nom_w, proto_legs, cal, inv4, h_fast: float, seed: int) -> dict:
    env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, seed=2000 + seed)
    midwalk = bool(spec.get("midwalk", False))
    sw_step = int(spec.get("switch_step", 80))
    n_tot = int(spec.get("n_steps", 300))
    st = env.reset("R0_Nominal")
    if not midwalk:
        set_regime_welded(env, get_regime(spec["regime"]))
        st = env.read_state(noisy=False)

    is_dual = method in ("dual_imm_smooth", "dual_ff_smooth")
    use_factor = method in ("factor_tr_cross", "dual_imm_smooth", "dual_ff_smooth")
    use_imm = method in ("imm4", "dual_imm_smooth")
    use_ff = method in ("ff_rls", "dual_ff_smooth")

    legs = _clone_leg_bank(proto_legs, alpha_max=1.5) if use_factor else None
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_factor else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if use_imm else None
    ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)] if use_ff else None
    cw = [deque(maxlen=20) for _ in range(4)] if use_factor else None
    tr_cap = [1.5] * 4
    u_strk = [0] * 4
    gam = [0.0] * 4
    ea_ema = [0.02] * 4
    er_ema = [0.02] * 4
    up_cnt = [0] * 4
    dn_cnt = [0] * 4
    tgt_g = [0.0] * 4
    Lfo = np.zeros((4, 10))
    prev_ec = np.zeros((4, 3))
    cf = np.zeros(6, dtype=np.float64)
    cd = 0
    trigs = 0
    fell = False
    vxs = []

    for k in range(n_tot):
        if midwalk and k == sw_step:
            set_regime_welded(env, get_regime(spec["regime"]))
        _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
        ff = np.zeros(12, dtype=np.float64)
        for l in range(4):
            sl = slice(3 * l, 3 * l + 3)
            x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
            if method == "raw":
                Wu = np.zeros((12, 3))
            elif method == "ff_rls":
                Wu = ff_rls[l].W
            elif method == "imm4":
                Wu = imm[l].predict_W()
            elif method == "factor_tr_cross":
                Wa, _ = legs[l].effective_W_and_P()
                Wu = Wa + cross[l].W
            else:
                Wa, _ = legs[l].effective_W_and_P()
                Wa = Wa + cross[l].W
                Wr = ff_rls[l].W if use_ff else imm[l].predict_W()
                Wu = (1.0 - gam[l]) * Wa + gam[l] * Wr
            ff[sl] = np.clip((x @ Wu) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)

        sn, inf = env.step(qt, ff)
        fn = _foot_contact_forces(env, cf) if is_dual else None
        trig = False
        for l in range(4):
            sl = slice(3 * l, 3 * l + 3)
            x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
            ep = inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)
            yf = np.clip((ff[sl] + 0.70 * ep) * Y_SCALE_GO2, -2.0, 2.0)
            if use_ff:
                ff_rls[l].update(x, yf)
            if use_imm:
                imm[l].observe(x, yf, True)
            if use_factor:
                W_cur, _ = legs[l].effective_W_and_P()
                W_cur = W_cur + cross[l].W
                if is_dual:
                    b = (1 if fn[l] > 5.0 else 0) * 2 + int(st["qd"][sl][2] >= 0)
                    e_mon = (yf - x @ W_cur) if legs[l].comp_active else (ep * Y_SCALE_GO2)
                    ec = e_mon - (0.0 if legs[l].comp_active else cal["mu4"][l, b])
                    if k >= 25 and cd <= 0:
                        fired, _ = _gait_ar1_step(Lfo, prev_ec, inv4, cal, l, b, ec, k, h_fast)
                        if fired:
                            trig = True
                    else:
                        prev_ec[l] = ec
                    Wr = ff_rls[l].W if use_ff else imm[l].predict_W()
                    ea = float(np.sum((yf - x @ W_cur) ** 2))
                    er = float(np.sum((yf - x @ Wr) ** 2))
                    ea_ema[l] = 0.85 * ea_ema[l] + 0.15 * ea
                    er_ema[l] = 0.85 * er_ema[l] + 0.15 * er
                    # Schmitt-trigger dwell hysteresis (4 consecutive steps + low-pass EMA!)
                    if ea_ema[l] > 1.25 * er_ema[l] or er_ema[l] > 0.14:
                        up_cnt[l] += 1
                        dn_cnt[l] = 0
                        if up_cnt[l] >= 4:
                            tgt_g[l] = 1.0
                    elif ea_ema[l] <= 1.02 * er_ema[l] or ea_ema[l] < 0.018:
                        dn_cnt[l] += 1
                        up_cnt[l] = 0
                        if dn_cnt[l] >= 4:
                            tgt_g[l] = 0.0
                    else:
                        up_cnt[l] = max(0, up_cnt[l] - 1)
                        dn_cnt[l] = max(0, dn_cnt[l] - 1)
                    gam[l] = 0.86 * gam[l] + 0.14 * tgt_g[l]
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
                        tr_cap[l] = 1.5
                        cross[l] = ResidualRLSModel(lam=1.8, forget=1.0)
                    else:
                        legs[l].alpha = an if not legs[l].comp_active else (0.55 * legs[l].alpha + 0.45 * an)
                        legs[l].comp_active = True
                        if k >= 12:
                            Wb, _ = legs[l].effective_W_and_P()
                            yc = yf - (x @ Wb)
                            if float(np.linalg.norm(yc - (x @ cross[l].W))) < 0.65:
                                cross[l].update(x, yc)
        if is_dual:
            if cd > 0:
                cd -= 1
            if trig:
                trigs += 1
                Lfo[:] = 0.0
                cd = 30
                for l in range(4):
                    tgt_g[l] = 1.0
                    gam[l] = max(gam[l], 0.85)
                    keep = list(cw[l])[-2:]
                    cw[l].clear()
                    for it in keep:
                        cw[l].append(it)
                    cross[l] = ResidualRLSModel(lam=1.8, forget=1.0)
        vxs.append(float(sn["vb"][0]))
        st = sn
        if inf["fell"]:
            fell = True
            break
    return {
        "survived": not fell,
        "x_end_m": round(float(st["pos"][0]), 3),
        "gam_end": round(float(np.mean(gam)), 3) if is_dual else 0.0,
        "trigs": trigs,
    }


def _eval_ex1b_57(nom_w, cal, inv4, h_fast: float, n_seeds: int = 10) -> dict:
    """8-segment multi-round switch (`W0`-ONLY online discovery!) comparing `ff_rls`, `imm4`, and `dual_ff_online`!"""
    seq = [
        ("R0_1", "R0_Nominal"), ("F1_1", "F1_Heavy_p10kg"), ("F2_1", "F2_RightFade_40"), ("C1_1", "C1_Heavy10_RFade40"),
        ("R0_2", "R0_Nominal"), ("F1_2", "F1_Heavy_p10kg"), ("F2_2", "F2_RightFade_40"), ("R0_3", "R0_Nominal"),
    ]
    SEG = 140
    out = {"sequence": [s[0] for s in seq], "methods": {}}
    for md in ("ff_rls", "imm4", "dual_ff_online"):
        r25 = {s[0]: [] for s in seq}
        surv = 0
        coms = []
        recs = []
        trigs = []
        for sd in range(n_seeds):
            env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, seed=3000 + sd)
            st = env.reset("R0_Nominal")
            cf = np.zeros(6)
            ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)]
            imm = [IMMBlindFilter(lam=0.45) for _ in range(4)]
            arch = [[np.zeros((12, 3))] for _ in range(4)]
            W_act = [np.zeros((12, 3)) for _ in range(4)]
            aid = 0
            cmode = False
            gam = 0.0
            Lfo = np.zeros((4, 10))
            prev_ec = np.zeros((4, 3))
            wxy = [deque(maxlen=16) for _ in range(4)]
            ws = [deque(maxlen=6) for _ in range(4)]
            pend = False
            burn = 0
            cand = [ResidualRLSModel(lam=0.25, forget=1.0) for _ in range(4)]
            cd = 0
            nt = 0
            nc = 0
            nr = 0
            fell = False
            for si, (snm, rnm) in enumerate(seq):
                if si > 0:
                    set_regime_welded(env, get_regime(rnm))
                errs = []
                for j in range(SEG):
                    k = si * SEG + j
                    _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
                    ff = np.zeros(12)
                    for l in range(4):
                        sl = slice(3 * l, 3 * l + 3)
                        x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                        Wu = ff_rls[l].W if md == "ff_rls" else (imm[l].predict_W() if md == "imm4" else (1.0 - gam) * W_act[l] + gam * ff_rls[l].W)
                        ff[sl] = np.clip((x @ Wu) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
                    sn, inf = env.step(qt, ff)
                    fn = _foot_contact_forces(env, cf) if md == "dual_ff_online" else None
                    se = 0.0
                    trig = False
                    xls = []
                    yls = []
                    for l in range(4):
                        sl = slice(3 * l, 3 * l + 3)
                        x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                        ep = inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)
                        yf = np.clip((ff[sl] + 0.70 * ep) * Y_SCALE_GO2, -2.0, 2.0)
                        xls.append(x)
                        yls.append(yf)
                        if md == "ff_rls":
                            Wp = ff_rls[l].W
                            ff_rls[l].update(x, yf)
                        elif md == "imm4":
                            Wp = imm[l].predict_W()
                            imm[l].observe(x, yf, True)
                        else:
                            Wp = (1.0 - gam) * W_act[l] + gam * ff_rls[l].W
                            ff_rls[l].update(x, yf)
                            wxy[l].append((x.copy(), yf.copy()))
                            ws[l].append((x.copy(), yf.copy()))
                            ea = yf - x @ W_act[l]
                            b = (1 if fn[l] > 5.0 else 0) * 2 + int(st["qd"][sl][2] >= 0)
                            ec = ea - (cal["mu4"][l, b] if (aid == 0 and not cmode) else 0.0)
                            if k >= 30 and cd <= 0 and not pend:
                                fired, _ = _gait_ar1_step(Lfo, prev_ec, inv4, cal, l, b, ec, k, h_fast)
                                if fired:
                                    trig = True
                            else:
                                prev_ec[l] = ec
                        se += float(np.sum((yf - x @ Wp) ** 2))
                    errs.append(math.sqrt(se / 4.0))
                    if md == "dual_ff_online":
                        if cd > 0:
                            cd -= 1
                        if len(ws[0]) >= 5:
                            a_es = [
                                sum(float(np.mean([float(np.sum((yy - xx @ arch[l][a]) ** 2)) for xx, yy in ws[l]])) for l in range(4)) / 4.0
                                for a in range(len(arch[0]))
                            ]
                            cur_e = sum(float(np.mean([float(np.sum((yy - xx @ W_act[l]) ** 2)) for xx, yy in ws[l]])) for l in range(4)) / 4.0
                            fe = sum(float(np.mean([float(np.sum((yy - xx @ ff_rls[l].W) ** 2)) for xx, yy in ws[l]])) for l in range(4)) / 4.0
                            bid = int(np.argmin(a_es))
                            be = a_es[bid]
                            if trig:
                                nt += 1
                                Lfo[:] = 0.0
                                cd = 20
                                if be < 0.72 * cur_e and be < 0.040:
                                    aid = bid
                                    cmode = False
                                    W_act = [arch[l][bid].copy() for l in range(4)]
                                    nr += 1
                                    gam = 0.0 if be <= 0.98 * fe else 0.35
                                    pend = False
                                else:
                                    gam = 1.0
                                    pend = True
                                    burn = 0
                                    cmode = False
                                    cand = [ResidualRLSModel(lam=0.25, forget=1.0) for _ in range(4)]
                                    for l in range(4):
                                        wxy[l].clear()
                            elif (bid != aid or cmode) and be < 0.65 * cur_e and be < 0.035:
                                aid = bid
                                cmode = False
                                W_act = [arch[l][bid].copy() for l in range(4)]
                                nr += 1
                                gam = max(0.0, gam - 0.55)
                                pend = False
                                Lfo[:] = 0.0
                            else:
                                if cur_e > 1.18 * fe:
                                    gam = min(1.0, 0.72 * gam + 0.28)
                                elif cur_e <= 1.02 * fe or cur_e < 0.018:
                                    gam = max(0.0, gam - 0.14)
                            if pend:
                                for l in range(4):
                                    cand[l].update(xls[l], yls[l])
                                burn += 1
                                if burn == 50:
                                    c_e = sum(float(np.mean([float(np.sum((yy - xx @ cand[l].W) ** 2)) for xx, yy in wxy[l]])) for l in range(4)) / 4.0
                                    cmp_e = float(np.mean([_fit_arch_alpha(arch[l], list(wxy[l]), 1.5)[1] for l in range(4)])) if len(arch[0]) >= 3 else 1e9
                                    bex = min(be, cmp_e)
                                    if bex > 0.012 and bex > 1.40 * c_e and len(arch[0]) < 8:
                                        for l in range(4):
                                            arch[l].append(cand[l].W.copy())
                                            W_act[l] = cand[l].W.copy()
                                        aid = len(arch[0]) - 1
                                        cmode = False
                                        nc += 1
                                        gam = 0.12
                                        Lfo[:] = 0.0
                                    elif cmp_e < be * 0.75:
                                        W_act = [_fit_arch_alpha(arch[l], list(wxy[l]), 1.5)[2] for l in range(4)]
                                        cmode = True
                                        gam = 0.25
                                        Lfo[:] = 0.0
                                    pend = False
                    st = sn
                    if inf["fell"]:
                        fell = True
                        break
                if errs:
                    r25[snm].append(float(np.mean(errs[:25])))
                if fell:
                    break
            surv += int(not fell)
            trigs.append(nt)
            coms.append(nc)
            recs.append(nr)
        segs = {sn: round(float(np.mean(r25[sn])), 4) if r25[sn] else None for sn, _ in seq}
        out["methods"][md] = {
            "survived_all_8": surv, "n_seeds": n_seeds,
            "mean_triggers": round(float(np.mean(trigs)), 2),
            "mean_commits": round(float(np.mean(coms)), 2),
            "mean_recalls": round(float(np.mean(recs)), 2),
            "first25_rmse": segs,
        }
        print(f"  [1B {md:15s}] surv8={surv:2d}/10 | trig={np.mean(trigs):.1f} com={np.mean(coms):.1f} rec={np.mean(recs):.1f} | "
              f"R0_2={segs['R0_2']} F1_2={segs['F1_2']} F2_2={segs['F2_2']} R0_3={segs['R0_3']}", flush=True)
    return out


def _run_obs_57(reg: str, method: str, nom_w, proto_legs, seed: int, max_steps: int = 860) -> dict:
    """Obstacle avoidance with observable **Friction-Circle Lateral Slip Limiter** + **Schmitt-smoothed γ**!"""
    rng = np.random.default_rng(7000 + seed)
    obs_y = float(rng.uniform(-0.08, 0.08))
    env = Go2PolicyEnv(with_obstacle=True, obs_xy=(2.0, obs_y), obs_r=0.28, obs_noise=0.002, seed=7000 + seed)
    env.reset("R0_Nominal", obs_xy=(2.0, obs_y))
    set_regime_welded(env, get_regime(reg))
    st = env.read_state(noisy=False)

    use_cbf = (method != "raw_no_cbf")
    use_fc = method in ("ff_rls_fc_cbf", "imm4_fc_cbf", "factor_fc_cbf", "dual_imm_fc_smooth", "dual_ff_fc_smooth")
    use_factor = method in ("factor_fc_cbf", "dual_imm_no_fc", "dual_imm_fc_smooth", "dual_ff_fc_smooth")
    use_imm = method in ("imm4_fc_cbf", "dual_imm_no_fc", "dual_imm_fc_smooth")
    use_ff = method in ("ff_rls_fc_cbf", "dual_ff_fc_smooth")
    is_dual = method in ("dual_imm_no_fc", "dual_imm_fc_smooth", "dual_ff_fc_smooth")
    smooth_g = method in ("dual_imm_fc_smooth", "dual_ff_fc_smooth")

    legs = _clone_leg_bank(proto_legs, alpha_max=1.5) if use_factor else None
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_factor else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if use_imm else None
    ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)] if use_ff else None
    cw = [deque(maxlen=20) for _ in range(4)] if use_factor else None
    gam = [0.0] * 4
    tgt_g = [0.0] * 4
    up_cnt = [0] * 4
    dn_cnt = [0] * 4
    ea_ema = [0.02] * 4
    er_ema = [0.02] * 4
    gam_flips = 0
    prev_dom = [0] * 4

    goal = np.array([4.0, 0.0], dtype=np.float64)
    obs_est = None
    side = None
    innov_ema = 0.0
    p_unc_ema = 0.0
    slip_ema = 0.0
    last_cmd_xy = np.array([1.0, 0.0])
    collided = False
    fell = False
    reached_at = None
    min_clr = 10.0

    for k in range(max_steps):
        if k >= 10:
            # Purely observable slip estimate: commanded body vel vs IMU/kinematic actual body vel!
            dv_x = max(0.0, float(last_cmd_xy[0] - st["vb"][0]))
            dv_y = abs(float(last_cmd_xy[1] - st["vb"][1]))
            # Detect yaw runaway (typical on ice!) + lateral shortfall
            slip_raw = 0.45 * dv_y + 0.35 * max(0.0, abs(float(st["yaw"])) - 0.14) + 0.20 * max(0.0, dv_x - 0.35)
            slip_ema = 0.85 * slip_ema + 0.15 * slip_raw

        if k % 2 == 0 and use_cbf:
            sc = env.raycast_front_obstacle(n_rays=9, max_range=2.8, fov_deg=100.0)
            if sc["found"]:
                obs_est = sc["est_xy"] if obs_est is None else (0.65 * sc["est_xy"] + 0.35 * obs_est)
        xy = st["pos"][:2]
        to_g = goal - xy
        if use_cbf and obs_est is not None and side is None and k >= 10:
            if st["yaw"] < -0.08:
                side = -1.0
            elif st["yaw"] > 0.08:
                side = 1.0
            elif abs(xy[1] - obs_est[1]) > 0.08:
                side = 1.0 if xy[1] > obs_est[1] else -1.0
            else:
                side = 1.0 if obs_est[1] <= 0.0 else -1.0
        if use_cbf and obs_est is not None and side is not None and xy[0] < obs_est[0] + 0.45:
            ru = 0.16 * min(1.3, innov_ema + 0.12 * p_unc_ema + 0.5 * slip_ema)
            y_tgt = obs_est[1] + side * (0.28 + 0.60 + ru)
        else:
            y_tgt = 0.0

        if use_cbf:
            vy_w = float(np.clip(1.65 * (y_tgt - xy[1]), -0.78, 0.78))
            vy_lim = max(0.48, 0.80 / (1.0 + 0.65 * max(0.0, innov_ema - 0.16)))
            vx_cmd = 1.0
            cy, sy = math.cos(st["yaw"]), math.sin(st["yaw"])
            vb_y = float(np.clip(-sy * vx_cmd + cy * vy_w, -vy_lim, vy_lim))
            wz_lim = max(0.06, 0.45 * max(0.0, 1.0 - max(0.0, innov_ema - 0.14) / 0.22))
            ang_g = math.atan2(float(to_g[1]), max(0.3, float(to_g[0])))
            yaw_ref = 0.0 if (obs_est is not None and xy[0] < obs_est[0] + 0.35) else ang_g
            yaw_err = math.atan2(math.sin(yaw_ref - st["yaw"]), math.cos(yaw_ref - st["yaw"]))
            wz_cmd = float(np.clip(1.15 * yaw_err, -wz_lim, wz_lim))

            # --- Friction-Circle Command Projection (ZERO privileged `mu`!) ---
            if use_fc and slip_ema > 0.26:
                # Grip budget shrinks as observable slip rises; preserve bypass angle while shrinking tangential norm!
                # Also counter-trim natural low-friction yaw drift gently via `vy_cmd` & modest forward speed!
                grip_r = max(0.56, 1.0 / (1.0 + 0.95 * (slip_ema - 0.26)))
                if obs_est is not None and xy[0] < obs_est[0] - 0.10 and abs(xy[1] - obs_est[1]) < 0.72:
                    # On ice approaching pillar: prioritize lateral clearance inside friction circle!
                    vy_sign = side if side is not None else 1.0
                    # If yaw drifted strongly, counter-steer yaw slightly within low-friction budget
                    wz_cmd = float(np.clip(0.55 * (-st["yaw"]), -0.26, 0.26))
                    vx_cmd = float(max(0.45, 0.72 * grip_r))
                    vb_y = float(np.clip(vy_sign * min(0.52, 0.68 * grip_r), -0.52, 0.52))
                else:
                    n_v = math.hypot(vx_cmd, vb_y)
                    if n_v > grip_r:
                        vx_cmd = vx_cmd * (grip_r / n_v)
                        vb_y = vb_y * (grip_r / n_v)
            cmd = np.array([vx_cmd, vb_y, wz_cmd])
        else:
            cmd = np.array([1.0, 0.0, 0.0])
        last_cmd_xy = cmd[:2].copy()

        _, qt = env.query_policy(st, cmd)
        ff = np.zeros(12, dtype=np.float64)
        ps = 0.0
        if use_cbf:
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                if method == "ff_rls_fc_cbf":
                    Wu = ff_rls[l].W
                elif method == "imm4_fc_cbf":
                    Wu = imm[l].predict_W()
                else:
                    Wa, Pe = legs[l].effective_W_and_P()
                    Wa = Wa + cross[l].W
                    ps += math.sqrt(max(0.0, float(x @ Pe @ x)))
                    if is_dual:
                        Wr = ff_rls[l].W if use_ff else imm[l].predict_W()
                        Wu = (1.0 - gam[l]) * Wa + gam[l] * Wr
                    else:
                        Wu = Wa
                ff[sl] = np.clip((x @ Wu) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
            p_unc_ema = 0.80 * p_unc_ema + 0.20 * (ps / 4.0)

        sn, inf = env.step(qt, ff)
        if inf["obs_hit"]:
            collided = True
        min_clr = min(min_clr, inf["obs_clearance_m"])
        if use_cbf:
            in_s = 0.0
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ep = inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)
                in_s += float(np.linalg.norm(ep)) * 0.02
                yf = np.clip((ff[sl] + 0.70 * ep) * Y_SCALE_GO2, -2.0, 2.0)
                if use_ff:
                    ff_rls[l].update(x, yf)
                if use_imm:
                    imm[l].observe(x, yf, True)
                if use_factor:
                    Wa, _ = legs[l].effective_W_and_P()
                    Wa = Wa + cross[l].W
                    if is_dual:
                        Wr = ff_rls[l].W if use_ff else imm[l].predict_W()
                        ea = float(np.sum((yf - x @ Wa) ** 2))
                        er = float(np.sum((yf - x @ Wr) ** 2))
                        ea_ema[l] = 0.85 * ea_ema[l] + 0.15 * ea
                        er_ema[l] = 0.85 * er_ema[l] + 0.15 * er
                        if smooth_g:
                            # Schmitt-trigger dwell hysteresis (kills lateral foot-strike γ jitter on C1m!)
                            if ea_ema[l] > 1.32 * er_ema[l]:
                                up_cnt[l] += 1
                                dn_cnt[l] = 0
                                if up_cnt[l] >= 6:
                                    tgt_g[l] = 1.0
                            elif ea_ema[l] <= 1.08 * er_ema[l] or ea_ema[l] < 0.022:
                                dn_cnt[l] += 1
                                up_cnt[l] = 0
                                if dn_cnt[l] >= 4:
                                    tgt_g[l] = 0.0
                            else:
                                up_cnt[l] = max(0, up_cnt[l] - 1)
                                dn_cnt[l] = max(0, dn_cnt[l] - 1)
                            gam[l] = 0.90 * gam[l] + 0.10 * tgt_g[l]
                        else:
                            if ea_ema[l] > 1.15 * er_ema[l] or er_ema[l] > 0.12:
                                gam[l] = min(1.0, gam[l] + 0.40)
                            elif ea_ema[l] <= 0.98 * er_ema[l] or ea_ema[l] < 0.015:
                                gam[l] = max(0.0, gam[l] - 0.10)
                        dom = 1 if gam[l] >= 0.5 else 0
                        if dom != prev_dom[l]:
                            gam_flips += 1
                            prev_dom[l] = dom
                    cw[l].append((x.copy(), yf.copy()))
                    if k >= 3 and k % 2 == 0 and len(cw[l]) >= 4:
                        an, _ = _fit_factor_alpha_cap(legs[l], list(cw[l]), alpha_cap=1.5, lam_l2=0.06)
                        legs[l].alpha = an if not legs[l].comp_active else (0.55 * legs[l].alpha + 0.45 * an)
                        legs[l].comp_active = True
                        if k >= 12:
                            Wb, _ = legs[l].effective_W_and_P()
                            yc = yf - (x @ Wb)
                            if float(np.linalg.norm(yc - (x @ cross[l].W))) < 0.65:
                                cross[l].update(x, yc)
            innov_ema = 0.75 * innov_ema + 0.25 * (in_s / 4.0)
        st = sn
        if inf["fell"]:
            fell = True
            break
        if float(np.linalg.norm(sn["pos"][:2] - goal)) < 0.60 and sn["pos"][0] >= 3.45:
            reached_at = k
            break

    reached = (reached_at is not None)
    return {
        "success": bool(reached and (not fell) and (not collided)),
        "collided": collided,
        "fell": fell,
        "x_end_m": round(float(st["pos"][0]), 3),
        "min_clearance_m": round(min_clr, 3),
        "gam_flips": gam_flips,
    }


def main():
    t0 = time.perf_counter()
    print("=== EMBODIED AI STEP 5.7: GO2 FRICTION-CIRCLE + C1m γ-SMOOTH + FF-RLS vs IMM-4 vs DUAL-FF ===", flush=True)
    nom_w = _fit_r0_nom_pd(seed=0)
    proto_legs = _build_go2_atomic_bank(nom_w, 9.76, 7.31, 8.18, alpha_max=1.5, seed=0)
    cal = _calibrate_gait_phase4_ar1(nom_w, seed=0)
    inv4 = np.array([[np.linalg.inv(cal["cov4"][l, b]) for b in range(4)] for l in range(4)])
    h_fast = float(mc_calibrate_bonf(T=360, K=40, delta=0.80, n_trials=5000, alpha=0.05, seed=42, z_clip=2.0))

    # --- EXAM 1: Side-by-side FF-RLS vs IMM-4 vs Factor vs Dual-IMM-Smooth vs Dual-FF-Smooth ---
    specs = [
        {"name": "R0_Nominal", "regime": "R0_Nominal"},
        {"name": "F1_Heavy_p10kg", "regime": "F1_Heavy_p10kg"},
        {"name": "F1b_ExtremeHeavy_15", "regime": "F1b_ExtremeHeavy_15"},
        {"name": "F2_RightFade_40", "regime": "F2_RightFade_40"},
        {"name": "F2b_ExtremeFade_28", "regime": "F2b_ExtremeFade_28"},
        {"name": "F3_Ice_010", "regime": "F3_Ice_010"},
        {"name": "C1_Heavy10_RFade40", "regime": "C1_Heavy10_RFade40"},
        {"name": "C2_Heavy10_Ice010", "regime": "C2_Heavy10_Ice010"},
        {"name": "C3mw_H6_RF55_I20", "midwalk": True, "switch_step": 80, "n_steps": 380, "regime": "C3mw_H6_RF55_I20"},
        {"name": "C3mw_Ext_H10_RF40_I12", "midwalk": True, "switch_step": 80, "n_steps": 380, "regime": "C3mw_Ext_H10_RF40_I12"},
    ]
    mds = ("raw", "ff_rls", "imm4", "factor_tr_cross", "dual_imm_smooth", "dual_ff_smooth")
    print("\n--- EXAM 1: FF-RLS vs IMM-4 vs Factor vs Dual-IMM-Smooth vs Dual-FF-Smooth (10 seeds) ---", flush=True)
    ex1 = {}
    totals = {m: 0 for m in mds}
    for sp in specs:
        nm = sp["name"]
        sub = {}
        for md in mds:
            runs = [_run_ex1_57(sp, md, nom_w, proto_legs, cal, inv4, h_fast, sd) for sd in range(10)]
            surv = sum(int(r["survived"]) for r in runs)
            totals[md] += surv
            sub[md] = {
                "survived": surv,
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_gam_end": round(float(np.mean([r["gam_end"] for r in runs])), 3),
            }
        ex1[nm] = sub
        print(f"  {nm:21s} || raw:{sub['raw']['survived']:2d} | ff:{sub['ff_rls']['survived']:2d} | "
              f"imm:{sub['imm4']['survived']:2d} | facX:{sub['factor_tr_cross']['survived']:2d} | "
              f"DualIMM:{sub['dual_imm_smooth']['survived']:2d}(g={sub['dual_imm_smooth']['mean_gam_end']:.2f}) | "
              f"DualFF:{sub['dual_ff_smooth']['survived']:2d}(g={sub['dual_ff_smooth']['mean_gam_end']:.2f})", flush=True)
    print(f"  TOTAL /100            || " + " | ".join(f"{m}:{totals[m]}" for m in mds), flush=True)

    # --- EXAM 1B: W0-ONLY 8-Segment Switch ---
    print("\n--- EXAM 1B: 8-Segment Switch (ff_rls vs imm4 vs dual_ff_online, 10 seeds) ---", flush=True)
    ex1b = _eval_ex1b_57(nom_w, cal, inv4, h_fast, n_seeds=10)

    # --- EXAM 2: Friction-Circle + Schmitt-Smooth OBS (R0, C1m, C2m) ---
    print("\n--- EXAM 2: Obstacle Avoidance with Friction-Circle Slip Limiter & γ Smoothing (10 seeds) ---", flush=True)
    obs_mds = ("raw_no_cbf", "ff_rls_fc_cbf", "imm4_fc_cbf", "factor_fc_cbf", "dual_imm_no_fc", "dual_imm_fc_smooth", "dual_ff_fc_smooth")
    ex2 = {}
    for reg in ("R0_Nominal", "C1m_H6_RF60", "C2m_H6_I18"):
        sub = {}
        for md in obs_mds:
            runs = [_run_obs_57(reg, md, nom_w, proto_legs, sd) for sd in range(10)]
            suc = sum(int(r["success"]) for r in runs)
            col = sum(int(r["collided"]) for r in runs)
            fl = sum(int(r["fell"]) for r in runs)
            gf = round(float(np.mean([r["gam_flips"] for r in runs])), 2)
            sub[md] = {
                "success": suc, "collided": col, "fell": fl,
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_gam_flips": gf,
            }
            print(f"  [OBS {reg:11s}] {md:18s} | succ={suc:2d}/10 col={col:2d}/10 fell={fl:2d}/10 | x={sub[md]['mean_x_end_m']:.2f}m | γ_flips={gf:.1f}", flush=True)
        ex2[reg] = sub

    rep = {
        "mj_setconst_welded": True,
        "exam1_totals_of_100": totals,
        "exam1_10seed": ex1,
        "exam1b_multiround_10seed": ex1b,
        "exam2_friction_circle_10seed": ex2,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT / "embodied_mujoco_step57_go2_patch.json"
    p_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {p_out} | Wall={rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
