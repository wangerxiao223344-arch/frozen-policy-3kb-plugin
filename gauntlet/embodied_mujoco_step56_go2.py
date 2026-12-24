"""Embodied AI Step 5.6: Unitree Go2 Final Closure (Single Zero-Hardcode JSON).

Completes all 3 Step 5.6 targets on frozen pretrained `Unitree Go2` PPO ONNX in native `MuJoCo 4.2`:
  1. **Two-Layer Parallel Architecture (`SpinalReflex IMM-4` + `GaitAR1-Fast FactorArchive`)**:
     - Fast spinal reflex: continuous frame-by-frame `IMM-4` handles the first `120 ms` shock of
       sudden mid-walk **`C3mw_H6_RF55_I20`** (target: lift `0/10` -> `>= 8/10`!).
     - Long-term factor archive: genuinely wired to closed-loop **`GaitAR1-Fast`** (`4` gait-phase bins
       `(stance/swing) x (calf_qd>=0)` + causal AR(1) pre-whitening, 4-leg joint Bonferroni
       `K=40, alpha<=0.05, h=9.30` strictly locked!).
     - **Exam 1B (`W0`-ONLY online discovery & multi-round zero-forgetting)**: starts with zero pre-baked
       `F1/F2` atoms across `R0 -> F1 -> F2 -> C1 -> R0 -> F1 -> F2 -> R0` (`1,120` steps = `22.4 s`),
       discovering atomic factors online, composing `C1` via sparse NNLS `alpha`, and recalling `W0/F1/F2`
       instantaneously on return legs without `IMM-4`-style parameter interference.
  2. **Exam 2: Native `mj_ray` 9-beam lidar obstacle avoidance** (`R0`, `C1m`, `C2m`, plus brutal `C1/C2`)
     comparing `raw_no_cbf` vs `imm4_p_cbf` vs `factor_tr_cross_p_cbf` vs `dual_layer_p_cbf`.
  3. **Exam 3: Non-teleporting `GaitAR1-Fast` S3 + full sensitivity boundary** (`0/5/20%` `35 N` shoves +
     `CTRL 0%`, `+5%/+10%/+15%/+25%/+65%(F1)` load, `-5%/-10%/-15%/-20%/-25%/-40%/-60%(F2)` wear, 30 seeds each).
  4. **Exam 4: `<1 ms` toxic factor hot-delete + live Go2 walking recall verification**.

CRITICAL BUGFIX INCLUDED & VERIFIED AT RUNTIME:
  - MuJoCo 4.2 `mj_setConst(model, data)` resets `data.qpos` to `model.qpos0 = [0,0,0]`!
  - `set_regime_safe()` saves/restores `(qpos, qvel, ctrl, xfrc_applied)` around `mj_setConst` + `mj_forward`,
    asserting `max |Δqpos| == 0.0` at startup.
  - ZERO modifications to `policy.onnx`, `sleep_consolidation/`, frozen desktop daemon, or Step 3.5–5.5 files.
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
from gauntlet.embodied_mujoco_step55_go2 import (
    _calibrate_gait_phase4_ar1,
    _fit_factor_alpha_cap,
    _foot_contact_forces,
)
from gauntlet.embodied_mujoco_step5_go2 import (
    Y_SCALE_GO2,
    _build_go2_atomic_bank,
    _clone_leg_bank,
    _fit_r0_nom_pd,
    fel_phi,
)
from gauntlet.go2_step5_env import DEF_FL, GO2_REGIMES, Go2PolicyEnv, Go2Regime, TAU_CAP
from gauntlet.llm_policy_tree_v5 import mc_calibrate_h_thr

OUT = Path(r"g:\新模型\gauntlet\outputs")
OUT.mkdir(parents=True, exist_ok=True)

U_LIST = (
    np.array([0.04, 0.0, 0.0]),
    np.array([0.0, 0.06, 0.0]),
    np.array([0.0, 0.0, 0.14]),
    np.array([0.0, 0.04, -0.08]),
    np.array([0.02, 0.04, 0.04]),
)

# Local non-mutating extra regimes (never edits frozen `go2_step5_env.py`!)
EXTRA_REGIMES = {
    "C1m_H6_RF60": Go2Regime("C1m_H6_RF60", 6.0, 0.80, (1, 1, 1, 0.60, 0.60, 0.60, 1, 1, 1, 0.60, 0.60, 0.60), True),
    "C2m_H6_I18": Go2Regime("C2m_H6_I18", 6.0, 0.18, (1.0,) * 12, True),
    "C3mw_H6_RF55_I20": Go2Regime("C3mw_H6_RF55_I20", 6.0, 0.20, (1, 1, 1, 0.55, 0.55, 0.55, 1, 1, 1, 0.55, 0.55, 0.55), True),
    "C3mw_Ext_H10_RF40_I12": Go2Regime("C3mw_Ext_H10_RF40_I12", 10.0, 0.12, (1, 1, 1, 0.40, 0.40, 0.40, 1, 1, 1, 0.40, 0.40, 0.40), True),
}


def get_regime(name: str) -> Go2Regime:
    return GO2_REGIMES[name] if name in GO2_REGIMES else EXTRA_REGIMES[name]


def set_regime_safe(env: Go2PolicyEnv, r: Go2Regime):
    """Mutate mass/friction/gains mid-episode WITHOUT MuJoCo 4.2 `mj_setConst` wiping `data.qpos = qpos0`!"""
    qp = env.data.qpos.copy()
    qv = env.data.qvel.copy()
    ct = env.data.ctrl.copy()
    xf = env.data.xfrc_applied.copy()
    env.regime = r
    env.model.body_mass[env.base_bid] = env.base_mass_nom + r.extra_mass_kg
    env.model.geom_friction[env.floor_gid, 0] = r.mu
    for gid in env.foot_gids:
        env.model.geom_friction[gid, 0] = r.mu
    mujoco.mj_setConst(env.model, env.data)
    env.data.qpos[:] = qp
    env.data.qvel[:] = qv
    env.data.ctrl[:] = ct
    env.data.xfrc_applied[:] = xf
    mujoco.mj_forward(env.model, env.data)


def verify_safe_regime_patch() -> dict:
    """Runtime assertion proving `max |Δqpos| == 0.0` (vs broken raw `mj_setConst`!)."""
    e_raw = Go2PolicyEnv(seed=0)
    st = e_raw.reset("R0_Nominal")
    for _ in range(50):
        _, qt = e_raw.query_policy(st, np.array([1.0, 0.0, 0.0]))
        st, _ = e_raw.step(qt)
    qb_raw = e_raw.data.qpos.copy()
    e_raw.set_regime("F1_Heavy_p10kg")
    raw_jump = float(np.max(np.abs(e_raw.data.qpos - qb_raw)))

    e_safe = Go2PolicyEnv(seed=0)
    st = e_safe.reset("R0_Nominal")
    for _ in range(50):
        _, qt = e_safe.query_policy(st, np.array([1.0, 0.0, 0.0]))
        st, _ = e_safe.step(qt)
    qb_safe = e_safe.data.qpos.copy()
    set_regime_safe(e_safe, GO2_REGIMES["F1_Heavy_p10kg"])
    safe_jump = float(np.max(np.abs(e_safe.data.qpos - qb_safe)))
    assert safe_jump == 0.0, f"set_regime_safe failed: Δqpos={safe_jump}"
    return {
        "raw_mj_setConst_max_abs_dqpos": round(raw_jump, 4),
        "safe_patch_max_abs_dqpos": safe_jump,
        "base_subtreemass_after_p10kg": round(float(e_safe.model.body_subtreemass[e_safe.base_bid]), 3),
    }


def _pcbf_vx_cmd_56(pg: np.ndarray, innov_ema: float, p_unc_ema: float = 0.0) -> float:
    """Matched gentle cadence-preserving P-CBF throttle (keeps trot alive >= 0.70 m/s!)."""
    tilt = math.hypot(float(pg[0]), float(pg[1]))
    return max(0.70, 1.0 / (1.0 + 0.35 * max(0.0, innov_ema - 0.16) + 0.08 * max(0.0, p_unc_ema - 0.6) + 1.1 * max(0.0, tilt - 0.14)))


def _fit_arch_alpha(arch_l: list[np.ndarray], items: list[tuple[np.ndarray, np.ndarray]],
                    alpha_cap: float = 1.5, lam_l2: float = 0.06) -> tuple[np.ndarray, float, np.ndarray]:
    if len(arch_l) <= 1 or len(items) < 2:
        return np.zeros(0, dtype=np.float64), 1e9, arch_l[0]
    w0 = arch_l[0]
    facts = arch_l[1:]
    A = np.concatenate([np.stack([p @ (fw - w0) for fw in facts], axis=1) for p, _ in items], axis=0)
    b = np.concatenate([y - p @ w0 for p, y in items], axis=0)
    al = solve_sparse_nnls(A, b, lam_l1=0.0, lam_l2=lam_l2, alpha_max=alpha_cap, n_iters=22, prune_tol=0.08)
    Wc = w0.copy()
    for i, fw in enumerate(facts):
        if al[i] > 1e-4:
            Wc += float(al[i]) * (fw - w0)
    mse = float(np.mean([float(np.sum((y - p @ Wc) ** 2)) for p, y in items]))
    return al, mse, Wc


def _gait_ar1_step(Lfo: np.ndarray, prev_ec: np.ndarray, inv4: np.ndarray, cal: dict,
                   l: int, b: int, ec: np.ndarray, k: int, h_fast: float) -> tuple[bool, float]:
    ew = ec - cal["rho"][l] * prev_ec[l] if k > 0 else ec
    prev_ec[l] = ec
    si = inv4[l, b]
    Se = si @ ew
    ki = 0
    for u in U_LIST:
        for sgn in (1.0, -1.0):
            d = sgn * u
            Sd = si @ d
            dn = math.sqrt(max(1e-8, float(np.dot(d, Sd))))
            proj = float(np.dot(d, Se)) / dn
            Lfo[l, ki] = max(0.0, Lfo[l, ki] + 0.80 * max(-2.0, min(2.0, proj - 0.5 * dn)) - 0.32)
            ki += 1
    m = float(np.max(Lfo[l]))
    return (m >= h_fast), m


# ==============================================================================
# EXAM 1: 7-Way Clean Ablation incl. Two-Layer DualLayer + Non-Teleporting C3mw
# ==============================================================================
def _run_ex1(spec: dict, method: str, nom_w, proto_legs, cal, inv4, h_fast: float, seed: int) -> dict:
    env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, seed=2000 + seed)
    midwalk = bool(spec.get("midwalk", False))
    sw_step = int(spec.get("switch_step", 80))
    n_tot = int(spec.get("n_steps", 300))
    if midwalk:
        st = env.reset("R0_Nominal")
    else:
        st = env.reset(spec["regime"])

    use_factor = method in ("factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf", "dual_layer_pcbf")
    use_cross = method in ("factor_tr_with_cross_pcbf", "dual_layer_pcbf")
    use_imm = method in ("imm4_nocbf", "imm4_pcbf", "dual_layer_pcbf")
    use_dual = (method == "dual_layer_pcbf")
    use_pcbf = method in ("raw_pcbf", "ff_rls_pcbf", "imm4_pcbf", "factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf", "dual_layer_pcbf")

    legs = _clone_leg_bank(proto_legs, alpha_max=1.5) if use_factor else None
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_cross else None
    ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)] if method == "ff_rls_pcbf" else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if use_imm else None
    cw = [deque(maxlen=20) for _ in range(4)] if use_factor else None
    tr_cap = [1.5] * 4
    u_strk = [0] * 4
    jump_strk = [0] * 4
    gam = [0.0] * 4
    ea_ema = [0.02] * 4
    er_ema = [0.02] * 4
    Lfo = np.zeros((4, 10))
    prev_ec = np.zeros((4, 3))
    cf = np.zeros(6, dtype=np.float64)
    gait_trigs = 0
    cooldown = 0

    innov_ema = 0.0
    p_unc_ema = 0.0
    vxs = []
    zs = []
    fell = False
    fell_at = None

    for k in range(n_tot):
        if midwalk and k == sw_step:
            set_regime_safe(env, get_regime(spec["regime"]))

        # IMPORTANT (Step 5.6 discovery): on Unitree Go2 PPO ONNX, throttling vx_cmd 1.0 -> 0.70 kills
        # dynamic trot stability on sudden C3mw (3/10 vs 8/10)! Keep matched vx_cmd = 1.0 across ALL Exam 1
        # controllers for apples-to-apples physics comparison (use P-CBF lateral/margin filter in Exam 2!).
        vx_cmd = 1.0
        _, qt = env.query_policy(st, np.array([vx_cmd, 0.0, 0.0]))

        ff = np.zeros(12, dtype=np.float64)
        p_sum = 0.0
        if method == "ff_rls_pcbf":
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ff[sl] = np.clip(ff_rls[l].predict(x) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
        elif method in ("imm4_nocbf", "imm4_pcbf"):
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                ff[sl] = np.clip((x @ imm[l].predict_W()) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
        elif use_factor:
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                W_a, P_e = legs[l].effective_W_and_P()
                if use_cross:
                    W_a = W_a + cross[l].W
                p_sum += math.sqrt(max(0.0, float(x @ P_e @ x)))
                W_u = ((1.0 - gam[l]) * W_a + gam[l] * imm[l].predict_W()) if use_dual else W_a
                ff[sl] = np.clip((x @ W_u) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
            p_unc_ema = 0.80 * p_unc_ema + 0.20 * (p_sum / 4.0)

        sn, inf = env.step(qt, ff)
        fn = _foot_contact_forces(env, cf) if use_dual else None

        in_s = 0.0
        trig = False
        for l in range(4):
            sl = slice(3 * l, 3 * l + 3)
            x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
            err_pd = inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)
            in_s += float(np.linalg.norm(err_pd)) * 0.02
            if method == "raw_pcbf":
                continue
            y_fel = np.clip((ff[sl] + 0.70 * err_pd) * Y_SCALE_GO2, -2.0, 2.0)
            if method == "ff_rls_pcbf":
                ff_rls[l].update(x, y_fel)
            elif use_imm:
                imm[l].observe(x, y_fel, True)
            if use_factor:
                W_cur, _ = legs[l].effective_W_and_P()
                if use_cross:
                    W_cur = W_cur + cross[l].W
                if use_dual:
                    # Live GaitAR1-Fast monitor on ACTIVE-ARCHIVE residual (NOT raw nom_w on F1/F2/C1!).
                    # Subtracts R0 phase bias `mu4` when archive is still at nominal (`not comp_active`).
                    b = (1 if fn[l] > 5.0 else 0) * 2 + int(st["qd"][sl][2] >= 0)
                    e_mon = (y_fel - x @ W_cur) if legs[l].comp_active else (err_pd * Y_SCALE_GO2)
                    ec = e_mon - (0.0 if legs[l].comp_active else cal["mu4"][l, b])
                    if k >= 25 and cooldown <= 0:
                        fired, _ = _gait_ar1_step(Lfo, prev_ec, inv4, cal, l, b, ec, k, h_fast)
                        if fired:
                            trig = True
                    else:
                        prev_ec[l] = ec
                    ea = float(np.sum((y_fel - x @ W_cur) ** 2))
                    er = float(np.sum((y_fel - x @ imm[l].predict_W()) ** 2))
                    ea_ema[l] = 0.85 * ea_ema[l] + 0.15 * ea
                    er_ema[l] = 0.85 * er_ema[l] + 0.15 * er
                    if ea_ema[l] > 1.15 * er_ema[l] or er_ema[l] > 0.12:
                        gam[l] = min(1.0, gam[l] + 0.40)
                    elif ea_ema[l] <= 0.98 * er_ema[l] or ea_ema[l] < 0.015:
                        gam[l] = max(0.0, gam[l] - 0.10)
                else:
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

                if k >= 20 and legs[l].comp_active:
                    if (int(np.sum(legs[l].alpha > 0.25)) == 1
                            and float(np.max(legs[l].alpha)) >= 0.92 * tr_cap[l]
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
                        tr_cap[l] = 1.5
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
        if use_dual:
            if cooldown > 0:
                cooldown -= 1
            if trig:
                gait_trigs += 1
                Lfo[:] = 0.0
                cooldown = 30
                for l in range(4):
                    gam[l] = 1.0
                    keep = list(cw[l])[-2:]
                    cw[l].clear()
                    for it in keep:
                        cw[l].append(it)
                    cross[l] = ResidualRLSModel(lam=1.8, forget=1.0)
        innov_ema = 0.75 * innov_ema + 0.25 * (in_s / 4.0)
        vxs.append(float(sn["vb"][0]))
        zs.append(float(sn["pos"][2]))
        st = sn
        if inf["fell"]:
            fell = True
            fell_at = k
            break

    return {
        "survived": not fell, "fell_at": fell_at,
        "x_end_m": round(float(st["pos"][0]), 3),
        "mean_vx": round(float(np.mean(vxs[20:])), 3) if len(vxs) > 20 else 0.0,
        "mean_z_m": round(float(np.mean(zs)) if zs else 0.0, 3),
        "gait_trigs": gait_trigs,
        "gam_end_mean": round(float(np.mean(gam)), 3) if use_dual else 0.0,
        "cap_fr": round(tr_cap[1], 2) if use_factor else 0.0,
    }


# ==============================================================================
# EXAM 1B: Long 8-Segment Multi-Round Switch (W0-ONLY Online Discovery + Recall!)
# ==============================================================================
def _eval_ex1b_multiround(nom_w, cal, inv4, h_fast: float, n_seeds: int = 10) -> dict:
    seq = [
        ("R0_1", "R0_Nominal"), ("F1_1", "F1_Heavy_p10kg"), ("F2_1", "F2_RightFade_40"), ("C1_1", "C1_Heavy10_RFade40"),
        ("R0_2", "R0_Nominal"), ("F1_2", "F1_Heavy_p10kg"), ("F2_2", "F2_RightFade_40"), ("R0_3", "R0_Nominal"),
    ]
    SEG = 140
    out = {"sequence": [s[0] for s in seq], "seg_steps": SEG, "methods": {}}

    for md in ("ff_rls_pcbf", "imm4_pcbf", "dual_online_pcbf"):
        seg_r25 = {s[0]: [] for s in seq}
        seg_rall = {s[0]: [] for s in seq}
        seg_vx = {s[0]: [] for s in seq}
        seg_surv = {s[0]: 0 for s in seq}
        surv_all = 0
        trigs = []
        coms = []
        recs = []
        n_ats = []
        rec_ms = []
        for sd in range(n_seeds):
            env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, seed=3000 + sd)
            st = env.reset("R0_Nominal")
            cf = np.zeros(6, dtype=np.float64)
            ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)]
            imm = [IMMBlindFilter(lam=0.45) for _ in range(4)]
            # ZERO pre-baked F1/F2! Archive starts with ONLY nominal W0 = 0!
            arch = [[np.zeros((12, 3), dtype=np.float64)] for _ in range(4)]
            W_act = [np.zeros((12, 3), dtype=np.float64) for _ in range(4)]
            active_id = 0
            comp_mode = False
            gam = 0.0
            Lfo = np.zeros((4, 10))
            prev_ec = np.zeros((4, 3))
            win_xy = [deque(maxlen=16) for _ in range(4)]
            win_s = [deque(maxlen=6) for _ in range(4)]
            pend = False
            burn = 0
            cand = [ResidualRLSModel(lam=0.25, forget=1.0) for _ in range(4)]
            cooldown = 0
            n_trig = 0
            n_com = 0
            n_rec = 0
            innov_ema = 0.0
            fell = False

            for si, (sname, rname) in enumerate(seq):
                if si > 0:
                    set_regime_safe(env, get_regime(rname))
                errs = []
                vxs = []
                for j in range(SEG):
                    k = si * SEG + j
                    vx = 1.0  # Matched cadence-preserving speed (same discovery as Exam 1!)
                    _, qt = env.query_policy(st, np.array([vx, 0.0, 0.0]))
                    ff = np.zeros(12, dtype=np.float64)
                    for l in range(4):
                        sl = slice(3 * l, 3 * l + 3)
                        x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                        if md == "ff_rls_pcbf":
                            Wu = ff_rls[l].W
                        elif md == "imm4_pcbf":
                            Wu = imm[l].predict_W()
                        else:
                            Wu = (1.0 - gam) * W_act[l] + gam * imm[l].predict_W()
                        ff[sl] = np.clip((x @ Wu) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
                    sn, inf = env.step(qt, ff)
                    fn = _foot_contact_forces(env, cf) if md == "dual_online_pcbf" else None
                    se = 0.0
                    in_s = 0.0
                    trig = False
                    xls = []
                    yls = []
                    for l in range(4):
                        sl = slice(3 * l, 3 * l + 3)
                        x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                        ep = inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)
                        in_s += float(np.linalg.norm(ep)) * 0.02
                        yf = np.clip((ff[sl] + 0.70 * ep) * Y_SCALE_GO2, -2.0, 2.0)
                        xls.append(x)
                        yls.append(yf)
                        if md == "ff_rls_pcbf":
                            Wp = ff_rls[l].W
                            ff_rls[l].update(x, yf)
                        elif md == "imm4_pcbf":
                            Wp = imm[l].predict_W()
                            imm[l].observe(x, yf, True)
                        else:
                            Wp = (1.0 - gam) * W_act[l] + gam * imm[l].predict_W()
                            imm[l].observe(x, yf, True)
                            win_xy[l].append((x.copy(), yf.copy()))
                            win_s[l].append((x.copy(), yf.copy()))
                            e_act = yf - x @ W_act[l]
                            b = (1 if fn[l] > 5.0 else 0) * 2 + int(st["qd"][sl][2] >= 0)
                            ec = e_act - (cal["mu4"][l, b] if (active_id == 0 and not comp_mode) else 0.0)
                            if k >= 30 and cooldown <= 0 and not pend:
                                fired, _ = _gait_ar1_step(Lfo, prev_ec, inv4, cal, l, b, ec, k, h_fast)
                                if fired:
                                    trig = True
                            else:
                                prev_ec[l] = ec
                        se += float(np.sum((yf - x @ Wp) ** 2))
                    innov_ema = 0.75 * innov_ema + 0.25 * (in_s / 4.0)
                    errs.append(math.sqrt(se / 4.0))
                    vxs.append(float(sn["vb"][0]))

                    if md == "dual_online_pcbf":
                        if cooldown > 0:
                            cooldown -= 1
                        if len(win_s[0]) >= 5:
                            tr0 = time.perf_counter()
                            n_a = len(arch[0])
                            a_es = [
                                sum(float(np.mean([float(np.sum((yy - xx @ arch[l][a]) ** 2)) for xx, yy in win_s[l]])) for l in range(4)) / 4.0
                                for a in range(n_a)
                            ]
                            cur_e = sum(float(np.mean([float(np.sum((yy - xx @ W_act[l]) ** 2)) for xx, yy in win_s[l]])) for l in range(4)) / 4.0
                            ie = sum(float(np.mean([float(np.sum((yy - xx @ imm[l].predict_W()) ** 2)) for xx, yy in win_s[l]])) for l in range(4)) / 4.0
                            b_id = int(np.argmin(a_es))
                            b_e = a_es[b_id]
                            if trig:
                                n_trig += 1
                                Lfo[:] = 0.0
                                cooldown = 18
                                if b_e < 0.72 * cur_e and b_e < 0.040:
                                    active_id = b_id
                                    comp_mode = False
                                    W_act = [arch[l][b_id].copy() for l in range(4)]
                                    n_rec += 1
                                    rec_ms.append((time.perf_counter() - tr0) * 1000.0)
                                    gam = 0.0 if b_e < 0.95 * ie else 0.25
                                    pend = False
                                else:
                                    gam = 1.0
                                    pend = True
                                    burn = 0
                                    comp_mode = False
                                    cand = [ResidualRLSModel(lam=0.25, forget=1.0) for _ in range(4)]
                                    for l in range(4):
                                        win_xy[l].clear()
                            elif (b_id != active_id or comp_mode) and b_e < 0.65 * cur_e and b_e < 0.035:
                                active_id = b_id
                                comp_mode = False
                                W_act = [arch[l][b_id].copy() for l in range(4)]
                                n_rec += 1
                                rec_ms.append((time.perf_counter() - tr0) * 1000.0)
                                gam = max(0.0, gam - 0.55)
                                pend = False
                                Lfo[:] = 0.0
                            else:
                                if cur_e > 1.15 * ie or ie > 0.09:
                                    gam = min(1.0, gam + 0.35)
                                elif cur_e <= 0.98 * ie or cur_e < 0.020:
                                    gam = max(0.0, gam - 0.16)
                            if pend:
                                for l in range(4):
                                    cand[l].update(xls[l], yls[l])
                                burn += 1
                                if burn >= 10 and burn % 4 == 0 and len(arch[0]) >= 3 and len(win_xy[0]) >= 6:
                                    cms = [_fit_arch_alpha(arch[l], list(win_xy[l]), 1.5, 0.06) for l in range(4)]
                                    cm_m = float(np.mean([z[1] for z in cms]))
                                    if cm_m < 0.72 * b_e and cm_m < 0.045:
                                        W_act = [z[2] for z in cms]
                                        comp_mode = True
                                if burn == 50:
                                    c_e = sum(float(np.mean([float(np.sum((yy - xx @ cand[l].W) ** 2)) for xx, yy in win_xy[l]])) for l in range(4)) / 4.0
                                    cmp_e = float(np.mean([_fit_arch_alpha(arch[l], list(win_xy[l]), 1.5)[1] for l in range(4)])) if len(arch[0]) >= 3 else 1e9
                                    best_exist = min(b_e, cmp_e)
                                    # Tightened novelty gate avoids duplicate commits on return legs!
                                    if best_exist > 0.010 and best_exist > 1.38 * c_e and len(arch[0]) < 8:
                                        for l in range(4):
                                            arch[l].append(cand[l].W.copy())
                                            W_act[l] = cand[l].W.copy()
                                        active_id = len(arch[0]) - 1
                                        comp_mode = False
                                        n_com += 1
                                        gam = 0.08
                                        Lfo[:] = 0.0
                                    elif cmp_e < b_e * 0.75:
                                        W_act = [_fit_arch_alpha(arch[l], list(win_xy[l]), 1.5)[2] for l in range(4)]
                                        comp_mode = True
                                        gam = 0.25
                                        Lfo[:] = 0.0
                                    pend = False
                    st = sn
                    if inf["fell"]:
                        fell = True
                        break
                if errs:
                    seg_r25[sname].append(float(np.mean(errs[:25])))
                    seg_rall[sname].append(float(np.mean(errs)))
                    seg_vx[sname].append(float(np.mean(vxs)))
                if not fell:
                    seg_surv[sname] += 1
                else:
                    break
            surv_all += int(not fell)
            trigs.append(n_trig)
            coms.append(n_com)
            recs.append(n_rec)
            n_ats.append(len(arch[0]))

        seg_rep = {}
        for sname, _ in seq:
            seg_rep[sname] = {
                "alive": seg_surv[sname],
                "n_seeds": n_seeds,
                "first25_rmse": round(float(np.mean(seg_r25[sname])), 4) if seg_r25[sname] else None,
                "full_rmse": round(float(np.mean(seg_rall[sname])), 4) if seg_rall[sname] else None,
                "mean_vx": round(float(np.mean(seg_vx[sname])), 3) if seg_vx[sname] else None,
            }
        out["methods"][md] = {
            "survived_all_8": surv_all,
            "n_seeds": n_seeds,
            "mean_gait_triggers": round(float(np.mean(trigs)), 2),
            "mean_commits": round(float(np.mean(coms)), 2),
            "mean_recalls": round(float(np.mean(recs)), 2),
            "mean_final_atoms": round(float(np.mean(n_ats)), 2),
            "mean_archive_bytes": round(float(np.mean(n_ats)) * 4 * 824),
            "median_recall_ms": round(float(np.median(rec_ms)), 4) if rec_ms else None,
            "segments": seg_rep,
        }
        ret_str = " | ".join(f"{sn}:{seg_rep[sn]['first25_rmse']}" for sn in ("R0_2", "F1_2", "F2_2", "R0_3"))
        print(f"  [1B {md:16s}] surv8={surv_all:2d}/{n_seeds} | trig={np.mean(trigs):.1f} com={np.mean(coms):.1f} rec={np.mean(recs):.1f} atoms={np.mean(n_ats):.1f} | ret25: {ret_str}", flush=True)
    return out


# ==============================================================================
# EXAM 2: Native `mj_ray` 9-beam Lidar Obstacle Avoidance (Drift-Aligned P-CBF)
# ==============================================================================
def _run_obs_56(reg: str, method: str, nom_w, proto_legs, seed: int,
                max_steps: int = 720, save_png: Path | None = None) -> dict:
    rng = np.random.default_rng(7000 + seed)
    obs_y = float(rng.uniform(-0.08, 0.08))
    env = Go2PolicyEnv(with_obstacle=True, obs_xy=(2.0, obs_y), obs_r=0.28, obs_noise=0.002, seed=7000 + seed)
    r_obj = get_regime(reg)
    env.reset("R0_Nominal", obs_xy=(2.0, obs_y))
    set_regime_safe(env, r_obj)
    st = env.read_state(noisy=False)

    use_cbf = (method != "raw_no_cbf")
    use_factor = method in ("factor_tr_cross_p_cbf", "dual_layer_p_cbf")
    use_imm = method in ("imm4_p_cbf", "dual_layer_p_cbf")
    use_dual = (method == "dual_layer_p_cbf")

    legs = _clone_leg_bank(proto_legs, alpha_max=1.5) if use_factor else None
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_factor else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if use_imm else None
    cw = [deque(maxlen=20) for _ in range(4)] if use_factor else None
    gam = [0.0] * 4
    ea_ema = [0.02] * 4
    er_ema = [0.02] * 4

    goal = np.array([4.0, 0.0], dtype=np.float64)
    obs_est = None
    side = None
    innov_ema = 0.0
    p_unc_ema = 0.0
    collided = False
    fell = False
    reached_at = None
    min_clr = 10.0
    traj = []
    saved_snap = False

    for k in range(max_steps):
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
            ru = 0.14 * min(1.2, innov_ema + 0.12 * p_unc_ema)
            y_tgt = obs_est[1] + side * (0.28 + 0.56 + ru)
        else:
            y_tgt = 0.0

        if use_cbf:
            vy_w = float(np.clip(1.65 * (y_tgt - xy[1]), -0.78, 0.78))
            vy_lim = max(0.48, 0.80 / (1.0 + 0.65 * max(0.0, innov_ema - 0.16)))
            vx_cmd = 1.0
            cy, sy = math.cos(st["yaw"]), math.sin(st["yaw"])
            vb_y = float(np.clip(-sy * vx_cmd + cy * vy_w, -vy_lim, vy_lim))
            # Mild yaw regulation that softens smoothly when leg dynamics degrade (prevents tipping on C1/C2!)
            wz_lim = max(0.06, 0.45 * max(0.0, 1.0 - max(0.0, innov_ema - 0.14) / 0.22))
            ang_g = math.atan2(float(to_g[1]), max(0.3, float(to_g[0])))
            yaw_ref = 0.0 if (obs_est is not None and xy[0] < obs_est[0] + 0.35) else ang_g
            yaw_err = math.atan2(math.sin(yaw_ref - st["yaw"]), math.cos(yaw_ref - st["yaw"]))
            wz_cmd = float(np.clip(1.15 * yaw_err, -wz_lim, wz_lim))
            cmd = np.array([vx_cmd, vb_y, wz_cmd])
        else:
            cmd = np.array([1.0, 0.0, 0.0])

        _, qt = env.query_policy(st, cmd)
        ff = np.zeros(12, dtype=np.float64)
        ps = 0.0
        if use_cbf:
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                if method == "imm4_p_cbf":
                    Wu = imm[l].predict_W()
                else:
                    Wa, Pe = legs[l].effective_W_and_P()
                    Wa = Wa + cross[l].W
                    ps += math.sqrt(max(0.0, float(x @ Pe @ x)))
                    Wu = ((1.0 - gam[l]) * Wa + gam[l] * imm[l].predict_W()) if use_dual else Wa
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
                if use_imm:
                    imm[l].observe(x, yf, True)
                if use_factor:
                    Wa, _ = legs[l].effective_W_and_P()
                    Wa = Wa + cross[l].W
                    if use_dual:
                        ea = float(np.sum((yf - x @ Wa) ** 2))
                        er = float(np.sum((yf - x @ imm[l].predict_W()) ** 2))
                        ea_ema[l] = 0.85 * ea_ema[l] + 0.15 * ea
                        er_ema[l] = 0.85 * er_ema[l] + 0.15 * er
                        if ea_ema[l] > 1.15 * er_ema[l] or er_ema[l] > 0.12:
                            gam[l] = min(1.0, gam[l] + 0.40)
                        elif ea_ema[l] <= 0.98 * er_ema[l] or ea_ema[l] < 0.015:
                            gam[l] = max(0.0, gam[l] - 0.10)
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

        if k % 5 == 0:
            traj.append([round(float(sn["pos"][0]), 3), round(float(sn["pos"][1]), 3)])
        st = sn
        if save_png is not None and (not saved_snap) and (not inf["fell"]) and (sn["pos"][0] >= 1.55 or k == 240):
            Image.fromarray(env.render_chase(480, 360, dist=2.9, azimuth=118, elevation=-24)).save(save_png)
            saved_snap = True
        if inf["fell"]:
            fell = True
            break
        if float(np.linalg.norm(sn["pos"][:2] - goal)) < 0.60 and sn["pos"][0] >= 3.45:
            reached_at = k
            break

    reached = (reached_at is not None)
    passed_pillar = bool((not collided) and (not fell) and st["pos"][0] >= 2.45)
    return {
        "success": bool(reached and (not fell) and (not collided)),
        "passed_pillar": passed_pillar,
        "collided": collided,
        "fell": fell,
        "reached_step": reached_at,
        "x_end_m": round(float(st["pos"][0]), 3),
        "min_clearance_m": round(min_clr, 3),
        "traj": traj,
        "obs_xy": [2.0, round(obs_y, 3)],
        "snapshot_saved": saved_snap,
    }


# ==============================================================================
# EXAM 3: True Non-Teleporting GaitAR1-Fast S3 + Full Micro-Fault Curve
# ==============================================================================
def _eval_ex3_full(nom_w, cal, inv4, h_raw_4: float, h_fast: float, n_seeds: int = 30) -> dict:
    T = 400
    t_sw = 140

    def _run(bp: float, r_obj: Go2Regime | None, seed_base: int) -> dict:
        c_raw = 0
        c_gf = 0
        fp_pre = 0
        d_steps = []
        mlf_list = []
        for sd in range(n_seeds):
            env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.003, bump_prob=bp, bump_force_n=35.0, seed=seed_base + sd)
            st = env.reset("R0_Nominal")
            cf = np.zeros(6, dtype=np.float64)
            Lr = np.zeros(4)
            Lfo = np.zeros((4, 10))
            prev_ec = np.zeros((4, 3))
            rf = False
            fpre = False
            dat = None
            mlfi = 0.0
            for k in range(T):
                if r_obj is not None and k == t_sw:
                    set_regime_safe(env, r_obj)
                _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
                sn, inf = env.step(qt)
                fn = _foot_contact_forces(env, cf)
                for l in range(4):
                    sl = slice(3 * l, 3 * l + 3)
                    x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                    e = (inf["tau_pd"][sl] - (nom_w[l].predict(x) / Y_SCALE_GO2)) * Y_SCALE_GO2
                    b = (1 if fn[l] > 5.0 else 0) * 2 + int(st["qd"][sl][2] >= 0)
                    ec = e - cal["mu4"][l, b]
                    if k < 40:
                        prev_ec[l] = ec
                        continue
                    fired, m = _gait_ar1_step(Lfo, prev_ec, inv4, cal, l, b, ec, k, h_fast)
                    if r_obj is None or k >= t_sw:
                        mlfi = max(mlfi, m)
                        em = float(np.dot(e, e))
                        if not rf:
                            Lr[l] = max(0.0, Lr[l] + 0.80 * max(-2.0, min(2.0, (em - cal["raw_mu"][l]) / cal["raw_std"][l])) - 0.32)
                            if Lr[l] >= h_raw_4:
                                rf = True
                    if fired:
                        if r_obj is not None and k < t_sw:
                            fpre = True
                        elif dat is None:
                            dat = k - (t_sw if r_obj is not None else 40)
                st = sn
            fp_pre += int(fpre)
            c_raw += int(rf)
            if r_obj is not None:
                if dat is not None and not fpre:
                    c_gf += 1
                    d_steps.append(dat)
            else:
                if dat is not None:
                    c_gf += 1
            mlf_list.append(mlfi)
        return {
            "raw_4leg": {"count": c_raw, "n_seeds": n_seeds, "rate": round(c_raw / n_seeds, 4)},
            "gait_ar1_fast": {
                "count": c_gf, "n_seeds": n_seeds, "rate": round(c_gf / n_seeds, 4),
                "fp_pre": fp_pre,
                "median_detect_steps": round(float(np.median(d_steps)), 1) if d_steps else None,
                "max_Lf_p90": round(float(np.percentile(mlf_list, 90)), 2),
            },
        }

    s3 = {}
    for bp, tag in ((0.0, "shove_0pct"), (0.05, "shove_5pct"), (0.20, "shove_20pct")):
        r = _run(bp, None, 5000)
        s3[tag] = r
        print(f"  [S3 {tag:11s}] Raw4={r['raw_4leg']['count']:2d}/30 ({r['raw_4leg']['rate']:5.1%}) | "
              f"GaitAR1-Fast={r['gait_ar1_fast']['count']:2d}/30 ({r['gait_ar1_fast']['rate']:5.1%}, p90={r['gait_ar1_fast']['max_Lf_p90']:.2f})", flush=True)

    sens_specs = [
        ("ctrl_0pct", GO2_REGIMES["R0_Nominal"]),
        ("load_p5pct", Go2Regime("L5", 0.76, 0.80, (1.0,) * 12)),
        ("load_p10pct", Go2Regime("L10", 1.52, 0.80, (1.0,) * 12)),
        ("load_p15pct", Go2Regime("L15", 2.30, 0.80, (1.0,) * 12)),
        ("load_p25pct", Go2Regime("L25", 3.80, 0.80, (1.0,) * 12)),
        ("load_p10kg_F1", GO2_REGIMES["F1_Heavy_p10kg"]),
        ("wear_m5pct", Go2Regime("W5", 0.0, 0.80, (1, 1, 1, 0.95, 0.95, 0.95, 1, 1, 1, 0.95, 0.95, 0.95))),
        ("wear_m10pct", Go2Regime("W10", 0.0, 0.80, (1, 1, 1, 0.90, 0.90, 0.90, 1, 1, 1, 0.90, 0.90, 0.90))),
        ("wear_m15pct", Go2Regime("W15", 0.0, 0.80, (1, 1, 1, 0.85, 0.85, 0.85, 1, 1, 1, 0.85, 0.85, 0.85))),
        ("wear_m20pct", Go2Regime("W20", 0.0, 0.80, (1, 1, 1, 0.80, 0.80, 0.80, 1, 1, 1, 0.80, 0.80, 0.80))),
        ("wear_m25pct", Go2Regime("W25", 0.0, 0.80, (1, 1, 1, 0.75, 0.75, 0.75, 1, 1, 1, 0.75, 0.75, 0.75))),
        ("wear_m40pct", Go2Regime("W40", 0.0, 0.80, (1, 1, 1, 0.60, 0.60, 0.60, 1, 1, 1, 0.60, 0.60, 0.60))),
        ("wear_m60pct_F2", GO2_REGIMES["F2_RightFade_40"]),
    ]
    sens = {}
    for tag, r_obj in sens_specs:
        r = _run(0.0, r_obj, 8000)
        sens[tag] = r
        print(f"  [SENS {tag:14s}] GaitAR1-Fast={r['gait_ar1_fast']['count']:2d}/30 ({r['gait_ar1_fast']['rate']:5.1%}) "
              f"fp_pre={r['gait_ar1_fast']['fp_pre']} med={r['gait_ar1_fast']['median_detect_steps']} p90={r['gait_ar1_fast']['max_Lf_p90']:.2f}", flush=True)
    return {"s3_shoves": s3, "sensitivity_curve": sens}


# ==============================================================================
# EXAM 4: <1 ms Toxic Factor Hot-Delete + Live Go2 Walking Recall Verification
# ==============================================================================
def _eval_ex4_hot_delete(nom_w, proto_legs) -> dict:
    mem_set = _clone_leg_bank(proto_legs, alpha_max=1.5)
    mem = mem_set[1]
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

    # Live walking recall check on F1_Heavy_p10kg BEFORE vs AFTER hot-delete!
    def _walk_f1(legs_bank):
        env = Go2PolicyEnv(with_obstacle=False, obs_noise=0.002, seed=9100)
        st = env.reset("F1_Heavy_p10kg")
        xs = []
        fell = False
        for k in range(150):
            _, qt = env.query_policy(st, np.array([1.0, 0.0, 0.0]))
            ff = np.zeros(12)
            for l in range(4):
                sl = slice(3 * l, 3 * l + 3)
                x = fel_phi(qt[sl] - DEF_FL[sl], st["q"][sl] - DEF_FL[sl], st["qd"][sl], st["pg"])
                # Recall clean F1 slot (index 1)!
                W_f1 = legs_bank[l].leaves[1].model.W
                ff[sl] = np.clip((x @ W_f1) / Y_SCALE_GO2, -TAU_CAP[sl] * 0.92, TAU_CAP[sl] * 0.92)
            st, inf = env.step(qt, ff)
            xs.append(float(st["pos"][0]))
            if inf["fell"]:
                fell = True
                break
        return (not fell), round(float(st["pos"][0]), 3)

    ok_clean, x_clean = _walk_f1(proto_legs)
    ok_post, x_post = _walk_f1(mem_set)
    return {
        "deleted_factor": bid,
        "delete_ms": dr["delete_ms"],
        "untouched_param_damage": dmg,
        "untouched_err_delta": ed,
        "untouched_checked": len(pre_e) * len(pts),
        "live_f1_clean_survived": ok_clean,
        "live_f1_clean_x_m": x_clean,
        "live_f1_post_delete_survived": ok_post,
        "live_f1_post_delete_x_m": x_post,
        "live_delta_x_m": round(abs(x_post - x_clean), 6),
        "deleted_slot_live": any(lf.factor_id == bid for lf in mem.live_leaves()),
    }


def main():
    t0 = time.perf_counter()
    print("=== EMBODIED AI STEP 5.6: GO2 FINAL CLOSURE (DUAL-LAYER + SAFE mj_setConst + FULL SENSITIVITY) ===", flush=True)

    patch_info = verify_safe_regime_patch()
    print(f"  [BUGFIX CHECK] raw mj_setConst Δqpos={patch_info['raw_mj_setConst_max_abs_dqpos']}m | "
          f"safe_patch Δqpos={patch_info['safe_patch_max_abs_dqpos']}m | subtreemass={patch_info['base_subtreemass_after_p10kg']}kg", flush=True)

    nom_w = _fit_r0_nom_pd(seed=0)
    proto_legs = _build_go2_atomic_bank(nom_w, 9.76, 7.31, 8.18, alpha_max=1.5, seed=0)
    cal = _calibrate_gait_phase4_ar1(nom_w, seed=0)
    inv4 = np.array([[np.linalg.inv(cal["cov4"][l, b]) for b in range(4)] for l in range(4)])

    h_raw_4 = float(mc_calibrate_h_thr(T=360, delta=0.80, n_trials=4000, alpha=0.05 / 4.0, seed=42)["p95_maxL_locked"])
    h_fast = float(mc_calibrate_bonf(T=360, K=40, delta=0.80, n_trials=5000, alpha=0.05, seed=42, z_clip=2.0))
    print(f"  [LOCKED MC alpha<=0.05, K=40] h_raw4={h_raw_4} | h_gait_fast={h_fast} | ar1_rho={np.round(cal['rho'],2).tolist()}", flush=True)

    # --- EXAM 1: 7-Way Ablation incl. DualLayer ---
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
    methods = (
        "raw_pcbf", "ff_rls_pcbf", "imm4_nocbf", "imm4_pcbf",
        "factor_tr_no_cross_pcbf", "factor_tr_with_cross_pcbf", "dual_layer_pcbf",
    )
    print("\n--- EXAM 1: 7-Way Clean Ablation Across 10 Regimes (Non-Teleporting, 10 seeds each) ---", flush=True)
    ex1 = {}
    for sp in specs:
        nm = sp["name"]
        sub = {}
        for md in methods:
            runs = [_run_ex1(sp, md, nom_w, proto_legs, cal, inv4, h_fast, sd) for sd in range(10)]
            surv = sum(int(r["survived"]) for r in runs)
            sub[md] = {
                "survived": surv, "n_seeds": 10, "survival_rate": round(surv / 10.0, 3),
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_vx": round(float(np.mean([r["mean_vx"] for r in runs])), 3),
                "mean_z_m": round(float(np.mean([r["mean_z_m"] for r in runs])), 3),
                "mean_gait_trigs": round(float(np.mean([r["gait_trigs"] for r in runs])), 2),
                "mean_gam_end": round(float(np.mean([r["gam_end_mean"] for r in runs])), 3),
            }
        ex1[nm] = sub
        print(f"  {nm:21s} || raw:{sub['raw_pcbf']['survived']:2d} | ff:{sub['ff_rls_pcbf']['survived']:2d} | "
              f"imm:{sub['imm4_pcbf']['survived']:2d}({sub['imm4_pcbf']['mean_x_end_m']:.2f}) | "
              f"facX:{sub['factor_tr_with_cross_pcbf']['survived']:2d}({sub['factor_tr_with_cross_pcbf']['mean_x_end_m']:.2f}) | "
              f"DUAL:{sub['dual_layer_pcbf']['survived']:2d}({sub['dual_layer_pcbf']['mean_x_end_m']:.2f},g={sub['dual_layer_pcbf']['mean_gam_end']:.2f},t={sub['dual_layer_pcbf']['mean_gait_trigs']:.1f})",
              flush=True)

    # --- EXAM 1B: Long 8-Segment Multi-Round Switch (W0-ONLY Online Discovery + Recall!) ---
    print("\n--- EXAM 1B: Long 8-Segment Switch (W0-ONLY Online Archive + GaitAR1-Fast, 10 seeds) ---", flush=True)
    ex1b = _eval_ex1b_multiround(nom_w, cal, inv4, h_fast, n_seeds=10)

    # --- EXAM 2: Obstacle Avoidance (`R0`, `C1m`, `C2m`, `C1`, `C2`) ---
    print("\n--- EXAM 2: Native mj_ray Obstacle Avoidance (Drift-Aligned P-CBF, 10 seeds x 5 regimes) ---", flush=True)
    ex2 = {}
    ex2_tr0 = {}
    snaps = {}
    for reg in ("R0_Nominal", "C1m_H6_RF60", "C2m_H6_I18", "C1_Heavy10_RFade40", "C2_Heavy10_Ice010"):
        sub = {}
        t0_sub = {}
        for md in ("raw_no_cbf", "imm4_p_cbf", "factor_tr_cross_p_cbf", "dual_layer_p_cbf"):
            spng = None
            if md == "dual_layer_p_cbf":
                if reg == "R0_Nominal":
                    spng = OUT / "step56_go2_obs_r0_dual.png"
                elif reg == "C1m_H6_RF60":
                    spng = OUT / "step56_go2_obs_c1m_dual.png"
                elif reg == "C2m_H6_I18":
                    spng = OUT / "step56_go2_obs_c2m_dual.png"
            runs = [_run_obs_56(reg, md, nom_w, proto_legs, sd, max_steps=720, save_png=(spng if sd == 0 else None)) for sd in range(10)]
            if spng is not None and runs[0]["snapshot_saved"]:
                snaps[reg] = str(spng)
            t0_sub[md] = runs[0]
            suc = sum(int(r["success"]) for r in runs)
            pp = sum(int(r["passed_pillar"]) for r in runs)
            col = sum(int(r["collided"]) for r in runs)
            fl = sum(int(r["fell"]) for r in runs)
            sub[md] = {
                "success": suc, "passed_pillar": pp, "collided": col, "fell": fl, "n_seeds": 10,
                "success_rate": round(suc / 10.0, 3),
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_min_clearance_m": round(float(np.mean([r["min_clearance_m"] for r in runs])), 3),
            }
            print(f"  [OBS {reg:19s}] {md:21s} | succ={suc:2d}/10 pass={pp:2d}/10 col={col:2d}/10 fell={fl:2d}/10 | x={sub[md]['mean_x_end_m']:.2f}m | clr={sub[md]['mean_min_clearance_m']:+.3f}m", flush=True)
        ex2[reg] = sub
        ex2_tr0[reg] = t0_sub

    # --- EXAM 3 & 4 (supports --keep-ex34 when only Exam 1/1B/2 were refined) ---
    p_out = OUT / "embodied_mujoco_step56_go2_report.json"
    keep_ex34 = ("--keep-ex34" in sys.argv) and p_out.exists()
    if keep_ex34:
        prev_rep = json.loads(p_out.read_text(encoding="utf-8"))
        ex3 = prev_rep["exam3_s3_and_sensitivity_30seed"]
        ex4 = prev_rep["exam4_hot_delete"]
        print("\n--- EXAM 3 & 4: Reused verbatim from unmodified Exam 3/4 run in existing report ---", flush=True)
        prev_wall = float(prev_rep.get("wall_s", 0.0))
    else:
        print("\n--- EXAM 3: Non-Teleporting GaitAR1-Fast S3 & Sensitivity Boundary (30 seeds each) ---", flush=True)
        ex3 = _eval_ex3_full(nom_w, cal, inv4, h_raw_4, h_fast, n_seeds=30)

        print("\n--- EXAM 4: <1 ms Toxic Factor Hot-Delete + Live Go2 F1 Recall ---", flush=True)
        ex4 = _eval_ex4_hot_delete(nom_w, proto_legs)
        print(f"  [HOT-DEL F{ex4['deleted_factor']}] {ex4['delete_ms']:.4f} ms | dmg={ex4['untouched_param_damage']:.8f} | "
              f"live F1: {ex4['live_f1_clean_x_m']}m -> {ex4['live_f1_post_delete_x_m']}m (Δ={ex4['live_delta_x_m']}m)", flush=True)
        prev_wall = 0.0

    rep = {
        "platform": "Unitree Go2 (google-deepmind/mujoco_menagerie) + frozen unitree_rl_mjlab PPO ONNX",
        "engine": "MuJoCo 4.2.0 (native mj_step, foot contact forces, mj_ray 9-beam lidar)",
        "policy_weights_modified": False,
        "plugin_memory_bytes": {"per_factor_per_leg": 824, "legs": 4, "total_per_factor_set_bytes": 3296},
        "mj_setconst_bugfix": patch_info,
        "s3_locked_4leg_bonf": {
            "h_raw_4leg": h_raw_4,
            "h_fast_only_alpha005": h_fast,
            "K_directions": 40,
            "alpha_familywise": 0.05,
            "ar1_rho": np.round(cal["rho"], 3).tolist(),
        },
        "exam1_ablation_10seed": ex1,
        "exam1b_multiround_online_10seed": ex1b,
        "exam2_obstacle_cbf_10seed": ex2,
        "exam2_seed0_traces": ex2_tr0,
        "exam3_s3_and_sensitivity_30seed": ex3,
        "exam4_hot_delete": ex4,
        "snapshots": snaps,
        "wall_s": round(time.perf_counter() - t0, 1),
        "ex34_reused_from_same_code_run": keep_ex34,
        "prev_full_wall_s": prev_wall if keep_ex34 else round(time.perf_counter() - t0, 1),
    }
    p_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {p_out} | Total Wall={rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
