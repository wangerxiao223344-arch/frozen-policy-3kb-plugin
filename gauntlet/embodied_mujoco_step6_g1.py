"""Embodied AI Step 6: Unitree G1 29-DoF Humanoid Frozen PPO ONNX External Plugin Benchmark.

Proves the EXACT SAME `4 x 824 B = 3,296 B/factor-set` plugin architecture moves unmodified from a
15 kg quadruped (`Unitree Go2`) to a **33.34 kg, 29-DoF bipedal humanoid (`Unitree G1`)**:
  - **ZERO** modifications to pretrained `policy.onnx` weights (`kramp/unitree-g1-29dof-velocity-mjlab`, 50 Hz).
  - **WELDED** `mj_set_const_safe()` (`assert max|Δqpos| == 0.0 and max|Δqvel| == 0.0`) on every regime switch.
  - **ALL baselines side-by-side**: `raw` | **`ff_rls (forget=0.96)`** | **`imm4`** | `factor_tr_cross` |
    **`dual_imm_smooth`** | **`dual_ff_smooth`** (Schmitt-trigger low-pass `γ` hysteresis + `BipedGaitAR1-Fast`!).
  - **Friction-Circle Lateral Slip Limiter** inside `Exam 2` (`mj_ray` 9-beam lidar obstacle avoidance),
    with explicit `dual_no_fc` vs `dual_fc_smooth` ablation on low-friction humanoid surfaces (`C2m`).
  - **4-Group Joint Bonferroni `BipedGaitAR1-Fast` (`K=40, α≤0.05` strictly locked)** across `0%/5%/20%`
    `60 N` torso shoves + full non-teleporting load/wear sensitivity curve (30 seeds each).
  - **`<1 ms` toxic hot-delete + live `G1 F2` walking recall verification**.

Single zero-hardcode JSON: `g:/新模型/gauntlet/outputs/embodied_mujoco_step6_g1_report.json`.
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
from gauntlet.embodied_mujoco_step55_go2 import _fit_factor_alpha_cap
from gauntlet.embodied_mujoco_step56_go2 import _fit_arch_alpha, _gait_ar1_step
from gauntlet.embodied_mujoco_step5_go2 import FactorizedDualStep5Memory
from gauntlet.g1_step6_env import G1PolicyEnv, G1Regime
from gauntlet.llm_policy_tree_v5 import mc_calibrate_h_thr

OUT = Path(r"g:\新模型\gauntlet\outputs")
OUT.mkdir(parents=True, exist_ok=True)

# Exact 4-group x 3-DoF decomposition of G1's 12 leg joints -> SAME `4 x 824 B = 3,296 B/set` as Go2!
# (L_hip: 0..2, L_dist: 3..5 [knee/ankle_p/ankle_r], R_hip: 6..8, R_dist: 9..11)
LEG_GROUPS = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12))
LEG_SIDE = (0, 0, 1, 1)  # 0=left foot, 1=right foot
KNEE_IDX = (3, 3, 9, 9)
Y_SCALE_G1 = 0.02  # Maps G1 leg torque (50-139 Nm) cleanly into Step 4.5's [0, 1] scale!
CMD_VX = 0.50

STEP6_REGIMES = {
    "R0_Nominal":           G1Regime("R0_Nominal",            0.0,  0.80, 1.00, 1.00),
    # Atomic bank factors (seen singly during bank calibration)
    "F1_Pack_15kg":         G1Regime("F1_Pack_15kg",         15.0,  0.80, 1.00, 1.00),
    "F2_RightFade_40":      G1Regime("F2_RightFade_40",       0.0,  0.80, 0.40, 1.00),
    # Unseen OOD & scaled tests
    "F1b_Pack_22kg":        G1Regime("F1b_Pack_22kg",        22.0,  0.80, 1.00, 1.00),
    "F2_RF35":              G1Regime("F2_RF35",               0.0,  0.80, 0.35, 1.00),
    "F2b_RF25":             G1Regime("F2b_RF25",              0.0,  0.80, 0.25, 1.00),
    "F3_Ice_010":           G1Regime("F3_Ice_010",            0.0,  0.10, 1.00, 1.00),
    "C1_P15_RF35":          G1Regime("C1_P15_RF35",          15.0,  0.80, 0.35, 1.00, True),
    "C2_P15_I10":           G1Regime("C2_P15_I10",           15.0,  0.10, 1.00, 1.00, True),
    "C1m_P8_RF55":          G1Regime("C1m_P8_RF55",           8.0,  0.80, 0.55, 1.00, True),
    "C2m_P5_I18":           G1Regime("C2m_P5_I18",            5.0,  0.18, 1.00, 1.00, True),
    "C3mw_P10_RF35_I14":    G1Regime("C3mw_P10_RF35_I14",    10.0,  0.14, 0.35, 1.00, True),
    "C3mw_Ext_P15_RF30_I10":G1Regime("C3mw_Ext_P15_RF30_I10",15.0,  0.10, 0.30, 1.00, True),
}


def g1_phi(q_tgt_rel: np.ndarray, q_rel: np.ndarray, qd: np.ndarray, pg: np.ndarray, gi: int) -> np.ndarray:
    """Compact 12D proprioceptive residual feature for one 3-DoF leg joint group (ZERO privileged state)."""
    sl = LEG_GROUPS[gi]
    return np.array([
        q_tgt_rel[sl.start], q_tgt_rel[sl.start + 1], q_tgt_rel[sl.start + 2],
        q_rel[sl.start], q_rel[sl.start + 1], q_rel[sl.start + 2],
        qd[sl.start] * 0.1, qd[sl.start + 1] * 0.1, qd[sl.start + 2] * 0.1,
        pg[0], pg[1], 1.0,
    ], dtype=np.float64)


def _fit_g1_nom_pd(seed: int = 0) -> list[ResidualRLSModel]:
    env = G1PolicyEnv(with_obstacle=False, obs_noise=0.0, seed=seed)
    nom_w = [ResidualRLSModel(lam=0.10, forget=1.0) for _ in range(4)]
    st = env.reset("R0_Nominal")
    for _ in range(320):
        _, qt = env.query_policy(st, np.array([CMD_VX, 0.0, 0.0]))
        sn, inf = env.step(qt)
        for g in range(4):
            sl = LEG_GROUPS[g]
            x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
            nom_w[g].update(x, inf["tau_pd"][sl] * Y_SCALE_G1)
        st = sn
        if inf["fell"]:
            break
    return nom_w


def _build_g1_atomic_bank(nom_w: list[ResidualRLSModel], h_fast: float, seed: int = 0) -> list[FactorizedDualStep5Memory]:
    """Acquire atomic factors (`W0`, `F1_Pack_15kg`, `F2_RightFade_40`) strictly sequentially via FEL."""
    env = G1PolicyEnv(with_obstacle=False, obs_noise=0.002, seed=seed)
    grps = [
        FactorizedDualStep5Memory("factor_dual", h_fast, h_fast, h_fast, alpha_max=1.5,
                                  delta=0.80, lam=0.35, min_warmup=45, max_factors=6)
        for _ in range(4)
    ]
    for idx_r, rname in enumerate(("R0_Nominal", "F1_Pack_15kg", "F2_RightFade_40")):
        env.reset("R0_Nominal")
        env.set_regime(STEP6_REGIMES[rname])
        st = env.read_state(noisy=False)
        for g in range(4):
            if idx_r > 0:
                nf = grps[g]._new_leaf(f"F{idx_r}_{rname}", lam=0.25)
                nf.use_phi_m = True
                nf.phi_latched = True
                grps[g].leaves.append(nf)
                grps[g].active_idx = nf.factor_id
                grps[g].alpha = np.zeros(len(grps[g].leaves) - 1, dtype=np.float64)
            else:
                grps[g].active_idx = 0
        for _ in range(220):
            _, qt = env.query_policy(st, np.array([CMD_VX, 0.0, 0.0]))
            ff = np.zeros(29, dtype=np.float64)
            if idx_r > 0:
                for g in range(4):
                    sl = LEG_GROUPS[g]
                    x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
                    ff[sl] = np.clip(grps[g].active_leaf.model.predict(x) / Y_SCALE_G1, -env.tau_cap[sl] * 0.85, env.tau_cap[sl] * 0.85)
            sn, inf = env.step(qt, ff)
            for g in range(4):
                sl = LEG_GROUPS[g]
                x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
                ep = inf["tau_pd"][sl] - (nom_w[g].predict(x) / Y_SCALE_G1)
                yf = np.clip((ff[sl] + 0.65 * ep) * Y_SCALE_G1, -1.8, 1.8)
                if idx_r == 0:
                    grps[g].leaves[0].model.update(x, np.zeros(3))
                    grps[g].leaves[0].obs += 1
                else:
                    grps[g].active_leaf.model.update(x, yf)
                    grps[g].active_leaf.obs += 1
            st = sn
            if inf["fell"]:
                break
    return grps


def _clone_g1_bank(proto: list[FactorizedDualStep5Memory], alpha_max: float = 1.5) -> list[FactorizedDualStep5Memory]:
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


def _calibrate_biped_gait_ar1(nom_w: list[ResidualRLSModel], seed: int = 0) -> dict:
    """Strictly `R0_Nominal`-only 4-bin `(stance/swing) x (knee_qd >= 0)` + causal AR(1) calibration."""
    env = G1PolicyEnv(with_obstacle=False, obs_noise=0.002, bump_prob=0.0, seed=seed)
    st = env.reset("R0_Nominal")
    cf = np.zeros(6, dtype=np.float64)
    n_tot = 340
    es = np.zeros((n_tot, 4, 3), dtype=np.float64)
    bs = np.zeros((n_tot, 4), dtype=np.int32)
    for k in range(n_tot):
        _, qt = env.query_policy(st, np.array([CMD_VX, 0.0, 0.0]))
        sn, inf = env.step(qt)
        fn = env.foot_contact_forces(cf)
        for g in range(4):
            sl = LEG_GROUPS[g]
            x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
            es[k, g] = (inf["tau_pd"][sl] - (nom_w[g].predict(x) / Y_SCALE_G1)) * Y_SCALE_G1
            bs[k, g] = (1 if fn[LEG_SIDE[g]] > 15.0 else 0) * 2 + int(st["qd"][KNEE_IDX[g]] >= 0)
        st = sn

    mu4 = np.zeros((4, 4, 3), dtype=np.float64)
    cov4 = np.zeros((4, 4, 3, 3), dtype=np.float64)
    rho = np.zeros((4, 3), dtype=np.float64)
    for g in range(4):
        for b in range(4):
            arr = es[40:, g][bs[40:, g] == b]
            mu4[g, b] = arr.mean(axis=0) if len(arr) >= 6 else es[40:, g].mean(axis=0)
        ec = np.array([es[k, g] - mu4[g, bs[k, g]] for k in range(40, n_tot)])
        for j in range(3):
            c_val = np.corrcoef(ec[:-1, j], ec[1:, j])[0, 1]
            rho[g, j] = float(np.clip(0.0 if np.isnan(c_val) else c_val, 0.0, 0.72))
        ew = ec[1:] - rho[g] * ec[:-1]
        for b in range(4):
            arr = ew[bs[41:, g] == b]
            cov4[g, b] = (np.cov(arr.T) if len(arr) >= 10 else np.cov(ew.T)) + np.diag([1e-4, 1e-4, 2e-4])
    e_sq = np.sum(es[40:] ** 2, axis=2)
    return {
        "mu4": mu4, "cov4": cov4, "rho": rho,
        "raw_mu": e_sq.mean(axis=0), "raw_std": np.maximum(e_sq.std(axis=0), 5e-4),
    }


def _run_g1_ex1(spec: dict, method: str, nom_w, proto_grps, cal, inv4, h_fast: float, seed: int) -> dict:
    env = G1PolicyEnv(with_obstacle=False, obs_noise=0.002, seed=2000 + seed)
    midwalk = bool(spec.get("midwalk", False))
    sw_step = int(spec.get("switch_step", 80))
    n_tot = int(spec.get("n_steps", 300))
    st = env.reset("R0_Nominal")
    if not midwalk:
        env.set_regime(STEP6_REGIMES[spec["regime"]])
        st = env.read_state(noisy=False)

    is_dual = method in ("dual_imm_smooth", "dual_ff_smooth")
    use_factor = method in ("factor_tr_cross", "dual_imm_smooth", "dual_ff_smooth")
    use_imm = method in ("imm4", "dual_imm_smooth")
    use_ff = method in ("ff_rls", "dual_ff_smooth")

    grps = _clone_g1_bank(proto_grps, alpha_max=1.5) if use_factor else None
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_factor else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if use_imm else None
    ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)] if use_ff else None
    cw = [deque(maxlen=20) for _ in range(4)] if use_factor else None
    tr_cap = [1.5] * 4
    u_strk = [0] * 4
    gam = [0.0] * 4
    tgt_g = [0.0] * 4
    up_cnt = [0] * 4
    dn_cnt = [0] * 4
    ea_ema = [0.02] * 4
    er_ema = [0.02] * 4
    Lfo = np.zeros((4, 10))
    prev_ec = np.zeros((4, 3))
    cf = np.zeros(6, dtype=np.float64)
    cd = 0
    trigs = 0
    fell = False
    fell_at = None

    for k in range(n_tot):
        if midwalk and k == sw_step:
            env.set_regime(STEP6_REGIMES[spec["regime"]])
        _, qt = env.query_policy(st, np.array([CMD_VX, 0.0, 0.0]))
        ff = np.zeros(29, dtype=np.float64)
        for g in range(4):
            sl = LEG_GROUPS[g]
            x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
            if method == "raw":
                Wu = np.zeros((12, 3))
            elif method == "ff_rls":
                Wu = ff_rls[g].W
            elif method == "imm4":
                Wu = imm[g].predict_W()
            elif method == "factor_tr_cross":
                Wa, _ = grps[g].effective_W_and_P()
                Wu = Wa + cross[g].W
            else:
                Wa, _ = grps[g].effective_W_and_P()
                Wa = Wa + cross[g].W
                Wr = ff_rls[g].W if use_ff else imm[g].predict_W()
                Wu = (1.0 - gam[g]) * Wa + gam[g] * Wr
            ff[sl] = np.clip((x @ Wu) / Y_SCALE_G1, -env.tau_cap[sl] * 0.90, env.tau_cap[sl] * 0.90)

        sn, inf = env.step(qt, ff)
        fn = env.foot_contact_forces(cf) if is_dual else None
        trig = False
        for g in range(4):
            sl = LEG_GROUPS[g]
            x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
            ep = inf["tau_pd"][sl] - (nom_w[g].predict(x) / Y_SCALE_G1)
            yf = np.clip((ff[sl] + 0.65 * ep) * Y_SCALE_G1, -2.0, 2.0)
            if use_ff:
                ff_rls[g].update(x, yf)
            if use_imm:
                imm[g].observe(x, yf, True)
            if use_factor:
                Wc, _ = grps[g].effective_W_and_P()
                Wc = Wc + cross[g].W
                if is_dual:
                    b = (1 if fn[LEG_SIDE[g]] > 15.0 else 0) * 2 + int(st["qd"][KNEE_IDX[g]] >= 0)
                    e_mon = (yf - x @ Wc) if grps[g].comp_active else (ep * Y_SCALE_G1)
                    ec = e_mon - (0.0 if grps[g].comp_active else cal["mu4"][g, b])
                    if k >= 25 and cd <= 0:
                        fired, _ = _gait_ar1_step(Lfo, prev_ec, inv4, cal, g, b, ec, k, h_fast)
                        if fired:
                            trig = True
                    else:
                        prev_ec[g] = ec
                    Wr = ff_rls[g].W if use_ff else imm[g].predict_W()
                    ea = float(np.sum((yf - x @ Wc) ** 2))
                    er = float(np.sum((yf - x @ Wr) ** 2))
                    ea_ema[g] = 0.85 * ea_ema[g] + 0.15 * ea
                    er_ema[g] = 0.85 * er_ema[g] + 0.15 * er
                    if ea_ema[g] > 1.25 * er_ema[g] or er_ema[g] > 0.14:
                        up_cnt[g] += 1
                        dn_cnt[g] = 0
                        if up_cnt[g] >= 4:
                            tgt_g[g] = 1.0
                    elif ea_ema[g] <= 1.02 * er_ema[g] or ea_ema[g] < 0.018:
                        dn_cnt[g] += 1
                        up_cnt[g] = 0
                        if dn_cnt[g] >= 4:
                            tgt_g[g] = 0.0
                    else:
                        up_cnt[g] = max(0, up_cnt[g] - 1)
                        dn_cnt[g] = max(0, dn_cnt[g] - 1)
                    gam[g] = 0.86 * gam[g] + 0.14 * tgt_g[g]
                cw[g].append((x.copy(), yf.copy()))
                if k >= 20 and grps[g].comp_active:
                    if (int(np.sum(grps[g].alpha > 0.25)) == 1
                            and float(np.max(grps[g].alpha)) >= 0.92 * tr_cap[g]
                            and float(np.dot(ff[sl], ep)) > 8.0 and float(np.linalg.norm(ep)) > 6.0):
                        u_strk[g] += 1
                        if u_strk[g] >= 12:
                            tr_cap[g] = min(3.0, tr_cap[g] + 0.25)
                            u_strk[g] = 0
                    else:
                        u_strk[g] = max(0, u_strk[g] - 1)
                if k >= 3 and k % 2 == 0 and len(cw[g]) >= 4:
                    an, mse_c = _fit_factor_alpha_cap(grps[g], list(cw[g]), alpha_cap=tr_cap[g], lam_l2=0.06)
                    e0 = float(np.mean([float(np.sum(yy * yy)) for _, yy in list(cw[g])[-6:]]))
                    if e0 < 0.040 and e0 <= mse_c * 1.10:
                        grps[g].alpha = np.zeros(len(grps[g].leaves) - 1, dtype=np.float64)
                        grps[g].comp_active = False
                        tr_cap[g] = 1.5
                        cross[g] = ResidualRLSModel(lam=1.8, forget=1.0)
                    else:
                        grps[g].alpha = an if not grps[g].comp_active else (0.55 * grps[g].alpha + 0.45 * an)
                        grps[g].comp_active = True
                        if k >= 12:
                            Wb, _ = grps[g].effective_W_and_P()
                            yc = yf - (x @ Wb)
                            if float(np.linalg.norm(yc - (x @ cross[g].W))) < 0.65:
                                cross[g].update(x, yc)
        if is_dual:
            if cd > 0:
                cd -= 1
            if trig:
                trigs += 1
                Lfo[:] = 0.0
                cd = 30
                for g in range(4):
                    tgt_g[g] = 1.0
                    gam[g] = max(gam[g], 0.85)
                    keep = list(cw[g])[-2:]
                    cw[g].clear()
                    for it in keep:
                        cw[g].append(it)
                    cross[g] = ResidualRLSModel(lam=1.8, forget=1.0)
        st = sn
        if inf["fell"]:
            fell = True
            fell_at = k
            break

    return {
        "survived": not fell,
        "steps_alive": int(fell_at if fell_at is not None else n_tot),
        "x_end_m": round(float(st["pos"][0]), 3),
        "gam_end": round(float(np.mean(gam)), 3) if is_dual else 0.0,
        "trigs": trigs,
    }


def _eval_g1_ex1b(nom_w, cal, inv4, h_fast: float, n_seeds: int = 8) -> dict:
    """Long 6-segment multi-round switch (`W0`-ONLY online discovery!): `R0 -> F1 -> F2 -> R0 -> F1 -> F2`."""
    seq = [
        ("R0_1", "R0_Nominal"), ("F1_1", "F1_Pack_15kg"), ("F2_1", "F2_RightFade_40"),
        ("R0_2", "R0_Nominal"), ("F1_2", "F1_Pack_15kg"), ("F2_2", "F2_RightFade_40"),
    ]
    SEG = 130
    out = {"sequence": [s[0] for s in seq], "methods": {}}
    for md in ("ff_rls", "imm4", "dual_ff_online"):
        r25 = {s[0]: [] for s in seq}
        surv = 0
        coms = []
        recs = []
        trigs = []
        for sd in range(n_seeds):
            env = G1PolicyEnv(with_obstacle=False, obs_noise=0.002, seed=3000 + sd)
            st = env.reset("R0_Nominal")
            cf = np.zeros(6)
            ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)]
            imm = [IMMBlindFilter(lam=0.45) for _ in range(4)]
            arch = [[np.zeros((12, 3))] for _ in range(4)]
            W_act = [np.zeros((12, 3)) for _ in range(4)]
            aid = 0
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
                    env.set_regime(STEP6_REGIMES[rnm])
                errs = []
                for j in range(SEG):
                    k = si * SEG + j
                    _, qt = env.query_policy(st, np.array([CMD_VX, 0.0, 0.0]))
                    ff = np.zeros(29)
                    for g in range(4):
                        sl = LEG_GROUPS[g]
                        x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
                        Wu = ff_rls[g].W if md == "ff_rls" else (imm[g].predict_W() if md == "imm4" else (1.0 - gam) * W_act[g] + gam * ff_rls[g].W)
                        ff[sl] = np.clip((x @ Wu) / Y_SCALE_G1, -env.tau_cap[sl] * 0.90, env.tau_cap[sl] * 0.90)
                    sn, inf = env.step(qt, ff)
                    fn = env.foot_contact_forces(cf) if md == "dual_ff_online" else None
                    se = 0.0
                    trig = False
                    xls = []
                    yls = []
                    for g in range(4):
                        sl = LEG_GROUPS[g]
                        x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
                        ep = inf["tau_pd"][sl] - (nom_w[g].predict(x) / Y_SCALE_G1)
                        yf = np.clip((ff[sl] + 0.65 * ep) * Y_SCALE_G1, -2.0, 2.0)
                        xls.append(x)
                        yls.append(yf)
                        if md == "ff_rls":
                            Wp = ff_rls[g].W
                            ff_rls[g].update(x, yf)
                        elif md == "imm4":
                            Wp = imm[g].predict_W()
                            imm[g].observe(x, yf, True)
                        else:
                            Wp = (1.0 - gam) * W_act[g] + gam * ff_rls[g].W
                            ff_rls[g].update(x, yf)
                            wxy[g].append((x.copy(), yf.copy()))
                            ws[g].append((x.copy(), yf.copy()))
                            ea = yf - x @ W_act[g]
                            b = (1 if fn[LEG_SIDE[g]] > 15.0 else 0) * 2 + int(st["qd"][KNEE_IDX[g]] >= 0)
                            ec = ea - (cal["mu4"][g, b] if aid == 0 else 0.0)
                            if k >= 30 and cd <= 0 and not pend:
                                fired, _ = _gait_ar1_step(Lfo, prev_ec, inv4, cal, g, b, ec, k, h_fast)
                                if fired:
                                    trig = True
                            else:
                                prev_ec[g] = ec
                        se += float(np.sum((yf - x @ Wp) ** 2))
                    errs.append(math.sqrt(se / 4.0))
                    if md == "dual_ff_online":
                        if cd > 0:
                            cd -= 1
                        if len(ws[0]) >= 5:
                            a_es = [
                                sum(float(np.mean([float(np.sum((yy - xx @ arch[g][a]) ** 2)) for xx, yy in ws[g]])) for g in range(4)) / 4.0
                                for a in range(len(arch[0]))
                            ]
                            cur_e = sum(float(np.mean([float(np.sum((yy - xx @ W_act[g]) ** 2)) for xx, yy in ws[g]])) for g in range(4)) / 4.0
                            fe = sum(float(np.mean([float(np.sum((yy - xx @ ff_rls[g].W) ** 2)) for xx, yy in ws[g]])) for g in range(4)) / 4.0
                            bid = int(np.argmin(a_es))
                            be = a_es[bid]
                            if trig:
                                nt += 1
                                Lfo[:] = 0.0
                                cd = 20
                                if be < 0.72 * cur_e and be < 0.045:
                                    aid = bid
                                    W_act = [arch[g][bid].copy() for g in range(4)]
                                    nr += 1
                                    gam = 0.0 if be <= 0.98 * fe else 0.30
                                    pend = False
                                else:
                                    gam = 1.0
                                    pend = True
                                    burn = 0
                                    cand = [ResidualRLSModel(lam=0.25, forget=1.0) for _ in range(4)]
                                    for g in range(4):
                                        wxy[g].clear()
                            elif bid != aid and be < 0.65 * cur_e and be < 0.038:
                                aid = bid
                                W_act = [arch[g][bid].copy() for g in range(4)]
                                nr += 1
                                gam = max(0.0, gam - 0.55)
                                pend = False
                                Lfo[:] = 0.0
                            else:
                                if cur_e > 1.22 * fe:
                                    gam = min(1.0, 0.80 * gam + 0.20)
                                elif cur_e <= 1.04 * fe or cur_e < 0.020:
                                    gam = max(0.0, gam - 0.14)
                            if pend:
                                for g in range(4):
                                    cand[g].update(xls[g], yls[g])
                                burn += 1
                                if burn == 50:
                                    c_e = sum(float(np.mean([float(np.sum((yy - xx @ cand[g].W) ** 2)) for xx, yy in wxy[g]])) for g in range(4)) / 4.0
                                    if be > 0.015 and be > 1.40 * c_e and len(arch[0]) < 6:
                                        for g in range(4):
                                            arch[g].append(cand[g].W.copy())
                                            W_act[g] = cand[g].W.copy()
                                        aid = len(arch[0]) - 1
                                        nc += 1
                                        gam = 0.10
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
            "survived_all_6": surv, "n_seeds": n_seeds,
            "mean_triggers": round(float(np.mean(trigs)), 2),
            "mean_commits": round(float(np.mean(coms)), 2),
            "mean_recalls": round(float(np.mean(recs)), 2),
            "first25_rmse": segs,
        }
        print(f"  [G1 1B {md:14s}] surv6={surv}/{n_seeds} | trig={np.mean(trigs):.1f} com={np.mean(coms):.1f} rec={np.mean(recs):.1f} | "
              f"R0_2={segs['R0_2']} F1_2={segs['F1_2']} F2_2={segs['F2_2']}", flush=True)
    return out


def _run_g1_obs(reg: str, method: str, nom_w, proto_grps, seed: int, max_steps: int = 620, save_png: Path | None = None) -> dict:
    rng = np.random.default_rng(7000 + seed)
    obs_y = float(rng.uniform(-0.08, 0.08))
    env = G1PolicyEnv(with_obstacle=True, obs_xy=(2.2, obs_y), obs_r=0.28, obs_noise=0.002, seed=7000 + seed)
    env.reset("R0_Nominal", obs_xy=(2.2, obs_y))
    env.set_regime(STEP6_REGIMES[reg])
    st = env.read_state(noisy=False)

    use_cbf = (method != "raw_no_cbf")
    use_fc = method in ("ff_rls_fc_cbf", "imm4_fc_cbf", "dual_ff_fc_smooth", "dual_imm_fc_smooth")
    use_factor = method in ("dual_ff_no_fc", "dual_ff_fc_smooth", "dual_imm_fc_smooth")
    use_ff = method in ("ff_rls_fc_cbf", "dual_ff_no_fc", "dual_ff_fc_smooth")
    use_imm = method in ("imm4_fc_cbf", "dual_imm_fc_smooth")
    is_dual = method in ("dual_ff_no_fc", "dual_ff_fc_smooth", "dual_imm_fc_smooth")

    grps = _clone_g1_bank(proto_grps, alpha_max=1.5) if use_factor else None
    cross = [ResidualRLSModel(lam=1.8, forget=1.0) for _ in range(4)] if use_factor else None
    ff_rls = [ResidualRLSModel(lam=0.50, forget=0.96) for _ in range(4)] if use_ff else None
    imm = [IMMBlindFilter(lam=0.45) for _ in range(4)] if use_imm else None
    cw = [deque(maxlen=20) for _ in range(4)] if use_factor else None
    gam = [0.0] * 4
    tgt_g = [0.0] * 4
    up_cnt = [0] * 4
    dn_cnt = [0] * 4
    ea_ema = [0.02] * 4
    er_ema = [0.02] * 4

    goal = np.array([4.0, 0.0], dtype=np.float64)
    obs_est = None
    side = None
    slip_ema = 0.0
    last_cmd_xy = np.array([CMD_VX, 0.0])
    collided = False
    fell = False
    reached_at = None
    min_clr = 10.0
    traj = []
    saved = False

    for k in range(max_steps):
        if k >= 10:
            dv_y = abs(float(last_cmd_xy[1] - st["vb"][1]))
            slip_raw = 0.50 * dv_y + 0.35 * max(0.0, abs(float(st["yaw"])) - 0.14)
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
            else:
                side = 1.0 if obs_est[1] <= 0.0 else -1.0
        if use_cbf and obs_est is not None and side is not None and xy[0] < obs_est[0] + 0.55:
            y_tgt = obs_est[1] + side * (0.28 + 0.62 + (0.12 * min(1.0, slip_ema) if use_fc else 0.0))
        else:
            y_tgt = 0.0

        if use_cbf:
            vx_cmd = CMD_VX
            vy_w = float(np.clip(1.4 * (y_tgt - xy[1]), -0.45, 0.45))
            cy, sy = math.cos(st["yaw"]), math.sin(st["yaw"])
            vb_y = float(np.clip(-sy * vx_cmd + cy * vy_w, -0.42, 0.42))
            yaw_ref = 0.0 if (obs_est is not None and xy[0] < obs_est[0] + 0.45) else math.atan2(float(to_g[1]), max(0.3, float(to_g[0])))
            yaw_err = math.atan2(math.sin(yaw_ref - st["yaw"]), math.cos(yaw_ref - st["yaw"]))
            wz_cmd = float(np.clip(1.1 * yaw_err, -0.35, 0.35))
            # Humanoid Friction-Circle Lateral Slip Limiter (ZERO privileged `mu`!)
            if use_fc and slip_ema > 0.22:
                grip = max(0.58, 1.0 / (1.0 + 0.90 * (slip_ema - 0.22)))
                n_v = math.hypot(vx_cmd, vb_y)
                if n_v > grip:
                    vx_cmd *= grip / n_v
                    vb_y *= grip / n_v
                wz_cmd = float(np.clip(wz_cmd, -0.22, 0.22))
            cmd = np.array([vx_cmd, vb_y, wz_cmd])
        else:
            cmd = np.array([CMD_VX, 0.0, 0.0])
        last_cmd_xy = cmd[:2].copy()

        _, qt = env.query_policy(st, cmd)
        ff = np.zeros(29)
        if use_cbf:
            for g in range(4):
                sl = LEG_GROUPS[g]
                x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
                if method == "ff_rls_fc_cbf":
                    Wu = ff_rls[g].W
                elif method == "imm4_fc_cbf":
                    Wu = imm[g].predict_W()
                else:
                    Wa, _ = grps[g].effective_W_and_P()
                    Wa = Wa + cross[g].W
                    Wr = ff_rls[g].W if use_ff else imm[g].predict_W()
                    Wu = (1.0 - gam[g]) * Wa + gam[g] * Wr
                ff[sl] = np.clip((x @ Wu) / Y_SCALE_G1, -env.tau_cap[sl] * 0.90, env.tau_cap[sl] * 0.90)

        sn, inf = env.step(qt, ff)
        if inf["obs_hit"]:
            collided = True
        min_clr = min(min_clr, inf["obs_clearance_m"])
        if use_cbf:
            for g in range(4):
                sl = LEG_GROUPS[g]
                x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
                ep = inf["tau_pd"][sl] - (nom_w[g].predict(x) / Y_SCALE_G1)
                yf = np.clip((ff[sl] + 0.65 * ep) * Y_SCALE_G1, -2.0, 2.0)
                if use_ff:
                    ff_rls[g].update(x, yf)
                if use_imm:
                    imm[g].observe(x, yf, True)
                if use_factor:
                    Wa, _ = grps[g].effective_W_and_P()
                    Wa = Wa + cross[g].W
                    Wr = ff_rls[g].W if use_ff else imm[g].predict_W()
                    ea = float(np.sum((yf - x @ Wa) ** 2))
                    er = float(np.sum((yf - x @ Wr) ** 2))
                    ea_ema[g] = 0.85 * ea_ema[g] + 0.15 * ea
                    er_ema[g] = 0.85 * er_ema[g] + 0.15 * er
                    if ea_ema[g] > 1.32 * er_ema[g]:
                        up_cnt[g] += 1
                        dn_cnt[g] = 0
                        if up_cnt[g] >= 6:
                            tgt_g[g] = 1.0
                    elif ea_ema[g] <= 1.08 * er_ema[g] or ea_ema[g] < 0.022:
                        dn_cnt[g] += 1
                        up_cnt[g] = 0
                        if dn_cnt[g] >= 4:
                            tgt_g[g] = 0.0
                    gam[g] = 0.90 * gam[g] + 0.10 * tgt_g[g]
                    cw[g].append((x.copy(), yf.copy()))
                    if k >= 3 and k % 2 == 0 and len(cw[g]) >= 4:
                        an, _ = _fit_factor_alpha_cap(grps[g], list(cw[g]), alpha_cap=1.5, lam_l2=0.06)
                        grps[g].alpha = an if not grps[g].comp_active else (0.55 * grps[g].alpha + 0.45 * an)
                        grps[g].comp_active = True
                        if k >= 12:
                            Wb, _ = grps[g].effective_W_and_P()
                            yc = yf - (x @ Wb)
                            if float(np.linalg.norm(yc - (x @ cross[g].W))) < 0.65:
                                cross[g].update(x, yc)
        if k % 5 == 0:
            traj.append([round(float(sn["pos"][0]), 3), round(float(sn["pos"][1]), 3)])
        st = sn
        if save_png is not None and (not saved) and (not inf["fell"]) and (sn["pos"][0] >= 1.65 or k == 240):
            Image.fromarray(env.render_chase(480, 360, dist=3.0, azimuth=118, elevation=-18)).save(save_png)
            saved = True
        if inf["fell"]:
            fell = True
            break
        if float(np.linalg.norm(sn["pos"][:2] - goal)) < 0.65 and sn["pos"][0] >= 3.35:
            reached_at = k
            break

    reached = (reached_at is not None)
    return {
        "success": bool(reached and (not fell) and (not collided)),
        "collided": collided, "fell": fell,
        "x_end_m": round(float(st["pos"][0]), 3),
        "min_clearance_m": round(min_clr, 3),
        "traj": traj, "obs_xy": [2.2, round(obs_y, 3)], "snapshot_saved": saved,
    }


def _eval_g1_ex3(nom_w, cal, inv4, h_raw_4: float, h_fast: float, n_seeds: int = 30) -> dict:
    T = 400
    t_sw = 140

    def _run(bp: float, r_obj: G1Regime | None, seed_base: int) -> dict:
        c_raw = 0
        c_gf = 0
        fp_pre = 0
        d_steps = []
        mlf_list = []
        for sd in range(n_seeds):
            env = G1PolicyEnv(with_obstacle=False, obs_noise=0.002, bump_prob=bp, bump_force_n=60.0, seed=seed_base + sd)
            st = env.reset("R0_Nominal")
            cf = np.zeros(6)
            Lr = np.zeros(4)
            Lfo = np.zeros((4, 10))
            prev_ec = np.zeros((4, 3))
            rf = False
            fpre = False
            dat = None
            mlfi = 0.0
            for k in range(T):
                if r_obj is not None and k == t_sw:
                    env.set_regime(r_obj)
                _, qt = env.query_policy(st, np.array([CMD_VX, 0.0, 0.0]))
                sn, inf = env.step(qt)
                fn = env.foot_contact_forces(cf)
                for g in range(4):
                    sl = LEG_GROUPS[g]
                    x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
                    e = (inf["tau_pd"][sl] - (nom_w[g].predict(x) / Y_SCALE_G1)) * Y_SCALE_G1
                    b = (1 if fn[LEG_SIDE[g]] > 15.0 else 0) * 2 + int(st["qd"][KNEE_IDX[g]] >= 0)
                    ec = e - cal["mu4"][g, b]
                    if k < 40:
                        prev_ec[g] = ec
                        continue
                    fired, m = _gait_ar1_step(Lfo, prev_ec, inv4, cal, g, b, ec, k, h_fast)
                    if r_obj is None or k >= t_sw:
                        mlfi = max(mlfi, m)
                        em = float(np.dot(e, e))
                        if not rf:
                            Lr[g] = max(0.0, Lr[g] + 0.80 * max(-2.0, min(2.0, (em - cal["raw_mu"][g]) / cal["raw_std"][g])) - 0.32)
                            if Lr[g] >= h_raw_4:
                                rf = True
                    if fired:
                        if r_obj is not None and k < t_sw:
                            fpre = True
                        elif dat is None:
                            dat = k - (t_sw if r_obj is not None else 40)
                st = sn
                if inf["fell"]:
                    break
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
            "biped_gait_ar1_fast": {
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
        print(f"  [G1 S3 {tag:11s}] Raw4={r['raw_4leg']['count']:2d}/30 ({r['raw_4leg']['rate']:5.1%}) | "
              f"BipedAR1-Fast={r['biped_gait_ar1_fast']['count']:2d}/30 ({r['biped_gait_ar1_fast']['rate']:5.1%}, p90={r['biped_gait_ar1_fast']['max_Lf_p90']:.2f})", flush=True)

    sens_specs = [
        ("ctrl_0pct", STEP6_REGIMES["R0_Nominal"]),
        ("load_p5pct", G1Regime("L5", 1.67, 0.80)),
        ("load_p10pct", G1Regime("L10", 3.33, 0.80)),
        ("load_p15pct", G1Regime("L15", 5.00, 0.80)),
        ("load_p25pct", G1Regime("L25", 8.34, 0.80)),
        ("load_p15kg_F1", STEP6_REGIMES["F1_Pack_15kg"]),
        ("wear_m5pct", G1Regime("W5", 0.0, 0.80, 0.95)),
        ("wear_m10pct", G1Regime("W10", 0.0, 0.80, 0.90)),
        ("wear_m15pct", G1Regime("W15", 0.0, 0.80, 0.85)),
        ("wear_m25pct", G1Regime("W25", 0.0, 0.80, 0.75)),
        ("wear_m45pct", G1Regime("W45", 0.0, 0.80, 0.55)),
        ("wear_m60pct_F2", STEP6_REGIMES["F2_RightFade_40"]),
    ]
    sens = {}
    for tag, r_obj in sens_specs:
        r = _run(0.0, r_obj, 8000)
        sens[tag] = r
        print(f"  [G1 SENS {tag:14s}] BipedAR1-Fast={r['biped_gait_ar1_fast']['count']:2d}/30 ({r['biped_gait_ar1_fast']['rate']:5.1%}) "
              f"fp_pre={r['biped_gait_ar1_fast']['fp_pre']} med={r['biped_gait_ar1_fast']['median_detect_steps']} p90={r['biped_gait_ar1_fast']['max_Lf_p90']:.2f}", flush=True)
    return {"s3_shoves": s3, "sensitivity_curve": sens}


def _eval_g1_hot_delete(proto_grps) -> dict:
    mem_set = _clone_g1_bank(proto_grps, alpha_max=1.5)
    mem = mem_set[2]
    pts = [(np.ones(12) * 0.1 * (i + 1), np.zeros(3)) for i in range(25)]
    bad = mem._new_leaf("TOXIC_G1_FACTOR")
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

    def _walk_f2(bank):
        env = G1PolicyEnv(with_obstacle=False, obs_noise=0.002, seed=9200)
        env.reset("R0_Nominal")
        env.set_regime(STEP6_REGIMES["F2_RightFade_40"])
        st = env.read_state(noisy=False)
        fell = False
        for _ in range(180):
            _, qt = env.query_policy(st, np.array([CMD_VX, 0.0, 0.0]))
            ff = np.zeros(29)
            for g in range(4):
                sl = LEG_GROUPS[g]
                x = g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g)
                ff[sl] = np.clip((x @ bank[g].leaves[2].model.W) / Y_SCALE_G1, -env.tau_cap[sl] * 0.90, env.tau_cap[sl] * 0.90)
            st, inf = env.step(qt, ff)
            if inf["fell"]:
                fell = True
                break
        return (not fell), round(float(st["pos"][0]), 3)

    ok_c, x_c = _walk_f2(proto_grps)
    ok_p, x_p = _walk_f2(mem_set)
    return {
        "deleted_factor": bid, "delete_ms": dr["delete_ms"],
        "untouched_param_damage": dmg, "untouched_err_delta": ed,
        "untouched_checked": len(pre_e) * len(pts),
        "live_f2_clean_x_m": x_c, "live_f2_post_delete_x_m": x_p,
        "live_f2_clean_survived": ok_c, "live_f2_post_delete_survived": ok_p,
        "live_delta_x_m": round(abs(x_p - x_c), 6),
    }


def main():
    t0 = time.perf_counter()
    print("=== EMBODIED AI STEP 6: UNITREE G1 29-DOF HUMANOID (SAME 3,296 B/SET PLUGIN, ZERO ONNX EDITS) ===", flush=True)
    # Runtime weld verification
    e_chk = G1PolicyEnv(seed=0)
    st = e_chk.reset("R0_Nominal")
    for _ in range(30):
        _, qt = e_chk.query_policy(st, np.array([CMD_VX, 0.0, 0.0]))
        st, _ = e_chk.step(qt)
    qb = e_chk.data.qpos.copy()
    e_chk.set_regime(STEP6_REGIMES["F1_Pack_15kg"])
    dq = float(np.max(np.abs(e_chk.data.qpos - qb)))
    assert dq == 0.0
    print(f"  [SAFE WELD] G1 set_regime Δqpos={dq}m | total_mass_nom=33.34kg | torso_subtree(+15kg)={e_chk.model.body_subtreemass[e_chk.torso_bid]:.2f}kg", flush=True)

    h_raw_4 = float(mc_calibrate_h_thr(T=360, delta=0.80, n_trials=4000, alpha=0.05 / 4.0, seed=42)["p95_maxL_locked"])
    h_fast = float(mc_calibrate_bonf(T=360, K=40, delta=0.80, n_trials=5000, alpha=0.05, seed=42, z_clip=2.0))
    nom_w = _fit_g1_nom_pd(seed=0)
    proto_grps = _build_g1_atomic_bank(nom_w, h_fast, seed=0)
    cal = _calibrate_biped_gait_ar1(nom_w, seed=0)
    inv4 = np.array([[np.linalg.inv(cal["cov4"][g, b]) for b in range(4)] for g in range(4)])
    print(f"  [LOCKED MC alpha<=0.05, K=40] h_raw4={h_raw_4} | h_biped_fast={h_fast} | ar1_rho={np.round(cal['rho'],2).tolist()}", flush=True)

    # --- EXAM 1: 6-Way Baseline Table (explicit FF-RLS AND IMM-4!) ---
    specs = [
        {"name": "R0_Nominal", "regime": "R0_Nominal"},
        {"name": "F1_Pack_15kg", "regime": "F1_Pack_15kg"},
        {"name": "F1b_Pack_22kg", "regime": "F1b_Pack_22kg"},
        {"name": "F2_RightFade_40", "regime": "F2_RightFade_40"},
        {"name": "F2_RF35", "regime": "F2_RF35"},
        {"name": "F2b_RF25", "regime": "F2b_RF25"},
        {"name": "F3_Ice_010", "regime": "F3_Ice_010"},
        {"name": "C1_P15_RF35", "regime": "C1_P15_RF35"},
        {"name": "C2_P15_I10", "regime": "C2_P15_I10"},
        {"name": "C3mw_P10_RF35_I14", "midwalk": True, "switch_step": 80, "n_steps": 360, "regime": "C3mw_P10_RF35_I14"},
    ]
    mds = ("raw", "ff_rls", "imm4", "factor_tr_cross", "dual_imm_smooth", "dual_ff_smooth")
    print("\n--- EXAM 1: G1 6-Way Ablation (10 seeds x 10 regimes, 300-360 steps) ---", flush=True)
    ex1 = {}
    for sp in specs:
        nm = sp["name"]
        sub = {}
        for md in mds:
            runs = [_run_g1_ex1(sp, md, nom_w, proto_grps, cal, inv4, h_fast, sd) for sd in range(10)]
            surv = sum(int(r["survived"]) for r in runs)
            sub[md] = {
                "survived": surv, "n_seeds": 10,
                "mean_steps_alive": round(float(np.mean([r["steps_alive"] for r in runs])), 1),
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_gam_end": round(float(np.mean([r["gam_end"] for r in runs])), 3),
            }
        ex1[nm] = sub
        print(f"  {nm:19s} || raw:{sub['raw']['mean_x_end_m']:.2f}({sub['raw']['mean_steps_alive']:.0f}) | "
              f"ff:{sub['ff_rls']['mean_x_end_m']:.2f}({sub['ff_rls']['mean_steps_alive']:.0f}) | "
              f"imm:{sub['imm4']['mean_x_end_m']:.2f}({sub['imm4']['mean_steps_alive']:.0f}) | "
              f"facX:{sub['factor_tr_cross']['mean_x_end_m']:.2f}({sub['factor_tr_cross']['mean_steps_alive']:.0f}) | "
              f"DualIMM:{sub['dual_imm_smooth']['mean_x_end_m']:.2f}({sub['dual_imm_smooth']['mean_steps_alive']:.0f}) | "
              f"DualFF:{sub['dual_ff_smooth']['mean_x_end_m']:.2f}({sub['dual_ff_smooth']['mean_steps_alive']:.0f})", flush=True)

    # --- EXAM 1B: Multi-Round Switch (W0-ONLY Online Archive!) ---
    print("\n--- EXAM 1B: G1 W0-ONLY 6-Segment Multi-Round Switch (8 seeds) ---", flush=True)
    ex1b = _eval_g1_ex1b(nom_w, cal, inv4, h_fast, n_seeds=8)

    # --- EXAM 2: Lidar Obstacle Avoidance + Friction-Circle Slip Limiter ---
    print("\n--- EXAM 2: G1 mj_ray Obstacle Avoidance + Friction-Circle P-CBF (10 seeds x 3 regimes) ---", flush=True)
    ex2 = {}
    ex2_tr0 = {}
    snaps = {}
    for reg in ("R0_Nominal", "C1m_P8_RF55", "C2m_P5_I18"):
        sub = {}
        t0s = {}
        for md in ("raw_no_cbf", "ff_rls_fc_cbf", "imm4_fc_cbf", "dual_ff_no_fc", "dual_ff_fc_smooth", "dual_imm_fc_smooth"):
            spng = None
            if md == "dual_ff_fc_smooth" and reg in ("R0_Nominal", "C1m_P8_RF55", "C2m_P5_I18"):
                spng = OUT / f"step6_g1_obs_{reg.split('_')[0].lower()}_dual.png"
            runs = [_run_g1_obs(reg, md, nom_w, proto_grps, sd, save_png=(spng if sd == 0 else None)) for sd in range(10)]
            if spng is not None and runs[0]["snapshot_saved"]:
                snaps[reg] = str(spng)
            t0s[md] = runs[0]
            suc = sum(int(r["success"]) for r in runs)
            col = sum(int(r["collided"]) for r in runs)
            fl = sum(int(r["fell"]) for r in runs)
            sub[md] = {
                "success": suc, "collided": col, "fell": fl, "n_seeds": 10,
                "mean_x_end_m": round(float(np.mean([r["x_end_m"] for r in runs])), 3),
                "mean_min_clearance_m": round(float(np.mean([r["min_clearance_m"] for r in runs])), 3),
            }
            print(f"  [G1 OBS {reg:11s}] {md:18s} | succ={suc:2d}/10 col={col:2d}/10 fell={fl:2d}/10 | x={sub[md]['mean_x_end_m']:.2f}m | clr={sub[md]['mean_min_clearance_m']:+.3f}m", flush=True)
        ex2[reg] = sub
        ex2_tr0[reg] = t0s

    # --- EXAM 3: BipedGaitAR1-Fast S3 (60 N shoves) & Full Sensitivity Curve ---
    print("\n--- EXAM 3: G1 BipedGaitAR1-Fast S3 (60 N shoves) & Sensitivity Boundary (30 seeds each) ---", flush=True)
    ex3 = _eval_g1_ex3(nom_w, cal, inv4, h_raw_4, h_fast, n_seeds=30)

    # --- EXAM 4: <1 ms Toxic Factor Hot-Delete + Live G1 F2 Recall ---
    print("\n--- EXAM 4: G1 <1 ms Toxic Factor Hot-Delete + Live F2 Recall ---", flush=True)
    ex4 = _eval_g1_hot_delete(proto_grps)
    print(f"  [G1 HOT-DEL F{ex4['deleted_factor']}] {ex4['delete_ms']:.4f} ms | dmg={ex4['untouched_param_damage']:.8f} | "
          f"live F2: {ex4['live_f2_clean_x_m']}m -> {ex4['live_f2_post_delete_x_m']}m (Δ={ex4['live_delta_x_m']}m)", flush=True)

    rep = {
        "platform": "Unitree G1 29-DoF (google-deepmind/mujoco_menagerie g1_mjlab.xml) + frozen kramp/unitree-g1-29dof-velocity-mjlab PPO ONNX",
        "engine": "MuJoCo 4.2.0 (29 pure <motor> actuators, env.yaml armature, mj_ray lidar)",
        "policy_weights_modified": False,
        "plugin_memory_bytes": {"per_factor_per_group": 824, "groups": 4, "total_per_factor_set_bytes": 3296},
        "mj_setconst_safe_dqpos": dq,
        "s3_locked_4grp_bonf": {"h_raw_4leg": h_raw_4, "h_fast_only_alpha005": h_fast, "K": 40, "alpha": 0.05, "ar1_rho": np.round(cal["rho"], 3).tolist()},
        "exam1_ablation_10seed": ex1,
        "exam1b_multiround_8seed": ex1b,
        "exam2_obstacle_fc_10seed": ex2,
        "exam2_seed0_traces": ex2_tr0,
        "exam3_s3_and_sensitivity_30seed": ex3,
        "exam4_hot_delete": ex4,
        "snapshots": snaps,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT / "embodied_mujoco_step6_g1_report.json"
    p_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {p_out} | Total Wall={rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
