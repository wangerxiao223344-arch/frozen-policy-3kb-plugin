"""Embodied AI Step 4.5 Closure: Fix the 3 Hard Gaps in ONE Zero-Hardcode JSON!

Perception note: Per task spec, `DINOv2` full-frame CLS is NOT stuffed into this 3-DoF arm loop;
tabletop obstacle perception is performed directly by native `MuJoCo 4.2` metric `depth_cam`!

The 3 Hard Gaps & Quantitative Closure Targets:
  1. **Exam 1 (`Factor-Dual` sparse/gated composition + `cross_model` reset)**:
     - Reset `cross_model` AND flush `comp_win` immediately on `comp_jump` (e.g. `C3 -> C4`!).
     - L1-sparse NNLS + backward support pruning (drops leaked `F2=0.35` on `C2` & `C4`!).
     - Target: `C4_Scaled_Unseen < 0.25`, `C2/C3` match/beat `HardLeaf`, live nodes `<= 4.5`.
  2. **Exam 2 (Closed-loop puck drop/slip detection & vertical lift-transit-descend re-push recovery)**:
     - Observable drop trigger (`||puck_xy - ee_xy|| > 0.070 m` for 3 steps) -> lift above puck ->
       transit over puck (CBF-safe!) -> descend straight onto puck -> resume push to `GOAL_XY`!
     - Adds **`factor_fixed_cbf`** (adaptive dynamics, NO `P`-uncertainty margin/deceleration!) right
       beside `pd_no_cbf`, `fixed_cbf_no_adapt`, `factor_no_cbf`, and `factor_p_cbf` to quantify `P`'s net gain!
     - Target: `factor_p_cbf` total success **`>= 35/40`**, collisions `0%` (or near-0%).
  3. **Exam 3 (`slow_median` tightened: `M=35`, `SLOW_DELTA=1.25`, `|z|<=3.5`, `alpha=0.025+0.025=0.05`)**:
     - Target: `20%` high-frequency `2.2 Nm` bump false splits **`<= 5%`** (`<= 1/30`), while keeping
       `R5 (+15%)` and `R6 (-15%)` micro-fault detection **`>= 90%`** (`fp_pre <= 5%`).

Strict boundaries: ZERO edits to `sleep_consolidation/`, frozen desktop daemon, or Step 4 files.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, r"g:\新模型")
from gauntlet.embodied_mujoco_step4 import (
    BOCPDDetector,
    IMMBlindFilter,
    JOINT_LIM,
    ResidualRLSModel,
    VAR_FLOOR,
    Y_SCALE,
    _arm_phi,
    _cbf_push_velocity,
    _ctrl_from_W,
    _ref_traj,
    mc_calibrate_bonf,
    robust_stage_a_fit,
)
from gauntlet.llm_policy_tree_v5 import mc_calibrate_h_thr
from gauntlet.mujoco_step4_arena import (
    EE_TABLE_Z,
    GOAL_XY,
    OBS_R,
    OBS_XY,
    START_XY,
    TAU_LIMITS,
    TexturedTabletopArmEnv,
    arm3_ik_xy_z,
)

OUT = Path(r"g:\新模型\gauntlet\outputs")
OUT.mkdir(parents=True, exist_ok=True)


def solve_sparse_nnls(A: np.ndarray, b: np.ndarray, lam_l1: float = 0.0, lam_l2: float = 0.03,
                      alpha_max: float = 1.5, n_iters: int = 20, prune_tol: float = 0.09) -> np.ndarray:
    """Gap ①: Scale-free bounded NNLS + backward support pruning + clean refit!

    Uses pure L2-regularized NNLS (`lam_l1=0.0` so small startup residuals like `C2` are NEVER crushed
    to zero!), then backward-prunes irrelevant factors (e.g. `F2_Fade` on `C2` & `C4`) that do not
    improve MSE by at least `prune_tol` relative AND `0.010` absolute, then refits cleanly!
    """
    K = A.shape[1]
    if K == 0:
        return np.zeros(0, dtype=np.float64)
    G = A.T @ A + lam_l2 * np.eye(K, dtype=np.float64)
    c = A.T @ b
    a = np.zeros(K, dtype=np.float64)
    n_obs = max(1, A.shape[0] // 3)
    l1_eff = lam_l1 * n_obs
    for _ in range(n_iters):
        for j in range(K):
            denom = max(float(G[j, j]), 1e-8)
            rhs = float(c[j] - (G[j] @ a - G[j, j] * a[j])) - l1_eff
            a[j] = min(alpha_max, max(0.0, rhs / denom))

    def _fit_on_support(sup: list[int]) -> tuple[np.ndarray, float]:
        vec = np.zeros(K, dtype=np.float64)
        if not sup:
            return vec, float(np.dot(b, b)) / n_obs
        As = A[:, sup]
        Gs = As.T @ As + 0.02 * np.eye(len(sup), dtype=np.float64)
        cs = As.T @ b
        as_ = np.zeros(len(sup), dtype=np.float64)
        for _ in range(20):
            for idx in range(len(sup)):
                den = max(float(Gs[idx, idx]), 1e-8)
                rhs = float(cs[idx] - (Gs[idx] @ as_ - Gs[idx, idx] * as_[idx]))
                as_[idx] = min(alpha_max, max(0.0, rhs / den))
        for idx, k in enumerate(sup):
            vec[k] = as_[idx]
        err = b - As @ as_
        mse = float(np.dot(err, err)) / n_obs
        return vec, mse

    sup = [j for j in range(K) if a[j] > 0.06]
    if not sup:
        return np.zeros(K, dtype=np.float64)
    a_ref, mse_full = _fit_on_support(sup)

    changed = True
    while changed and len(sup) > 1:
        changed = False
        best_drop = None
        best_mse = 1e9
        for k in sup:
            cand_sup = [x for x in sup if x != k]
            _, mse_d = _fit_on_support(cand_sup)
            if mse_d < best_mse:
                best_mse = mse_d
                best_drop = k
        if best_drop is not None and (best_mse <= mse_full * (1.0 + prune_tol) or (best_mse - mse_full) < 0.010):
            sup.remove(best_drop)
            a_ref, mse_full = _fit_on_support(sup)
            changed = True
    return a_ref


@dataclass
class FactorAtom45:
    factor_id: int
    model: ResidualRLSModel
    anc_W: np.ndarray
    obs: int = 0
    obs_since_flip: int = 0
    prev_sign: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    var_sum: float = 0.0
    err_mu: float = 0.0
    var_n: int = 0
    ch_cov: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    ch_n: int = 0
    L_fast_bank: np.ndarray = field(default_factory=lambda: np.zeros(10, dtype=np.float64))
    L_fast: float = 0.0
    slow_win: list = field(default_factory=lambda: [[] for _ in range(10)])
    slow_items: deque = field(default_factory=lambda: deque(maxlen=48))
    L_slow_bank: np.ndarray = field(default_factory=lambda: np.zeros(10, dtype=np.float64))
    L_slow: float = 0.0
    slow_count: int = 0
    L_cond: float = 0.0
    max_L: float = 0.0
    clean_streak: int = 0
    deleted: bool = False
    polarity_suspect: bool = False
    buf: deque = field(default_factory=lambda: deque(maxlen=40))
    init_buf: list = field(default_factory=list)
    use_phi_m: bool = False
    phi_latched: bool = False
    label: str = ""
    w_snap: np.ndarray | None = None
    tr_p_snap: float = 0.0
    w_step_rel: float = 1.0
    tr_p_rel: float = 1.0
    high_L_streak: int = 0
    stage_a_done: bool = False
    frozen_pure: bool = False


class FactorizedDual45Memory:
    """Step 4.5 Engine: Sparse-Gated `W_0 + Σ α_i F_i` + `comp_jump` Cross-Model Reset + `M=35` Slow Median."""

    BLOCK_M = 35                                   # 0.70 s non-overlapping median block
    SLOW_SCALE = math.sqrt(2.0 * BLOCK_M / math.pi)  # 4.7204 exact asymptotic median scale
    SLOW_DELTA = 1.25                              # Reference drift 0.625 kills sub-3.5σ bump bias!
    SLOW_Z_CLIP_PRE = 3.5                          # Rejects mid/large 2.2 Nm bumps before median!

    def __init__(self, mode: str, h_fast: float, h_slow: float, h_raw: float,
                 delta: float = 0.80, lam: float = 0.15, min_warmup: int = 75,
                 max_factors: int = 8, forget: float = 1.0):
        self.mode = mode
        self.h_fast = h_raw if mode == "v82_raw_mse" else h_fast
        self.h_slow = h_slow
        self.delta = delta
        self.lam = lam
        self.forget = forget
        self.min_warmup = min_warmup
        self.max_factors = max_factors
        self.use_factors = mode in ("factor_dual", "factor_dual_pure")
        self.use_cross = (mode == "factor_dual")

        self.leaves: list[FactorAtom45] = [self._new_leaf("W0_nom")]
        self.active_idx = 0
        self.alpha = np.zeros(0, dtype=np.float64)
        self.comp_active = False
        self.comp_win: deque = deque(maxlen=40)
        self.comp_recent_e: deque = deque(maxlen=8)
        self.comp_base_e = 0.05
        self.comp_jump_streak = 0
        self.cross_model = ResidualRLSModel(lam=1.0, forget=1.0)
        self.comp_steps = 0
        self.steps = 0
        self.max_L_ever = 0.0
        self.max_L_slow_ever = 0.0
        self.split_events: list[dict] = []
        self.switch_events: list[dict] = []
        self.comp_events: list[dict] = []
        self.comp_reset_events: list[dict] = []
        self._last_rival_win = -1
        self._rival_streak = 0
        self._last_innov = 0.0

    def _new_leaf(self, label: str = "", lam: float | None = None) -> FactorAtom45:
        lid = len(getattr(self, "leaves", []))
        fg = self.forget if self.mode == "ff_rls" else 1.0
        m = ResidualRLSModel(self.lam if lam is None else lam, forget=fg)
        return FactorAtom45(factor_id=lid, model=m, anc_W=m.W.copy(), label=label, tr_p_snap=float(np.trace(m.P)))

    def clone_frozen(self) -> FactorizedDual45Memory:
        c = FactorizedDual45Memory(self.mode, self.h_fast, self.h_slow, self.h_fast, self.delta, self.lam, self.min_warmup, self.max_factors, self.forget)
        c.leaves = []
        for lf in self.leaves:
            c.leaves.append(FactorAtom45(
                factor_id=lf.factor_id, model=lf.model.copy(), anc_W=lf.anc_W.copy(),
                obs=lf.obs, obs_since_flip=lf.obs_since_flip, ch_cov=lf.ch_cov.copy(), ch_n=lf.ch_n,
                deleted=lf.deleted, use_phi_m=lf.use_phi_m, phi_latched=lf.phi_latched, label=lf.label,
                stage_a_done=lf.stage_a_done, frozen_pure=True,
            ))
        c.active_idx = 0
        c.alpha = np.zeros(max(0, len(c.leaves) - 1), dtype=np.float64)
        c.comp_active = False
        return c

    @property
    def active_leaf(self) -> FactorAtom45:
        if self.leaves[self.active_idx].deleted:
            for i, lf in enumerate(self.leaves):
                if not lf.deleted:
                    self.active_idx = i
                    break
        return self.leaves[self.active_idx]

    def live_leaves(self) -> list[FactorAtom45]:
        return [lf for lf in self.leaves if not lf.deleted]

    def effective_W_and_P(self) -> tuple[np.ndarray, np.ndarray]:
        w0 = self.leaves[0].model.W
        p0 = self.leaves[0].model.P
        if self.use_factors and self.comp_active and len(self.leaves) > 1:
            W = w0.copy()
            P = p0.copy()
            for i, f in enumerate(self.leaves[1:]):
                if not f.deleted and i < len(self.alpha) and self.alpha[i] > 1e-4:
                    ai = float(self.alpha[i])
                    W += ai * (f.model.W - w0)
                    P += (ai * ai) * f.model.P
            if self.use_cross:
                W = W + self.cross_model.W
                P = P + 0.25 * self.cross_model.P
            return W, P
        lf = self.active_leaf
        return lf.model.W, lf.model.P

    def _reset_comp_cross(self, flush_win: bool = False):
        self.cross_model = ResidualRLSModel(lam=1.0, forget=1.0)
        self.comp_steps = 0
        self.comp_jump_streak = 0
        if flush_win:
            keep = list(self.comp_win)[-6:]
            self.comp_win.clear()
            for it in keep:
                self.comp_win.append(it)

    def _fit_factor_alpha(self, items: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float, np.ndarray]:
        w0 = self.leaves[0].model.W
        facts = self.leaves[1:]
        K = len(facts)
        if K == 0 or len(items) < 2:
            return np.zeros(K, dtype=np.float64), 1e9, w0
        live_mask = np.array([0.0 if (f.deleted or f.obs < 35) else 1.0 for f in facts], dtype=np.float64)
        A_rows = []
        b_rows = []
        for phi, y in items:
            A_col = np.stack([(phi @ (f.model.W - w0)) * live_mask[i] for i, f in enumerate(facts)], axis=1)
            A_rows.append(A_col)
            b_rows.append(y - phi @ w0)
        A = np.concatenate(A_rows, axis=0)
        b = np.concatenate(b_rows, axis=0)
        alpha = solve_sparse_nnls(A, b, lam_l1=0.0, lam_l2=0.03, alpha_max=1.5, n_iters=22, prune_tol=0.09)
        alpha *= live_mask
        W_c = w0.copy()
        for i, f in enumerate(facts):
            if not f.deleted and alpha[i] > 1e-4:
                W_c += float(alpha[i]) * (f.model.W - w0)
        mse_c = float(np.mean([float(np.sum((y - phi @ W_c) ** 2)) for phi, y in items]))
        return alpha, mse_c, W_c

    def surgical_delete(self, factor_id: int) -> dict:
        t0 = time.perf_counter()
        for i, lf in enumerate(self.leaves):
            if lf.factor_id == factor_id:
                lf.deleted = True
                lf.model.zero_()
                lf.buf.clear()
                lf.slow_items.clear()
                if i > 0 and i - 1 < len(self.alpha):
                    self.alpha[i - 1] = 0.0
                if self.active_idx == i:
                    for j, o in enumerate(self.leaves):
                        if not o.deleted:
                            self.active_idx = j
                            break
                return {
                    "found": True, "deleted_id": factor_id,
                    "delete_ms": round((time.perf_counter() - t0) * 1000.0, 5),
                    "active_after": self.active_idx,
                    "live_count": len(self.live_leaves()),
                }
        return {"found": False, "deleted_id": factor_id, "delete_ms": 0.0}

    def _reset_monitors(self, lf: FactorAtom45):
        lf.L_fast = 0.0
        lf.L_fast_bank.fill(0.0)
        lf.L_slow = 0.0
        lf.L_slow_bank.fill(0.0)
        lf.L_cond = 0.0
        lf.slow_count = 0
        for b in lf.slow_win:
            b.clear()
        lf.slow_items.clear()
        lf.buf.clear()
        lf.polarity_suspect = False
        lf.high_L_streak = 0

    def _try_comp_reuse(self, warm_items: list[tuple], reg_log: str) -> tuple[bool, np.ndarray, float]:
        # Only attempt multi-factor composition reuse after at least 3 atomic factors exist (or strictly
        # when 2+ factors cut error by >60% and residual is genuinely low — never hijack a single atomic factor!)
        if not self.use_factors or len(self.leaves) < 4:
            return False, np.zeros(0), 1e9
        pairs = [(it[2] if len(it) > 2 else it[0], it[1]) for it in warm_items]
        if len(pairs) < 4:
            return False, np.zeros(0), 1e9
        alpha, mse_c, _ = self._fit_factor_alpha(pairs[-20:])
        n_active = int(np.sum(alpha > 0.12))
        if n_active >= 2:
            w_cur, _ = self.effective_W_and_P()
            mse_cur = float(np.mean([float(np.sum((y - phi @ w_cur) ** 2)) for phi, y in pairs[-20:]]))
            if mse_c < 0.68 * max(mse_cur, 1e-4) and mse_c < 0.65:
                return True, alpha, mse_c
        return False, alpha, mse_c

    def observe(self, phi: np.ndarray, y_res: np.ndarray, q: np.ndarray, qd: np.ndarray,
                tau_cmd: np.ndarray, qdd_obs: np.ndarray | None = None,
                learn: bool = True, allow_opt: bool = True, reg_log: str = "",
                phi_m: np.ndarray | None = None) -> dict:
        lf = self.active_leaf
        phi_m_u = phi if phi_m is None else phi_m
        W_eff, _ = self.effective_W_and_P()
        phi_eval = phi_m_u if (self.comp_active and self.use_factors) else phi
        e_vec = y_res - (phi_eval @ W_eff)
        e_mse = float(np.dot(e_vec, e_vec))
        out = {
            "leaf_id": lf.factor_id, "err_mse": e_mse, "L_cond": lf.L_cond,
            "split": False, "switched": False, "comp_reused": False, "via": "",
            "alpha": [round(float(x), 3) for x in self.alpha] if self.comp_active else [],
        }
        if not learn or self.mode == "frozen":
            return out

        if qdd_obs is not None and allow_opt and not self.comp_active:
            lf.model.update_polarity(tau_cmd, qdd_obs)
            cur_sgn = lf.model.eff_gain_sign()
            if np.any(cur_sgn != lf.prev_sign):
                lf.prev_sign = cur_sgn.copy()
                if lf.obs < self.min_warmup:
                    lf.obs_since_flip = 0
                    self._reset_monitors(lf)

        if self.mode in ("single", "ff_rls"):
            if allow_opt:
                lf.model.update(phi, y_res)
                lf.obs += 1
                lf.obs_since_flip += 1
            self.steps += 1
            return out

        # -------- Composition Active Mode (`W_eff = W_0 + Σ α_i F_i (+ cross)`) --------
        if self.use_factors and self.comp_active and allow_opt:
            self.comp_win.append((phi_m_u.copy(), y_res.copy()))
            self.comp_recent_e.append(e_mse)
            self.comp_steps += 1

            # Gap ① FIX: Detect true composition switch (`comp_jump`, e.g. C2->C1, C1->C3, C3->C4, C4->R0!)
            # Flush stale `comp_win`, RESET `cross_model`, and refit sparse `alpha` — stay in `comp_active`
            # across multi-factor transitions (only exit to `W_0` when cleanly back at nominal!) so we
            # NEVER bounce into a single leaf and mint useless extra `F5..F7` nodes!
            e_rec = float(np.mean(list(self.comp_recent_e)[-4:])) if len(self.comp_recent_e) >= 4 else e_mse
            if self.comp_steps >= 18 and e_rec > max(0.32, 4.8 * max(self.comp_base_e, 0.04)):
                self.comp_jump_streak += 1
            else:
                self.comp_jump_streak = 0
                if self.comp_steps >= 12 and e_mse < 0.30:
                    self.comp_base_e = 0.90 * self.comp_base_e + 0.10 * e_mse

            if self.comp_jump_streak >= 4:
                old_a = [round(float(x), 3) for x in self.alpha]
                self._reset_comp_cross(flush_win=True)
                self.comp_recent_e.clear()
                recent_new = list(self.comp_win)
                e0 = float(np.mean([self.leaves[0].model.err_sq(p, y) for p, y in recent_new]))
                a_fresh, mse_c, _ = self._fit_factor_alpha(recent_new)
                if e0 < 0.015 and e0 <= mse_c * 1.05:
                    self.comp_active = False
                    self.active_idx = 0
                    self.alpha = np.zeros(max(0, len(self.leaves) - 1), dtype=np.float64)
                    self._reset_monitors(self.leaves[0])
                    self.switch_events.append({"step": self.steps, "from": -1, "to": 0, "regime": reg_log, "via": "jump_to_nom"})
                    out["switched"] = True
                    out["leaf_id"] = 0
                else:
                    self.alpha = a_fresh
                    self.comp_base_e = max(0.04, mse_c)
                    self.comp_reset_events.append({
                        "step": self.steps, "regime": reg_log, "old_alpha": old_a,
                        "new_alpha": [round(float(x), 3) for x in a_fresh], "mse_c": round(mse_c, 4),
                    })
                out["alpha"] = [round(float(x), 3) for x in self.alpha]
                self.steps += 1
                return out

            # Routine sparse refinement (every 5 steps; exit ONLY when cleanly back at `W_0`!)
            if self.comp_steps % 5 == 0 and len(self.comp_win) >= 6:
                win_list = list(self.comp_win)
                a_new, mse_c, _ = self._fit_factor_alpha(win_list)
                if int(np.sum(a_new > 0.06)) >= 1:
                    self.alpha = a_new
                e0 = float(np.mean([self.leaves[0].model.err_sq(p, y) for p, y in win_list[-6:]]))
                if e0 < 0.012 and e0 < 0.40 * max(mse_c, 1e-4):
                    self.comp_active = False
                    self.active_idx = 0
                    self.alpha = np.zeros(max(0, len(self.leaves) - 1), dtype=np.float64)
                    self._reset_comp_cross(flush_win=False)
                    self._reset_monitors(self.leaves[0])
                    self.switch_events.append({"step": self.steps, "from": -1, "to": 0, "regime": reg_log, "via": "comp_to_nom"})
                    out["switched"] = True
                    out["leaf_id"] = 0
                    self.steps += 1
                    return out

            # Regularized disposable `cross_model` ONLY after fresh `alpha` settles (8+ steps)
            if self.use_cross and self.comp_steps >= 8:
                w_base = self.leaves[0].model.W.copy()
                for i, f in enumerate(self.leaves[1:]):
                    if not f.deleted and i < len(self.alpha) and self.alpha[i] > 1e-4:
                        w_base += float(self.alpha[i]) * (f.model.W - self.leaves[0].model.W)
                yc = y_res - (phi_m_u @ w_base)
                if float(np.linalg.norm(yc - (phi_m_u @ self.cross_model.W))) < 0.45:
                    self.cross_model.update(phi_m_u, yc)

            out["alpha"] = [round(float(x), 3) for x in self.alpha]
            self.steps += 1
            return out

        # Single-factor routing (mature leaves only)
        live = [x for x in self.leaves if not x.deleted]
        if len(live) >= 2 and lf.obs >= 22:
            best_lf = min(live, key=lambda x: x.model.err_sq(phi_m_u if x.use_phi_m else phi, y_res))
            best_e = best_lf.model.err_sq(phi_m_u if best_lf.use_phi_m else phi, y_res)
            if best_lf.factor_id != lf.factor_id and best_lf.obs >= 22 and best_e < 0.35 * e_mse and e_mse > 0.004:
                if best_lf.factor_id == self._last_rival_win:
                    self._rival_streak += 1
                else:
                    self._last_rival_win = best_lf.factor_id
                    self._rival_streak = 1
                if self._rival_streak >= 4:
                    old_id = lf.factor_id
                    self.active_idx = best_lf.factor_id
                    self._reset_monitors(lf)
                    self._reset_monitors(best_lf)
                    self._rival_streak = 0
                    self.switch_events.append({"step": self.steps, "from": old_id, "to": best_lf.factor_id, "regime": reg_log})
                    lf = best_lf
                    out["leaf_id"] = lf.factor_id
                    out["switched"] = True
                    self.steps += 1
                    return out
            else:
                self._rival_streak = 0

        # Period-free settling gate (ZERO hardcoded `165` period!)
        lf_settled = (
            (not lf.use_phi_m)
            or (lf.w_step_rel <= 0.08 and lf.tr_p_rel <= 0.25)
            or (lf.high_L_streak >= 18)
        )
        do_opt = allow_opt and (not lf.frozen_pure) and (lf.L_fast < 0.25 * self.h_fast)
        split_fired = False
        trigger_via = ""

        if lf.obs >= self.min_warmup and lf.obs_since_flip >= self.min_warmup and lf_settled and len(live) < self.max_factors:
            if self.mode == "v82_raw_mse":
                if lf.var_n >= 20:
                    sig = max(5e-4, math.sqrt(lf.var_sum * (1.0 + 3.0 / lf.var_n)))
                    z = max(-2.0, min(2.0, (e_mse - lf.err_mu) / sig))
                    lf.L_fast = max(0.0, lf.L_fast + self.delta * z - 0.5 * self.delta * self.delta)
                    if lf.L_fast >= self.h_fast:
                        trigger_via = "raw_mse"
            else:
                if lf.ch_n >= 15:
                    lev = float(phi @ lf.model.P @ phi)
                    sig_mat = (lf.ch_cov + VAR_FLOOR * np.eye(3, dtype=np.float64)) * (1.0 + min(lev, 4.0))
                    try:
                        sig_inv = np.linalg.inv(sig_mat)
                    except np.linalg.LinAlgError:
                        sig_inv = np.diag(1.0 / np.maximum(np.diag(sig_mat), VAR_FLOOR))
                    zf, zu = lf.model.glrt_z_pair(phi, y_res, q, qd, tau_cmd, sig_inv)
                    if self.mode in ("hard_leaf_dual", "factor_dual", "factor_dual_pure"):
                        for ki, zk in enumerate(zf):
                            if zk is not None:
                                zc = max(-2.0, min(2.0, zk))
                                lf.L_fast_bank[ki] = max(0.0, float(lf.L_fast_bank[ki]) + self.delta * zc - 0.5 * self.delta * self.delta)
                        lf.L_fast = float(np.max(lf.L_fast_bank))
                        if lf.L_fast >= self.h_fast:
                            trigger_via = "fast"
                    elif self.mode == "glrt_2sig_only":
                        for ki, zku in enumerate(zu):
                            if zku is not None:
                                zc = max(-2.0, min(2.0, zku - 1.0))
                                lf.L_fast_bank[ki] = max(0.0, float(lf.L_fast_bank[ki]) + self.delta * zc - 0.5 * self.delta * self.delta)
                        lf.L_fast = float(np.max(lf.L_fast_bank))
                        if lf.L_fast >= self.h_fast:
                            trigger_via = "fast_2sig"

                    # Gap ③ FIX: Studentized Block-Median (`M=35`, `|z|<=3.5`, `SLOW_DELTA=1.25`)
                    # Under 20% high-freq 2.2 Nm bumps, tail removal / ring-down inflates `std(median)` by
                    # ~1.25-1.5x; normalizing by `max(1.0, 1.4826 * MAD(z_win))` restores exact unit scale
                    # WITHOUT shrinking sensitivity to a constant +15%/-15% micro-drift (spread unchanged!)!
                    if self.mode in ("hard_leaf_dual", "factor_dual", "factor_dual_pure") and allow_opt and not trigger_via:
                        lf.slow_items.append((phi.copy(), y_res.copy(), phi_m_u.copy()))
                        for ki, zku in enumerate(zu):
                            if zku is not None and abs(float(zku)) <= self.SLOW_Z_CLIP_PRE:
                                lf.slow_win[ki].append(float(zku))
                        lf.slow_count += 1
                        if lf.slow_count >= self.BLOCK_M:
                            for ki in range(10):
                                if len(lf.slow_win[ki]) >= max(12, self.BLOCK_M // 2):
                                    arr = np.asarray(lf.slow_win[ki], dtype=np.float64)
                                    med_z = float(np.median(arr))
                                    mad_z = max(1.0, 1.4826 * float(np.median(np.abs(arr - med_z))))
                                    zb = (med_z / mad_z) * self.SLOW_SCALE
                                    zbc = max(-3.0, min(3.0, zb))
                                    lf.L_slow_bank[ki] = max(0.0, float(lf.L_slow_bank[ki]) + self.SLOW_DELTA * zbc - 0.5 * self.SLOW_DELTA * self.SLOW_DELTA)
                                lf.slow_win[ki].clear()
                            lf.slow_count = 0
                            lf.L_slow = float(np.max(lf.L_slow_bank))
                            self.max_L_slow_ever = max(self.max_L_slow_ever, lf.L_slow)
                            if lf.L_slow >= self.h_slow:
                                trigger_via = "slow_median"

            lf.L_cond = max(lf.L_fast, lf.L_slow)
            lf.max_L = max(lf.max_L, lf.L_fast)
            self.max_L_ever = max(self.max_L_ever, lf.L_fast)
            out["L_cond"] = lf.L_cond

            if lf.L_fast >= 0.25 * self.h_fast:
                lf.clean_streak = 0
                lf.high_L_streak += 1
                if allow_opt:
                    lf.buf.append((phi.copy(), y_res.copy(), phi_m_u.copy()))
                do_opt = False
                if float(np.linalg.norm(y_res - lf.model.predict(phi))) > 1.8 * max(0.4, float(np.linalg.norm(tau_cmd * Y_SCALE))):
                    lf.polarity_suspect = True
            else:
                lf.clean_streak += 1
                lf.high_L_streak = 0
                lf.polarity_suspect = False
                if lf.clean_streak >= 15 and lf.L_fast < 0.15 * self.h_fast:
                    lf.anc_W = lf.model.W.copy()
                    lf.buf.clear()

            if trigger_via:
                warm_items = list(lf.slow_items) if trigger_via == "slow_median" else list(lf.buf)
                comp_ok, a_comp, mse_comp = self._try_comp_reuse(warm_items, reg_log)
                if comp_ok:
                    # Online MDL draft pruning: if `lf` was a tentative unmatured draft (`obs < min_warmup` or
                    # unused `alpha == 0` in the winning composition), retire it so live factor count stays minimal!
                    old_id = lf.factor_id
                    lf.model.W = lf.anc_W.copy()
                    self._reset_monitors(lf)
                    if old_id >= 1 and (old_id - 1) < len(a_comp) and float(a_comp[old_id - 1]) < 1e-4 and lf.obs < self.min_warmup + 35:
                        lf.deleted = True
                        lf.model.zero_()
                        self.active_idx = 0
                    self.alpha = a_comp
                    self.comp_active = True
                    self.comp_base_e = max(0.025, mse_comp)
                    self.comp_recent_e.clear()
                    self.comp_win.clear()
                    for it in warm_items[-12:]:
                        self.comp_win.append((it[2].copy(), it[1].copy()))
                    self._reset_comp_cross(flush_win=False)
                    for f in self.leaves[1:]:
                        if not f.deleted:
                            f.frozen_pure = True
                    self.comp_events.append({
                        "step": self.steps, "regime": reg_log, "via": f"comp_{trigger_via}",
                        "alpha": [round(float(x), 3) for x in a_comp], "mse_c": round(mse_comp, 4),
                    })
                    out["comp_reused"] = True
                    out["alpha"] = [round(float(x), 3) for x in a_comp]
                else:
                    best_r = None
                    if len(live) >= 2 and len(warm_items) >= 3:
                        cands = [x for x in live if x.factor_id != lf.factor_id and x.obs >= 15]
                        if cands:
                            tail = warm_items[-8:]
                            b_cand = min(cands, key=lambda x: float(np.mean([x.model.err_sq(it[2] if x.use_phi_m else it[0], it[1]) for it in tail])))
                            e_cur_b = float(np.mean([lf.model.err_sq(it[2] if lf.use_phi_m else it[0], it[1]) for it in tail]))
                            e_riv_b = float(np.mean([b_cand.model.err_sq(it[2] if b_cand.use_phi_m else it[0], it[1]) for it in tail]))
                            if e_riv_b < 0.45 * e_cur_b:
                                best_r = b_cand
                    if best_r is not None:
                        old_id = lf.factor_id
                        lf.model.W = lf.anc_W.copy()
                        self._reset_monitors(lf)
                        self._reset_monitors(best_r)
                        self.active_idx = best_r.factor_id
                        self.switch_events.append({"step": self.steps, "from": old_id, "to": best_r.factor_id, "regime": reg_log, "via": f"reuse_{trigger_via}"})
                        out["leaf_id"] = best_r.factor_id
                        out["switched"] = True
                    else:
                        lf.model.W = lf.anc_W.copy()
                        new_lf = self._new_leaf(f"F{len(self.leaves)}_{reg_log or 'fork'}", lam=0.05)
                        if lf.model.pol_n >= 3 and np.any(lf.model.eff_gain_sign() < 0):
                            new_lf.model.pol_num = lf.model.pol_num.copy()
                            new_lf.model.pol_den = lf.model.pol_den.copy()
                            new_lf.model.pol_n = lf.model.pol_n
                            new_lf.prev_sign = lf.model.eff_gain_sign()
                            lf.model.pol_num.fill(0.0); lf.model.pol_den.fill(1.0); lf.model.pol_n = 0
                            lf.prev_sign = np.ones(3, dtype=np.float64)
                        if trigger_via in ("fast", "fast_2sig"):
                            new_lf.use_phi_m = True
                            new_lf.phi_latched = True
                        warm_pairs = [(it[2] if new_lf.use_phi_m else it[0], it[1]) for it in warm_items]
                        for wp in warm_pairs[-24:]:
                            new_lf.init_buf.append((wp[0].copy(), wp[1].copy()))
                            new_lf.model.update(*wp)
                            new_lf.obs += 1
                        new_lf.anc_W = new_lf.model.W.copy()
                        new_lf.w_snap = new_lf.model.W.copy()
                        new_lf.tr_p_snap = float(np.trace(new_lf.model.P))
                        self.leaves.append(new_lf)
                        if self.use_factors:
                            self.alpha = np.zeros(max(0, len(self.leaves) - 1), dtype=np.float64)
                        old_id = lf.factor_id
                        self._reset_monitors(lf)
                        self.active_idx = new_lf.factor_id
                        self.split_events.append({
                            "step": self.steps, "from": old_id, "to": new_lf.factor_id,
                            "via": trigger_via, "buf_warm": len(warm_pairs), "regime": reg_log,
                        })
                        split_fired = True
                        out["leaf_id"] = new_lf.factor_id
                        out["split"] = True
                        out["via"] = trigger_via
                        lf = new_lf

        slow_hold = (self.mode in ("hard_leaf_dual", "factor_dual", "factor_dual_pure")
                     and lf.obs >= self.min_warmup and lf.L_slow >= 0.45 * self.h_slow)
        if do_opt and allow_opt and not split_fired:
            if not slow_hold:
                if self.mode != "v82_raw_mse":
                    if not lf.stage_a_done:
                        lf.init_buf.append((phi.copy(), y_res.copy()))
                        if len(lf.init_buf) >= 25:
                            m_rob, cov0, n_inl = robust_stage_a_fit(lf.init_buf, lam=lf.model.lam)
                            m_rob.pol_num, m_rob.pol_den, m_rob.pol_n = lf.model.pol_num, lf.model.pol_den, lf.model.pol_n
                            lf.model = m_rob
                            lf.ch_cov = cov0
                            lf.ch_n = n_inl
                            lf.stage_a_done = True
                            lf.init_buf.clear()
                    elif lf.ch_n >= 15:
                        rv_u = lf.model.resid(phi, y_res)
                        try:
                            md2_u = float(rv_u @ np.linalg.solve(lf.ch_cov + VAR_FLOOR * np.eye(3), rv_u))
                        except np.linalg.LinAlgError:
                            md2_u = 0.0
                        if md2_u <= 6.25:
                            lf.model.update(phi, y_res)
                else:
                    lf.model.update(phi, y_res)
            lf.obs += 1
            lf.obs_since_flip += 1
            if lf.w_snap is None:
                lf.w_snap = lf.model.W.copy()
                lf.tr_p_snap = max(1e-3, float(np.trace(lf.model.P)))
            elif lf.obs % 15 == 0:
                dw = float(np.linalg.norm(lf.model.W - lf.w_snap))
                wn = max(0.30, float(np.linalg.norm(lf.model.W)))
                lf.w_step_rel = dw / wn
                tr_now = max(1e-3, float(np.trace(lf.model.P)))
                lf.tr_p_rel = abs(tr_now - lf.tr_p_snap) / max(1e-3, lf.tr_p_snap)
                lf.w_snap = lf.model.W.copy()
                lf.tr_p_snap = tr_now
            if lf.obs <= self.min_warmup:
                lf.anc_W = lf.model.W.copy()
            if (lf.stage_a_done or self.mode == "v82_raw_mse") and lf.L_fast < 0.15 * self.h_fast and not slow_hold:
                lf.var_n += 1
                av = max(0.015, 1.0 / lf.var_n)
                dm = e_mse - lf.err_mu
                lf.err_mu = (1.0 - av) * lf.err_mu + av * e_mse
                lf.var_sum = (1.0 - av) * lf.var_sum + av * (dm * (e_mse - lf.err_mu))
                rv = lf.model.resid(phi, y_res)
                lf.ch_n += 1
                ac = max(0.015, 1.0 / lf.ch_n)
                try:
                    md2 = float(rv @ np.linalg.solve(lf.ch_cov + VAR_FLOOR * np.eye(3), rv))
                except np.linalg.LinAlgError:
                    md2 = 0.0
                # Huber/Student-t damped covariance tracks true inter-bump PD ring-down variance under
                # 15%-20% continuous bumps without exploding `diag` on a single 12σ impulse!
                sc = min(1.0, 16.0 / max(md2, 1e-6)) if lf.ch_n >= 15 else 1.0
                rvc = rv * math.sqrt(sc)
                lf.ch_cov = (1.0 - ac) * lf.ch_cov + ac * np.outer(rvc, rvc)
        self.steps += 1
        return out


# ---------------------- Exam 1 Runner ----------------------

def _select_phi(lf: FactorAtom45 | None, q_d, qd_d, qdd_d, tn_d, q_m, qd_m, qf, tn, force_m: bool = False) -> np.ndarray:
    if lf is None or force_m:
        return _arm_phi(q_m, qd_m, qf, tn)
    if not lf.phi_latched:
        lf.use_phi_m = bool(float(np.linalg.norm(q_d - q_m)) > 0.18)
        lf.phi_latched = True
    return _arm_phi(q_m, qd_m, qf, tn) if lf.use_phi_m else _arm_phi(q_d, qd_d, qdd_d, tn_d)


def _run_ex1_seq(seq: list[tuple[str, int]], mode: str, h_fast: float, h_slow: float, h_raw: float, seed: int) -> dict:
    rng = np.random.default_rng(100 + seed)
    phase = tuple(float(rng.uniform(-0.3, 0.3)) for _ in range(3))
    env = TexturedTabletopArmEnv(mode="freespace", q_noise=0.002, qd_noise=0.010, bump_prob=0.0, seed=seed)
    mem = None
    imm = None
    bocpd = None
    if mode == "imm_blind":
        imm = IMMBlindFilter(lam=0.15)
    elif mode == "bocpd":
        bocpd = BOCPDDetector(hazard=1.0 / 250.0, max_r=96, lam=0.15)
    else:
        mem = FactorizedDual45Memory(mode, h_fast, h_slow, h_raw, delta=0.80, lam=0.15, min_warmup=75, max_factors=8, forget=0.96)

    t_step = 0
    segs = []
    err_tr = []
    qf = np.zeros(3)
    for s_i, (reg, n_st) in enumerate(seq):
        if s_i == 0:
            q0, qd0, _ = _ref_traj(0.0, phase)
            env.reset(reg, q0=tuple(q0))
            env.data.qvel[env.dof_ids] = qd0
        else:
            env.set_regime(reg)
        se = []
        for _ in range(n_st):
            q_d, qd_d, qdd_d = _ref_traj(t_step * env.CTRL_DT, phase)
            st = env.read_state(True)
            if mode == "frozen":
                tc = _ctrl_from_W(env, st["q"], st["qd"], q_d, qd_d, qdd_d, None, 0)
            elif mode == "imm_blind":
                tc = _ctrl_from_W(env, st["q"], st["qd"], q_d, qd_d, qdd_d, imm.predict_W(), imm.obs)
            elif mode == "bocpd":
                tc = _ctrl_from_W(env, st["q"], st["qd"], q_d, qd_d, qdd_d, bocpd.model.W, bocpd.obs)
            else:
                W_eff, _ = mem.effective_W_and_P()
                obs_cnt = 100 if mem.comp_active else mem.active_leaf.obs
                sgn = mem.active_leaf.model.eff_gain_sign() if (not mem.comp_active and obs_cnt >= 4) else None
                tc = _ctrl_from_W(env, st["q"], st["qd"], q_d, qd_d, qdd_d, W_eff, obs_cnt, sgn)
            sn, inf = env.step(tc)
            qf = 0.55 * inf["qdd"] + 0.45 * qf
            qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
            tn = env.nominal_r0_tau(qm, qdm, qf)
            tn_d = env.nominal_r0_tau(q_d, qd_d, qdd_d)
            phi_m_cur = _arm_phi(qm, qdm, qf, tn)
            y_res = (inf["tau_cmd"] - tn) * Y_SCALE
            if mode == "imm_blind":
                imm.observe(phi_m_cur, y_res, learn=True)
            elif mode == "bocpd":
                bocpd.observe(phi_m_cur, y_res, learn=True, reg_log=reg, step_i=t_step)
            elif mode != "frozen":
                phi_u = _select_phi(mem.active_leaf, q_d, qd_d, qdd_d, tn_d, qm, qdm, qf, tn, force_m=(mode in ("single", "ff_rls")))
                at_stop = bool(np.any(np.abs(sn["q"]) > JOINT_LIM - 0.04))
                mem.observe(phi_u, y_res, qm, qdm, inf["tau_cmd"], qdd_obs=inf["qdd"],
                            learn=True, allow_opt=(not at_stop), reg_log=reg, phi_m=phi_m_cur)
            qe = float(np.sqrt(np.mean((q_d - sn["q"]) ** 2)))
            se.append(qe)
            err_tr.append(round(qe, 5))
            t_step += 1
        segs.append({"segment": s_i, "regime": reg, "mean_q_rmse": round(float(np.mean(se)), 4), "tail50_q_rmse": round(float(np.mean(se[-50:])), 4)})
    env.close()
    if mode in ("imm_blind", "bocpd", "frozen"):
        return {
            "mode": mode, "segments": segs, "n_live_factors": 4 if mode == "imm_blind" else 1,
            "n_splits": len(bocpd.cp_events) if mode == "bocpd" else 0, "n_comp_reuses": 0,
            "n_comp_resets": 0, "splits": [], "comp_events": [], "comp_reset_events": [],
            "err_trace_ds": err_tr[::10], "mem_obj": None,
        }
    return {
        "mode": mode, "segments": segs, "n_live_factors": len(mem.live_leaves()),
        "n_splits": len(mem.split_events), "n_comp_reuses": len(mem.comp_events),
        "n_comp_resets": len(mem.comp_reset_events),
        "splits": mem.split_events, "switches": mem.switch_events,
        "comp_events": mem.comp_events, "comp_reset_events": mem.comp_reset_events,
        "err_trace_ds": err_tr[::10], "mem_obj": mem,
    }


# ---------------------- Gap ②: Closed-Loop Tabletop Push-Reach + Drop/Slip Re-Push Recovery ----------------------

def _run_tabletop_mission_45(mem_proto: FactorizedDual45Memory, ctrl_mode: str, regime_start: str,
                             switch_mid: str | None, seed: int, max_steps: int = 620) -> dict:
    """5-way ablation: `pd_no_cbf` | `fixed_cbf_no_adapt` | `factor_no_cbf` | `factor_fixed_cbf` | `factor_p_cbf`.

    Perception: strictly native `MuJoCo 4.2` metric `depth_cam` (updated at 10 Hz, ZERO DINOv2 CLS!).
    Closed-loop drop/slip recovery (enabled on CBF controllers so recovery stays fair!):
      `PUSH` -> drop detected (`||puck_xy - ee_xy|| > 0.070 m` for 3 steps) ->
      `RECOVER_LIFT` (`z -> EE_TABLE_Z + 0.095 m`, above puck top!) ->
      `RECOVER_TRANSIT` (move XY over `puck_xy`, CBF-safe around `obs_est`!) ->
      `RECOVER_DESCEND` (lower straight over puck to `EE_TABLE_Z`!) -> resume `PUSH`!
    """
    rng = np.random.default_rng(9000 + seed)
    obs_xy = OBS_XY + np.array([float(rng.uniform(-0.015, 0.018)), float(rng.uniform(-0.025, 0.025))])
    env = TexturedTabletopArmEnv(mode="tabletop", q_noise=0.002, qd_noise=0.010, seed=9000 + seed)
    st = env.reset(regime_start, obs_xy=obs_xy)

    use_adapt = ctrl_mode in ("factor_no_cbf", "factor_fixed_cbf", "factor_p_cbf")
    use_cbf = ctrl_mode in ("fixed_cbf_no_adapt", "factor_fixed_cbf", "factor_p_cbf")
    use_p_unc = (ctrl_mode == "factor_p_cbf")
    use_recover = use_cbf  # Identical drop-recovery FSM on ALL CBF modes for fair comparison!

    mem = mem_proto.clone_frozen() if use_adapt else None
    if mem is not None:
        mem.comp_win.clear()
        mem.comp_active = False
        mem.alpha = np.zeros(max(0, len(mem.leaves) - 1), dtype=np.float64)
        mem.cross_model = ResidualRLSModel(lam=1.0, forget=1.0)
        mem._last_innov = 0.0

    d_est = env.estimate_obs_dist_from_depth()
    obs_est = d_est["obs_xy_est"] if d_est["found"] else obs_xy.copy()
    depth_errs = [d_est["center_err_m"]] if d_est["found"] else []

    ref_xy = START_XY.copy()
    ref_z = EE_TABLE_Z
    qf = np.zeros(3)
    collided = False
    puck_contacts = 0
    cbf_steps = 0
    min_clr = 10.0
    speeds_near = []
    traj_ee = []
    traj_puck = []
    reached_at = None
    alpha_final = []

    fsm = "PUSH"
    drop_streak = 0
    recoveries = 0
    rec_cooldown = 0
    rec_target_xy = START_XY.copy()
    lift_z = EE_TABLE_Z + 0.095
    max_rec_allowed = 4

    for k in range(max_steps):
        if switch_mid is not None and k == 90:
            env.set_regime(switch_mid)
            # Clear transient `cross_model` & stale window naturally ONLY on innovation jump in loop below!
        if k > 0 and k % 5 == 0 and use_cbf:
            de = env.estimate_obs_dist_from_depth()
            if de["found"]:
                obs_est = 0.7 * de["obs_xy_est"] + 0.3 * obs_est
                depth_errs.append(de["center_err_m"])

        st = env.read_state(True)
        ee_xy = st["ee"][:2]
        ee_z = float(st["ee"][2])
        puck_xy = st["puck"][:2]
        # Clamp recovery target strictly onto reachable tabletop bounds
        puck_clamped = np.clip(puck_xy, [0.30, -0.40], [0.73, 0.40])
        sep = float(np.linalg.norm(puck_xy - ee_xy))

        if rec_cooldown > 0:
            rec_cooldown -= 1

        # Drop / slip FSM (strictly observable `ee_xy` vs `puck_xy`!)
        if use_recover:
            if fsm == "PUSH":
                if sep > 0.072 and rec_cooldown <= 0 and recoveries < max_rec_allowed:
                    drop_streak += 1
                    if drop_streak >= 3:
                        fsm = "RECOVER_LIFT"
                        drop_streak = 0
                        recoveries += 1
                        rec_target_xy = puck_clamped.copy()
                else:
                    drop_streak = 0
            elif fsm == "RECOVER_LIFT":
                if ee_z >= lift_z - 0.025:
                    fsm = "RECOVER_TRANSIT"
                    rec_target_xy = puck_clamped.copy()
            elif fsm == "RECOVER_TRANSIT":
                rec_target_xy = puck_clamped.copy()
                if float(np.linalg.norm(ee_xy - rec_target_xy)) < 0.026:
                    fsm = "RECOVER_DESCEND"
            elif fsm == "RECOVER_DESCEND":
                if ee_z <= EE_TABLE_Z + 0.016 or sep < 0.028:
                    if ee_z <= EE_TABLE_Z + 0.016:
                        fsm = "PUSH"
                        rec_cooldown = 35
                        ref_xy = ee_xy.copy()
                        ref_z = EE_TABLE_Z

        unc_t = 0.0
        if mem is not None and use_p_unc:
            tn_now = env.nominal_r0_tau(st["q"], st["qd"], np.zeros(3))
            phi_now = _arm_phi(st["q"], st["qd"], qf, tn_now)
            _, P_eff = mem.effective_W_and_P()
            p_unc = math.sqrt(max(0.0, float(phi_now @ P_eff @ phi_now)))
            unc_t = min(1.8, 0.16 * p_unc + 0.85 * mem._last_innov)

        # Compute target `(ref_xy, ref_z)` from FSM state
        if fsm == "PUSH":
            goal_cur = GOAL_XY
            v_cmd, c_act, _ = _cbf_push_velocity(ee_xy, goal_cur, obs_est, unc_t, use_cbf=use_cbf, use_p_unc=use_p_unc)
            if c_act:
                cbf_steps += 1
            ramp_v = min(1.0, (k + 1) / 14.0)
            ref_xy = ref_xy + (v_cmd * ramp_v) * env.CTRL_DT * 1.15
            ref_z = 0.75 * ref_z + 0.25 * EE_TABLE_Z
        elif fsm == "RECOVER_LIFT":
            ref_xy = 0.85 * ref_xy + 0.15 * ee_xy
            ref_z = min(lift_z, ref_z + 0.016)
        elif fsm == "RECOVER_TRANSIT":
            # Transit safely at `lift_z` back over `puck_clamped`; cap `r_sf` to puck's own obstacle distance
            # so a puck resting cleanly outside the pillar (e.g. +5.6 cm clear) is never orbited forever!
            to_pk = rec_target_xy - ee_xy
            d_pk = max(1e-4, float(np.linalg.norm(to_pk)))
            v_cmd = (to_pk / d_pk) * min(0.26, 2.8 * d_pk)
            rel_o = ee_xy - obs_est
            d_o = max(1e-4, float(np.linalg.norm(rel_o)))
            d_pk_obs = float(np.linalg.norm(rec_target_xy - obs_est))
            r_sf_nom = OBS_R + 0.110 + (0.040 * min(1.4, unc_t) if use_p_unc else 0.0)
            r_sf = min(r_sf_nom, max(OBS_R + 0.075, d_pk_obs - 0.012))
            if d_o < r_sf and d_pk > 0.08:
                n_o = rel_o / d_o
                t_dir = np.array([n_o[1], -n_o[0]], dtype=np.float64)
                if float(np.dot(t_dir, to_pk)) < 0.0:
                    t_dir = -t_dir
                push_out = max(0.0, (r_sf - d_o) * 4.5)
                v_cmd = n_o * push_out + t_dir * 0.22
                cbf_steps += 1
            ref_xy = ref_xy + v_cmd * env.CTRL_DT * 1.45
            ref_z = 0.75 * ref_z + 0.25 * lift_z
        elif fsm == "RECOVER_DESCEND":
            ref_xy = 0.75 * ref_xy + 0.25 * puck_clamped
            ref_z = max(EE_TABLE_Z, ref_z - 0.010)

        err_r = ref_xy - ee_xy
        en = float(np.linalg.norm(err_r))
        if en > 0.11:
            ref_xy = ee_xy + err_r * (0.11 / en)
        ref_xy = np.clip(ref_xy, [0.26, -0.44], [0.76, 0.44])
        q_d = arm3_ik_xy_z(float(ref_xy[0]), float(ref_xy[1]), float(ref_z))
        tn_d = env.nominal_r0_tau(q_d, np.zeros(3), np.zeros(3))
        tau_fb = np.array([30.0, 44.0, 24.0]) * (q_d - st["q"]) - np.array([3.4, 4.6, 2.4]) * st["qd"]
        if mem is not None:
            W_eff, _ = mem.effective_W_and_P()
            phi_d = _arm_phi(q_d, np.zeros(3), np.zeros(3), tn_d)
            dtau_ff = np.clip((phi_d @ W_eff) / Y_SCALE, -TAU_LIMITS * 0.90, TAU_LIMITS * 0.90)
            tc = np.clip(tn_d + dtau_ff + tau_fb, -TAU_LIMITS, TAU_LIMITS)
        else:
            tc = np.clip(tn_d + tau_fb, -TAU_LIMITS, TAU_LIMITS)

        sn, inf = env.step(tc)
        qf = 0.55 * inf["qdd"] + 0.45 * qf
        if inf["obs_hit"]:
            collided = True
        puck_contacts += int(inf["puck_contact"])
        if inf["obs_clearance_m"] < min_clr:
            min_clr = inf["obs_clearance_m"]
        spd = float(np.linalg.norm(sn["ee"][:2] - ee_xy)) / env.CTRL_DT
        if float(np.linalg.norm(sn["ee"][:2] - obs_xy)) < OBS_R + 0.20:
            speeds_near.append(spd)

        if mem is not None:
            qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
            tn = env.nominal_r0_tau(qm, qdm, qf)
            phi_m = _arm_phi(qm, qdm, qf, tn)
            y_res = (inf["tau_cmd"] - tn) * Y_SCALE
            W_eff, _ = mem.effective_W_and_P()
            innov = float(np.linalg.norm(y_res - (phi_m @ W_eff)))
            mem._last_innov = 0.65 * mem._last_innov + 0.35 * innov
            # Natural innovation-driven window flush, cross reset & admittance unwind (ZERO oracle `k==90` peek!)
            if innov > 0.65 and k >= 12:
                mem.comp_jump_streak += 1
                if mem.comp_jump_streak >= 2:
                    ref_xy = 0.7 * ref_xy + 0.3 * sn["ee"][:2]
                if mem.comp_jump_streak >= 3:
                    mem._reset_comp_cross(flush_win=True)
            else:
                mem.comp_jump_streak = 0
            if float(np.linalg.norm(y_res)) < 2.2:
                mem.comp_win.append((phi_m.copy(), y_res.copy()))
            if k >= 10 and k % 4 == 0 and len(mem.comp_win) >= 6:
                a_now, mse_c, _ = mem._fit_factor_alpha(list(mem.comp_win)[-20:])
                if int(np.sum(a_now > 0.08)) >= 1:
                    mem.alpha = a_now
                    mem.comp_active = True
                    w_b = mem.leaves[0].model.W.copy()
                    for i, f in enumerate(mem.leaves[1:]):
                        if not f.deleted and i < len(mem.alpha) and mem.alpha[i] > 1e-4:
                            w_b += float(mem.alpha[i]) * (f.model.W - mem.leaves[0].model.W)
                    yc = y_res - (phi_m @ w_b)
                    if float(np.linalg.norm(yc - (phi_m @ mem.cross_model.W))) < 0.35:
                        mem.cross_model.update(phi_m, yc)
            alpha_final = [round(float(x), 3) for x in mem.alpha]

        if k % 5 == 0:
            traj_ee.append([round(float(sn["ee"][0]), 4), round(float(sn["ee"][1]), 4)])
            traj_puck.append([round(float(sn["puck"][0]), 4), round(float(sn["puck"][1]), 4)])

        d_ee_g = float(np.linalg.norm(sn["ee"][:2] - GOAL_XY))
        d_pk_g = float(np.linalg.norm(sn["puck"][:2] - GOAL_XY))
        if d_ee_g < 0.095 and d_pk_g < 0.145:
            reached_at = k
            break

    env.close()
    d_ee_end = float(np.linalg.norm(sn["ee"][:2] - GOAL_XY))
    d_pk_end = float(np.linalg.norm(sn["puck"][:2] - GOAL_XY))
    reached = (reached_at is not None)
    return {
        "success": bool(reached and (not collided)), "collided": collided, "stalled": bool(not reached),
        "reached_step": reached_at, "recoveries": recoveries,
        "d_ee_end_m": round(d_ee_end, 4), "d_puck_end_m": round(d_pk_end, 4),
        "min_clearance_m": round(min_clr, 4), "puck_contact_steps": puck_contacts,
        "cbf_active_steps": cbf_steps,
        "speed_near_obs_mps": round(float(np.mean(speeds_near)), 3) if speeds_near else 0.0,
        "depth_center_err_cm": round(float(np.median(depth_errs)) * 100.0, 2) if depth_errs else None,
        "alpha_final": alpha_final, "traj_ee": traj_ee, "traj_puck": traj_puck,
        "obs_xy": [round(float(obs_xy[0]), 4), round(float(obs_xy[1]), 4)],
    }


# ---------------------- Exam 3 / 3B / 4 ----------------------

def _eval_s3_stress(h_fast: float, h_slow: float, h_raw: float, n_seeds: int = 30) -> dict:
    T = 600
    out = {}
    for bp, tag in ((0.0, "bump_0pct"), (0.05, "bump_5pct"), (0.15, "bump_15pct"), (0.20, "bump_20pct")):
        sub = {}
        for md in ("v82_raw_mse", "bocpd", "glrt_2sig_only", "factor_dual"):
            fs = 0
            by_via = {"fast": 0, "slow_median": 0, "other": 0}
            mxf = []
            mxs = []
            for sd in range(n_seeds):
                rng = np.random.default_rng(5000 + sd)
                phase = tuple(float(rng.uniform(-0.3, 0.3)) for _ in range(3))
                env = TexturedTabletopArmEnv(mode="freespace", q_noise=0.002, qd_noise=0.010, bump_prob=bp, bump_sigma=2.2, seed=5000 + sd)
                q0, qd0, _ = _ref_traj(0.0, phase)
                env.reset("R0_Nominal", q0=tuple(q0))
                env.data.qvel[env.dof_ids] = qd0
                qf = np.zeros(3)
                if md == "bocpd":
                    det = BOCPDDetector(hazard=1.0 / 250.0, max_r=96, lam=0.15)
                    for k in range(T):
                        q_d, qd_d, qdd_d = _ref_traj(k * env.CTRL_DT, phase)
                        st = env.read_state(True)
                        tc = _ctrl_from_W(env, st["q"], st["qd"], q_d, qd_d, qdd_d, det.model.W, det.obs)
                        sn, inf = env.step(tc)
                        qf = 0.55 * inf["qdd"] + 0.45 * qf
                        qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
                        tn = env.nominal_r0_tau(qm, qdm, qf)
                        det.observe(_arm_phi(qm, qdm, qf, tn), (inf["tau_cmd"] - tn) * Y_SCALE, True, "S3", k)
                    if det.cp_events:
                        fs += 1
                        by_via["other"] += 1
                    mxf.append(0.0); mxs.append(0.0)
                else:
                    mem = FactorizedDual45Memory(md, h_fast, h_slow, h_raw, delta=0.80, lam=0.15, min_warmup=75)
                    for k in range(T):
                        q_d, qd_d, qdd_d = _ref_traj(k * env.CTRL_DT, phase)
                        st = env.read_state(True)
                        tc = _ctrl_from_W(env, st["q"], st["qd"], q_d, qd_d, qdd_d, mem.active_leaf.model.W, mem.active_leaf.obs)
                        sn, inf = env.step(tc)
                        qf = 0.55 * inf["qdd"] + 0.45 * qf
                        qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
                        tn = env.nominal_r0_tau(qm, qdm, qf)
                        tn_d = env.nominal_r0_tau(q_d, qd_d, qdd_d)
                        phi_m_cur = _arm_phi(qm, qdm, qf, tn)
                        phi_u = _select_phi(mem.active_leaf, q_d, qd_d, qdd_d, tn_d, qm, qdm, qf, tn)
                        mem.observe(phi_u, (inf["tau_cmd"] - tn) * Y_SCALE, qm, qdm, inf["tau_cmd"],
                                    qdd_obs=inf["qdd"], learn=True, allow_opt=True, reg_log="S3", phi_m=phi_m_cur)
                    if mem.split_events:
                        fs += 1
                        v0 = mem.split_events[0].get("via", "other")
                        by_via[v0 if v0 in by_via else "other"] += 1
                    mxf.append(round(mem.max_L_ever, 2))
                    mxs.append(round(mem.max_L_slow_ever, 2))
                env.close()
            sub[md] = {
                "false_splits": fs, "n_seeds": n_seeds, "rate": round(fs / n_seeds, 4),
                "by_via": by_via, "max_Lf_p90": round(float(np.percentile(mxf, 90)), 2),
                "max_Ls_p90": round(float(np.percentile(mxs, 90)), 2), "max_Ls_max": max(mxs),
            }
            print(f"  [S3 {tag:10s}] {md:14s} | false={fs:2d}/30 ({fs/n_seeds:5.1%}) | via={by_via} | Lf_p90={sub[md]['max_Lf_p90']:.2f} Ls_p90={sub[md]['max_Ls_p90']:.2f} (max={max(mxs):.2f})", flush=True)
        out[tag] = sub
    return out


def _eval_micro(h_fast: float, h_slow: float, h_raw: float, n_seeds: int = 30) -> dict:
    T_pre, T_post = 200, 250
    out = {}
    for reg in ("R5_MicroLoad_p15", "R6_MicroWear_15"):
        sub = {}
        for md in ("bocpd", "glrt_2sig_only", "factor_dual"):
            det_c = 0
            fp = 0
            dsteps = []
            for sd in range(n_seeds):
                rng = np.random.default_rng(8000 + sd)
                phase = tuple(float(rng.uniform(-0.3, 0.3)) for _ in range(3))
                env = TexturedTabletopArmEnv(mode="freespace", q_noise=0.002, qd_noise=0.010, bump_prob=0.0, seed=8000 + sd)
                q0, qd0, _ = _ref_traj(0.0, phase)
                env.reset("R0_Nominal", q0=tuple(q0))
                env.data.qvel[env.dof_ids] = qd0
                qf = np.zeros(3)
                d_at = None
                fpre = False
                if md == "bocpd":
                    bo = BOCPDDetector(hazard=1.0 / 250.0, max_r=96, lam=0.15)
                    for k in range(T_pre + T_post):
                        if k == T_pre:
                            env.set_regime(reg)
                        q_d, qd_d, qdd_d = _ref_traj(k * env.CTRL_DT, phase)
                        st = env.read_state(True)
                        tc = _ctrl_from_W(env, st["q"], st["qd"], q_d, qd_d, qdd_d, bo.model.W, bo.obs)
                        sn, inf = env.step(tc)
                        qf = 0.55 * inf["qdd"] + 0.45 * qf
                        qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
                        tn = env.nominal_r0_tau(qm, qdm, qf)
                        if bo.observe(_arm_phi(qm, qdm, qf, tn), (inf["tau_cmd"] - tn) * Y_SCALE, True, reg, k):
                            if k < T_pre:
                                fpre = True
                            elif d_at is None:
                                d_at = k - T_pre
                else:
                    mem = FactorizedDual45Memory(md, h_fast, h_slow, h_raw, delta=0.80, lam=0.15, min_warmup=75)
                    for k in range(T_pre + T_post):
                        if k == T_pre:
                            env.set_regime(reg)
                        q_d, qd_d, qdd_d = _ref_traj(k * env.CTRL_DT, phase)
                        st = env.read_state(True)
                        tc = _ctrl_from_W(env, st["q"], st["qd"], q_d, qd_d, qdd_d, mem.active_leaf.model.W, mem.active_leaf.obs)
                        sn, inf = env.step(tc)
                        qf = 0.55 * inf["qdd"] + 0.45 * qf
                        qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
                        tn = env.nominal_r0_tau(qm, qdm, qf)
                        tn_d = env.nominal_r0_tau(q_d, qd_d, qdd_d)
                        phi_m_cur = _arm_phi(qm, qdm, qf, tn)
                        phi_u = _select_phi(mem.active_leaf, q_d, qd_d, qdd_d, tn_d, qm, qdm, qf, tn)
                        ob = mem.observe(phi_u, (inf["tau_cmd"] - tn) * Y_SCALE, qm, qdm, inf["tau_cmd"],
                                         qdd_obs=inf["qdd"], learn=True, allow_opt=True, reg_log=reg, phi_m=phi_m_cur)
                        if ob["split"]:
                            if k < T_pre:
                                fpre = True
                            elif d_at is None:
                                d_at = k - T_pre
                env.close()
                fp += int(fpre)
                if d_at is not None and not fpre:
                    det_c += 1
                    dsteps.append(d_at)
            sub[md] = {
                "detected": det_c, "n_seeds": n_seeds, "detect_rate": round(det_c / n_seeds, 4),
                "false_pre": fp, "median_detect_steps": round(float(np.median(dsteps)), 1) if dsteps else None,
            }
            print(f"  [MICRO {reg:17s}] {md:14s} | det={det_c:2d}/30 ({det_c/n_seeds:5.1%}) | fp_pre={fp:2d}/30 | med={sub[md]['median_detect_steps']}", flush=True)
        out[reg] = sub
    return out


def _eval_hot_delete(mem: FactorizedDual45Memory) -> dict:
    env = TexturedTabletopArmEnv(mode="freespace", seed=77)
    env.reset("R0_Nominal")
    pts = [(_arm_phi(q, qd, qdd, env.nominal_r0_tau(q, qd, qdd)), np.zeros(3)) for q, qd, qdd in (_ref_traj(k * 0.02, (0, 0, 0)) for k in range(30))]
    env.close()
    bad = mem._new_leaf("TOXIC_FACTOR")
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
    out = {
        "deleted_factor": bid, "delete_ms": dr["delete_ms"],
        "untouched_param_damage": dmg, "untouched_err_delta": ed,
        "untouched_checked": len(pre_e) * len(pts),
        "active_after_delete": dr["active_after"],
        "bad_factor_W_norm": float(np.linalg.norm(mem.leaves[bid].model.W)),
    }
    print(f"  [HOT-DEL TOXIC F{bid}] {out['delete_ms']:.4f} ms | dmg={dmg:.8f} | err_delta={ed:.8f} ({out['untouched_checked']} chk) | -> F{out['active_after_delete']}", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    print("=== EMBODIED AI STEP 4.5 CLOSURE: SPARSE FACTOR + RE-PUSH RECOVERY + M=35 SLOW MEDIAN ===", flush=True)

    # Strict N(0,1) MC union bound: alpha_fast=0.025 + alpha_slow=0.025 = 0.05 (ZERO peeking!)
    # M=35 blocks => T_blocks_main = ceil(2250/35)=65, T_blocks_s3 = ceil(600/35)=18
    h_raw_s3 = float(mc_calibrate_h_thr(T=600, delta=0.80, n_trials=3000, alpha=0.05, seed=42)["p95_maxL_locked"])
    h_fast_main = mc_calibrate_bonf(T=2250, K=10, delta=0.80, n_trials=4000, alpha=0.025, seed=42, z_clip=2.0)
    h_fast_s3 = mc_calibrate_bonf(T=600, K=10, delta=0.80, n_trials=4000, alpha=0.025, seed=42, z_clip=2.0)
    h_slow_main = mc_calibrate_bonf(T=65, K=10, delta=FactorizedDual45Memory.SLOW_DELTA, n_trials=6000, alpha=0.025, seed=99, z_clip=3.0)
    h_slow_s3 = mc_calibrate_bonf(T=18, K=10, delta=FactorizedDual45Memory.SLOW_DELTA, n_trials=6000, alpha=0.025, seed=99, z_clip=3.0)
    print(f"[LOCKED N(0,1) UNION alpha=0.025+0.025=0.05] raw={h_raw_s3} | fast={h_fast_main}/{h_fast_s3} | slow(M=35,d=1.25)={h_slow_main}/{h_slow_s3}", flush=True)

    seq_comp = [
        ("R0_Nominal", 250),
        ("F1_Heavy_2p6kg", 250),
        ("F2_AsymFade_85_45_70", 250),
        ("F3_Visc_7p2x", 250),
        ("C2_Heavy_Damp", 250),
        ("C1_Heavy_Fade", 250),
        ("C3_Triple_Unseen", 250),
        ("C4_Scaled_Unseen", 250),
        ("R0_Nominal", 250),
    ]
    modes = ("frozen", "single", "ff_rls", "imm_blind", "bocpd", "hard_leaf_dual", "factor_dual_pure", "factor_dual")
    print("\n--- EXAM 1: Atomic Factors -> 4 UNSEEN Compositions -> Return R0 (10 seeds) ---", flush=True)
    ex1_agg = {}
    ex1_tr0 = {}
    for md in modes:
        runs = [_run_ex1_seq(seq_comp, md, h_fast_main, h_slow_main, h_raw_s3, sd) for sd in range(10)]
        ex1_tr0[md] = {k: v for k, v in runs[0].items() if k != "mem_obj"}
        seg_agg = []
        for si in range(len(seq_comp)):
            vs = [r["segments"][si]["mean_q_rmse"] for r in runs]
            ts = [r["segments"][si]["tail50_q_rmse"] for r in runs]
            seg_agg.append({"segment": si, "regime": seq_comp[si][0], "mean": round(float(np.mean(vs)), 4),
                            "std": round(float(np.std(vs)), 4), "tail50_mean": round(float(np.mean(ts)), 4)})
        brs = [r["n_live_factors"] for r in runs]
        ex1_agg[md] = {
            "segments": seg_agg, "factors_mean": round(float(np.mean(brs)), 2),
            "factors_range": [int(min(brs)), int(max(brs))],
            "comp_reuses_mean": round(float(np.mean([r["n_comp_reuses"] for r in runs])), 2),
            "comp_resets_mean": round(float(np.mean([r["n_comp_resets"] for r in runs])), 2),
        }
        stxt = " | ".join(f"{s['regime'][:4]}:{s['mean']:.3f}" for s in seg_agg)
        print(f"  {md:16s} | f={ex1_agg[md]['factors_mean']:.1f}({ex1_agg[md]['factors_range'][0]}-{ex1_agg[md]['factors_range'][1]}) cr={ex1_agg[md]['comp_reuses_mean']:.1f} rst={ex1_agg[md]['comp_resets_mean']:.1f} | {stxt}", flush=True)

    # Atomic-only prototype for Exam 2 (ZERO composition peek!)
    atom_run = _run_ex1_seq([("R0_Nominal", 250), ("F1_Heavy_2p6kg", 250), ("F2_AsymFade_85_45_70", 250), ("F3_Visc_7p2x", 250)],
                            "factor_dual", h_fast_main, h_slow_main, h_raw_s3, seed=0)
    atom_proto = atom_run["mem_obj"]
    print(f"  [ATOMIC PROTO] {len(atom_proto.live_leaves())} live nodes: {[x.label for x in atom_proto.live_leaves()]}", flush=True)

    print("\n--- EXAM 2: Textured Tabletop Contact Push-Reach + Drop Recovery + `factor_fixed_cbf` (10 seeds x 4) ---", flush=True)
    scenarios = [
        ("R0_Nominal", "R0_Nominal", None),
        ("C2_Heavy_Damp", "C2_Heavy_Damp", None),
        ("C3_Triple_Unseen", "C3_Triple_Unseen", None),
        ("MidSwitch_R0_to_C3", "R0_Nominal", "C3_Triple_Unseen"),
    ]
    ctrl_modes = ("pd_no_cbf", "fixed_cbf_no_adapt", "factor_no_cbf", "factor_fixed_cbf", "factor_p_cbf")
    ex2_res = {}
    ex2_tr0 = {}
    for sname, r0_reg, r_sw in scenarios:
        sub = {}
        t0_sub = {}
        for cm in ctrl_modes:
            runs = [_run_tabletop_mission_45(atom_proto, cm, r0_reg, r_sw, sd, max_steps=620) for sd in range(10)]
            t0_sub[cm] = runs[0]
            suc = sum(int(r["success"]) for r in runs)
            col = sum(int(r["collided"]) for r in runs)
            stl = sum(int(r["stalled"]) for r in runs)
            rsteps = [r["reached_step"] for r in runs if r["reached_step"] is not None]
            d_errs = [r["depth_center_err_cm"] for r in runs if r["depth_center_err_cm"] is not None]
            sub[cm] = {
                "success": suc, "collided": col, "stalled": stl, "n_seeds": 10,
                "success_rate": round(suc / 10.0, 3), "collision_rate": round(col / 10.0, 3),
                "stall_rate": round(stl / 10.0, 3),
                "median_reach_steps": round(float(np.median(rsteps)), 1) if rsteps else None,
                "mean_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
                "mean_min_clearance_m": round(float(np.mean([r["min_clearance_m"] for r in runs])), 4),
                "mean_speed_near_obs": round(float(np.mean([r["speed_near_obs_mps"] for r in runs])), 3),
                "depth_err_cm": round(float(np.median(d_errs)), 2) if d_errs else None,
            }
            print(f"  [{sname:18s}] {cm:18s} | succ={suc:2d}/10 col={col:2d}/10 stl={stl:2d}/10 rec={sub[cm]['mean_recoveries']:.1f} | clr={sub[cm]['mean_min_clearance_m']:+.3f}m | v={sub[cm]['mean_speed_near_obs']:.2f} | reach={sub[cm]['median_reach_steps']}", flush=True)
        ex2_res[sname] = sub
        ex2_tr0[sname] = t0_sub

    print("\n--- EXAM 3: 30-Seed High-Frequency Bump Stress (0% / 5% / 15% / 20% @ 2.2 Nm) ---", flush=True)
    s3_res = _eval_s3_stress(h_fast_s3, h_slow_s3, h_raw_s3, 30)

    print("\n--- EXAM 3B: 30-Seed +15%/-15% Micro-Fault Sensitivity ---", flush=True)
    micro_res = _eval_micro(h_fast_s3, h_slow_s3, h_raw_s3, 30)

    print("\n--- EXAM 4: <1 ms Toxic Factor Hot-Delete ---", flush=True)
    del_res = _eval_hot_delete(atom_proto)

    # Depth-only perception note (ZERO DINOv2 CLS stuffed into arm loop!)
    all_d_errs = [ex2_res[s]["factor_p_cbf"]["depth_err_cm"] for s in ex2_res if ex2_res[s]["factor_p_cbf"]["depth_err_cm"] is not None]
    rep = {
        "engine": "MuJoCo 4.2.0 (native mj_step, mj_inverse, contact forces, native metric depth_cam)",
        "perception_note": "本关视觉完全由原生 MuJoCo 4.2 depth_cam 回投承担（未强塞 DINOv2 整图 CLS 进臂闭环）",
        "depth_cam_median_err_cm": round(float(np.median(all_d_errs)), 2) if all_d_errs else None,
        "slow_median_params": {
            "BLOCK_M": FactorizedDual45Memory.BLOCK_M,
            "SLOW_SCALE": round(FactorizedDual45Memory.SLOW_SCALE, 4),
            "SLOW_DELTA": FactorizedDual45Memory.SLOW_DELTA,
            "SLOW_Z_CLIP_PRE": FactorizedDual45Memory.SLOW_Z_CLIP_PRE,
        },
        "factor_memory_bytes": {
            "W0_fp32": 144, "per_factor_F_fp32": 144, "per_factor_P_fp32": 576,
            "per_factor_Sigma_fp32": 36, "per_factor_pol_fp32": 24,
            "per_factor_slowL_fp32": 40, "per_factor_alpha_fp32": 4,
            "total_per_factor_bytes": 144 + 576 + 36 + 24 + 40 + 4,
        },
        "locked_mc_h_thr": {
            "alpha_budget": "0.025_fast + 0.025_slow = 0.05",
            "h_raw_s3": h_raw_s3, "h_fast_main": h_fast_main, "h_fast_s3": h_fast_s3,
            "h_slow_main": h_slow_main, "h_slow_s3": h_slow_s3,
        },
        "atomic_proto_labels": [x.label for x in atom_proto.live_leaves()],
        "exam1_unseen_comp_10seed": ex1_agg,
        "exam1_seed0_trace": ex1_tr0,
        "exam2_tabletop_cbf_10seed": ex2_res,
        "exam2_seed0_traces": ex2_tr0,
        "exam3_s3_highfreq_bump_30seed": s3_res,
        "exam3b_micro_sensitivity_30seed": micro_res,
        "exam4_hot_delete": del_res,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT / "embodied_mujoco_step45_report.json"
    p_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {p_out} | Total Wall={rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
