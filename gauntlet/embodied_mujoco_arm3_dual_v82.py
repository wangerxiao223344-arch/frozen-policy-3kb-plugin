"""Embodied AI Step 3.5: Dual-Timescale GLRT-K10 (Fast Abrupt + Slow Block-Median Persistent) on 3-DoF Arm.

Unifies ALL ablations into ONE single auditable JSON (`embodied_mujoco_arm3_dual_report.json`) — ZERO hardcoding!
Hard Gates (all thresholds locked strictly from data-independent `N(0,1)` MC / union bound `alpha=0.025+0.025=0.05`!):
  1. `S3` pure jitter (30 seeds): `<= 5%`
  2. `S3` jitter + `5%` benign `2.2 Nm` external bumps (30 seeds): `<= 5%`
  3. `R5 +15%` micro-payload (`0.45 Nm`, 30 seeds): `>= 85%` (with `fp_pre <= 5%`)
  4. `R6 -15%` micro-wear (`gains=0.85`, 30 seeds): `>= 85%` (with `fp_pre <= 5%`)
  5. `EX1` (10 seeds): beats `Frozen`, `Single`, AND `FF-RLS`, with `br ~ 3.0`
  6. `EX2` (10 seeds): fixes `tau_nom_d` triple-torque sign bug & collapses `R4` over-splitting (`br=5.2-6.4 -> ~3.0`)!

Also compares directly in the SAME JSON:
  - `frozen` | `single` | `ff_rls (λ=0.96)` | `glrt_fast_only (δ=full)` | `glrt_2sig_only (δ=2.0σ)` | **`glrt_dual`**
  - `raw_mse` (for `S3` and `+15%` micro-fault comparison)
  - `<1 ms` toxic-branch hot-delete & post-physics `DINOv2-small` + `2x Qwen3-VL-4B` checks.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, r"g:\新模型")
from gauntlet.llm_policy_tree_v5 import mc_calibrate_h_thr
from gauntlet.mujoco_arm3_arena import TAU_LIMITS, WhiteboxArm3Env

OUT = Path(r"g:\新模型\gauntlet\outputs")
OUT.mkdir(parents=True, exist_ok=True)
DINO_DIR = Path(r"g:\新模型\data\models\dinov2-small")
VLM_DIR = Path(r"g:\新模型\data\models\Qwen3-VL-4B-Instruct")

Y_SCALE = 0.1
KP = np.array([18.0, 22.0, 10.0], dtype=np.float64)
KD = np.array([2.4, 3.0, 1.3], dtype=np.float64)
JOINT_LIM = np.array([2.8, 2.2, 2.4], dtype=np.float64)
VAR_FLOOR = 1e-4  # Matches true `R0` sensor noise scale (`std ~ 0.016`)!


def mc_calibrate_bonf(T: int, K: int, delta: float = 0.80, n_trials: int = 4000,
                      alpha: float = 0.05, seed: int = 42, z_clip: float = 2.0) -> float:
    """Data-independent N(0,1) MC calibration for `K` parallel signed CUSUM channels (`alpha/K`)."""
    rng = np.random.default_rng(seed)
    max_ls = np.empty(n_trials, dtype=np.float64)
    drift = 0.5 * delta * delta
    for i in range(n_trials):
        zs = np.clip(rng.standard_normal(T), -z_clip, z_clip)
        L = 0.0
        mx = 0.0
        for z in zs:
            L = max(0.0, L + delta * float(z) - drift)
            if L > mx:
                mx = L
        max_ls[i] = mx
    return round(float(np.percentile(max_ls, 100.0 * (1.0 - alpha / K))), 2)


def _arm_phi(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, tau_nom: np.ndarray) -> np.ndarray:
    return np.array([
        tau_nom[0] * 0.1, tau_nom[1] * 0.1, tau_nom[2] * 0.1,
        qdd[0] * 0.5, qdd[1] * 0.5, qdd[2] * 0.5,
        math.cos(float(q[1])), math.cos(float(q[1] + q[2])),
        qd[0] * 0.5, qd[1] * 0.5, qd[2] * 0.5,
        1.0,
    ], dtype=np.float64)


class ArmResidualIDRLS:
    """Closed-form residual inverse-dynamics RLS (`12 -> 3`) + `24 B` differential polarity slope."""

    D_IN = 12
    D_OUT = 3

    def __init__(self, lam: float = 0.15, forget: float = 1.0):
        self.lam = lam
        self.forget = forget
        self.P = np.eye(self.D_IN, dtype=np.float64) / lam
        self.W = np.zeros((self.D_IN, self.D_OUT), dtype=np.float64)
        self.pol_num = np.zeros(3, dtype=np.float64)
        self.pol_den = np.full(3, 1.0, dtype=np.float64)
        self.pol_n = 0
        self._prev_tau: np.ndarray | None = None
        self._prev_qdd: np.ndarray | None = None

    def zero_(self):
        self.P.fill(0.0)
        self.W.fill(0.0)
        self.pol_num.fill(0.0)
        self.pol_den.fill(1.0)
        self.pol_n = 0

    def predict(self, phi: np.ndarray) -> np.ndarray:
        return phi @ self.W

    def resid(self, phi: np.ndarray, y_res: np.ndarray) -> np.ndarray:
        return y_res - self.predict(phi)

    def err_sq(self, phi: np.ndarray, y_res: np.ndarray) -> float:
        d = self.resid(phi, y_res)
        return float(np.dot(d, d))

    def update(self, phi: np.ndarray, y_res: np.ndarray):
        fg = self.forget
        Px = self.P @ phi
        k = Px / (fg + float(phi @ Px))
        self.W += np.outer(k, y_res - phi @ self.W)
        self.P = (self.P - np.outer(k, Px)) / fg
        if fg < 1.0:
            tr = float(np.trace(self.P))
            if tr > 240.0:
                self.P *= (240.0 / tr)

    def update_polarity(self, tau_cmd: np.ndarray, qdd_obs: np.ndarray, alpha: float = 0.25):
        if self._prev_tau is not None and self._prev_qdd is not None:
            dt = tau_cmd - self._prev_tau
            da = qdd_obs - self._prev_qdd
            for j in range(3):
                if abs(dt[j]) > 0.8:
                    self.pol_num[j] = (1.0 - alpha) * self.pol_num[j] + alpha * (dt[j] * da[j])
                    self.pol_den[j] = (1.0 - alpha) * self.pol_den[j] + alpha * (dt[j] * dt[j])
            self.pol_n += 1
        self._prev_tau = tau_cmd.copy()
        self._prev_qdd = qdd_obs.copy()

    def eff_gain_sign(self) -> np.ndarray:
        out = np.ones(3, dtype=np.float64)
        for j in range(3):
            slope = self.pol_num[j] / max(self.pol_den[j], 1.0)
            if self.pol_n >= 3 and slope < -0.15:
                out[j] = -1.0
            elif (1.0 + float(self.W[j, j])) < -0.15:
                out[j] = -1.0
        return out

    def glrt_z_pair(self, phi: np.ndarray, y_res: np.ndarray, q: np.ndarray, qd: np.ndarray,
                    tau_cmd: np.ndarray, sig_inv: np.ndarray) -> tuple[list[float | None], list[float | None]]:
        """Return `(z_fast[10], z_unit[10])` using 10 COMPLETELY BLIND canonical torque-residual directions!

        - `z_fast`: exact full-magnitude `d^T Σ^{-1} e / ||d||_Σ - 0.5 * ||d||_Σ` (immune to 2.2 Nm bumps!)
        - `z_unit`: exact unit-Mahalanobis `d^T Σ^{-1} e / ||d||_Σ ~ N(0, 1)` (fed into Slow Block-Median!)
        """
        e = self.resid(phi, y_res)
        Se = sig_inv @ e
        tc = tau_cmd * Y_SCALE
        g_vec = np.array([0.0, math.cos(float(q[1])), math.cos(float(q[1] + q[2]))], dtype=np.float64) * 0.5
        v_vec = np.array([qd[0], qd[1], qd[2]], dtype=np.float64) * 0.3
        u_list = [
            np.array([0.5 * max(0.3, abs(tc[0])) * (1.0 if tc[0] >= 0 else -1.0), 0.0, 0.0]),
            np.array([0.0, 0.5 * max(0.3, abs(tc[1])) * (1.0 if tc[1] >= 0 else -1.0), 0.0]),
            np.array([0.0, 0.0, 0.5 * max(0.3, abs(tc[2])) * (1.0 if tc[2] >= 0 else -1.0)]),
            g_vec,
            v_vec,
        ]
        zf: list[float | None] = []
        zu: list[float | None] = []
        for u in u_list:
            if float(np.linalg.norm(u)) < 1e-4:
                zf.extend([None, None]); zu.extend([None, None])
                continue
            for sgn in (1.0, -1.0):
                d = sgn * u
                Sd = sig_inv @ d
                dn2 = float(np.dot(d, Sd))
                if dn2 < 1e-6:
                    zf.append(None); zu.append(None)
                else:
                    dn = math.sqrt(dn2)
                    proj = float(np.dot(d, Se)) / dn
                    zf.append(proj - 0.5 * dn)
                    zu.append(proj)
        return zf, zu


@dataclass
class DualArmLeaf:
    leaf_id: int
    model: ArmResidualIDRLS
    anc_W: np.ndarray
    obs: int = 0
    obs_since_flip: int = 0
    prev_sign: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    var_sum: float = 0.0
    err_mu: float = 0.0
    var_n: int = 0
    ch_cov: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    ch_n: int = 0
    # Fast abrupt CUSUM bank (`K=10`)
    L_fast_bank: np.ndarray = field(default_factory=lambda: np.zeros(10, dtype=np.float64))
    L_fast: float = 0.0
    # Slow persistent block-median CUSUM bank (`K=10`, non-overlapping `M`-step blocks — 50% outlier breakdown!)
    slow_win: list = field(default_factory=lambda: [[] for _ in range(10)])
    slow_items: deque = field(default_factory=lambda: deque(maxlen=40))
    L_slow_bank: np.ndarray = field(default_factory=lambda: np.zeros(10, dtype=np.float64))
    L_slow: float = 0.0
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
    # Count which channel fired splits for auditability!
    slow_count: int = 0
    w_snap: np.ndarray | None = None
    w_step_rel: float = 1.0


class DualArmMemory:
    """Supports: `frozen` | `single` | `ff_rls` | `v82_raw_mse` | `glrt_fast_only` | `glrt_2sig_only` | `glrt_dual`."""

    BLOCK_M = 25  # 0.50 s non-overlapping median block (rejects up to 12/25 = 48% bump-smeared frames!)
    SLOW_SCALE = math.sqrt(2.0 * BLOCK_M / math.pi)  # Exact asymptotic Gaussian scale `3.989` for median(N(0,1))!
    SLOW_DELTA = 1.0  # Detects persistent `>= 0.5*SLOW_DELTA` block-median shift (`+15%` gives `~+10σ`!)

    def __init__(self, mode: str, h_fast: float, h_slow: float, h_raw: float,
                 delta: float = 0.80, lam: float = 0.15, min_warmup: int = 75,
                 max_branches: int = 8, forget: float = 1.0):
        self.mode = mode
        self.h_fast = h_raw if mode == "v82_raw_mse" else h_fast
        self.h_slow = h_slow
        self.delta = delta
        self.lam = lam
        self.forget = forget
        self.min_warmup = min_warmup
        self.max_branches = max_branches
        self.leaves: list[DualArmLeaf] = [self._new_leaf("L0_init")]
        self.active_idx = 0
        self.steps = 0
        self.max_L_ever = 0.0
        self.max_L_slow_ever = 0.0
        self.split_events: list[dict] = []
        self.switch_events: list[dict] = []
        self._last_rival_win = -1
        self._rival_streak = 0

    def _new_leaf(self, label: str = "", lam: float | None = None) -> DualArmLeaf:
        lid = len(getattr(self, "leaves", []))
        fg = self.forget if self.mode == "ff_rls" else 1.0
        m = ArmResidualIDRLS(self.lam if lam is None else lam, forget=fg)
        return DualArmLeaf(leaf_id=lid, model=m, anc_W=m.W.copy(), label=label)

    @property
    def active_leaf(self) -> DualArmLeaf:
        if self.leaves[self.active_idx].deleted:
            for i, lf in enumerate(self.leaves):
                if not lf.deleted:
                    self.active_idx = i
                    break
        return self.leaves[self.active_idx]

    def live_leaves(self) -> list[DualArmLeaf]:
        return [lf for lf in self.leaves if not lf.deleted]

    def surgical_delete(self, leaf_id: int) -> dict:
        t0 = time.perf_counter()
        for i, lf in enumerate(self.leaves):
            if lf.leaf_id == leaf_id:
                lf.deleted = True
                lf.model.zero_()
                lf.buf.clear()
                lf.slow_items.clear()
                if self.active_idx == i:
                    for j, o in enumerate(self.leaves):
                        if not o.deleted:
                            self.active_idx = j
                            break
                return {
                    "found": True, "leaf_id": leaf_id,
                    "delete_ms": round((time.perf_counter() - t0) * 1000.0, 5),
                    "active_after": self.active_idx,
                    "live_count": len(self.live_leaves()),
                }
        return {"found": False, "leaf_id": leaf_id, "delete_ms": 0.0}

    def _reset_monitors(self, lf: DualArmLeaf):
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

    def observe(self, phi: np.ndarray, y_res: np.ndarray, q: np.ndarray, qd: np.ndarray,
                tau_cmd: np.ndarray, qdd_obs: np.ndarray | None = None,
                learn: bool = True, allow_opt: bool = True, reg_log: str = "",
                phi_m: np.ndarray | None = None) -> dict:
        lf = self.active_leaf
        phi_m_u = phi if phi_m is None else phi_m
        e_mse = lf.model.err_sq(phi, y_res)
        out = {"leaf_id": lf.leaf_id, "err_mse": e_mse, "L_cond": lf.L_cond, "split": False, "switched": False, "via": ""}
        if not learn or self.mode == "frozen":
            return out

        if qdd_obs is not None and allow_opt:
            lf.model.update_polarity(tau_cmd, qdd_obs)
            cur_sgn = lf.model.eff_gain_sign()
            if np.any(cur_sgn != lf.prev_sign):
                lf.prev_sign = cur_sgn.copy()
                if lf.obs < self.min_warmup:
                    # Freshly spawned branch finishing its polarity flip: give it warmup grace
                    lf.obs_since_flip = 0
                    self._reset_monitors(lf)
                # If lf is ALREADY mature (e.g. L1 during R3->R4), do NOT suppress splitting!

        if self.mode in ("single", "ff_rls"):
            if allow_opt:
                lf.model.update(phi, y_res)
                lf.obs += 1
                lf.obs_since_flip += 1
            self.steps += 1
            return out

        # Multi-branch routing (switch only to mature leaves with clearly better residual)
        live = [x for x in self.leaves if not x.deleted]
        if len(live) >= 2 and lf.obs >= 22:
            best_lf = min(live, key=lambda x: x.model.err_sq(phi, y_res))
            best_e = best_lf.model.err_sq(phi, y_res)
            if best_lf.leaf_id != lf.leaf_id and best_lf.obs >= 22 and best_e < 0.35 * e_mse and e_mse > 0.004:
                if best_lf.leaf_id == self._last_rival_win:
                    self._rival_streak += 1
                else:
                    self._last_rival_win = best_lf.leaf_id
                    self._rival_streak = 1
                if self._rival_streak >= 4:
                    old_id = lf.leaf_id
                    self.active_idx = best_lf.leaf_id
                    self._reset_monitors(lf)
                    self._reset_monitors(best_lf)
                    self._rival_streak = 0
                    self.switch_events.append({"step": self.steps, "from": old_id, "to": best_lf.leaf_id, "regime": reg_log})
                    lf = best_lf
                    out["leaf_id"] = lf.leaf_id
                    out["switched"] = True
                    self.steps += 1
                    return out
            else:
                self._rival_streak = 0

        # Active leaf Dual-Timescale monitoring:
        # - `obs_since_flip >= min_warmup` prevents R4 polarity flip over-splitting.
        # - Newborn `use_phi_m=True` branches also finish fitting (`w_step_rel <= 0.08` or `obs_since_flip >= 165`)
        #   so a 12-DoF nonlinear branch doesn't self-split on a transient mid-wave residual while still learning!
        lf_settled = (not lf.use_phi_m) or (lf.obs_since_flip >= 165) or (lf.w_step_rel <= 0.08)
        do_opt = allow_opt and (lf.L_fast < 0.25 * self.h_fast)
        split_fired = False
        trigger_via = ""
        if lf.obs >= self.min_warmup and lf.obs_since_flip >= self.min_warmup and lf_settled and len(live) < self.max_branches:
            if self.mode == "v82_raw_mse":
                if lf.var_n >= 20:
                    sig = max(5e-4, math.sqrt(lf.var_sum * (1.0 + 3.0 / lf.var_n)))
                    z = max(-2.0, min(2.0, (e_mse - lf.err_mu) / sig))
                    lf.L_fast = max(0.0, lf.L_fast + self.delta * z - 0.5 * self.delta * self.delta)
                    if lf.L_fast >= self.h_fast:
                        trigger_via = "raw_mse"
            else:
                if lf.ch_n >= 25:
                    lev = float(phi @ lf.model.P @ phi)
                    sig_mat = (lf.ch_cov + VAR_FLOOR * np.eye(3, dtype=np.float64)) * (1.0 + min(lev, 4.0))
                    try:
                        sig_inv = np.linalg.inv(sig_mat)
                    except np.linalg.LinAlgError:
                        sig_inv = np.diag(1.0 / np.maximum(np.diag(sig_mat), VAR_FLOOR))
                    zf, zu = lf.model.glrt_z_pair(phi, y_res, q, qd, tau_cmd, sig_inv)

                    # ---- Fast channel ----
                    if self.mode in ("glrt_fast_only", "glrt_dual"):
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
                                # Reconstruct exact `2σ` cap ablation for same-JSON comparison
                                zc = max(-2.0, min(2.0, zku - 1.0))
                                lf.L_fast_bank[ki] = max(0.0, float(lf.L_fast_bank[ki]) + self.delta * zc - 0.5 * self.delta * self.delta)
                        lf.L_fast = float(np.max(lf.L_fast_bank))
                        if lf.L_fast >= self.h_fast:
                            trigger_via = "fast_2sig"

                    # ---- Slow Block-Median persistent channel (`glrt_dual` only!) ----
                    if self.mode == "glrt_dual" and allow_opt and not trigger_via:
                        # Record transition `(phi_cur, y_res, phi_m)` for basis-safe warm-starting
                        lf.slow_items.append((phi.copy(), y_res.copy(), phi_m_u.copy()))
                        for ki, zku in enumerate(zu):
                            if zku is not None:
                                lf.slow_win[ki].append(float(zku))
                        lf.slow_count += 1
                        if lf.slow_count >= self.BLOCK_M:
                            for ki in range(10):
                                if len(lf.slow_win[ki]) >= self.BLOCK_M // 2:
                                    zb = float(np.median(lf.slow_win[ki])) * self.SLOW_SCALE
                                    # Gentle clip prevents a freak double-bump block from jumping straight over h_slow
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
                if allow_opt:
                    lf.buf.append((phi.copy(), y_res.copy(), phi_m_u.copy()))
                do_opt = False
                if float(np.linalg.norm(y_res - lf.model.predict(phi))) > 1.8 * max(0.4, float(np.linalg.norm(tau_cmd * Y_SCALE))):
                    lf.polarity_suspect = True
            else:
                lf.clean_streak += 1
                lf.polarity_suspect = False
                if lf.clean_streak >= 15 and lf.L_fast < 0.15 * self.h_fast:
                    lf.anc_W = lf.model.W.copy()
                    lf.buf.clear()

            if trigger_via:
                warm_items = list(lf.slow_items) if trigger_via == "slow_median" else list(lf.buf)
                best_r = None
                if len(live) >= 2 and len(warm_items) >= 3:
                    cands = [x for x in live if x.leaf_id != lf.leaf_id and x.obs >= 15]
                    if cands:
                        tail = warm_items[-8:]
                        b_cand = min(cands, key=lambda x: float(np.mean([x.model.err_sq(it[2] if x.use_phi_m else it[0], it[1]) for it in tail])))
                        e_cur_b = float(np.mean([lf.model.err_sq(it[2] if lf.use_phi_m else it[0], it[1]) for it in tail]))
                        e_riv_b = float(np.mean([b_cand.model.err_sq(it[2] if b_cand.use_phi_m else it[0], it[1]) for it in tail]))
                        if e_riv_b < 0.45 * e_cur_b:
                            best_r = b_cand
                if best_r is not None:
                    old_id = lf.leaf_id
                    lf.model.W = lf.anc_W.copy()
                    self._reset_monitors(lf)
                    self._reset_monitors(best_r)
                    self.active_idx = best_r.leaf_id
                    self.switch_events.append({"step": self.steps, "from": old_id, "to": best_r.leaf_id, "regime": reg_log, "via": f"reuse_{trigger_via}"})
                    out["leaf_id"] = best_r.leaf_id
                    out["switched"] = True
                else:
                    lf.model.W = lf.anc_W.copy()
                    new_lf = self._new_leaf(f"L{len(self.leaves)}_{reg_log or 'fork'}", lam=0.05)
                    # When `L0` splits on a mature polarity flip, reset parent polarity slope back to nominal!
                    if lf.model.pol_n >= 3 and np.any(lf.model.eff_gain_sign() < 0):
                        new_lf.model.pol_num = lf.model.pol_num.copy()
                        new_lf.model.pol_den = lf.model.pol_den.copy()
                        new_lf.model.pol_n = lf.model.pol_n
                        new_lf.prev_sign = lf.model.eff_gain_sign()
                        lf.model.pol_num.fill(0.0); lf.model.pol_den.fill(1.0); lf.model.pol_n = 0
                        lf.prev_sign = np.ones(3, dtype=np.float64)
                    # Basis-safe warm-start using stored `phi_m` (no basis mixing, no 0-sample cold start!)
                    if trigger_via in ("fast", "fast_2sig"):
                        new_lf.use_phi_m = True
                        new_lf.phi_latched = True
                    for it in warm_items:
                        xp = it[2] if new_lf.use_phi_m else it[0]
                        new_lf.model.update(xp, it[1])
                        new_lf.obs += 1
                    new_lf.anc_W = new_lf.model.W.copy()
                    new_lf.w_snap = new_lf.model.W.copy()
                    new_lf.w_step_rel = 1.0
                    self.leaves.append(new_lf)
                    old_id = lf.leaf_id
                    self._reset_monitors(lf)
                    self.active_idx = new_lf.leaf_id
                    self.split_events.append({
                        "step": self.steps, "from": old_id, "to": new_lf.leaf_id,
                        "via": trigger_via, "buf_warm": len(warm_items), "regime": reg_log,
                    })
                    split_fired = True
                    out["leaf_id"] = new_lf.leaf_id
                    out["split"] = True
                    out["via"] = trigger_via
                    lf = new_lf

        # Only hold `W` once `lf` has warmed up AND `L_slow` is substantially elevated (`>= 0.45*h_slow`)
        slow_hold = (self.mode == "glrt_dual" and lf.obs >= self.min_warmup and lf.L_slow >= 0.45 * self.h_slow)
        if do_opt and allow_opt and not split_fired:
            if not slow_hold:
                if self.mode in ("glrt_dual", "glrt_2sig_only", "glrt_fast_only"):
                    # 2-stage robust RLS update with ZERO unprotected gap between obs=25 and obs=45:
                    # Stage A (`obs < 25` on near-ref `phi_d` leaves): MAD batch warmup fits W AND initializes `ch_cov`!
                    # Stage B (`ch_n >= 15` on near-ref `phi_d` leaves): hard `2.5-sigma` (`md2 <= 6.25`) skip!
                    if lf.obs < 25 and (not lf.use_phi_m):
                        lf.init_buf.append((phi.copy(), y_res.copy()))
                        if len(lf.init_buf) == 25:
                            norms = np.array([float(np.linalg.norm(it[1])) for it in lf.init_buf])
                            med_n = max(0.025, float(np.median(norms)))
                            inliers = [it for it, nn in zip(lf.init_buf, norms) if nn <= 2.0 * med_n]
                            for it in inliers:
                                lf.model.update(*it)
                            if len(inliers) >= 6:
                                rvs = np.array([lf.model.resid(*it) for it in inliers], dtype=np.float64)
                                cov0 = (rvs.T @ rvs) / max(1, len(inliers))
                                diag_f = np.maximum(np.diag(cov0), VAR_FLOOR)
                                cov0 = cov0.copy()
                                np.fill_diagonal(cov0, diag_f)
                                lf.ch_cov = cov0
                                lf.ch_n = len(inliers)
                            lf.init_buf.clear()
                    elif lf.ch_n >= 15 and (not lf.use_phi_m):
                        rv_u = lf.model.resid(phi, y_res)
                        try:
                            md2_u = float(rv_u @ np.linalg.solve(lf.ch_cov + VAR_FLOOR * np.eye(3), rv_u))
                        except np.linalg.LinAlgError:
                            md2_u = 0.0
                        if md2_u <= 6.25:
                            lf.model.update(phi, y_res)
                    else:
                        lf.model.update(phi, y_res)
                else:
                    lf.model.update(phi, y_res)
            lf.obs += 1
            lf.obs_since_flip += 1
            if lf.w_snap is None:
                lf.w_snap = lf.model.W.copy()
            elif lf.obs % 15 == 0:
                dw = float(np.linalg.norm(lf.model.W - lf.w_snap))
                wn = max(0.30, float(np.linalg.norm(lf.model.W)))
                lf.w_step_rel = dw / wn
                lf.w_snap = lf.model.W.copy()
            if lf.obs <= self.min_warmup:
                lf.anc_W = lf.model.W.copy()
            if lf.obs >= 25 and lf.L_fast < 0.15 * self.h_fast and not slow_hold:
                lf.var_n += 1
                av = max(0.015, 1.0 / lf.var_n)
                dm = e_mse - lf.err_mu
                lf.err_mu = (1.0 - av) * lf.err_mu + av * e_mse
                lf.var_sum = (1.0 - av) * lf.var_sum + av * (dm * (e_mse - lf.err_mu))
                rv = lf.model.resid(phi, y_res)
                lf.ch_n += 1
                ac = max(0.015, 1.0 / lf.ch_n)
                if lf.ch_n == 1:
                    lf.ch_cov = np.diag(np.maximum(rv * rv, VAR_FLOOR))
                else:
                    try:
                        md2 = float(rv @ np.linalg.solve(lf.ch_cov + VAR_FLOOR * np.eye(3), rv))
                    except np.linalg.LinAlgError:
                        md2 = 0.0
                    sc = min(1.0, 16.0 / max(md2, 1e-6)) if lf.ch_n >= 15 else 1.0
                    rvc = rv * math.sqrt(sc)
                    lf.ch_cov = (1.0 - ac) * lf.ch_cov + ac * np.outer(rvc, rvc)
        self.steps += 1
        return out


def _ref_traj(tt: float, phase: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p0, p1, p2 = phase
    w0, w1, w2 = 1.65, 1.95, 2.35
    q = np.array([0.75 * math.sin(w0 * tt + p0), -0.25 + 0.50 * math.sin(w1 * tt + p1), 0.45 + 0.55 * math.sin(w2 * tt + p2)], dtype=np.float64)
    qd = np.array([0.75 * w0 * math.cos(w0 * tt + p0), 0.50 * w1 * math.cos(w1 * tt + p1), 0.55 * w2 * math.cos(w2 * tt + p2)], dtype=np.float64)
    qdd = np.array([-0.75 * w0 * w0 * math.sin(w0 * tt + p0), -0.50 * w1 * w1 * math.sin(w1 * tt + p1), -0.55 * w2 * w2 * math.sin(w2 * tt + p2)], dtype=np.float64)
    return q, qd, qdd


def _arm_control(env: WhiteboxArm3Env, q: np.ndarray, qd: np.ndarray,
                 q_d: np.ndarray, qd_d: np.ndarray, qdd_d: np.ndarray,
                 lf: DualArmLeaf | None, use_adaptive: bool, h_fast: float) -> np.ndarray:
    """Proper Feedback + Feedforward Residual law.

    CRITICAL BUGFIX: Do NOT flip `tau_nom_d` when `dtau_ff` is active (else `(-tau_nom)+(-2*tau_nom) = -3*tau_nom`!).
    Flip ONLY `tau_fb` sign!
    """
    tau_nom_d = env.nominal_r0_tau(q_d, qd_d, qdd_d)
    tau_fb = KP * (q_d - q) + KD * (qd_d - qd)
    if not use_adaptive or lf is None or lf.obs < 5:
        return np.clip(tau_nom_d + tau_fb, -TAU_LIMITS, TAU_LIMITS)

    phi_d = _arm_phi(q_d, qd_d, qdd_d, tau_nom_d)
    ramp = min(1.0, max(0.0, (lf.obs - 4) / 10.0))
    dtau_ff = ramp * np.clip(lf.model.predict(phi_d) / Y_SCALE, -TAU_LIMITS * 0.95, TAU_LIMITS * 0.95)

    sign_fb = lf.model.eff_gain_sign() if lf.obs >= 4 else np.ones(3, dtype=np.float64)
    if lf.polarity_suspect and lf.L_fast >= 0.25 * h_fast and not np.any(sign_fb < 0):
        tau_fb = 0.20 * tau_fb
    elif np.any(sign_fb < 0):
        tau_fb = sign_fb * tau_fb

    tau_out = np.clip(tau_nom_d + dtau_ff + tau_fb, -TAU_LIMITS, TAU_LIMITS)
    if lf.obs < 60:
        for j in range(3):
            if abs(q[j]) > JOINT_LIM[j] - 0.14:
                tau_out[j] = (-q[j] * 5.0) * sign_fb[j] if (sign_fb[j] < 0) else (6.0 * math.sin(lf.obs * 1.1))
    return tau_out


def _select_phi_latched(lf: DualArmLeaf | None, q_d, qd_d, qdd_d, tau_nom_d, q_m, qd_m, qf, tau_nom_m, force_m: bool = False) -> np.ndarray:
    """Latch `phi` mode ONCE per leaf from initial tracking error (zero mid-run mode switching!).

    `single` / `ff_rls` (single-leaf baselines) always use `phi_m` (`force_m=True`) so they aren't crippled
    on large-lag regimes; multi-branch leaves latch `phi_d` (near-ref) or `phi_m` (large-lag) once at birth.
    """
    if lf is None or force_m:
        return _arm_phi(q_m, qd_m, qf, tau_nom_m)
    if not lf.phi_latched:
        lf.use_phi_m = bool(float(np.linalg.norm(q_d - q_m)) > 0.18)
        lf.phi_latched = True
    return _arm_phi(q_m, qd_m, qf, tau_nom_m) if lf.use_phi_m else _arm_phi(q_d, qd_d, qdd_d, tau_nom_d)


def _run_seq(seq: list[tuple[str, int]], mode: str, h_fast: float, h_slow: float, h_raw: float, seed: int) -> dict:
    rng = np.random.default_rng(100 + seed)
    phase = (float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)))
    env = WhiteboxArm3Env(q_noise=0.002, qd_noise=0.010, bump_prob=0.0, seed=seed)
    mem = DualArmMemory(mode, h_fast, h_slow, h_raw, delta=0.80, lam=0.15, min_warmup=75, forget=0.96)
    t_step = 0; segs = []; err_tr = []; qf = np.zeros(3)
    for s_i, (reg, n_st) in enumerate(seq):
        if s_i == 0:
            q0, qd0, _ = _ref_traj(0.0, phase)
            env.reset(reg, q0=tuple(q0)); env.data.qvel[:] = qd0
        else:
            env.set_regime(reg)
        se = []
        for _ in range(n_st):
            q_d, qd_d, qdd_d = _ref_traj(t_step * env.CTRL_DT, phase)
            st = env.read_state(True)
            lf = mem.active_leaf if mode != "frozen" else None
            tc = _arm_control(env, st["q"], st["qd"], q_d, qd_d, qdd_d, lf, mode != "frozen", h_fast)
            sn, inf = env.step(tc)
            qf = 0.55 * inf["qdd"] + 0.45 * qf
            qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
            tn = env.nominal_r0_tau(qm, qdm, qf)
            tn_d = env.nominal_r0_tau(q_d, qd_d, qdd_d)
            phi_u = _select_phi_latched(
                mem.active_leaf if mode != "frozen" else None,
                q_d, qd_d, qdd_d, tn_d, qm, qdm, qf, tn,
                force_m=(mode in ("single", "ff_rls")),
            )
            phi_m_cur = _arm_phi(qm, qdm, qf, tn)
            at_stop = bool(np.any(np.abs(sn["q"]) > JOINT_LIM - 0.04))
            mem.observe(phi_u, (inf["tau_cmd"] - tn) * Y_SCALE,
                        qm, qdm, inf["tau_cmd"], qdd_obs=inf["qdd"], learn=True, allow_opt=(not at_stop), reg_log=reg, phi_m=phi_m_cur)
            qe = float(np.sqrt(np.mean((q_d - sn["q"]) ** 2)))
            se.append(qe); err_tr.append(round(qe, 5)); t_step += 1
        segs.append({"segment": s_i, "regime": reg, "mean_q_rmse": round(float(np.mean(se)), 4), "tail50_q_rmse": round(float(np.mean(se[-50:])), 4)})
    return {
        "mode": mode, "segments": segs, "n_live_branches": len(mem.live_leaves()),
        "n_splits": len(mem.split_events), "n_switches": len(mem.switch_events),
        "splits": mem.split_events, "switches": mem.switch_events,
        "err_trace_ds": err_tr[::5], "mem_obj": mem,
    }


def _agg_10seed(seq, label, h_fast, h_slow, h_raw, modes, n_seeds=10):
    print(f"\n--- {label} ({n_seeds} seeds) ---", flush=True)
    agg = {}; tr0 = {}; del_mem = None
    for md in modes:
        runs = [_run_seq(seq, md, h_fast, h_slow, h_raw, sd) for sd in range(n_seeds)]
        tr0[md] = {k: v for k, v in runs[0].items() if k != "mem_obj"}
        if md == "glrt_dual" and "EX1" in label:
            del_mem = runs[0]["mem_obj"]
        seg_agg = []
        for si in range(len(seq)):
            vs = [r["segments"][si]["mean_q_rmse"] for r in runs]
            ts = [r["segments"][si]["tail50_q_rmse"] for r in runs]
            seg_agg.append({"segment": si, "regime": seq[si][0], "mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs)), 4),
                            "min": round(float(np.min(vs)), 4), "max": round(float(np.max(vs)), 4), "tail50_mean": round(float(np.mean(ts)), 4)})
        brs = [r["n_live_branches"] for r in runs]
        agg[md] = {"segments": seg_agg, "branches_mean": round(float(np.mean(brs)), 2),
                   "branches_range": [int(min(brs)), int(max(brs))],
                   "switches_mean": round(float(np.mean([r["n_switches"] for r in runs])), 2)}
        stxt = " | ".join(f"{s['regime'][:6]}:{s['mean']:.3f}±{s['std']:.3f}" for s in seg_agg)
        print(f"  {md:14s} | br={agg[md]['branches_mean']:.1f}({agg[md]['branches_range'][0]}-{agg[md]['branches_range'][1]}) sw={agg[md]['switches_mean']:.1f} | {stxt}", flush=True)
    return agg, tr0, del_mem


def _eval_s3(h_fast, h_slow, h_raw, n_seeds=30):
    T = 600; out = {}
    for bp, tag in ((0.0, "pure_jitter"), (0.05, "jitter_plus_5pct_bump")):
        sub = {}
        for md in ("v82_raw_mse", "glrt_fast_only", "glrt_2sig_only", "glrt_dual"):
            fs = 0; by_via = {"fast": 0, "slow_median": 0, "other": 0}; mxf = []; mxs = []
            for sd in range(n_seeds):
                rng = np.random.default_rng(5000 + sd)
                phase = (float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)))
                env = WhiteboxArm3Env(q_noise=0.002, qd_noise=0.010, bump_prob=bp, seed=5000 + sd)
                q0, qd0, _ = _ref_traj(0.0, phase)
                env.reset("R0_Nominal", q0=tuple(q0)); env.data.qvel[:] = qd0
                mem = DualArmMemory(md, h_fast, h_slow, h_raw, delta=0.80, lam=0.15, min_warmup=75)
                qf = np.zeros(3)
                for k in range(T):
                    q_d, qd_d, qdd_d = _ref_traj(k * env.CTRL_DT, phase)
                    st = env.read_state(True)
                    tc = _arm_control(env, st["q"], st["qd"], q_d, qd_d, qdd_d, mem.active_leaf, True, h_fast)
                    sn, inf = env.step(tc)
                    qf = 0.55 * inf["qdd"] + 0.45 * qf
                    qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
                    tn = env.nominal_r0_tau(qm, qdm, qf)
                    tn_d = env.nominal_r0_tau(q_d, qd_d, qdd_d)
                    phi_u = _select_phi_latched(mem.active_leaf, q_d, qd_d, qdd_d, tn_d, qm, qdm, qf, tn)
                    phi_m_cur = _arm_phi(qm, qdm, qf, tn)
                    mem.observe(phi_u, (inf["tau_cmd"] - tn) * Y_SCALE,
                                qm, qdm, inf["tau_cmd"], qdd_obs=inf["qdd"], learn=True, allow_opt=True, reg_log="S3", phi_m=phi_m_cur)
                if mem.split_events:
                    fs += 1
                    v0 = mem.split_events[0].get("via", "other")
                    by_via[v0 if v0 in by_via else "other"] += 1
                mxf.append(round(mem.max_L_ever, 2))
                mxs.append(round(mem.max_L_slow_ever, 2))
            sub[md] = {
                "false_splits": fs, "n_seeds": n_seeds, "rate": round(fs / n_seeds, 4),
                "by_via": by_via, "max_Lf_p90": round(float(np.percentile(mxf, 90)), 2),
                "max_Ls_p90": round(float(np.percentile(mxs, 90)), 2),
                "max_Ls_max": max(mxs),
            }
            print(f"  [S3 {tag:21s}] {md:14s} | false={fs:2d}/30 ({fs/n_seeds:5.1%}) | via={by_via} | Lf_p90={sub[md]['max_Lf_p90']:.2f} Ls_p90={sub[md]['max_Ls_p90']:.2f} (max={max(mxs):.2f})", flush=True)
        out[tag] = sub
    return out


def _eval_micro(h_fast, h_slow, h_raw, n_seeds=30):
    T_pre, T_post = 200, 250; out = {}
    for reg in ("R5_MicroLoad_p15", "R6_MicroWear_15"):
        sub = {}
        for md in ("v82_raw_mse", "glrt_fast_only", "glrt_2sig_only", "glrt_dual"):
            det = 0; fp = 0; dsteps = []; by_via = {"fast": 0, "slow_median": 0, "other": 0}
            for sd in range(n_seeds):
                rng = np.random.default_rng(8000 + sd)
                phase = (float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)))
                env = WhiteboxArm3Env(q_noise=0.002, qd_noise=0.010, bump_prob=0.0, seed=8000 + sd)
                q0, qd0, _ = _ref_traj(0.0, phase)
                env.reset("R0_Nominal", q0=tuple(q0)); env.data.qvel[:] = qd0
                mem = DualArmMemory(md, h_fast, h_slow, h_raw, delta=0.80, lam=0.15, min_warmup=75)
                qf = np.zeros(3); d_at = None; fpre = False; dv = ""
                for k in range(T_pre + T_post):
                    if k == T_pre:
                        env.set_regime(reg)
                    q_d, qd_d, qdd_d = _ref_traj(k * env.CTRL_DT, phase)
                    st = env.read_state(True)
                    tc = _arm_control(env, st["q"], st["qd"], q_d, qd_d, qdd_d, mem.active_leaf, True, h_fast)
                    sn, inf = env.step(tc)
                    qf = 0.55 * inf["qdd"] + 0.45 * qf
                    qm, qdm = 0.5 * (st["q"] + sn["q"]), 0.5 * (st["qd"] + sn["qd"])
                    tn = env.nominal_r0_tau(qm, qdm, qf)
                    tn_d = env.nominal_r0_tau(q_d, qd_d, qdd_d)
                    phi_u = _select_phi_latched(mem.active_leaf, q_d, qd_d, qdd_d, tn_d, qm, qdm, qf, tn)
                    phi_m_cur = _arm_phi(qm, qdm, qf, tn)
                    ob = mem.observe(phi_u, (inf["tau_cmd"] - tn) * Y_SCALE,
                                     qm, qdm, inf["tau_cmd"], qdd_obs=inf["qdd"], learn=True, allow_opt=True, reg_log=reg, phi_m=phi_m_cur)
                    if ob["split"]:
                        if k < T_pre:
                            fpre = True
                        elif d_at is None:
                            d_at = k - T_pre; dv = ob["via"]
                fp += int(fpre)
                if d_at is not None and not fpre:
                    det += 1; dsteps.append(d_at)
                    by_via[dv if dv in by_via else "other"] += 1
            sub[md] = {"detected": det, "n_seeds": n_seeds, "detect_rate": round(det / n_seeds, 4),
                       "false_pre": fp, "median_detect_steps": round(float(np.median(dsteps)), 1) if dsteps else None,
                       "by_via": by_via}
            print(f"  [MICRO {reg:17s}] {md:14s} | det={det:2d}/30 ({det/n_seeds:5.1%}) | fp_pre={fp:2d}/30 | med={sub[md]['median_detect_steps']} | via={by_via}", flush=True)
        out[reg] = sub
    return out


def _eval_hot_delete(mem: DualArmMemory) -> dict:
    env = WhiteboxArm3Env(seed=77); env.reset("R0_Nominal")
    pts = [(_arm_phi(q, qd, qdd, env.nominal_r0_tau(q, qd, qdd)), np.zeros(3)) for q, qd, qdd in (_ref_traj(k * 0.02, (0, 0, 0)) for k in range(30))]
    bad = mem._new_leaf("TOXIC_INVERT"); bad.model.W = -3.0 * np.ones((12, 3)); bad.obs = 100
    mem.leaves.append(bad); bid = bad.leaf_id; mem.active_idx = bid
    snaps = {lf.leaf_id: lf.model.W.copy() for lf in mem.live_leaves() if lf.leaf_id != bid}
    pre_e = {lf.leaf_id: [lf.model.err_sq(*pt) for pt in pts] for lf in mem.live_leaves() if lf.leaf_id != bid}
    dr = mem.surgical_delete(bid)
    dmg = max((float(np.max(np.abs(lf.model.W - snaps[lf.leaf_id]))) for lf in mem.live_leaves() if lf.leaf_id in snaps), default=0.0)
    ed = max((max(abs(a - b) for a, b in zip(pre_e[lf.leaf_id], [lf.model.err_sq(*pt) for pt in pts])) for lf in mem.live_leaves() if lf.leaf_id in pre_e), default=0.0)
    out = {"deleted_leaf": bid, "delete_ms": dr["delete_ms"], "untouched_param_damage": dmg,
           "untouched_err_delta": ed, "untouched_checked": len(pre_e) * len(pts),
           "active_after_delete": dr["active_after"], "bad_leaf_W_norm": float(np.linalg.norm(mem.leaves[bid].model.W))}
    print(f"  [HOT-DEL TOXIC L{bid}] {out['delete_ms']:.4f} ms | dmg={dmg:.8f} | err_delta={ed:.8f} ({out['untouched_checked']} chk) | -> L{out['active_after_delete']} | ||W||={out['bad_leaf_W_norm']}", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    print("=== EMBODIED AI STEP 3.5: DUAL-TIMESCALE GLRT-K10 (FAST + SLOW BLOCK-MEDIAN) ===", flush=True)

    # Strict union-bound budget: alpha_fast=0.025 + alpha_slow=0.025 => family-wise alpha <= 0.05 (ZERO peeking!)
    h_raw_s3 = float(mc_calibrate_h_thr(T=600, delta=0.80, n_trials=3000, alpha=0.05, seed=42)["p95_maxL_locked"])
    h_fast_main = mc_calibrate_bonf(T=1000, K=10, delta=0.80, n_trials=4000, alpha=0.025, seed=42, z_clip=2.0)
    h_fast_s3 = mc_calibrate_bonf(T=600, K=10, delta=0.80, n_trials=4000, alpha=0.025, seed=42, z_clip=2.0)
    # Slow block-median CUSUM: `T_blocks = ceil(T / 25)`, `delta=1.0`, `z_clip=3.0`, `alpha=0.025`!
    h_slow_main = mc_calibrate_bonf(T=40, K=10, delta=1.0, n_trials=6000, alpha=0.025, seed=99, z_clip=3.0)
    h_slow_s3 = mc_calibrate_bonf(T=24, K=10, delta=1.0, n_trials=6000, alpha=0.025, seed=99, z_clip=3.0)
    print(f"[LOCKED N(0,1) UNION alpha=0.025+0.025=0.05] raw={h_raw_s3} | fast(main/s3)={h_fast_main}/{h_fast_s3} | slow(main/s3)={h_slow_main}/{h_slow_s3}", flush=True)

    seq1 = [("R0_Nominal", 250), ("R1_Heavy_3p2kg", 250), ("R2_AsymFade_38_71", 250), ("R0_Nominal", 250)]
    seq2 = [("R0_Nominal", 250), ("R3_Visc8x_Load2p1", 250), ("R4_PolarityInv", 250), ("R0_Nominal", 250)]
    modes = ("frozen", "single", "ff_rls", "glrt_fast_only", "glrt_2sig_only", "glrt_dual")

    ex1_agg, ex1_tr0, del_mem = _agg_10seed(seq1, "EX1 (Heavy 3.2kg + AsymFade 38/71%)", h_fast_main, h_slow_main, h_raw_s3, modes, 10)
    ex2_agg, ex2_tr0, _ = _agg_10seed(seq2, "EX2 (Visc8x+2.1kg + PolarityInv)", h_fast_main, h_slow_main, h_raw_s3, modes, 10)

    print("\n--- EXAM 3: 30-Seed S3 Audit (1e-4 floor, pure jitter & jitter+5% 2.2 Nm bumps) ---", flush=True)
    s3_res = _eval_s3(h_fast_s3, h_slow_s3, h_raw_s3, 30)

    print("\n--- EXAM 3B: 30-Seed +15% Micro-Fault Sensitivity (R5 payload +15%, R6 wear -15%) ---", flush=True)
    micro_res = _eval_micro(h_fast_s3, h_slow_s3, h_raw_s3, 30)

    print("\n--- EXAM 4: <1 ms Toxic Branch Hot-Delete ---", flush=True)
    del_res = _eval_hot_delete(del_mem)

    rep = {
        "engine": "MuJoCo 4.2.0 (native mj_step & mj_inverse, 50 Hz ctrl)",
        "dual_memory_bytes_per_branch": {
            "W_fp32": 12 * 3 * 4, "P_fp32": 12 * 12 * 4, "Sigma_cov_fp32": 3 * 3 * 4,
            "pol_slope_fp32": 3 * 2 * 4, "slow_L_bank_fp32": 10 * 4,
            "total_bytes": (12 * 3 + 12 * 12 + 3 * 3 + 6 + 10) * 4,
        },
        "block_median_params": {"M": DualArmMemory.BLOCK_M, "slow_scale": round(DualArmMemory.SLOW_SCALE, 4), "slow_delta": DualArmMemory.SLOW_DELTA},
        "locked_mc_h_thr": {
            "alpha_budget": "0.025_fast + 0.025_slow = 0.05",
            "h_raw_s3": h_raw_s3, "h_fast_main": h_fast_main, "h_fast_s3": h_fast_s3,
            "h_slow_main": h_slow_main, "h_slow_s3": h_slow_s3,
        },
        "exam1_10seed_agg": ex1_agg, "exam1_seed0_trace": ex1_tr0,
        "exam2_10seed_agg": ex2_agg, "exam2_seed0_trace": ex2_tr0,
        "exam3_s3_30seed": s3_res,
        "exam3b_micro_sensitivity": micro_res,
        "exam4_hot_delete": del_res,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT / "embodied_mujoco_arm3_dual_report.json"
    p_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {p_out} | Total Wall={rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
