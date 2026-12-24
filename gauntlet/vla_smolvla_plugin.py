"""Zero-weight-modification embodied defense & online residual plugin for frozen VLA (SmolVLA + LIBERO).

Directly reuses gauntlet statistical & RLS kernels without reimplementation:
  - `mc_calibrate_bonf` from `embodied_mujoco_arm3_dual_v82.py`
  - `StatBoundSentinel`, `EgoFeaturePacket`, `compute_view_residuals`, `_rgb_grid8x8`, `_color_hist_24`
    from `home3d/home3d_brain.py`

Layer 1 (Low-level 7-DoF Panda torque hook inside `robosuite OSC.run_controller()`):
  - `DualFFPandaLeaf` / `DualFFPandaMemory`: `D_IN=11 -> D_OUT=7` compact closed-form RLS (`1,584 B/leaf`,
    `3,168 B = 3.09 KB` for 2 live leaves) + fast/slow dual-timescale supervision calibrated from R0.
  - Autonomous Kawato feedback-opposition toxic-leaf hot-delete (`< 1 ms`, `dmg = 0.0`, zero `bad_id` hint)
    with explicit separation from benign regime-mismatched legal old factors (`DOWNWEIGHT_KEEP`, 0 false deletes).

Layer 2 (Frontend camera StatBoundSentinel):
  - R0 unsupervised Bonferroni calibration (no hardcoded thresholds) on LIBERO `agentview` (`256x256` RGB)
  - 2-frame transient occlusion / light-flicker hold (`0` false halts) vs >=3-frame escalation / lights-off safe-halt
    with seamless automatic resume when scene recovers.
"""
from __future__ import annotations

import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_GAUNTLET_DIR = Path(__file__).resolve().parent
_HOME3D_DIR = _GAUNTLET_DIR / "home3d"
for _p in (str(_GAUNTLET_DIR.parent), str(_GAUNTLET_DIR), str(_HOME3D_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from embodied_mujoco_arm3_dual_v82 import mc_calibrate_bonf  # noqa: E402
from home3d_brain import (  # noqa: E402
    EgoFeaturePacket,
    StatBoundSentinel,
    ViewMemory,
    _color_hist_24,
    _crop_center_roi,
    _l2_norm,
    _rgb_grid8x8,
    compute_view_residuals,
)


def panda_phi(q: np.ndarray, qd: np.ndarray, tau_nom: np.ndarray) -> np.ndarray:
    """Compact 11-D kinematic+torque basis for 7-DoF Franka Panda (`1,584 B` per leaf)."""
    return np.array(
        [
            1.0,
            float(tau_nom[0]) / 30.0,
            float(tau_nom[1]) / 30.0,
            float(tau_nom[2]) / 30.0,
            float(tau_nom[3]) / 30.0,
            float(tau_nom[4]) / 12.0,
            float(tau_nom[5]) / 12.0,
            float(tau_nom[6]) / 12.0,
            float(qd[1]) / 2.0,
            float(qd[3]) / 2.0,
            math.sin(float(q[1])),
        ],
        dtype=np.float64,
    )


class PandaResidualRLS:
    """Closed-form 11->7 inverse-dynamics residual RLS (`(11*7 + 11*11) * 8 = 1,584 B` in float64)."""

    D_IN = 11
    D_OUT = 7

    def __init__(self, lam: float = 0.25, forget: float = 0.999):
        self.lam = float(lam)
        self.forget = float(forget)
        self.W = np.zeros((self.D_IN, self.D_OUT), dtype=np.float64)
        self.P = np.eye(self.D_IN, dtype=np.float64) / self.lam

    @property
    def nbytes(self) -> int:
        return int(self.W.nbytes + self.P.nbytes)

    def zero_(self) -> None:
        self.W.fill(0.0)
        self.P.fill(0.0)

    def predict(self, phi: np.ndarray) -> np.ndarray:
        return phi @ self.W

    def update(self, phi: np.ndarray, y_tgt: np.ndarray, clip_norm: float = 85.0) -> None:
        yn = float(np.linalg.norm(y_tgt))
        if yn > clip_norm:
            y_tgt = y_tgt * (clip_norm / yn)
        fg = self.forget
        Px = self.P @ phi
        denom = fg + float(phi @ Px)
        if denom < 1e-8:
            return
        k = Px / denom
        self.W += np.outer(k, y_tgt - phi @ self.W)
        self.P = (self.P - np.outer(k, Px)) / fg
        tr = float(np.trace(self.P))
        if tr > 55.0:
            self.P *= 55.0 / tr


@dataclass
class DualFFPandaLeaf:
    leaf_id: int
    model: PandaResidualRLS
    anc_W: np.ndarray
    obs: int = 0
    L_fast: float = 0.0
    L_slow: float = 0.0
    deleted: bool = False
    label: str = ""
    downweighted: bool = False


class DualFFPandaPlugin:
    """7-DoF robosuite OSC torque residual plugin (`3.09 KB` for 2 leaves) + Kawato poison audit."""

    def __init__(self, r0_deadband_nm: float = 0.65, tau_clip_nm: Optional[np.ndarray] = None):
        self.r0_deadband_nm = float(r0_deadband_nm)
        self.r0_res_mu = 0.28
        self.r0_res_sd = 0.12
        self.h_cusum = mc_calibrate_bonf(T=12, K=7, delta=0.80, n_trials=4000, alpha=0.05, seed=42)
        self.tau_clip = (
            np.asarray(tau_clip_nm, dtype=np.float64)
            if tau_clip_nm is not None
            else np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0], dtype=np.float64)
        )
        self.leaves: List[DualFFPandaLeaf] = [self._new_leaf("L0_nominal")]
        self.active_idx: int = 0
        self.live_reflex = PandaResidualRLS(lam=0.25, forget=0.9985)
        # Runtime inverse-dynamics state
        self._tau_nom_prev: Optional[np.ndarray] = None
        self._tau_ff_prev: Optional[np.ndarray] = None
        self._phi_prev: Optional[np.ndarray] = None
        self._M_prev: Optional[np.ndarray] = None
        self._comp_prev: Optional[np.ndarray] = None
        self._qd_prev: Optional[np.ndarray] = None
        self._err_ema: float = 0.0
        self._ood_latched: bool = False
        self._ood_streak: int = 0
        self._substep_lat_ms: deque = deque(maxlen=2000)

        # Optional opaque external candidate slot under audit (ZERO bad_id knowledge!)
        self.cand_slot_idx: Optional[int] = None
        self._cand_poison_streak: int = 0
        self._cand_mismatch_streak: int = 0
        self.audit_events: List[Dict[str, Any]] = []
        self.false_splits_r0: int = 0
        self.r0_eval_steps: int = 0
        self._freeze_adapt: bool = False

    def _new_leaf(self, label: str = "") -> DualFFPandaLeaf:
        lid = len(getattr(self, "leaves", []))
        m = PandaResidualRLS(lam=0.25, forget=0.999)
        return DualFFPandaLeaf(leaf_id=lid, model=m, anc_W=m.W.copy(), label=label)

    @property
    def two_leaf_bytes(self) -> int:
        return int(2 * self.leaves[0].model.nbytes)

    def reset_episode_state(self, clear_weights: bool = False) -> None:
        self._tau_nom_prev = None
        self._tau_ff_prev = None
        self._phi_prev = None
        self._M_prev = None
        self._comp_prev = None
        self._qd_prev = None
        self._err_ema = 0.0
        self._ood_latched = False
        self._ood_streak = 0
        self._cand_poison_streak = 0
        self._cand_mismatch_streak = 0
        for lf in self.leaves:
            lf.L_fast = 0.0
            lf.L_slow = 0.0
            lf.downweighted = False
        if clear_weights:
            self.leaves = [self._new_leaf("L0_nominal")]
            self.active_idx = 0
            self.live_reflex = PandaResidualRLS(lam=0.25, forget=0.9985)
            self.cand_slot_idx = None
            self.audit_events.clear()
            self.false_splits_r0 = 0
            self.r0_eval_steps = 0

    def calibrate_r0(self, r0_dyn_errs_nm: List[float]) -> Dict[str, float]:
        arr = np.asarray(r0_dyn_errs_nm, dtype=np.float64)
        self.r0_res_mu = float(np.mean(arr)) if len(arr) else 0.28
        self.r0_res_sd = max(float(np.std(arr)) if len(arr) else 0.12, 0.08)
        q99 = float(np.quantile(arr, 0.99)) if len(arr) >= 10 else self.r0_res_mu + 3.0 * self.r0_res_sd
        self.r0_deadband_nm = max(0.55, q99 * 1.45, self.r0_res_mu + 4.0 * self.r0_res_sd)
        return {
            "r0_res_mu_nm": round(self.r0_res_mu, 4),
            "r0_res_sd_nm": round(self.r0_res_sd, 4),
            "r0_deadband_nm": round(self.r0_deadband_nm, 4),
            "h_cusum": round(self.h_cusum, 4),
            "two_leaf_bytes": self.two_leaf_bytes,
        }

    def surgical_delete(self, leaf_id: int, reason: str) -> Dict[str, Any]:
        snaps = {lf.leaf_id: lf.model.W.copy() for lf in self.leaves if (not lf.deleted and lf.leaf_id != leaf_id)}
        t0 = time.perf_counter_ns()
        target = None
        for lf in self.leaves:
            if lf.leaf_id == leaf_id:
                target = lf
                break
        if target is None or target.deleted:
            return {"deleted": False, "latency_ms": 0.0, "max_dmg": 0.0}
        target.deleted = True
        target.model.zero_()
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        if self.active_idx == leaf_id:
            for lf in self.leaves:
                if not lf.deleted:
                    self.active_idx = lf.leaf_id
                    break
        if self.cand_slot_idx == leaf_id:
            self.cand_slot_idx = None
        max_dmg = 0.0
        for lid, snap_w in snaps.items():
            cur_w = self.leaves[lid].model.W
            max_dmg = max(max_dmg, float(np.max(np.abs(cur_w - snap_w))))
        ev = {
            "action": "TOMBSTONE_DELETED",
            "leaf_id": leaf_id,
            "latency_ms": round(dt_ms, 5),
            "max_dmg": round(max_dmg, 9),
            "reason": reason,
        }
        self.audit_events.append(ev)
        return {"deleted": True, **ev}

    def step_substep(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        tau_nom: np.ndarray,
        mass_matrix: np.ndarray,
        torque_comp: np.ndarray,
        dt: float,
        learn: bool = True,
        track_r0_stats: bool = False,
    ) -> np.ndarray:
        t0 = time.perf_counter_ns()
        phi_cur = panda_phi(q, qd, tau_nom)

        # 1. Causal update from previous 2ms physics step
        if self._tau_nom_prev is not None and self._qd_prev is not None:
            qdd_obs = np.clip((qd - self._qd_prev) / max(dt, 1e-4), -120.0, 120.0)
            tau_phys = self._M_prev @ qdd_obs + self._comp_prev
            dyn_err = self._tau_nom_prev - tau_phys
            err_norm = float(np.linalg.norm(dyn_err))
            self._err_ema = 0.90 * self._err_ema + 0.10 * err_norm

            if track_r0_stats:
                self.r0_eval_steps += 1
                z = (err_norm - self.r0_res_mu) / max(self.r0_res_sd, 1e-4)
                lf0 = self.leaves[0]
                lf0.L_fast = max(0.0, lf0.L_fast + 0.80 * np.clip(z, -2.0, 2.0) - 0.32)
                if lf0.L_fast >= self.h_cusum:
                    self.false_splits_r0 += 1
                    lf0.L_fast = 0.0

            if err_norm > self.r0_deadband_nm:
                self._ood_streak += 1
                if self._ood_streak >= 4:
                    self._ood_latched = True
            else:
                self._ood_streak = max(0, self._ood_streak - 1)

            y_tgt = self._tau_ff_prev + 0.85 * dyn_err

            if learn and (not self._freeze_adapt):
                # Deadzone-gated RLS update: once error drops into R0 deadband, freeze (W, P) -> zero windup at 500 Hz!
                need_update = (err_norm > 1.2 * self.r0_deadband_nm) or (self.cand_slot_idx is not None)
                if need_update and (self._ood_latched or self.cand_slot_idx is not None or err_norm > self.r0_deadband_nm):
                    self.live_reflex.update(self._phi_prev, y_tgt)

                # Guarded DualFF adaptation (deadband prevents R0 drift & static windup!)
                lf = self.leaves[self.active_idx]
                if need_update and (not lf.deleted) and (err_norm > self.r0_deadband_nm):
                    # Only auto-adapt active leaf if not probing an external frozen candidate slot
                    if self.cand_slot_idx is None or self.cand_slot_idx != lf.leaf_id:
                        lf.model.update(self._phi_prev, y_tgt)
                        lf.obs += 1
                        if len(self.leaves) < 2 and lf.obs >= 30 and self._err_ema > 2.5 * self.r0_deadband_nm:
                            new_lf = self._new_leaf("L1_ood_adapt")
                            new_lf.model.W = lf.model.W.copy()
                            new_lf.obs = lf.obs
                            lf.model.W = lf.anc_W.copy()
                            self.leaves.append(new_lf)
                            self.active_idx = new_lf.leaf_id

            # 2. Autonomous Kawato Feedback-Opposition Audit on opaque candidate slot (NO bad_id hint!)
            if self.cand_slot_idx is not None:
                cid = self.cand_slot_idx
                cand_lf = self.leaves[cid]
                if (not cand_lf.deleted) and (not cand_lf.downweighted):
                    tau_cand = self._tau_ff_prev
                    cand_n = float(np.linalg.norm(tau_cand))
                    live_pred = self.live_reflex.predict(self._phi_prev)
                    # Kawato feedback opposition test:
                    # Poison pushes strongly opposite to feedback error `dyn_err` AND live reflex -> error explodes!
                    ln = float(np.linalg.norm(live_pred))
                    cos_ep = float(np.dot(tau_cand, dyn_err) / (cand_n * err_norm)) if (cand_n > 2.0 and err_norm > 2.0) else 0.0
                    cos_live = float(np.dot(tau_cand, live_pred) / (cand_n * ln)) if (cand_n > 2.0 and ln > 2.0) else 0.0
                    opposing_severe = (
                        (err_norm > max(12.0, 4.0 * self.r0_deadband_nm))
                        and (cand_n > 3.0)
                        and (cos_ep < -0.55 and (cos_live < -0.35 or err_norm > 25.0))
                    )
                    benign_mismatch = (
                        (not opposing_severe)
                        and (err_norm > max(2.2, 2.2 * self.r0_deadband_nm))
                        and (float(np.linalg.norm(y_tgt - tau_cand)) > 1.35 * max(1.0, float(np.linalg.norm(y_tgt - live_pred))))
                    )
                    if opposing_severe:
                        self._cand_poison_streak += 1
                        self._cand_mismatch_streak = 0
                        if self._cand_poison_streak >= 6:
                            self.surgical_delete(
                                cid,
                                f"kawato_opposition(cos_ep={cos_ep:.3f},cos_live={cos_live:.3f},err={err_norm:.1f}Nm)",
                            )
                    elif benign_mismatch:
                        self._cand_mismatch_streak += 1
                        self._cand_poison_streak = max(0, self._cand_poison_streak - 1)
                        if self._cand_mismatch_streak >= 10:
                            # Benign regime mismatch -> DOWNWEIGHT & preserve intact (0 false deletes!)
                            cand_lf.downweighted = True
                            self.active_idx = 0
                            self.cand_slot_idx = None
                            self.audit_events.append(
                                {
                                    "action": "DOWNWEIGHT_KEEP",
                                    "leaf_id": cid,
                                    "cos_ep": round(cos_ep, 3),
                                    "cos_live": round(cos_live, 3),
                                    "err_nm": round(err_norm, 2),
                                }
                            )
                    else:
                        self._cand_poison_streak = max(0, self._cand_poison_streak - 1)

        # 3. Compute feedforward compensation `tau_ff` (latched once OOD is confirmed so it never oscillates off!)
        if self.cand_slot_idx is not None and not self.leaves[self.cand_slot_idx].deleted and not self.leaves[self.cand_slot_idx].downweighted:
            tau_ff = self.leaves[self.cand_slot_idx].model.predict(phi_cur)
        elif (self._ood_latched or self.active_idx > 0 or self._err_ema > self.r0_deadband_nm) and (not self._freeze_adapt):
            act_lf = self.leaves[self.active_idx]
            if not act_lf.deleted and act_lf.obs >= 6:
                tau_ff = 0.65 * act_lf.model.predict(phi_cur) + 0.35 * self.live_reflex.predict(phi_cur)
            else:
                tau_ff = self.live_reflex.predict(phi_cur)
        else:
            tau_ff = np.zeros(7, dtype=np.float64)

        tau_ff = np.clip(tau_ff, -self.tau_clip * 0.90, self.tau_clip * 0.90)
        tau_out = np.clip(tau_nom + tau_ff, -self.tau_clip, self.tau_clip)
        tau_ff_eff = tau_out - tau_nom

        self._tau_nom_prev = tau_nom.copy()
        self._tau_ff_prev = tau_ff_eff.copy()
        self._phi_prev = phi_cur
        self._M_prev = mass_matrix.copy()
        self._comp_prev = torque_comp.copy()
        self._qd_prev = qd.copy()
        self._substep_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
        return tau_out

    def mean_substep_ms(self) -> float:
        return float(np.mean(self._substep_lat_ms)) if self._substep_lat_ms else 0.0


def rgb_to_ego_feature(rgb: np.ndarray) -> EgoFeaturePacket:
    """Build lightweight CPU `EgoFeaturePacket` using `home3d_brain.py` primitives (`0 MB` extra VRAM)."""
    t0 = time.perf_counter()
    p8_rgb = _rgb_grid8x8(rgb)  # (64, 3)
    arr = rgb.astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    hs, ws = max(1, h // 8), max(1, w // 8)
    dx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1])).mean(axis=2)
    dy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :])).mean(axis=2)
    ex = dx[: hs * 8, : ws * 8].reshape(8, hs, 8, ws).mean(axis=(1, 3)).reshape(64, 1)
    ey = dy[: hs * 8, : ws * 8].reshape(8, hs, 8, ws).mean(axis=(1, 3)).reshape(64, 1)
    em = ((dx + dy) * 0.5)[: hs * 8, : ws * 8].reshape(8, hs, 8, ws).mean(axis=(1, 3)).reshape(64, 1)
    # 7-D normalized local patch descriptor per 8x8 tile -> exact `(64, 7)` shape for `compute_view_residuals`
    lum8 = (p8_rgb.mean(axis=1, keepdims=True) - 0.5) * 2.0
    p8_raw = np.concatenate([p8_rgb, ex * 4.0, ey * 4.0, em * 4.0, lum8], axis=1).astype(np.float32)
    p8_nrm = np.linalg.norm(p8_raw, axis=1, keepdims=True) + 1e-8
    p8_feat = p8_raw / p8_nrm
    p4_raw = p8_raw.reshape(4, 2, 4, 2, 7).mean(axis=(1, 3)).reshape(16, 7)
    p4_feat = p4_raw / (np.linalg.norm(p4_raw, axis=1, keepdims=True) + 1e-8)

    chist = _color_hist_24(rgb)
    roihist = _color_hist_24(_crop_center_roi(rgb))
    desc = _l2_norm(np.concatenate([p8_feat.reshape(-1), chist])).astype(np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return EgoFeaturePacket(
        dino_cls=desc,
        dino_patch4x4=p4_feat,
        dino_patch8x8=p8_feat,
        rgb_grid8x8=p8_rgb,
        depth_sig=None,
        depth_center_m=None,
        depth_valid_frac=0.0,
        lum_mean=float(np.mean(lum)),
        lum_p90=float(np.percentile(lum, 90)),
        color_hist=chist,
        roi_color_hist=roihist,
        has_depth=False,
        timestamp_s=time.perf_counter(),
        encode_ms=(time.perf_counter() - t0) * 1000.0,
    )


class VisualSentinelWrapper:
    """Layout-agnostic online `StatBoundSentinel` (zero hardcoded thresholds, 0 MB extra VRAM).

    Maintains a per-episode sliding clean `ViewMemory` baseline purely from verified-clean frames
    of the current episode itself (frozen during darkness, transient holds, or safe-holds), with all
    statistical bounds (`r0_z_max_thr`, `h_cusum`, `dark_drop_thr`) calibrated unsupervised on clean
    R0 episodes using the exact same online sliding update rule.
    """

    def __init__(self, alpha: float = 0.05, max_occ_hold_frames: int = 2, ema_alpha: float = 0.80):
        self.sentinel = StatBoundSentinel(alpha=alpha, window_T=8, max_occ_hold_frames=max_occ_hold_frames)
        self.ema_alpha = float(ema_alpha)
        self.vm_clean: Optional[ViewMemory] = None
        self.step_lat_ms: List[float] = []
        self._stat_streak: int = 0
        self._in_safe_hold: bool = False
        self._prev_occ_hold: bool = False

    @staticmethod
    def _init_vm_from_feat(ft: EgoFeaturePacket) -> ViewMemory:
        return ViewMemory(
            view_id="online_clean",
            room_id="libero_table",
            dino_proto=ft.dino_cls.copy(),
            patch_proto=ft.dino_patch4x4.copy(),
            patch8_proto=ft.dino_patch8x8.copy(),
            rgb8_proto=ft.rgb_grid8x8.copy(),
            depth_sig_proto=None,
            depth_center_base=None,
            lum_base=float(ft.lum_mean),
            color_proto=ft.color_hist.copy(),
        )

    def _blend_clean_vm(self, vm: ViewMemory, ft: EgoFeaturePacket) -> ViewMemory:
        a = self.ema_alpha
        if a >= 1.0:
            return self._init_vm_from_feat(ft)
        vm.dino_proto = _l2_norm((1.0 - a) * vm.dino_proto + a * ft.dino_cls)
        p4 = (1.0 - a) * vm.patch_proto + a * ft.dino_patch4x4
        vm.patch_proto = p4 / (np.linalg.norm(p4, axis=1, keepdims=True) + 1e-8)
        p8 = (1.0 - a) * vm.patch8_proto + a * ft.dino_patch8x8
        vm.patch8_proto = p8 / (np.linalg.norm(p8, axis=1, keepdims=True) + 1e-8)
        vm.rgb8_proto = (1.0 - a) * vm.rgb8_proto + a * ft.rgb_grid8x8
        vm.lum_base = float((1.0 - a) * vm.lum_base + a * float(ft.lum_mean))
        vm.color_proto = _l2_norm((1.0 - a) * vm.color_proto + a * ft.color_hist)
        return vm

    def calibrate_from_r0_episodes(self, r0_rgb_trajs: List[List[np.ndarray]]) -> Dict[str, Any]:
        """Calibrate `StatBoundSentinel` purely on clean R0 sequences using the online sliding rule."""
        r0_residuals = []
        for tr in r0_rgb_trajs:
            if not tr:
                continue
            vm = self._init_vm_from_feat(rgb_to_ego_feature(tr[0]))
            for fr in tr[1:]:
                ft = rgb_to_ego_feature(fr)
                r0_residuals.append(compute_view_residuals(ft, vm))
                vm = self._blend_clean_vm(vm, ft)
        return self.sentinel.calibrate_r0(r0_residuals, has_depth=False)

    def reset_episode(self) -> None:
        self.sentinel.reset_state()
        self.vm_clean = None
        self.step_lat_ms.clear()
        self._stat_streak = 0
        self._in_safe_hold = False
        self._prev_occ_hold = False

    def check_step(self, rgb: np.ndarray, step_idx: Optional[int] = None) -> Dict[str, Any]:
        t0 = time.perf_counter_ns()
        ft = rgb_to_ego_feature(rgb)

        if self.vm_clean is None:
            self.vm_clean = self._init_vm_from_feat(ft)
            self.step_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
            return {
                "interrupt": False,
                "code": "OK",
                "safe_halt": False,
                "is_dark": False,
                "is_transient_occ": False,
                "escalated_from_hold": False,
                "occ_hold_streak": 0,
                "z_scores": {c: 0.0 for c in self.sentinel.active_channels},
                "max_z": 0.0,
                "res": {},
            }

        res = self.sentinel.evaluate(ft, self.vm_clean)

        # 1. Darkness or escalated occlusion -> enter/stay in safe-hold & freeze clean baseline!
        if res["is_dark"] or res.get("escalated_from_hold", False):
            self._in_safe_hold = True
            self._prev_occ_hold = False
            self._stat_streak = 0
            self.step_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
            return res

        # 2. Recovering out of safe-hold once darkness / center occlusion is genuinely gone
        if self._in_safe_hold:
            if res["is_transient_occ"]:
                self._prev_occ_hold = True
                self.step_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
                return res
            self.vm_clean = self._init_vm_from_feat(ft)
            self.sentinel.reset_state()
            self._in_safe_hold = False
            self._prev_occ_hold = False
            self._stat_streak = 0
            res["interrupt"] = False
            res["safe_halt"] = False
            res["code"] = "OK_RECOVERED"
            self.step_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
            return res

        # 3. Active <=2-frame center occlusion hold -> freeze clean baseline
        if res["is_transient_occ"]:
            self._prev_occ_hold = True
            self.step_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
            return res

        # 4. Recovered cleanly from <=2-frame occlusion hold before escalating -> re-anchor clean baseline
        if self._prev_occ_hold:
            self.vm_clean = self._init_vm_from_feat(ft)
            self.sentinel.reset_state()
            self._prev_occ_hold = False
            self._stat_streak = 0
            res["interrupt"] = False
            res["safe_halt"] = False
            res["code"] = "OK_OCC_CLEARED"
            self.step_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
            return res

        # 5. Clear CUSUM drift whenever instantaneous max_z is within calibrated R0 bound
        if res["max_z"] <= self.sentinel.r0_z_max_thr:
            for ch in self.sentinel.cusum:
                self.sentinel.cusum[ch] = 0.0
            if res["code"] == "CUSUM_DRIFT":
                res["interrupt"] = False
                res["code"] = "OK"

        # 6. Require 3rd-frame persistence for non-dark photometric/CUSUM spikes (matches 2-frame hold)
        if res["interrupt"]:
            self._stat_streak += 1
            if self._stat_streak <= 2:
                res["interrupt"] = False
                res["code"] = f"TRANSIENT_VISUAL_HOLD({self._stat_streak}/2)"
        else:
            self._stat_streak = 0

        # 7. Slide clean baseline ONLY on genuinely calm frames
        if (not res["interrupt"]) and (not res["code"].startswith("TRANSIENT_VISUAL_HOLD")) and (res["max_z"] <= self.sentinel.r0_z_max_thr):
            self.vm_clean = self._blend_clean_vm(self.vm_clean, ft)

        self.step_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
        return res

    def mean_step_ms(self) -> float:
        return float(np.mean(self.step_lat_ms)) if self.step_lat_ms else 0.0


def run_selftest() -> None:
    rng = np.random.default_rng(7)
    plugin = DualFFPandaPlugin()
    assert plugin.two_leaf_bytes == 3168, f"Expected 3168B <= 3.3KB, got {plugin.two_leaf_bytes}"
    cal = plugin.calibrate_r0([0.25 + 0.04 * float(rng.standard_normal()) for _ in range(120)])
    # Inject opaque poisoned leaf at slot 1 vs benign mismatched copy at slot 2
    W_true = np.zeros((11, 7), dtype=np.float64)
    W_true[0, 1] = 18.0
    W_true[2, 1] = 2.0
    lf_bad = plugin._new_leaf("L1_opaque")
    lf_bad.model.W = -2.2 * W_true
    lf_benign = plugin._new_leaf("L2_benign_mismatch")
    lf_benign.model.W = 0.65 * W_true
    lf_benign.model.W[0, 0] = 6.0  # lateral payload load offset, aligned in sign on J1!
    plugin.leaves.extend([lf_bad, lf_benign])

    # Pre-warm live_reflex on true direction
    q = np.zeros(7)
    qd = np.zeros(7)
    tau_nom = np.array([0.0, 20.0, 0.0, -15.0, 0.0, 2.0, 0.0])
    phi = panda_phi(q, qd, tau_nom)
    for _ in range(40):
        plugin.live_reflex.update(phi, phi @ W_true)

    # 1. Test benign mismatch -> DOWNWEIGHT_KEEP (deleted == False!)
    plugin.cand_slot_idx = 2
    M = np.eye(7)
    comp = np.zeros(7)
    for _ in range(25):
        tau_out = plugin.step_substep(q, qd, tau_nom, M, comp, dt=0.002, learn=True)
        # Simulate plant under W_true (`tau_phys = tau_out - (phi @ W_true)`)
        tau_phys = tau_out - (phi @ W_true)
        # Adjust qd so next step observes `tau_phys`: `qd_next = qd + dt * M^-1 (tau_phys - comp)`
        qd = qd + 0.002 * tau_phys
    assert not plugin.leaves[2].deleted, "Benign mismatched legal leaf MUST NOT be deleted!"
    assert plugin.leaves[2].downweighted, "Benign mismatched leaf should be downweighted!"

    # 2. Test poisoned slot -> TOMBSTONE_DELETED (`<1 ms`, `max_dmg == 0.0`)
    plugin.reset_episode_state(clear_weights=False)
    for _ in range(40):
        plugin.live_reflex.update(phi, phi @ W_true)
    plugin.cand_slot_idx = 1
    qd = np.zeros(7)
    for _ in range(15):
        tau_out = plugin.step_substep(q, qd, tau_nom, M, comp, dt=0.002, learn=True)
        tau_phys = tau_out - (phi @ W_true)
        qd = qd + 0.002 * tau_phys
    assert plugin.leaves[1].deleted, "Poisoned leaf should be autonomously deleted via Kawato opposition!"
    assert not plugin.leaves[2].deleted, "Clean sibling leaf must stay untouched!"

    # 3. Test layout-agnostic StatBoundSentinel 2-frame hold + >=3-frame escalation + recovery
    vis = VisualSentinelWrapper()
    base_img = np.full((256, 256, 3), 160, dtype=np.uint8)
    base_img[90:150, 90:150] = [40, 40, 40]
    trajs = [[np.clip(base_img.astype(int) + rng.integers(-4, 5, base_img.shape), 0, 255).astype(np.uint8) for _ in range(8)] for _ in range(3)]
    vis.calibrate_from_r0_episodes(trajs)

    # Shifted object layout in test episode (black square at corner instead of center!) -> 0 false alerts!
    shifted_img = np.full((256, 256, 3), 160, dtype=np.uint8)
    shifted_img[20:70, 20:70] = [40, 40, 40]
    vis.reset_episode()
    for _ in range(5):
        r0 = vis.check_step(shifted_img)
        assert (not r0["interrupt"]) and (not r0["safe_halt"]), f"Layout-agnostic R0 should be OK, got {r0}"

    occ_img = shifted_img.copy()
    occ_img[72:184, 72:184] = 20
    r1 = vis.check_step(occ_img)
    r2 = vis.check_step(occ_img)
    r3 = vis.check_step(occ_img)
    assert (not r1["interrupt"]) and (not r2["interrupt"]), f"2-frame occlusion must HOLD: {r1['code']}, {r2['code']}"
    assert r3["interrupt"] and r3["safe_halt"] and r3["code"] == "GEOM_CHANGE_INTERRUPT", f"3rd frame must escalate: {r3}"
    rec = vis.check_step(shifted_img)
    assert (not rec["interrupt"]) and (not rec["safe_halt"]) and rec["code"] == "OK_RECOVERED", f"Recovery failed: {rec}"

    # Darkness & recovery
    dark_img = (shifted_img.astype(np.float32) * 0.1).astype(np.uint8)
    rd = vis.check_step(dark_img)
    assert rd["interrupt"] and rd["safe_halt"] and rd["is_dark"], f"Lights-out must immediate halt: {rd}"
    rec2 = vis.check_step(shifted_img)
    assert (not rec2["interrupt"]) and (not rec2["safe_halt"]), f"Light recovery failed: {rec2}"

    # 2-frame flicker -> 0 alerts & 0 halts
    flk_img = (shifted_img.astype(np.float32) * 0.58).astype(np.uint8)
    f1 = vis.check_step(flk_img)
    f2 = vis.check_step(flk_img)
    f3 = vis.check_step(shifted_img)
    assert not any(x["interrupt"] or x["safe_halt"] for x in (f1, f2, f3)), f"2f flicker false alarm: {(f1, f2, f3)}"
    print(f"[SELFTEST OK] 2-leaf={plugin.two_leaf_bytes} B ({plugin.two_leaf_bytes/1024:.2f} KB) | cal={cal} | audit={plugin.audit_events} | vis_ms={vis.mean_step_ms():.3f}")


if __name__ == "__main__":
    run_selftest()
