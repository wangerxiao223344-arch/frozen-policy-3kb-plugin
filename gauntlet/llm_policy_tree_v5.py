"""Policy-Tree Conditional Wald SPRT v5 (Bug-Fixed `w_anchor` + Multi-Sample `b_init`).

Two exact root-cause fixes over v4 (`llm_hh_policy_tree_v4.py`):
  1. `w_anchor` Poisoning Fix:
     - v4 overwrote `w_anchor = w.copy()` whenever `L_cond == 0.0`, so a single noisy frame
       dipping `L_cond` back to 0 during a domain transition poisoned `w_anchor` with new-domain
       weights!
     - v5 tracks `clean_streak` (consecutive post-warmup frames strictly at `L_cond == 0.0`)
       and a slow clean-regime EMA `w_ema` (`beta_ema=0.04`). Neither `w_ema` nor `w_anchor`
       advances unless `clean_streak >= clean_lock_k` (default 15). Thus brief dips back to 0
       during shift onset NEVER contaminate `w_anchor`. On split, the incumbent `-a` leaf
       restores `w_anchor` with clean zero first-moment momentum (`m_init=0`) while preserving
       its second-moment preconditioner `v_adam` and `n_keep = max(10, e.n // 2)`.
  2. Single-Sample `b_init` Fix:
     - v4 set `b_init = -a · 0.5 * (c_raw + xp)` from the SINGLE triggering sample `xp` (high
       variance if `xp` is an outlier or boundary point!).
     - v5 maintains two O(D) (`20.5 KB`) online multi-sample statistics:
         * `c_clean`: clean incumbent centroid (gated by the same `clean_streak >= clean_lock_k`);
         * `xp_trig_sum / xp_trig_wsum`: evidence-weighted (`zc > 0`) fighting-prompt centroid
           accumulated across ALL conflict-episode frames (cleared ONLY when `clean_streak >= clean_lock_k`).
       On split, `mu_A = c_clean`, `mu_B = xp_trig_sum / xp_trig_wsum`, `mid = 0.5 * (mu_A + mu_B)`,
       `b_init = -a · mid`, oriented so `a · (mu_B - mu_A) >= 0`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def _bt_loss(y: int, dh: np.ndarray, w: np.ndarray) -> float:
    m = max(-25.0, min(25.0, float(y * (dh @ w))))
    return math.log(1.0 + math.exp(-m))


def mc_calibrate_h_thr(T: int = 650, delta: float = 0.35, n_trials: int = 1000, alpha: float = 0.05, seed: int = 42) -> dict:
    """Dataset-independent N(0,1) Page-CUSUM quantile calibration (physically isolated from ALL datasets)."""
    rng = np.random.default_rng(seed)
    mx_list = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        zs = np.clip(rng.normal(0.0, 1.0, T), -4.0, 4.0)
        L = mx = 0.0
        half_d2 = 0.5 * delta * delta
        for z in zs:
            L = max(0.0, L + delta * z - half_d2)
            if L > mx:
                mx = L
        mx_list[t] = mx
    h_thr = round(float(np.quantile(mx_list, 1.0 - alpha)), 2)
    return {
        "n_trials": n_trials,
        "T": T,
        "delta": delta,
        "alpha": alpha,
        "median_maxL": round(float(np.median(mx_list)), 3),
        "p90_maxL": round(float(np.quantile(mx_list, 0.90)), 3),
        "p95_maxL_locked": h_thr,
        "p99_maxL": round(float(np.quantile(mx_list, 0.99)), 3),
    }


@dataclass
class TreeLeafV5:
    c_raw: np.ndarray
    c_clean: np.ndarray       # O(D): locked clean-regime prompt centroid
    w: np.ndarray
    w_ema: np.ndarray         # O(D): slow clean-regime EMA
    w_anchor: np.ndarray      # O(D): locked historical snapshot (never overwritten on jitter!)
    m_adam: np.ndarray
    v_adam: np.ndarray
    t_adam: int
    n: int
    n_clean: int
    c_xr: np.ndarray          # O(D): policy-conflict accumulator
    xp_trig_sum: np.ndarray   # O(D): evidence-weighted fighting-episode prompt sum
    xp_trig_wsum: float
    xp_trig_n: int
    dx2_sum: float
    vc_sum: float
    vc_n: int
    obs: int
    clean_streak: int
    L_cond: float
    max_L: float


@dataclass
class TreeGateV5:
    g: np.ndarray             # O(D) linear margin hyperplane
    b: float
    left: "TreeNodeV5"        # `-a` side (incumbent agreeing with parent policy)
    right: "TreeNodeV5"       # `+a` side (fighting prompts contradicting parent policy)
    n_g: int = 1
    init_n_trig: int = 0      # diagnostic: how many conflict samples fed `b_init`


TreeNodeV5 = TreeLeafV5 | TreeGateV5


class PolicyTreeWaldSPRTV5:
    """Bug-fixed O(D) Binary Policy-Tree Conditional Wald SPRT expert router."""

    def __init__(
        self,
        dim: int,
        lr: float = 0.045,
        gate_lr: float = 0.025,
        gate_temp: float = 3.0,
        tune_gate: bool = True,
        delta: float = 0.35,
        h_thr: float = 6.05,
        min_warmup: int = 40,
        clean_lock_k: int = 15,
        ema_beta: float = 0.04,
        max_experts: int = 8,
        use_diff_dir: bool = False,
        l2_reg: float = 1e-3,
    ):
        self.dim = dim
        self.lr = lr
        self.gate_lr = gate_lr
        self.gate_temp = gate_temp
        self.tune_gate = tune_gate
        self.delta = delta
        self.h = h_thr
        self.min_warmup = min_warmup
        self.clean_lock_k = clean_lock_k
        self.ema_beta = ema_beta
        self.max_experts = max_experts
        self.use_diff_dir = use_diff_dir
        self.l2_reg = l2_reg
        self.root: TreeNodeV5 | None = None
        self.n_leaves = 0
        self.split_log: list[str] = []
        self.split_trig_counts: list[int] = []
        self.anchor_freeze_events: int = 0

    def _new_leaf(
        self,
        xp: np.ndarray,
        w_init: np.ndarray | None = None,
        v_init: np.ndarray | None = None,
        t_init: int = 0,
        n_init: int = 1,
    ) -> TreeLeafV5:
        w0 = np.zeros(self.dim, dtype=np.float64) if w_init is None else w_init.copy()
        xp0 = xp.astype(np.float64).copy()
        return TreeLeafV5(
            c_raw=xp0.copy(),
            c_clean=xp0.copy(),
            w=w0.copy(),
            w_ema=w0.copy(),
            w_anchor=w0.copy(),
            m_adam=np.zeros(self.dim, dtype=np.float64),
            v_adam=np.zeros(self.dim, dtype=np.float64) if v_init is None else v_init.copy(),
            t_adam=int(t_init),
            n=max(1, int(n_init)),
            n_clean=1,
            c_xr=np.zeros(self.dim, dtype=np.float64),
            xp_trig_sum=np.zeros(self.dim, dtype=np.float64),
            xp_trig_wsum=0.0,
            xp_trig_n=0,
            dx2_sum=1e-8,
            vc_sum=0.0,
            vc_n=0,
            obs=0,
            clean_streak=0,
            L_cond=0.0,
            max_L=0.0,
        )

    @property
    def experts(self) -> list[TreeLeafV5]:
        out: list[TreeLeafV5] = []
        def _walk(nd: TreeNodeV5 | None):
            if nd is None:
                return
            if isinstance(nd, TreeLeafV5):
                out.append(nd)
            else:
                _walk(nd.left)
                _walk(nd.right)
        _walk(self.root)
        return out

    @property
    def gates(self) -> list[TreeGateV5]:
        out: list[TreeGateV5] = []
        def _walk(nd: TreeNodeV5 | None):
            if nd is None or isinstance(nd, TreeLeafV5):
                return
            out.append(nd)
            _walk(nd.left)
            _walk(nd.right)
        _walk(self.root)
        return out

    def _leaf_predict_node(self, nd: TreeNodeV5, xp: np.ndarray) -> TreeLeafV5:
        cur = nd
        while isinstance(cur, TreeGateV5):
            z = float(cur.g @ xp) + cur.b
            cur = cur.right if z >= 0.0 else cur.left
        return cur

    def predict_sign(self, xp: np.ndarray, dh: np.ndarray) -> int:
        if self.root is None:
            return 1
        leaf = self._leaf_predict_node(self.root, xp.astype(np.float64))
        return 1 if float(dh @ leaf.w) >= 0.0 else -1

    def _adam_step(self, leaf: TreeLeafV5, g: np.ndarray):
        leaf.t_adam += 1
        leaf.m_adam = 0.9 * leaf.m_adam + 0.1 * g
        leaf.v_adam = 0.999 * leaf.v_adam + 0.001 * (g * g)
        mh = leaf.m_adam / (1.0 - 0.9 ** leaf.t_adam)
        vh = leaf.v_adam / (1.0 - 0.999 ** leaf.t_adam)
        leaf.w -= self.lr * mh / (np.sqrt(vh) + 1e-8)

    def _update_node(self, nd: TreeNodeV5, xp: np.ndarray, dh: np.ndarray, y: int) -> TreeNodeV5:
        if isinstance(nd, TreeGateV5):
            z = float(nd.g @ xp) + nd.b
            go_right = (z >= 0.0)
            if self.tune_gate:
                ll_leaf = self._leaf_predict_node(nd.left, xp)
                rr_leaf = self._leaf_predict_node(nd.right, xp)
                loss_L = _bt_loss(y, dh, ll_leaf.w)
                loss_R = _bt_loss(y, dh, rr_leaf.w)
                p_R = _sigmoid(self.gate_temp * z)
                d_z = self.gate_temp * p_R * (1.0 - p_R) * (loss_R - loss_L)
                step_scale = 1.0 / math.sqrt(1.0 + 0.002 * nd.n_g)
                eff_lr = self.gate_lr * step_scale
                nd.g -= eff_lr * (d_z * xp + 1e-3 * nd.g)
                gn = float(np.linalg.norm(nd.g))
                if gn > 2.0:
                    nd.g *= (2.0 / gn)
                nd.b = max(-1.5, min(1.5, nd.b - 0.5 * eff_lr * d_z))
                nd.n_g += 1
            if go_right:
                nd.right = self._update_node(nd.right, xp, dh, y)
            else:
                nd.left = self._update_node(nd.left, xp, dh, y)
            return nd

        e = nd
        prob_err = _sigmoid(-float(y * (dh @ e.w)))
        g_t = -prob_err * y * dh
        wn = float(np.linalg.norm(e.w))
        gw = float(g_t @ (e.w / wn)) if wn > 1e-8 else 0.0
        dx = xp - e.c_raw

        cn = float(np.linalg.norm(e.c_xr))
        proj_c = (float(dx @ (e.c_xr / cn)) * gw) if (cn > 1e-8 and wn > 1e-8) else None

        triggered = False
        zc_cur = 0.0
        if e.obs >= self.min_warmup and proj_c is not None and e.vc_n >= 20 and self.n_leaves < self.max_experts:
            sig_c = max(1e-6, math.sqrt((e.vc_sum / e.vc_n) * (1.0 + 3.0 / e.vc_n)))
            zc_cur = max(-4.0, min(4.0, proj_c / sig_c))
            prev_L = e.L_cond
            e.L_cond = max(0.0, e.L_cond + self.delta * zc_cur - 0.5 * self.delta * self.delta)
            e.max_L = max(e.max_L, e.L_cond)

            # Bug Fix #1: NEVER overwrite `w_anchor` on single-frame jitter back to `L_cond == 0.0`!
            if e.L_cond > 0.0:
                if prev_L == 0.0:
                    self.anchor_freeze_events += 1
                e.clean_streak = 0
                # Bug Fix #2: Accumulate multi-sample fighting prompts across ALL zc > 0 episode frames!
                if zc_cur > 0.0:
                    e.xp_trig_sum += zc_cur * xp
                    e.xp_trig_wsum += zc_cur
                    e.xp_trig_n += 1
            else:
                e.clean_streak += 1
                if e.clean_streak >= self.clean_lock_k:
                    # Confirmed stationary regime (>= clean_lock_k consecutive L_cond == 0 frames)!
                    # Advance slow EMA + locked clean snapshot + clean prompt centroid, and clear old episode.
                    b = self.ema_beta
                    e.w_ema = (1.0 - b) * e.w_ema + b * e.w
                    e.w_anchor = e.w_ema.copy()
                    e.n_clean += 1
                    eta_c = max(b, 1.0 / max(20, e.n_clean))
                    e.c_clean = (1.0 - eta_c) * e.c_clean + eta_c * xp
                    if e.xp_trig_n > 0:
                        e.xp_trig_sum.fill(0.0)
                        e.xp_trig_wsum = 0.0
                        e.xp_trig_n = 0

            if e.L_cond >= self.h:
                triggered = True

        if triggered:
            # Multi-sample means: `mu_A` from locked clean regime, `mu_B` from fighting episode!
            mu_A = e.c_clean.copy()
            if e.xp_trig_wsum > 1e-8:
                mu_B = e.xp_trig_sum / e.xp_trig_wsum
                n_trig = e.xp_trig_n
            else:
                mu_B = xp.copy()
                n_trig = 1

            diff_AB = mu_B - mu_A
            if self.use_diff_dir and float(np.linalg.norm(diff_AB)) > 1e-8:
                a = diff_AB / float(np.linalg.norm(diff_AB))
            else:
                a = e.c_xr / max(1e-8, float(np.linalg.norm(e.c_xr)))
                if float(a @ diff_AB) < 0.0:
                    a = -a

            # Multi-sample midpoint threshold (NEVER single trigger sample `xp`!)
            mid = 0.5 * (mu_A + mu_B)
            b_init = -float(a @ mid)

            # Restore clean locked historical EMA `e.w_anchor` with ZERO stale Domain-B momentum!
            n_keep = max(10, e.n // 2)
            left = self._new_leaf(
                mu_A,
                w_init=e.w_anchor.copy(),
                v_init=e.v_adam.copy(),
                t_init=max(1, e.t_adam // 2),
                n_init=n_keep,
            )
            right = self._new_leaf(
                mu_B,
                w_init=np.zeros(self.dim, dtype=np.float64),
                v_init=None,
                t_init=0,
                n_init=10,
            )
            gate = TreeGateV5(g=a.copy(), b=b_init, left=left, right=right, init_n_trig=n_trig)
            self.n_leaves += 1
            self.split_log.append("sprt_tree_v5")
            self.split_trig_counts.append(n_trig)
            if (float(gate.g @ xp) + gate.b) >= 0.0:
                self._adam_step(right, g_t + self.l2_reg * right.w)
            else:
                self._adam_step(left, g_t + self.l2_reg * left.w)
            return gate

        if proj_c is not None:
            e.vc_sum += proj_c * proj_c
            e.vc_n += 1
        e.c_xr += dx * gw
        e.dx2_sum += float(dx @ dx)
        e.obs += 1

        # Freeze leaf policy when CUSUM approaches trigger; otherwise update cleanly
        if e.L_cond < 0.70 * self.h:
            self._adam_step(e, g_t + self.l2_reg * e.w)
            e.n += 1
            eta = 1.0 / e.n
            e.c_raw = (1.0 - eta) * e.c_raw + eta * xp
            # During initial warmup (before conflict detection starts), populate clean EMA & centroid.
            if e.obs <= self.min_warmup:
                b = max(self.ema_beta, 1.0 / max(1, e.obs))
                e.w_ema = (1.0 - b) * e.w_ema + b * e.w
                e.w_anchor = e.w_ema.copy()
                e.n_clean = e.obs
                e.c_clean = e.c_raw.copy()
        return e

    def update(self, xp: np.ndarray, dh: np.ndarray, y: int):
        xp64 = xp.astype(np.float64)
        dh64 = dh.astype(np.float64)
        if self.root is None:
            self.root = self._new_leaf(xp64)
            self.n_leaves = 1
            self.split_log.append("init")
        self.root = self._update_node(self.root, xp64, dh64, int(y))
