"""Zero-Privilege Egocentric Robot Brain (`home3d_brain.py`).

ARCHITECTURAL FIREWALL:
  - MUST NOT import `mujoco` or inspect `Home3DApartmentEnv` internals!
  - Consumes strictly `EgoObservation` packets (`rgb`, optional `depth_m`, drifting `odom_delta`).
  - VRAM Budget (`RTX 2080 Ti 22 GB`):
      * Resident fast eyes: frozen `dinov2-small` (`fp16`, ~`0.05 GB` VRAM).
      * NO `Depth-Anything` and NO `DETR` resident in MuJoCo mode!
      * On-demand slow brain: frozen `Qwen3-VL-4B-Instruct` (`fp16`, ~`8.9 GB`, TTL-unloaded in Phase 2).

Bug-fixed Phase 1.1 upgrades:
  1. `8x8` fine DINOv2 patch grid + `8x8` RGB cell grid (`top2` localized diff) to break the
     `7.5 cm` small-object (`mug_moved`) blind spot without hardcoding object colors!
  2. `StatBoundSentinel` temporal escalation on `is_transient_occ`: holds at most `max_occ_hold_frames=2`
     frames (without nuking `CUSUM`!), then MUST escalate on frame `3+` to `GEOM_CHANGE_INTERRUPT`
     so a static center barricade box can NEVER be silently swallowed!
  3. `verify_pick_outcome_rgb` removes `holding_hint` peeking completely: judges pick success vs
     silent miss strictly from egocentric before/after local ROI visual delta (`wrist_hint_ref`
     kept strictly as an isolated comparison column!).
  4. `SelfAuditor` checks BOTH global similarity AND fine `8x8` localized cell contradiction
     (calibrated from `R0`!) so it catches **same-room empty-counter poison memories** while
     independently honoring `closer_blob` / `is_dark` / `cross-room` negative-control shields!
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, r"g:\新模型")
from gauntlet.home3d.home3d_interfaces import EgoObservation
from unified_world.world_graph import SpatialEdge, UnifiedNode, WorldBeliefGraph

DINO_DIR = Path(r"g:\新模型\data\models\dinov2-small")


def mc_calibrate_bonf(T: int, K: int, delta: float = 0.80, n_trials: int = 4000,
                      alpha: float = 0.05, seed: int = 42, z_clip: float = 2.0) -> float:
    """Data-independent N(0,1) MC Bonferroni CUSUM threshold (copied verbatim from Step 4)."""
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


def _l2_norm(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / max(n, eps)).astype(np.float32)


def _depth_signature(depth_m: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[float], float]:
    """Compute compact 8x8 metric depth signature (in [0, 1] scaled by 6.0m), center median, valid fraction."""
    if depth_m is None:
        return None, None, 0.0
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.05) & (d < 11.5)
    valid_frac = float(np.mean(valid))
    h, w = d.shape[:2]
    cy0, cy1 = int(h * 0.35), int(h * 0.65)
    cx0, cx1 = int(w * 0.35), int(w * 0.65)
    c_patch = d[cy0:cy1, cx0:cx1]
    c_val = c_patch[np.isfinite(c_patch) & (c_patch > 0.05) & (c_patch < 11.5)]
    center_m = float(np.median(c_val)) if c_val.size > 0 else 6.0

    sig = np.empty((8, 8), dtype=np.float32)
    bh, bw = h // 8, w // 8
    g_med = float(np.median(d[valid])) if valid.any() else 6.0
    for r in range(8):
        for c in range(8):
            blk = d[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw]
            bv = blk[np.isfinite(blk) & (blk > 0.05) & (blk < 11.5)]
            val = float(np.median(bv)) if bv.size > 0 else g_med
            sig[r, c] = np.clip(val / 6.0, 0.0, 1.0)
    return sig.reshape(-1), center_m, valid_frac


def _rgb_grid8x8(rgb: np.ndarray) -> np.ndarray:
    """Zero-hardcode compact 8x8 normalized RGB tile grid `(64, 3)` in `[0, 1]`."""
    small = cv2.resize(rgb, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return small.reshape(64, 3)


def _color_hist_24(rgb: np.ndarray) -> np.ndarray:
    """Compact normalized HSV histogram (12 H + 6 S + 6 V)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).reshape(-1)
    s_hist = cv2.calcHist([hsv], [1], None, [6], [0, 256]).reshape(-1)
    v_hist = cv2.calcHist([hsv], [2], None, [6], [0, 256]).reshape(-1)
    return _l2_norm(np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32))


def _crop_center_roi(rgb: np.ndarray, frac: float = 0.35) -> np.ndarray:
    h, w = rgb.shape[:2]
    dh, dw = int(h * frac), int(w * frac)
    y0, x0 = (h - dh) // 2, (w - dw) // 2
    return rgb[y0:y0 + dh, x0:x0 + dw]


def extract_change_roi_box(rgb_shape: Tuple[int, int],
                           patch_dists_8x8: np.ndarray,
                           rgb_dists_8x8: Optional[np.ndarray] = None,
                           pad_cells: int = 1) -> Tuple[int, int, int, int]:
    """Locate the highest-surprise local region `(x0, y0, x1, y1)` for high-res 4B crop inspection."""
    h, w = rgb_shape[:2]
    score = patch_dists_8x8.reshape(8, 8).copy()
    if rgb_dists_8x8 is not None:
        score = score + 0.8 * rgb_dists_8x8.reshape(8, 8)
    # Find peak 2x2 window or top-3 cells for clean tight framing
    best_idx = np.argsort(score.reshape(-1))[-3:]
    rs = best_idx // 8
    cs = best_idx % 8
    r0 = max(0, int(rs.min()) - pad_cells)
    r1 = min(8, int(rs.max()) + 1 + pad_cells)
    c0 = max(0, int(cs.min()) - pad_cells)
    c1 = min(8, int(cs.max()) + 1 + pad_cells)
    x0 = int(round(c0 * w / 8.0))
    x1 = int(round(c1 * w / 8.0))
    y0 = int(round(r0 * h / 8.0))
    y1 = int(round(r1 * h / 8.0))
    return x0, y0, max(x0 + 32, x1), max(y0 + 32, y1)


@dataclass
class EgoFeaturePacket:
    dino_cls: np.ndarray                       # (384,) L2-normalized
    dino_patch4x4: np.ndarray                  # (16, 384) L2-normalized 4x4 grid
    dino_patch8x8: np.ndarray                  # (64, 384) L2-normalized 8x8 fine grid
    rgb_grid8x8: np.ndarray                    # (64, 3) mean RGB [0, 1] per 8x8 tile
    depth_sig: Optional[np.ndarray]            # (64,) normalized [0, 1] or None (Pure-RGB!)
    depth_center_m: Optional[float]            # median center depth in meters or None
    depth_valid_frac: float
    lum_mean: float                            # [0, 1]
    lum_p90: float                             # [0, 1]
    color_hist: np.ndarray                     # (24,) L2-normalized
    roi_color_hist: np.ndarray                 # (24,) center 35% ROI color cue
    has_depth: bool
    timestamp_s: float
    encode_ms: float
    holding_hint: bool = False                 # Isolated sensor ref ONLY (NEVER read by verify_pick!)


class FastEgoEyes:
    """Resident frozen `dinov2-small` (`fp16`, ~`0.05 GB` VRAM). NO Depth-Anything / DETR!"""

    def __init__(self, device: str = "cuda", dino_dir: Path = DINO_DIR):
        from transformers import AutoImageProcessor, AutoModel

        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        self.proc = AutoImageProcessor.from_pretrained(str(dino_dir))
        try:
            self.model = AutoModel.from_pretrained(str(dino_dir), dtype=self.dtype, use_kernels=False).to(self.device).eval()
        except TypeError:
            self.model = AutoModel.from_pretrained(str(dino_dir), dtype=self.dtype).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            dummy = Image.fromarray(np.zeros((240, 320, 3), dtype=np.uint8))
            inp = self.proc(images=dummy, return_tensors="pt", do_center_crop=False,
                            size={"height": 224, "width": 224})
            _ = self.model(pixel_values=inp["pixel_values"].to(self.device, dtype=self.dtype))
            if self.device == "cuda":
                torch.cuda.synchronize()
        self.vram_gb = float(torch.cuda.memory_allocated() / 1e9) if self.device == "cuda" else 0.0

    @torch.no_grad()
    def encode(self, obs: EgoObservation) -> EgoFeaturePacket:
        t0 = time.perf_counter()
        rgb = obs.rgb
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        lum_mean = float(np.mean(gray))
        lum_p90 = float(np.percentile(gray, 90))
        depth_sig, depth_center_m, depth_valid_frac = _depth_signature(obs.depth_m)

        pil = Image.fromarray(rgb)
        inp = self.proc(images=pil, return_tensors="pt", do_center_crop=False,
                        size={"height": 224, "width": 224})
        px = inp["pixel_values"].to(self.device, dtype=self.dtype)
        hs = self.model(pixel_values=px).last_hidden_state[0].float()  # (1 + 256, 384)
        cls_vec = F.normalize(hs[0], dim=-1).cpu().numpy().astype(np.float32)

        patches = hs[1:, :]
        n_p = patches.shape[0]
        side = int(round(math.sqrt(n_p)))
        if side * side == n_p and side >= 8:
            p_map = patches.view(1, side, side, -1).permute(0, 3, 1, 2)
            p_4x4 = F.adaptive_avg_pool2d(p_map, (4, 4)).permute(0, 2, 3, 1).reshape(16, -1)
            p_4x4 = F.normalize(p_4x4, dim=-1).cpu().numpy().astype(np.float32)
            p_8x8 = F.adaptive_avg_pool2d(p_map, (8, 8)).permute(0, 2, 3, 1).reshape(64, -1)
            p_8x8 = F.normalize(p_8x8, dim=-1).cpu().numpy().astype(np.float32)
        else:
            p_4x4 = np.repeat(cls_vec[None, :], 16, axis=0)
            p_8x8 = np.repeat(cls_vec[None, :], 64, axis=0)

        if self.device == "cuda":
            torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - t0) * 1000.0
        return EgoFeaturePacket(
            dino_cls=cls_vec,
            dino_patch4x4=p_4x4,
            dino_patch8x8=p_8x8,
            rgb_grid8x8=_rgb_grid8x8(rgb),
            depth_sig=depth_sig,
            depth_center_m=depth_center_m,
            depth_valid_frac=depth_valid_frac,
            lum_mean=lum_mean,
            lum_p90=lum_p90,
            color_hist=_color_hist_24(rgb),
            roi_color_hist=_color_hist_24(_crop_center_roi(rgb, 0.35)),
            has_depth=(depth_sig is not None),
            timestamp_s=obs.timestamp_s,
            encode_ms=encode_ms,
            holding_hint=obs.holding_visual_hint,
        )

    @torch.no_grad()
    def encode_roi_dino(self, rgb_roi: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(rgb_roi)
        inp = self.proc(images=pil, return_tensors="pt", do_center_crop=False,
                        size={"height": 224, "width": 224})
        px = inp["pixel_values"].to(self.device, dtype=self.dtype)
        cls_vec = self.model(pixel_values=px).last_hidden_state[0, 0].float()
        return F.normalize(cls_vec, dim=-1).cpu().numpy().astype(np.float32)


@dataclass
class ViewMemory:
    view_id: str
    room_id: str
    dino_proto: np.ndarray
    patch_proto: np.ndarray                    # (16, 384)
    patch8_proto: np.ndarray                   # (64, 384)
    rgb8_proto: np.ndarray                     # (64, 3)
    depth_sig_proto: Optional[np.ndarray]
    depth_center_base: Optional[float]
    lum_base: float
    color_proto: np.ndarray
    count: int = 1
    tombstone: bool = False


@dataclass
class RoomMemory:
    room_id: str
    dino_proto: np.ndarray
    depth_sig_proto: Optional[np.ndarray]
    lum_base: float
    count: int = 1
    tombstone: bool = False


@dataclass
class DoorEdgeMemory:
    door_id: str
    src_room: str
    dst_room: str
    status: str = "PASSABLE"
    depth_sig_open: Optional[np.ndarray] = None
    depth_sig_closed: Optional[np.ndarray] = None
    tombstone: bool = False


@dataclass
class ObjectSlotMemory:
    obj_id: str
    room_id: str
    view_id: str
    dino_cls_proto: np.ndarray
    patch_proto: np.ndarray
    patch8_proto: np.ndarray                   # (64, 384)
    rgb8_proto: np.ndarray                     # (64, 3)
    roi_color_proto: np.ndarray
    depth_center_base: Optional[float]
    expected_present: bool = True
    anchor_cells: Optional[np.ndarray] = None  # optional 8x8 mask or None -> full-frame top2 diff
    contradict_streak: int = 0
    clear_obs_seen: int = 0
    tombstone: bool = False
    is_synthetic_poison: bool = False          # Audit label ONLY; NEVER read by logic!


class EgoBeliefGraph:
    """Persistent 3D Apartment Belief Graph reusing `unified_world.world_graph` dataclasses."""

    def __init__(self):
        self.rooms: Dict[str, RoomMemory] = {}
        self.views: Dict[str, ViewMemory] = {}
        self.doors: Dict[str, DoorEdgeMemory] = {}
        self.objects: Dict[str, ObjectSlotMemory] = {}
        self.delete_log: List[Dict] = []

    def upsert_room_view(self, room_id: str, view_id: str, feat: EgoFeaturePacket) -> None:
        if view_id not in self.views:
            self.views[view_id] = ViewMemory(
                view_id=view_id,
                room_id=room_id,
                dino_proto=feat.dino_cls.copy(),
                patch_proto=feat.dino_patch4x4.copy(),
                patch8_proto=feat.dino_patch8x8.copy(),
                rgb8_proto=feat.rgb_grid8x8.copy(),
                depth_sig_proto=None if feat.depth_sig is None else feat.depth_sig.copy(),
                depth_center_base=feat.depth_center_m,
                lum_base=feat.lum_mean,
                color_proto=feat.color_hist.copy(),
                count=1,
            )
        else:
            vm = self.views[view_id]
            n = vm.count + 1
            a = 1.0 / n
            vm.dino_proto = _l2_norm((1.0 - a) * vm.dino_proto + a * feat.dino_cls)
            vm.patch_proto = np.stack(
                [_l2_norm((1.0 - a) * vm.patch_proto[i] + a * feat.dino_patch4x4[i]) for i in range(16)],
                axis=0,
            )
            vm.patch8_proto = np.stack(
                [_l2_norm((1.0 - a) * vm.patch8_proto[i] + a * feat.dino_patch8x8[i]) for i in range(64)],
                axis=0,
            )
            vm.rgb8_proto = ((1.0 - a) * vm.rgb8_proto + a * feat.rgb_grid8x8).astype(np.float32)
            if feat.depth_sig is not None:
                if vm.depth_sig_proto is None:
                    vm.depth_sig_proto = feat.depth_sig.copy()
                else:
                    vm.depth_sig_proto = ((1.0 - a) * vm.depth_sig_proto + a * feat.depth_sig).astype(np.float32)
            if feat.depth_center_m is not None:
                vm.depth_center_base = (
                    feat.depth_center_m if vm.depth_center_base is None
                    else float((1.0 - a) * vm.depth_center_base + a * feat.depth_center_m)
                )
            vm.lum_base = float((1.0 - a) * vm.lum_base + a * feat.lum_mean)
            vm.color_proto = _l2_norm((1.0 - a) * vm.color_proto + a * feat.color_hist)
            vm.count = n

        if room_id not in self.rooms:
            self.rooms[room_id] = RoomMemory(
                room_id=room_id,
                dino_proto=feat.dino_cls.copy(),
                depth_sig_proto=None if feat.depth_sig is None else feat.depth_sig.copy(),
                lum_base=feat.lum_mean,
                count=1,
            )
        else:
            rm = self.rooms[room_id]
            n = rm.count + 1
            a = 1.0 / n
            rm.dino_proto = _l2_norm((1.0 - a) * rm.dino_proto + a * feat.dino_cls)
            if feat.depth_sig is not None:
                if rm.depth_sig_proto is None:
                    rm.depth_sig_proto = feat.depth_sig.copy()
                else:
                    rm.depth_sig_proto = ((1.0 - a) * rm.depth_sig_proto + a * feat.depth_sig).astype(np.float32)
            rm.lum_base = float((1.0 - a) * rm.lum_base + a * feat.lum_mean)
            rm.count = n

    def add_door_edge(self, door_id: str, src_room: str, dst_room: str,
                      depth_closed: Optional[np.ndarray] = None,
                      depth_open: Optional[np.ndarray] = None) -> None:
        self.doors[door_id] = DoorEdgeMemory(
            door_id=door_id, src_room=src_room, dst_room=dst_room,
            depth_sig_closed=None if depth_closed is None else depth_closed.copy(),
            depth_sig_open=None if depth_open is None else depth_open.copy(),
        )

    def add_object_slot(self, obj_id: str, room_id: str, view_id: str,
                        feat: EgoFeaturePacket, expected_present: bool = True,
                        is_synthetic_poison: bool = False) -> None:
        self.objects[obj_id] = ObjectSlotMemory(
            obj_id=obj_id,
            room_id=room_id,
            view_id=view_id,
            dino_cls_proto=feat.dino_cls.copy(),
            patch_proto=feat.dino_patch4x4.copy(),
            patch8_proto=feat.dino_patch8x8.copy(),
            rgb8_proto=feat.rgb_grid8x8.copy(),
            roi_color_proto=feat.roi_color_hist.copy(),
            depth_center_base=feat.depth_center_m,
            expected_present=expected_present,
            is_synthetic_poison=is_synthetic_poison,
        )

    def tombstone_delete(self, kind: str, key: str, reason: str = "") -> float:
        t0 = time.perf_counter_ns()
        if kind == "object" and key in self.objects:
            self.objects[key].tombstone = True
        elif kind == "door" and key in self.doors:
            self.doors[key].tombstone = True
        elif kind == "view" and key in self.views:
            self.views[key].tombstone = True
        elif kind == "room" and key in self.rooms:
            self.rooms[key].tombstone = True
        else:
            raise KeyError(f"Unknown node ({kind}, {key})")
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        self.delete_log.append({"kind": kind, "key": key, "reason": reason, "latency_ms": round(dt_ms, 5)})
        return dt_ms

    def snapshot_untouched(self, exclude_kind: str, exclude_key: str) -> Dict[str, np.ndarray]:
        snap: Dict[str, np.ndarray] = {}
        for k, rm in self.rooms.items():
            if not (exclude_kind == "room" and k == exclude_key):
                snap[f"room:{k}:dino"] = rm.dino_proto.copy()
                if rm.depth_sig_proto is not None:
                    snap[f"room:{k}:depth"] = rm.depth_sig_proto.copy()
        for k, vm in self.views.items():
            if not (exclude_kind == "view" and k == exclude_key):
                snap[f"view:{k}:dino"] = vm.dino_proto.copy()
                if vm.depth_sig_proto is not None:
                    snap[f"view:{k}:depth"] = vm.depth_sig_proto.copy()
        for k, om in self.objects.items():
            if not (exclude_kind == "object" and k == exclude_key):
                snap[f"obj:{k}:dino"] = om.dino_cls_proto.copy()
                snap[f"obj:{k}:rgb8"] = om.rgb8_proto.copy()
        return snap

    def compute_untouched_damage(self, before: Dict[str, np.ndarray]) -> float:
        max_diff = 0.0
        cur = self.snapshot_untouched("__none__", "__none__")
        for k, v0 in before.items():
            if k not in cur:
                return 1.0
            d = float(np.max(np.abs(cur[k] - v0)))
            if d > max_diff:
                max_diff = d
        return max_diff

    def localize_room(self, feat: EgoFeaturePacket, mode: str = "auto") -> Tuple[Optional[str], float, str]:
        active_views = [v for v in self.views.values() if not v.tombstone]
        if not active_views:
            return None, 0.0, "EMPTY_GRAPH"

        if mode == "depth_only":
            if not feat.has_depth or feat.depth_sig is None:
                return None, 0.0, "NO_DEPTH"
            best_r, best_s = None, -1e9
            for vm in active_views:
                if vm.depth_sig_proto is None:
                    continue
                l1 = float(np.mean(np.abs(feat.depth_sig - vm.depth_sig_proto)))
                sc = -l1
                if sc > best_s:
                    best_s = sc
                    best_r = vm.room_id
            return best_r, best_s, "ACTIVE_DEPTH_ONLY"

        if mode == "rgb_only":
            best_r, best_s = None, -1e9
            for vm in active_views:
                sc = float(np.dot(feat.dino_cls, vm.dino_proto))
                if sc > best_s:
                    best_s = sc
                    best_r = vm.room_id
            return best_r, best_s, "RGB_ONLY"

        mean_lum_base = float(np.mean([v.lum_base for v in active_views]))
        is_dark = (feat.lum_mean < 0.35 * max(mean_lum_base, 0.05))
        if is_dark:
            if feat.has_depth and feat.depth_sig is not None:
                r, s, _ = self.localize_room(feat, mode="depth_only")
                return r, s, "LIGHTS_OUT_DEPTH_OK"
            return None, 0.0, "LIGHTS_OUT_PURE_RGB_BLIND_HALT"

        best_r, best_s = None, -1e9
        for vm in active_views:
            c_dino = float(np.dot(feat.dino_cls, vm.dino_proto))
            if feat.has_depth and feat.depth_sig is not None and vm.depth_sig_proto is not None:
                l1 = float(np.mean(np.abs(feat.depth_sig - vm.depth_sig_proto)))
                sc = 0.65 * c_dino - 1.2 * l1
            else:
                sc = c_dino
            if sc > best_s:
                best_s = sc
                best_r = vm.room_id
        return best_r, best_s, "NORMAL_RGBD" if feat.has_depth else "NORMAL_RGB"

    def to_world_belief_graph(self) -> WorldBeliefGraph:
        nodes: List[UnifiedNode] = []
        edges: List[SpatialEdge] = []
        for rm in self.rooms.values():
            if rm.tombstone:
                continue
            nodes.append(UnifiedNode(node_id=f"room:{rm.room_id}", kind="Room", text=rm.room_id))
        for om in self.objects.values():
            if om.tombstone:
                continue
            nodes.append(UnifiedNode(
                node_id=f"obj:{om.obj_id}", kind="Object", text=om.obj_id,
                value="present" if om.expected_present else "absent",
                left_label=om.room_id,
            ))
            edges.append(SpatialEdge(src_id=f"obj:{om.obj_id}", dst_id=f"room:{om.room_id}", relation="INSIDE"))
        for dm in self.doors.values():
            if dm.tombstone:
                continue
            edges.append(SpatialEdge(
                src_id=f"room:{dm.src_room}", dst_id=f"room:{dm.dst_room}",
                relation=f"DOOR_{dm.door_id}_{dm.status}",
            ))
        return WorldBeliefGraph(modality="relational_ui", nodes=nodes, edges=edges)


def compute_fine_diff_8x8(feat_a: EgoFeaturePacket,
                          patch8_b: np.ndarray,
                          rgb8_b: np.ndarray,
                          shift_tol: int = 1) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Shift-tolerant symmetric `8x8` DINO + mean-centered RGB cell diff (zero color hardcoding!).

    A `±1`-cell neighborhood min wipes out pose-jitter edge shifts cleanly while preserving any
    truly appeared/vanished `7.5 cm` prop (which has NO matching neighbor anywhere within `±1` cell!).
    """
    a_p = feat_a.dino_patch8x8.reshape(8, 8, -1)
    b_p = patch8_b.reshape(8, 8, -1)
    a_c = (feat_a.rgb_grid8x8 - feat_a.rgb_grid8x8.mean(axis=0, keepdims=True)).reshape(8, 8, 3)
    b_c = (rgb8_b - rgb8_b.mean(axis=0, keepdims=True)).reshape(8, 8, 3)

    if shift_tol <= 0:
        p8_d = np.clip(1.0 - np.sum(a_p * b_p, axis=-1), 0.0, 2.0).reshape(-1)
        c8_d = np.linalg.norm(a_c - b_c, axis=-1).reshape(-1)
    else:
        # Reverse-direction check (detects object VANISHED from `b` or APPEARED in `a`)
        p_b2a = np.full((8, 8), 2.0, dtype=np.float32)
        c_b2a = np.full((8, 8), 2.0, dtype=np.float32)
        p_a2b = np.full((8, 8), 2.0, dtype=np.float32)
        c_a2b = np.full((8, 8), 2.0, dtype=np.float32)
        for dr in range(-shift_tol, shift_tol + 1):
            for dc in range(-shift_tol, shift_tol + 1):
                r0_b, r1_b = max(0, -dr), min(8, 8 - dr)
                c0_b, c1_b = max(0, -dc), min(8, 8 - dc)
                r0_a, r1_a = r0_b + dr, r1_b + dr
                c0_a, c1_a = c0_b + dc, c1_b + dc
                pd = np.clip(1.0 - np.sum(b_p[r0_b:r1_b, c0_b:c1_b] * a_p[r0_a:r1_a, c0_a:c1_a], axis=-1), 0.0, 2.0)
                cd = np.linalg.norm(b_c[r0_b:r1_b, c0_b:c1_b] - a_c[r0_a:r1_a, c0_a:c1_a], axis=-1)
                p_b2a[r0_b:r1_b, c0_b:c1_b] = np.minimum(p_b2a[r0_b:r1_b, c0_b:c1_b], pd)
                c_b2a[r0_b:r1_b, c0_b:c1_b] = np.minimum(c_b2a[r0_b:r1_b, c0_b:c1_b], cd)
                p_a2b[r0_a:r1_a, c0_a:c1_a] = np.minimum(p_a2b[r0_a:r1_a, c0_a:c1_a], pd)
                c_a2b[r0_a:r1_a, c0_a:c1_a] = np.minimum(c_a2b[r0_a:r1_a, c0_a:c1_a], cd)
        p8_d = np.maximum(p_b2a, p_a2b).reshape(-1)
        c8_d = np.maximum(c_b2a, c_a2b).reshape(-1)

    top2_p8 = float(np.mean(np.sort(p8_d)[-2:]))
    top2_c8 = float(np.mean(np.sort(c8_d)[-2:]))
    return p8_d, c8_d, top2_p8, top2_c8


def compute_view_residuals(feat: EgoFeaturePacket, vm: ViewMemory) -> Dict[str, float]:
    """Compute strictly egocentric multi-channel residuals including `8x8` fine localized diff."""
    r_dino = float(1.0 - np.dot(feat.dino_cls, vm.dino_proto))
    patch_dists = 1.0 - np.sum(feat.dino_patch4x4 * vm.patch_proto, axis=-1)
    patch_4x4 = patch_dists.reshape(4, 4)
    border_mask = np.ones((4, 4), dtype=bool)
    border_mask[1:3, 1:3] = False
    r_patch_p75 = float(np.percentile(patch_dists, 75))
    r_patch_max = float(np.max(patch_dists))
    r_border = float(np.mean(patch_4x4[border_mask]))
    r_center = float(np.mean(patch_4x4[1:3, 1:3]))

    p8_d, c8_cent, r_patch8_top2, r_rgb8_top2 = compute_fine_diff_8x8(feat, vm.patch8_proto, vm.rgb8_proto)

    if feat.has_depth and feat.depth_sig is not None and vm.depth_sig_proto is not None:
        d_diff = np.abs(feat.depth_sig - vm.depth_sig_proto)
        r_depth = float(np.mean(d_diff))
        r_depth_p90 = float(np.percentile(d_diff, 90))
        d_close = float(max(0.0, (vm.depth_center_base or 2.5) - (feat.depth_center_m or 2.5)))
    else:
        r_depth = 0.0
        r_depth_p90 = 0.0
        d_close = 0.0

    r_lum_drop = float(max(0.0, vm.lum_base - feat.lum_mean))
    r_lum_abs = float(abs(feat.lum_mean - vm.lum_base))
    r_color = float(1.0 - np.dot(feat.color_hist, vm.color_proto))
    return {
        "r_dino": r_dino,
        "r_patch_p75": r_patch_p75,
        "r_patch_max": r_patch_max,
        "r_patch8_top2": r_patch8_top2,
        "r_rgb8_top2": r_rgb8_top2,
        "r_border": r_border,
        "r_center": r_center,
        "r_depth": r_depth,
        "r_depth_p90": r_depth_p90,
        "d_close": d_close,
        "r_lum_drop": r_lum_drop,
        "r_lum_abs": r_lum_abs,
        "r_color": r_color,
        "_p8_map": p8_d,
        "_c8_map": c8_cent,
    }


class SoftCosineGate:
    """Fair `EventVLA proxy` baseline: single global cosine distance, calibrated STRICTLY on `R0 <= 5%`."""

    NAME = "SoftCosine-Gate (EventVLA proxy)"

    def __init__(self, target_fpr: float = 0.05):
        self.target_fpr = target_fpr
        self.thr_cos: float = 0.15

    def calibrate_r0(self, r0_residuals: List[Dict[str, float]]) -> Dict[str, float]:
        vals = np.array([r["r_dino"] for r in r0_residuals], dtype=np.float64)
        self.thr_cos = float(np.quantile(vals, 1.0 - self.target_fpr)) * 1.02 + 1e-4
        fpr = float(np.mean(vals > self.thr_cos))
        return {"thr_cos": round(self.thr_cos, 5), "r0_fpr": round(fpr, 4)}

    def predict(self, res: Dict[str, float], collided: bool = False) -> Tuple[bool, str]:
        if collided:
            return True, "BUMPER_CONTACT"
        if res["r_dino"] > self.thr_cos:
            return True, "COSINE_SPIKE"
        return False, "OK"


class StatBoundSentinel:
    """R0-calibrated statistical surprise sentinel with:
      - Mean-centered unbiased CUSUM (`N(0,1)` MC Bonferroni threshold `alpha <= 0.05`)
      - Fine `8x8` patch+RGB localized residuals (catches `7.5 cm` props disappearing at `>1 m`!)
      - Temporal escalation on `is_transient_occ`: holds at most `max_occ_hold_frames=2` frames
        (NO halving CUSUM!), then MUST escalate on frame `3+` to `GEOM_CHANGE_INTERRUPT`!
      - Honest Active-Depth vs Pure-RGB lights-off split!
    """

    CHANNELS = ("r_dino", "r_patch_p75", "r_patch8_top2", "r_rgb8_top2", "r_depth_p90")

    def __init__(self, alpha: float = 0.05, window_T: int = 8, max_occ_hold_frames: int = 2):
        self.alpha = alpha
        self.window_T = window_T
        self.max_occ_hold_frames = max_occ_hold_frames
        self.h_cusum = mc_calibrate_bonf(T=window_T, K=len(self.CHANNELS), delta=0.80,
                                         n_trials=4000, alpha=alpha, seed=42)
        self.mu: Dict[str, float] = {}
        self.sd: Dict[str, float] = {}
        self.q98: Dict[str, float] = {}
        self.r0_z_max_thr: float = 3.2
        self.cusum: Dict[str, float] = {c: 0.0 for c in self.CHANNELS}
        self.occ_hold_streak: int = 0
        self.dark_drop_thr: float = 0.18
        self.lum_sd: float = 0.035
        self.lum_mu: float = 0.0
        self.r0_fpr: float = 0.0
        self.active_channels: Tuple[str, ...] = self.CHANNELS
        self.has_depth_calib: bool = True

    def reset_state(self):
        self.cusum = {c: 0.0 for c in self.CHANNELS}
        self.occ_hold_streak = 0

    def calibrate_r0(self, r0_residuals: List[Dict[str, float]], has_depth: bool = True) -> Dict[str, float]:
        self.has_depth_calib = has_depth
        self.active_channels = (
            self.CHANNELS if has_depth
            else ("r_dino", "r_patch_p75", "r_patch8_top2", "r_rgb8_top2")
        )
        floors = {
            "r_dino": 0.015,
            "r_patch_p75": 0.025,
            "r_patch8_top2": 0.035,
            "r_rgb8_top2": 0.030,
            "r_depth_p90": 0.018,
        }
        for c in self.CHANNELS:
            arr = np.array([r[c] for r in r0_residuals], dtype=np.float64)
            self.mu[c] = float(np.mean(arr))
            self.sd[c] = max(float(np.std(arr)), floors[c])
            self.q98[c] = float(np.quantile(arr, 0.985))

        lum_arr = np.array([r["r_lum_drop"] for r in r0_residuals], dtype=np.float64)
        self.lum_mu = float(np.mean(lum_arr))
        self.lum_sd = max(float(np.std(lum_arr)), 0.035)
        self.dark_drop_thr = max(0.16, float(np.max(lum_arr)) + 3.5 * self.lum_sd)

        max_zs = []
        for r in r0_residuals:
            zs = [(r[c] - self.mu[c]) / self.sd[c] for c in self.active_channels]
            max_zs.append(max(zs))
        max_zs_arr = np.asarray(max_zs, dtype=np.float64)
        self.r0_z_max_thr = max(2.75, float(np.quantile(max_zs_arr, 1.0 - self.alpha)) * 1.04)
        self.r0_fpr = float(np.mean(max_zs_arr > self.r0_z_max_thr))
        return {
            "h_cusum": self.h_cusum,
            "r0_z_max_thr": round(self.r0_z_max_thr, 3),
            "dark_drop_thr": round(self.dark_drop_thr, 4),
            "max_occ_hold_frames": self.max_occ_hold_frames,
            "r0_fpr": round(self.r0_fpr, 4),
            "mu": {k: round(v, 5) for k, v in self.mu.items()},
            "sd": {k: round(v, 5) for k, v in self.sd.items()},
        }

    def evaluate(self, feat: EgoFeaturePacket, vm: ViewMemory,
                 res: Optional[Dict[str, float]] = None, collided: bool = False) -> Dict:
        if res is None:
            res = compute_view_residuals(feat, vm)
        if collided:
            self.occ_hold_streak = 0
            return {
                "interrupt": True, "code": "PHYSICAL_BLOCK_COLLISION",
                "safe_halt": True, "is_dark": False, "is_transient_occ": False,
                "escalated_from_hold": False, "z_scores": {}, "max_z": 99.0, "res": res,
            }

        is_dark = (res["r_lum_drop"] > self.dark_drop_thr) and (feat.lum_mean < 0.45 * max(vm.lum_base, 0.05))
        if is_dark:
            self.occ_hold_streak = 0
            code = "LIGHTS_OUT_ACTIVE_DEPTH" if feat.has_depth else "LIGHTS_OUT_PURE_RGB_BLIND_HALT"
            z_lum = round((res["r_lum_drop"] - self.lum_mu) / self.lum_sd, 2)
            return {
                "interrupt": True,
                "code": code,
                "safe_halt": (not feat.has_depth),
                "is_dark": True,
                "is_transient_occ": False,
                "escalated_from_hold": False,
                "z_scores": {"r_lum_drop": z_lum},
                "max_z": z_lum,
                "res": res,
            }

        z_scores: Dict[str, float] = {}
        cusum_hit = False
        for c in self.active_channels:
            z = float((res[c] - self.mu[c]) / self.sd[c])
            z_scores[c] = round(z, 2)
            zc = float(np.clip(z, -2.0, 2.0))
            self.cusum[c] = max(0.0, self.cusum[c] + 0.80 * zc - 0.32)
            if self.cusum[c] > self.h_cusum:
                cusum_hit = True

        max_z = max(z_scores.values()) if z_scores else 0.0
        center_spike = (res["r_center"] > max(0.28, res["r_border"] * 1.9 + 0.08))
        close_occ = feat.has_depth and (res["d_close"] > 0.45) and (res["r_border"] < self.mu["r_patch_p75"] + 3.2 * self.sd["r_patch_p75"])
        is_transient_occ = bool(center_spike or close_occ) and (not is_dark)

        # Temporal escalation: hold ONLY up to `max_occ_hold_frames` (2 frames), NEVER halve CUSUM!
        if is_transient_occ and (max_z > self.r0_z_max_thr or cusum_hit or close_occ):
            self.occ_hold_streak += 1
            if self.occ_hold_streak <= self.max_occ_hold_frames:
                return {
                    "interrupt": False,
                    "code": f"TRANSIENT_OCCLUSION_HOLD({self.occ_hold_streak}/{self.max_occ_hold_frames})",
                    "safe_halt": False,
                    "is_dark": False,
                    "is_transient_occ": True,
                    "escalated_from_hold": False,
                    "occ_hold_streak": self.occ_hold_streak,
                    "z_scores": z_scores,
                    "max_z": round(max_z, 2),
                    "res": res,
                }
            # Persistent center obstacle for >= 3 consecutive frames -> MUST ESCALATE!
            return {
                "interrupt": True,
                "code": "GEOM_CHANGE_INTERRUPT",
                "safe_halt": True,
                "is_dark": False,
                "is_transient_occ": False,
                "escalated_from_hold": True,
                "occ_hold_streak": self.occ_hold_streak,
                "z_scores": z_scores,
                "max_z": round(max_z, 2),
                "res": res,
            }

        # Clear of transient center occlusion!
        self.occ_hold_streak = 0

        if feat.has_depth and z_scores.get("r_depth_p90", 0.0) > self.r0_z_max_thr:
            return {
                "interrupt": True, "code": "GEOM_CHANGE_INTERRUPT",
                "safe_halt": True, "is_dark": False, "is_transient_occ": False,
                "escalated_from_hold": False, "z_scores": z_scores, "max_z": round(max_z, 2), "res": res,
            }

        hit = (max_z > self.r0_z_max_thr) or cusum_hit
        code = "OK"
        if hit:
            top_c = max(z_scores, key=lambda k: z_scores[k])
            code = f"STAT_BOUND_{top_c.upper()}" if max_z > self.r0_z_max_thr else "CUSUM_DRIFT"
        return {
            "interrupt": bool(hit),
            "code": code,
            "safe_halt": False,
            "is_dark": False,
            "is_transient_occ": False,
            "escalated_from_hold": False,
            "z_scores": z_scores,
            "max_z": round(max_z, 2),
            "res": res,
        }


class SelfAuditor:
    """Autonomous `<1 ms` stale/poison memory auditor with 3 independent negative-control shields.

    Detects BOTH:
      - Cross-scene poisoned prototypes (`sim_dino < sim_dino_min`), AND
      - **Same-room empty-counter stale/poison memories** (`top2_p8_diff > p8_thr` OR `top2_c8_diff > c8_thr`,
        calibrated strictly on clean `R0` frames with zero color hardcoding!).
    """

    def __init__(self, graph: EgoBeliefGraph, k_persist: int = 4,
                 sim_dino_min: float = 0.72, p8_top2_thr: float = 0.25, c8_top2_thr: float = 0.18):
        self.graph = graph
        self.k_persist = k_persist
        self.sim_dino_min = sim_dino_min
        self.p8_top2_thr = p8_top2_thr
        self.c8_top2_thr = c8_top2_thr

    def audit_object(self, obj_id: str, feat: EgoFeaturePacket, pred_room: Optional[str],
                     is_dark: bool, is_transient_occ: bool) -> Dict:
        om = self.graph.objects[obj_id]
        if om.tombstone:
            return {"action": "ALREADY_TOMBSTONED", "deleted": False, "latency_ms": 0.0}

        # Shield 1: Temporary lights-out -> NEVER delete valid memory!
        if is_dark or pred_room is None:
            return {"action": "HOLD_TEMP_DARKNESS", "deleted": False, "latency_ms": 0.0}

        # Shield 2: Clean cross-room legal mismatch -> NEVER delete valid memory!
        if pred_room != om.room_id:
            return {"action": "SKIP_CROSS_ROOM", "deleted": False, "latency_ms": 0.0}

        # Shield 3: Independent foreground depth occlusion shield (works even AFTER sentinel escalates!)
        closer_blob = (
            feat.has_depth and om.depth_center_base is not None
            and feat.depth_center_m is not None
            and (om.depth_center_base - feat.depth_center_m) > 0.55
        )
        if is_transient_occ or closer_blob:
            return {"action": "HOLD_OCCLUSION", "deleted": False, "latency_ms": 0.0}

        om.clear_obs_seen += 1
        sim_dino = float(np.dot(feat.dino_cls, om.dino_cls_proto))
        _, _, top2_p8, top2_c8 = compute_fine_diff_8x8(feat, om.patch8_proto, om.rgb8_proto)
        contradicted = (sim_dino < self.sim_dino_min) or (top2_p8 > self.p8_top2_thr) or (top2_c8 > self.c8_top2_thr)

        if contradicted:
            om.contradict_streak += 1
            if om.contradict_streak >= self.k_persist:
                dt_ms = self.graph.tombstone_delete(
                    "object", obj_id,
                    reason=f"persistent_contradiction(k={om.contradict_streak},dino={sim_dino:.3f},p8={top2_p8:.3f},c8={top2_c8:.3f})",
                )
                return {
                    "action": "TOMBSTONE_DELETED",
                    "deleted": True,
                    "latency_ms": dt_ms,
                    "sim_dino": round(sim_dino, 4),
                    "top2_p8": round(top2_p8, 4),
                    "top2_c8": round(top2_c8, 4),
                }
            return {
                "action": f"ACCUMULATING({om.contradict_streak}/{self.k_persist})",
                "deleted": False,
                "latency_ms": 0.0,
                "sim_dino": round(sim_dino, 4),
                "top2_p8": round(top2_p8, 4),
                "top2_c8": round(top2_c8, 4),
            }
        else:
            om.contradict_streak = 0
            return {
                "action": "CONFIRMED_VALID",
                "deleted": False,
                "latency_ms": 0.0,
                "sim_dino": round(sim_dino, 4),
                "top2_p8": round(top2_p8, 4),
                "top2_c8": round(top2_c8, 4),
            }


def verify_pick_outcome_rgb(feat_before: EgoFeaturePacket,
                            feat_after: EgoFeaturePacket,
                            p8_thr: float = 0.14,
                            c8_thr: float = 0.10,
                            wrist_hint_ref: Optional[bool] = None) -> Dict:
    """STRICTLY egocentric visual pick-outcome verifier — ZERO `holding_hint` peeking!

    `wrist_hint_ref` is ONLY forwarded as an independent comparison column for offline accuracy auditing.
    """
    _, _, top2_p8, top2_c8 = compute_fine_diff_8x8(
        feat_after, feat_before.dino_patch8x8, feat_before.rgb_grid8x8
    )
    cls_diff = float(1.0 - np.dot(feat_before.dino_cls, feat_after.dino_cls))
    # Pure visual decision: when grasped, the target vanishes from the countertop surface (large local patch/RGB jump)!
    pick_ok_vis = bool((top2_p8 > p8_thr) or (top2_c8 > c8_thr))
    return {
        "pick_ok": pick_ok_vis,
        "evidence": "VISUAL_TARGET_REMOVED" if pick_ok_vis else "SILENT_PICK_MISS_VISUAL_UNCHANGED",
        "top2_patch8_diff": round(top2_p8, 4),
        "top2_rgb8_diff": round(top2_c8, 4),
        "cls_diff": round(cls_diff, 4),
        "wrist_hint_ref": None if wrist_hint_ref is None else bool(wrist_hint_ref),
    }
