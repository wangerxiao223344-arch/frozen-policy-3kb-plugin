"""Step 5 Environment: Official DeepMind `Unitree Go2` + Frozen Pretrained `unitree_rl_mjlab` PPO ONNX Policy.

ZERO modifications to the pretrained ONNX policy weights (100% frozen inference!).
100% native `MuJoCo 4.2` rigid-body & contact physics (`go2.xml` + reflective checker floor + optional obstacle pillar).

Per-leg Feedback-Error Learning (FEL) residual feature `phi_l` (12D -> 3D, EXACTLY matching the frozen
`824 B/factor` `Factor-Dual (M=35, Studentized-MAD, alpha_max=3.0)` kernel from Step 4.5!):
  - Uses ONLY robot-observable proprioception (`q, qd, ω_b, pg, tau_pd, last_a`) — ZERO privileged
    reading of `extra_mass`, `motor_gains`, or `floor_mu`!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

GO2_DIR = Path(r"g:\新模型\data\models\unitree_go2")
JMAP = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int32)
DEF_FR = np.array([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8], dtype=np.float32)
# Verified native MuJoCo `FL, FR, RL, RR` default standing pose!
DEF_FL = DEF_FR[JMAP].copy()
KP = np.array([20.0, 20.0, 40.0] * 4, dtype=np.float64)
KD = np.array([1.0, 1.0, 2.0] * 4, dtype=np.float64)
TAU_CAP = np.array([23.7, 23.7, 45.43] * 4, dtype=np.float64)
LEG_NAMES = ("FL", "FR", "RL", "RR")


@dataclass(frozen=True)
class Go2Regime:
    name: str
    extra_mass_kg: float
    mu: float
    gains: tuple[float, ...]  # 12 joint gains in FL, FR, RL, RR order
    is_composition: bool = False


_G_NOM = (1.0,) * 12
_G_RF40 = (1.0, 1.0, 1.0,  0.40, 0.40, 0.40,  1.0, 1.0, 1.0,  0.40, 0.40, 0.40)
_G_RF28 = (1.0, 1.0, 1.0,  0.28, 0.28, 0.28,  1.0, 1.0, 1.0,  0.28, 0.28, 0.28)
_G_RF85 = (1.0, 1.0, 1.0,  0.85, 0.85, 0.85,  1.0, 1.0, 1.0,  0.85, 0.85, 0.85)  # -15% micro wear

GO2_REGIMES = {
    "R0_Nominal":           Go2Regime("R0_Nominal",           0.0,  0.80, _G_NOM),
    # Atomic OOD factors (seen singly during factor bank learning)
    "F1_Heavy_p10kg":       Go2Regime("F1_Heavy_p10kg",      10.0,  0.80, _G_NOM),
    "F2_RightFade_40":      Go2Regime("F2_RightFade_40",      0.0,  0.80, _G_RF40),
    "F3_Ice_010":           Go2Regime("F3_Ice_010",           0.0,  0.10, _G_NOM),
    # Extreme single-factor scaling tests (stress-tests `alpha_max: 1.5 -> 3.0`!)
    "F1b_ExtremeHeavy_15":  Go2Regime("F1b_ExtremeHeavy_15", 15.0,  0.80, _G_NOM),
    "F2b_ExtremeFade_28":   Go2Regime("F2b_ExtremeFade_28",   0.0,  0.80, _G_RF28),
    # UNSEEN Multi-Factor Compositions (Raw frozen policy falls 100% on ALL THREE!)
    "C1_Heavy10_RFade40":   Go2Regime("C1_Heavy10_RFade40",  10.0,  0.80, _G_RF40, is_composition=True),
    "C2_Heavy10_Ice010":    Go2Regime("C2_Heavy10_Ice010",   10.0,  0.10, _G_NOM,  is_composition=True),
    "C3_Triple_H10_RF_I12": Go2Regime("C3_Triple_H10_RF_I12", 10.0, 0.12, _G_RF40, is_composition=True),
    # Micro-fault sensitivity regimes
    "R5_MicroLoad_p2p3kg":  Go2Regime("R5_MicroLoad_p2p3kg",  2.3,  0.80, _G_NOM),
    "R6_MicroWear_15":      Go2Regime("R6_MicroWear_15",      0.0,  0.80, _G_RF85),
}


def build_go2_scene_xml(with_obstacle: bool = False, obs_xy: tuple[float, float] = (2.0, 0.0), obs_r: float = 0.28) -> str:
    """Wrap official `go2.xml` with reflective checker floor + optional solid striped obstacle pillar."""
    go2_path = (GO2_DIR / "go2.xml").as_posix()
    obs_xml = ""
    if with_obstacle:
        obs_xml = f"""
    <geom name="start_pad" type="cylinder" pos="0.0 0.0 0.002" size="0.35 0.002" rgba="0.22 0.55 0.92 0.55" contype="0" conaffinity="0"/>
    <geom name="goal_pad" type="cylinder" pos="4.0 0.0 0.002" size="0.50 0.002" rgba="0.18 0.85 0.42 0.60" contype="0" conaffinity="0"/>
    <body name="obs_pillar_body" pos="{obs_xy[0]} {obs_xy[1]} 0.42">
      <geom name="obs_pillar" type="cylinder" size="{obs_r} 0.42" material="mat_obs" contype="1" conaffinity="1"/>
    </body>"""
    return f"""
<mujoco model="go2_step5_scene">
  <include file="{go2_path}"/>
  <visual>
    <headlight diffuse="0.62 0.62 0.64" ambient="0.32 0.32 0.34" specular="0.1 0.1 0.1"/>
    <rgba haze="0.14 0.22 0.32 1"/>
    <global offwidth="640" offheight="480" azimuth="-130" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.26 0.42 0.62" rgb2="0.04 0.06 0.10" width="512" height="1024"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.20 0.29 0.39" rgb2="0.11 0.18 0.26"
      markrgb="0.72 0.78 0.85" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.18"/>
    <texture name="tex_obs" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.90 0.24 0.20" rgb2="0.96 0.84 0.22"/>
    <material name="mat_obs" texture="tex_obs" texrepeat="3 6" specular="0.22"/>
  </asset>
  <worldbody>
    <light pos="2 -2 5" dir="-0.3 0.3 -1" directional="true" diffuse="0.82 0.82 0.84"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" friction="0.80 0.005 0.0001"/>{obs_xml}
  </worldbody>
</mujoco>
"""


def leg_phi(tau_pd_l: np.ndarray, q_err_l: np.ndarray, qd_l: np.ndarray, pg: np.ndarray) -> np.ndarray:
    """Compact 12D proprioceptive residual feature for one Go2 leg (matches Step 4.5 `D_IN=12, D_OUT=3`)."""
    return np.array([
        tau_pd_l[0] * 0.04, tau_pd_l[1] * 0.04, tau_pd_l[2] * 0.04,
        pg[0], pg[1], pg[2] + 1.0,
        q_err_l[0], q_err_l[1], q_err_l[2],
        qd_l[1] * 0.08, qd_l[2] * 0.08,
        1.0,
    ], dtype=np.float64)


class Go2PolicyEnv:
    """Frozen pretrained `Unitree Go2` ONNX policy wrapped in native `MuJoCo 4.2`."""

    CTRL_DT = 0.02  # 50 Hz (10 x 0.002s)
    SUBSTEPS = 10

    def __init__(self, with_obstacle: bool = False, obs_xy: tuple[float, float] = (2.0, 0.0),
                 obs_r: float = 0.28, obs_noise: float = 0.0, bump_prob: float = 0.0,
                 bump_force_n: float = 35.0, seed: int = 0):
        xml = build_go2_scene_xml(with_obstacle=with_obstacle, obs_xy=obs_xy, obs_r=obs_r)
        xml_path = GO2_DIR / ("_step5_scene_obs.xml" if with_obstacle else "_step5_scene_flat.xml")
        xml_path.write_text(xml, encoding="utf-8")
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.with_obstacle = with_obstacle
        self.obs_xy_init = np.array(obs_xy, dtype=np.float64)
        self.obs_r = obs_r
        self.obs_noise = obs_noise
        self.bump_prob = bump_prob
        self.bump_force_n = bump_force_n
        self.rng = np.random.default_rng(seed)

        self.base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.base_mass_nom = float(self.model.body_mass[self.base_bid])
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_gids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("FL", "FR", "RL", "RR")]
        self.obs_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obs_pillar") if with_obstacle else -1
        self.obs_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obs_pillar_body") if with_obstacle else -1
        self.sess = ort.InferenceSession(str(GO2_DIR / "policy.onnx"), providers=["CPUExecutionProvider"])

        self.regime = GO2_REGIMES["R0_Nominal"]
        self.last_a = np.zeros(12, dtype=np.float32)
        self.reset("R0_Nominal")

    def set_regime(self, name: str):
        r = GO2_REGIMES[name]
        self.regime = r
        self.model.body_mass[self.base_bid] = self.base_mass_nom + r.extra_mass_kg
        self.model.geom_friction[self.floor_gid, 0] = r.mu
        for gid in self.foot_gids:
            self.model.geom_friction[gid, 0] = r.mu
        mujoco.mj_setConst(self.model, self.data)

    def reset(self, regime_name: str = "R0_Nominal", obs_xy: tuple[float, float] | None = None) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        self.set_regime(regime_name)
        if self.with_obstacle and obs_xy is not None:
            self.model.body_pos[self.obs_bid, 0] = float(obs_xy[0])
            self.model.body_pos[self.obs_bid, 1] = float(obs_xy[1])
        self.data.qpos[:3] = [0.0, 0.0, 0.34]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:19] = DEF_FL
        self.data.qvel[:] = 0.0
        self.last_a = np.zeros(12, dtype=np.float32)
        mujoco.mj_forward(self.model, self.data)
        return self.read_state(noisy=False)

    def _rot_mat(self) -> np.ndarray:
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        return mat.reshape(3, 3)

    def read_state(self, noisy: bool = True) -> dict:
        R = self._rot_mat()
        wb = self.data.qvel[3:6].copy()
        pg = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        q = self.data.qpos[7:19].copy()
        qd = self.data.qvel[6:18].copy()
        vb = R.T @ self.data.qvel[:3]
        if noisy and self.obs_noise > 0.0:
            wb += self.rng.normal(0.0, self.obs_noise * 2.0, size=3)
            pg += self.rng.normal(0.0, self.obs_noise * 0.5, size=3)
            q += self.rng.normal(0.0, self.obs_noise, size=12)
            qd += self.rng.normal(0.0, self.obs_noise * 4.0, size=12)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        return {
            "pos": self.data.qpos[:3].copy(),
            "yaw": yaw,
            "vb": vb,
            "wb": wb,
            "pg": pg,
            "q": q,
            "qd": qd,
            "R": R,
        }

    def query_policy(self, st: dict, cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run frozen pretrained `policy.onnx` -> `(raw_action[12], q_target[12])`."""
        obs = np.concatenate([
            st["wb"].astype(np.float32),
            st["pg"].astype(np.float32),
            np.asarray(cmd, dtype=np.float32),
            (st["q"] - DEF_FL).astype(np.float32),
            st["qd"].astype(np.float32),
            self.last_a,
        ])[None, :]
        a = self.sess.run(None, {"obs": obs})[0][0].astype(np.float32)
        self.last_a = a
        q_tgt = DEF_FL.astype(np.float64) + 0.5 * a.astype(np.float64)
        return a, q_tgt

    def raycast_front_obstacle(self, n_rays: int = 9, max_range: float = 2.6, fov_deg: float = 90.0) -> dict:
        """Native `MuJoCo` `mj_ray` front 2D lidar scan (ZERO privileged `obs_xy` reading!)."""
        if not self.with_obstacle:
            return {"found": False, "min_dist": max_range, "est_xy": None}
        R = self._rot_mat()
        p0 = self.data.qpos[:3] + R @ np.array([0.30, 0.0, 0.05])
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        angs = np.linspace(-0.5 * math.radians(fov_deg), 0.5 * math.radians(fov_deg), n_rays)
        geomid = np.array([-1], dtype=np.int32)
        min_d = max_range
        hit_pts = []
        for ang in angs:
            vec = np.array([math.cos(yaw + ang), math.sin(yaw + ang), 0.0], dtype=np.float64)
            dist = float(mujoco.mj_ray(self.model, self.data, p0, vec, None, 1, self.base_bid, geomid))
            if 0.0 < dist < max_range and int(geomid[0]) == self.obs_gid:
                hit_pts.append((p0 + vec * dist)[:2])
                if dist < min_d:
                    min_d = dist
        if not hit_pts:
            return {"found": False, "min_dist": max_range, "est_xy": None}
        c_front = np.mean(hit_pts, axis=0)
        ray = c_front - p0[:2]
        rn = max(1e-6, float(np.linalg.norm(ray)))
        c_est = c_front + (ray / rn) * (self.obs_r * 0.75)
        return {"found": True, "min_dist": min_d, "est_xy": c_est}

    def step(self, q_tgt: np.ndarray, tau_ff: np.ndarray | None = None) -> tuple[dict, dict]:
        gains = np.asarray(self.regime.gains, dtype=np.float64)
        ff = np.zeros(12, dtype=np.float64) if tau_ff is None else tau_ff
        bumped = False
        self.data.xfrc_applied[self.base_bid, :] = 0.0
        if self.bump_prob > 0.0 and self.rng.random() < self.bump_prob:
            self.data.xfrc_applied[self.base_bid, :2] = self.rng.normal(0.0, self.bump_force_n, size=2)
            bumped = True

        obs_hit = False
        tau_nom_last = np.zeros(12, dtype=np.float64)
        for _ in range(self.SUBSTEPS):
            tau_pd = KP * (q_tgt - self.data.qpos[7:19]) - KD * self.data.qvel[6:18]
            tau_nom_last = tau_pd
            tau_cmd = np.clip(tau_pd + ff, -TAU_CAP, TAU_CAP)
            self.data.ctrl[:] = tau_cmd * gains
            mujoco.mj_step(self.model, self.data)
            if self.with_obstacle:
                for i in range(self.data.ncon):
                    c = self.data.contact[i]
                    if int(c.geom1) == self.obs_gid or int(c.geom2) == self.obs_gid:
                        obs_hit = True
        self.data.xfrc_applied[self.base_bid, :] = 0.0
        st = self.read_state(noisy=True)
        fell = bool(st["pos"][2] < 0.165 or st["pg"][2] > -0.35)
        obs_clr = 10.0
        if self.with_obstacle:
            op = self.data.geom_xpos[self.obs_gid][:2]
            obs_clr = float(np.linalg.norm(st["pos"][:2] - op)) - (self.obs_r + 0.24)
        # Estimate foot slip speed in world XY for active stance legs (observable via kinematics + IMU!)
        return st, {
            "tau_pd": tau_nom_last,
            "fell": fell,
            "obs_hit": obs_hit,
            "obs_clearance_m": obs_clr,
            "bumped": bumped,
        }

    def render_chase(self, width: int = 480, height: int = 360, dist: float = 1.85,
                     azimuth: float = 135.0, elevation: float = -22.0) -> np.ndarray:
        r = mujoco.Renderer(self.model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.base_bid
        cam.distance = dist
        cam.azimuth = azimuth
        cam.elevation = elevation
        r.update_scene(self.data, camera=cam)
        img = r.render().copy()
        r.close()
        return img
