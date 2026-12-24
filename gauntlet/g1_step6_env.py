"""Step 6 Environment: Official DeepMind `Unitree G1 29-DoF` + Frozen Pretrained `unitree_rl_mjlab` PPO ONNX.

Hard invariants:
  - ZERO modifications to pretrained `policy.onnx` weights (100% frozen 50 Hz inference!).
  - Uses `g1.xml` (29/29 exact joint & `<motor>` actuator match with `policy.onnx` metadata!).
  - WELDS `mj_set_const_safe()` (`assert max|Δqpos| == 0.0 and max|Δqvel| == 0.0`) into `set_regime()`!
  - Native `MuJoCo 4.2` rigid-body contact physics + `mj_ray` front 2D lidar + reflective checker floor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from gauntlet.mujoco_safe_utils import mj_set_const_safe

G1_DIR = Path(r"g:\新模型\data\models\unitree_g1")


@dataclass(frozen=True)
class G1Regime:
    name: str
    extra_torso_kg: float
    mu: float
    right_leg_gain: float = 1.0  # scales joints 6..11 (right leg 6 DoF)
    left_leg_gain: float = 1.0   # scales joints 0..5  (left leg 6 DoF)
    is_composition: bool = False


G1_REGIMES = {
    "R0_Nominal":           G1Regime("R0_Nominal",            0.0, 0.80, 1.00, 1.00),
    # Atomic OOD factors (seen singly during factor bank acquisition)
    "F1_Backpack_p8kg":     G1Regime("F1_Backpack_p8kg",      8.0, 0.80, 1.00, 1.00),
    "F2_RightLegFade_55":   G1Regime("F2_RightLegFade_55",    0.0, 0.80, 0.55, 1.00),
    "F3_Ice_020":           G1Regime("F3_Ice_020",            0.0, 0.20, 1.00, 1.00),
    # Extreme unseen single-factor scaling
    "F1b_ExtremePack_12":   G1Regime("F1b_ExtremePack_12",   12.0, 0.80, 1.00, 1.00),
    "F2b_ExtremeFade_40":   G1Regime("F2b_ExtremeFade_40",    0.0, 0.80, 0.40, 1.00),
    # Unseen multi-factor compositions
    "C1_Pack8_RFade55":     G1Regime("C1_Pack8_RFade55",      8.0, 0.80, 0.55, 1.00, True),
    "C2_Pack8_Ice020":      G1Regime("C2_Pack8_Ice020",       8.0, 0.20, 1.00, 1.00, True),
    "C1m_Pack5_RFade70":    G1Regime("C1m_Pack5_RFade70",     5.0, 0.80, 0.70, 1.00, True),
    "C2m_Pack5_Ice028":     G1Regime("C2m_Pack5_Ice028",      5.0, 0.28, 1.00, 1.00, True),
    "C3mw_P5_RF68_I30":     G1Regime("C3mw_P5_RF68_I30",      5.0, 0.30, 0.68, 1.00, True),
    "C3mw_Ext_P8_RF55_I20": G1Regime("C3mw_Ext_P8_RF55_I20",  8.0, 0.20, 0.55, 1.00, True),
    # Micro-fault sensitivity regimes
    "M_Load_p5pct":         G1Regime("M_Load_p5pct",          1.67, 0.80, 1.00, 1.00),
    "M_Load_p10pct":        G1Regime("M_Load_p10pct",         3.33, 0.80, 1.00, 1.00),
    "M_Load_p15pct":        G1Regime("M_Load_p15pct",         5.00, 0.80, 1.00, 1.00),
    "M_Load_p25pct":        G1Regime("M_Load_p25pct",         8.34, 0.80, 1.00, 1.00),
    "M_Wear_m5pct":         G1Regime("M_Wear_m5pct",          0.0,  0.80, 0.95, 1.00),
    "M_Wear_m10pct":        G1Regime("M_Wear_m10pct",         0.0,  0.80, 0.90, 1.00),
    "M_Wear_m15pct":        G1Regime("M_Wear_m15pct",         0.0,  0.80, 0.85, 1.00),
    "M_Wear_m25pct":        G1Regime("M_Wear_m25pct",         0.0,  0.80, 0.75, 1.00),
    "M_Wear_m45pct":        G1Regime("M_Wear_m45pct",         0.0,  0.80, 0.55, 1.00),
}


G1_TORQUE_CAPS = [
    88.0, 139.0, 88.0, 139.0, 50.0, 50.0,
    88.0, 139.0, 88.0, 139.0, 50.0, 50.0,
    88.0, 50.0, 50.0,
    25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
    25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
]
G1_MJLAB_ARMATURE = [
    0.01018, 0.02510, 0.01018, 0.02510, 0.00722, 0.00722,
    0.01018, 0.02510, 0.01018, 0.02510, 0.00722, 0.00722,
    0.01018, 0.00722, 0.00722,
    0.00361, 0.00361, 0.00361, 0.00361, 0.00361, 0.00425, 0.00425,
    0.00361, 0.00361, 0.00361, 0.00361, 0.00361, 0.00425, 0.00425,
]


def _g1_motor_actuators_xml(joint_names: list[str]) -> str:
    rows = []
    for nm, cap in zip(joint_names, G1_TORQUE_CAPS):
        rows.append(f'    <motor name="{nm}" joint="{nm}" gear="1" ctrllimited="true" ctrlrange="{-cap} {cap}"/>')
    return "\n  <actuator>\n" + "\n".join(rows) + "\n  </actuator>"


def build_g1_scene_xml(joint_names: list[str], with_obstacle: bool = False,
                       obs_xy: tuple[float, float] = (2.2, 0.0), obs_r: float = 0.28) -> str:
    """Wrap `g1_mjlab.xml` with 29 PURE TORQUE `<motor>` actuators (NO `<position kp=500>` bug!)."""
    g1_path = (G1_DIR / "g1_mjlab.xml").as_posix()
    obs_xml = ""
    if with_obstacle:
        obs_xml = f"""
    <geom name="start_pad" type="cylinder" pos="0.0 0.0 0.002" size="0.35 0.002" rgba="0.22 0.55 0.92 0.55" contype="0" conaffinity="0"/>
    <geom name="goal_pad" type="cylinder" pos="4.0 0.0 0.002" size="0.55 0.002" rgba="0.18 0.85 0.42 0.60" contype="0" conaffinity="0"/>
    <body name="obs_pillar_body" pos="{obs_xy[0]} {obs_xy[1]} 0.65">
      <geom name="obs_pillar" type="cylinder" size="{obs_r} 0.65" material="mat_obs" contype="1" conaffinity="1"/>
    </body>"""
    return f"""
<mujoco model="g1_step6_scene">
  <include file="{g1_path}"/>
  <option timestep="0.002" integrator="implicitfast" iterations="50" impratio="1.0"/>
  <visual>
    <headlight diffuse="0.62 0.62 0.64" ambient="0.34 0.34 0.36" specular="0.12 0.12 0.12"/>
    <rgba haze="0.14 0.22 0.32 1"/>
    <global offwidth="640" offheight="480" azimuth="-130" elevation="-16"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.24 0.39 0.58" rgb2="0.04 0.06 0.10" width="512" height="1024"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.19 0.27 0.36" rgb2="0.11 0.17 0.25"
      markrgb="0.72 0.78 0.85" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.18"/>
    <texture name="tex_obs" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.90 0.24 0.20" rgb2="0.96 0.84 0.22"/>
    <material name="mat_obs" texture="tex_obs" texrepeat="3 6" specular="0.22"/>
  </asset>
  <worldbody>
    <light pos="2 -3 6" dir="-0.3 0.3 -1" directional="true" diffuse="0.85 0.85 0.88"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" friction="0.80 0.005 0.0001"/>{obs_xml}
  </worldbody>{_g1_motor_actuators_xml(joint_names)}
</mujoco>
"""


def g1_leg_phi(q_tgt_l: np.ndarray, q_l: np.ndarray, qd_l: np.ndarray, pg: np.ndarray) -> np.ndarray:
    """Compact 12D proprioceptive basis per leg (6-DoF leg compressed symmetrically -> 6 outputs!)."""
    # Use hip_pitch, hip_roll, knee, ankle_pitch + velocities + gravity pitch/roll + bias = 12D!
    return np.array([
        q_tgt_l[0], q_tgt_l[1], q_tgt_l[3], q_tgt_l[4],
        q_l[0], q_l[1], q_l[3], q_l[4],
        qd_l[3] * 0.1, qd_l[4] * 0.1,
        pg[0] + pg[1], 1.0,
    ], dtype=np.float64)


class G1PolicyEnv:
    """Frozen pretrained `Unitree G1 29-DoF` ONNX locomotion policy in native `MuJoCo 4.2`."""

    CTRL_DT = 0.02  # 50 Hz (10 x 0.002 s)
    SUBSTEPS = 10
    GAIT_PERIOD = 0.60

    def __init__(self, with_obstacle: bool = False, obs_xy: tuple[float, float] = (2.2, 0.0),
                 obs_r: float = 0.28, obs_noise: float = 0.0, bump_prob: float = 0.0,
                 bump_force_n: float = 45.0, seed: int = 0):
        self.sess = ort.InferenceSession(str(G1_DIR / "policy.onnx"), providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.joint_names = meta["joint_names"].split(",")
        self.kp = np.array([float(x) for x in meta["joint_stiffness"].split(",")], dtype=np.float64)
        self.kd = np.array([float(x) for x in meta["joint_damping"].split(",")], dtype=np.float64)
        self.default_q = np.array([float(x) for x in meta["default_joint_pos"].split(",")], dtype=np.float64)
        self.action_scale = np.array([float(x) for x in meta["action_scale"].split(",")], dtype=np.float64)
        self.tau_cap = np.asarray(G1_TORQUE_CAPS, dtype=np.float64)

        xml = build_g1_scene_xml(self.joint_names, with_obstacle=with_obstacle, obs_xy=obs_xy, obs_r=obs_r)
        xml_path = G1_DIR / ("_step6_scene_obs.xml" if with_obstacle else "_step6_scene_flat.xml")
        xml_path.write_text(xml, encoding="utf-8")
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.dof_armature[6:35] = np.asarray(G1_MJLAB_ARMATURE, dtype=np.float64)
        self.data = mujoco.MjData(self.model)
        self.with_obstacle = with_obstacle
        self.obs_r = obs_r
        self.obs_noise = obs_noise
        self.bump_prob = bump_prob
        self.bump_force_n = bump_force_n
        self.rng = np.random.default_rng(seed)

        # Verify 29/29 exact joint/actuator alignment with `policy.onnx`
        mj_j = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                for i in range(self.model.njnt) if self.model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
        mj_a = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.model.nu)]
        assert mj_j == self.joint_names and mj_a == self.joint_names, "G1 joint/actuator mismatch!"

        self.pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.torso_mass_nom = float(self.model.body_mass[self.torso_bid])
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        lf_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        rf_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.left_foot_gids = [i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == lf_bid and self.model.geom_contype[i] > 0]
        self.right_foot_gids = [i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == rf_bid and self.model.geom_contype[i] > 0]
        self.obs_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obs_pillar") if with_obstacle else -1
        self.obs_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obs_pillar_body") if with_obstacle else -1

        self.regime = G1_REGIMES["R0_Nominal"]
        self.gains = np.ones(29, dtype=np.float64)
        self.last_a = np.zeros(29, dtype=np.float32)
        self.step_count = 0
        self.reset("R0_Nominal")

    def set_regime(self, name: str):
        """SAFE mid-episode mass/friction/gain switch (`mj_set_const_safe` + `assert Δqpos == 0.0`)!"""
        r = G1_REGIMES[name] if isinstance(name, str) else name
        self.regime = r
        self.gains = np.ones(29, dtype=np.float64)
        self.gains[0:6] = r.left_leg_gain
        self.gains[6:12] = r.right_leg_gain
        self.model.body_mass[self.torso_bid] = self.torso_mass_nom + r.extra_torso_kg
        self.model.geom_friction[self.floor_gid, 0] = r.mu
        for gid in self.left_foot_gids + self.right_foot_gids:
            self.model.geom_friction[gid, 0] = r.mu
        mj_set_const_safe(self.model, self.data, verify_zero=True)

    def reset(self, regime_name: str = "R0_Nominal", obs_xy: tuple[float, float] | None = None) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [0.0, 0.0, 0.785]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:36] = self.default_q
        self.data.qvel[:] = 0.0
        self.last_a = np.zeros(29, dtype=np.float32)
        self.step_count = 0
        if self.with_obstacle and obs_xy is not None:
            self.model.body_pos[self.obs_bid, 0] = float(obs_xy[0])
            self.model.body_pos[self.obs_bid, 1] = float(obs_xy[1])
        self.set_regime(regime_name)
        return self.read_state(noisy=False)

    def _rot_mat(self) -> np.ndarray:
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        return mat.reshape(3, 3)

    def read_state(self, noisy: bool = True) -> dict:
        R = self._rot_mat()
        wb = self.data.qvel[3:6].copy()
        pg = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        q = self.data.qpos[7:36].copy()
        qd = self.data.qvel[6:35].copy()
        vb = R.T @ self.data.qvel[:3]
        if noisy and self.obs_noise > 0.0:
            wb += self.rng.normal(0.0, self.obs_noise * 2.0, size=3)
            pg += self.rng.normal(0.0, self.obs_noise * 0.5, size=3)
            q += self.rng.normal(0.0, self.obs_noise, size=29)
            qd += self.rng.normal(0.0, self.obs_noise * 4.0, size=29)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        return {"pos": self.data.qpos[:3].copy(), "yaw": yaw, "vb": vb, "wb": wb, "pg": pg, "q": q, "qd": qd, "R": R}

    def query_policy(self, st: dict, cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = self.step_count * self.CTRL_DT
        ph_arg = 2.0 * math.pi * ((t % self.GAIT_PERIOD) / self.GAIT_PERIOD)
        phase = np.array([math.sin(ph_arg), math.cos(ph_arg)], dtype=np.float32)
        obs = np.concatenate([
            st["wb"].astype(np.float32),
            st["pg"].astype(np.float32),
            np.asarray(cmd, dtype=np.float32),
            phase,
            (st["q"] - self.default_q).astype(np.float32),
            st["qd"].astype(np.float32),
            self.last_a,
        ])[None, :]
        a = self.sess.run(None, {"obs": obs})[0][0].astype(np.float32)
        self.last_a = a
        q_tgt = self.default_q + self.action_scale * a.astype(np.float64)
        return a, q_tgt

    def foot_contact_forces(self, cf_buf: np.ndarray) -> np.ndarray:
        """Binary/normal contact force readout `[left_N, right_N]` from native MuJoCo solver."""
        fn = np.zeros(2, dtype=np.float64)
        lf_set = set(self.left_foot_gids)
        rf_set = set(self.right_foot_gids)
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 != self.floor_gid and g2 != self.floor_gid:
                continue
            other = g2 if g1 == self.floor_gid else g1
            if other in lf_set:
                mujoco.mj_contactForce(self.model, self.data, ci, cf_buf)
                fn[0] += abs(float(cf_buf[0]))
            elif other in rf_set:
                mujoco.mj_contactForce(self.model, self.data, ci, cf_buf)
                fn[1] += abs(float(cf_buf[0]))
        return fn

    def raycast_front_obstacle(self, n_rays: int = 9, max_range: float = 2.8, fov_deg: float = 100.0) -> dict:
        if not self.with_obstacle:
            return {"found": False, "min_dist": max_range, "est_xy": None}
        R = self._rot_mat()
        p0 = self.data.qpos[:3] + R @ np.array([0.16, 0.0, 0.20])
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        angs = np.linspace(-0.5 * math.radians(fov_deg), 0.5 * math.radians(fov_deg), n_rays)
        geomid = np.array([-1], dtype=np.int32)
        min_d = max_range
        hit_pts = []
        for ang in angs:
            vec = np.array([math.cos(yaw + ang), math.sin(yaw + ang), 0.0], dtype=np.float64)
            dist = float(mujoco.mj_ray(self.model, self.data, p0, vec, None, 1, self.pelvis_bid, geomid))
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
        ff = np.zeros(29, dtype=np.float64) if tau_ff is None else tau_ff
        bumped = False
        self.data.xfrc_applied[self.torso_bid, :] = 0.0
        if self.bump_prob > 0.0 and self.rng.random() < self.bump_prob:
            self.data.xfrc_applied[self.torso_bid, :2] = self.rng.normal(0.0, self.bump_force_n, size=2)
            bumped = True

        obs_hit = False
        tau_pd_last = np.zeros(29, dtype=np.float64)
        for _ in range(self.SUBSTEPS):
            tau_pd = self.kp * (q_tgt - self.data.qpos[7:36]) - self.kd * self.data.qvel[6:35]
            tau_pd_last = tau_pd
            tau_cmd = np.clip(tau_pd + ff, -self.tau_cap, self.tau_cap)
            self.data.ctrl[:] = tau_cmd * self.gains
            mujoco.mj_step(self.model, self.data)
            if self.with_obstacle:
                for i in range(self.data.ncon):
                    c = self.data.contact[i]
                    if int(c.geom1) == self.obs_gid or int(c.geom2) == self.obs_gid:
                        obs_hit = True
        self.data.xfrc_applied[self.torso_bid, :] = 0.0
        self.step_count += 1
        st = self.read_state(noisy=True)
        fell = bool(st["pos"][2] < 0.48 or st["pg"][2] > -0.45)
        obs_clr = 10.0
        if self.with_obstacle:
            op = self.data.geom_xpos[self.obs_gid][:2]
            obs_clr = float(np.linalg.norm(st["pos"][:2] - op)) - (self.obs_r + 0.24)
        return st, {
            "tau_pd": tau_pd_last,
            "fell": fell,
            "obs_hit": obs_hit,
            "obs_clearance_m": obs_clr,
            "bumped": bumped,
        }

    def render_chase(self, width: int = 480, height: int = 360, dist: float = 2.6,
                     azimuth: float = 135.0, elevation: float = -16.0) -> np.ndarray:
        r = mujoco.Renderer(self.model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.pelvis_bid
        cam.distance = dist
        cam.azimuth = azimuth
        cam.elevation = elevation
        r.update_scene(self.data, camera=cam)
        img = r.render().copy()
        r.close()
        return img
