"""Embodied AI Step 4: Native `MuJoCo 4.2` Textured Tabletop Contact Push-Transfer & Obstacle Avoidance Arena.

ZERO hand-rolled rigid-body physics, contact, friction, inertia, or Coriolis equations — 100% native
`mj_step`, `mj_inverse`, and native `MuJoCo` offscreen RGB + Depth rendering (`enable_depth_rendering`).

Scene elements:
  - Checker-textured floor + wood/tile-textured tabletop (`z_top = 0.32 m`)
  - Solid high-contrast striped obstacle pillar (`obs_pillar`, `r=0.085 m`) blocking the direct line
    from `start_xy = (0.48, -0.32)` to `goal_xy = (0.48, +0.32)`
  - Movable free-joint cargo puck (`puck`, `mass=0.45 kg`, real Coulomb sliding friction on table)
  - 3-DoF coupled articulated arm (`j0_yaw`, `j1_shld`, `j2_elbw`) with a real-contact end-effector
    pusher tip (`pusher_core`, `r=0.036 m`) + lightweight passive side prongs that nudge/carry the
    puck across the textured table into the goal pad!
  - Native Depth camera (`overview_cam` / `table_cam`) for obstacle proximity measurement + RGB camera
    for frozen `DINOv2-small` visual perception check.

Regime taxonomy (explicit separation of atomic training factors vs UNSEEN multi-factor compositions!):
  - Nominal:
      `R0_Nominal`          : payload=0.35 kg, gains=(1.00, 1.00, 1.00), damping=(0.25, 0.25, 0.20)
  - Atomic factors (learned singly during factor library acquisition):
      `F1_Heavy_2p6kg`      : payload=2.60 kg
      `F2_AsymFade_85_45_70`: gains=(0.85, 0.45, 0.70)
      `F3_Visc_7p2x`        : damping=(1.80, 1.80, 1.44)
  - UNSEEN multi-factor compositions (NEVER seen together during factor learning!):
      `C1_Heavy_Fade`       : F1 + F2  (real multiplicative M/gain cross-term!)
      `C2_Heavy_Damp`       : F1 + F3  (additive inertia + viscous superposition)
      `C3_Triple_Unseen`    : F1 + F2 + F3 (all 3 simultaneously!)
      `C4_Scaled_Unseen`    : payload=1.90 kg (~0.69*F1) + damping=(1.20, 1.20, 0.96) (~0.61*F3)
  - Micro-faults & polarity:
      `R4_PolarityInv`      : gains=(1.00, -1.00, -1.00)
      `R5_MicroLoad_p15`    : payload=0.4025 kg (+15%)
      `R6_MicroWear_15`     : gains=(0.85, 0.85, 0.85) (-15%)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

TABLE_Z = 0.32
L1 = 0.45
L2 = 0.40
SHLD_Z = 0.41
START_XY = np.array([0.48, -0.32], dtype=np.float64)
GOAL_XY = np.array([0.48, 0.32], dtype=np.float64)
OBS_XY = np.array([0.49, 0.00], dtype=np.float64)
OBS_R = 0.082
PUSHER_R = 0.036
PUCK_R = 0.038
PUCK_H = 0.030
PUCK_Z = TABLE_Z + PUCK_H
EE_TABLE_Z = TABLE_Z + 0.044

TAU_LIMITS = np.array([65.0, 85.0, 50.0], dtype=np.float64)

STEP4_XML = f"""
<mujoco model="step4_textured_tabletop_arm3">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81" iterations="50"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <map znear="0.05" zfar="8.0"/>
    <rgba haze="0.12 0.16 0.22 1"/>
  </visual>
  <asset>
    <texture name="tex_floor" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.22 0.25 0.30" rgb2="0.29 0.33 0.39" mark="edge" markrgb="0.18 0.20 0.25"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="6 6" specular="0.12" shininess="0.2"/>

    <texture name="tex_table" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.68 0.56 0.42" rgb2="0.60 0.49 0.36" mark="edge" markrgb="0.46 0.37 0.27"/>
    <material name="mat_table" texture="tex_table" texrepeat="5 6" specular="0.15" shininess="0.25"/>

    <texture name="tex_obs" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.90 0.24 0.20" rgb2="0.95 0.86 0.25"/>
    <material name="mat_obs" texture="tex_obs" texrepeat="3 5" specular="0.25" shininess="0.35"/>

    <texture name="tex_puck" type="2d" builtin="checker" width="64" height="64"
             rgb1="0.16 0.72 0.86" rgb2="0.92 0.96 0.99"/>
    <material name="mat_puck" texture="tex_puck" texrepeat="2 2" specular="0.3"/>
  </asset>
  <default>
    <joint damping="0.25" armature="0.015"/>
    <geom contype="1" conaffinity="1" condim="3" friction="0.42 0.005 0.0001" solref="0.012 1.2" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <light pos="1.4 -1.6 3.0" dir="-0.35 0.45 -0.82" diffuse="0.88 0.86 0.84" specular="0.18 0.18 0.18" attenuation="1 0 0"/>
    <light pos="-1.4 1.8 2.6" dir="0.45 -0.50 -0.75" diffuse="0.42 0.45 0.50" specular="0.06 0.06 0.06"/>

    <camera name="overview_cam" pos="1.28 -1.08 1.24" xyaxes="0.64 0.77 0 -0.44 0.36 0.82" fovy="46"/>
    <!-- Angled forward depth/RGB camera overlooking the textured tabletop corridor -->
    <camera name="depth_cam" pos="0.48 -0.96 0.74" xyaxes="1 0 0 0 0.44 0.90" fovy="52"/>

    <geom name="floor" type="plane" size="3 3 0.1" material="mat_floor" contype="1" conaffinity="1"/>

    <!-- Textured Tabletop Workspace (only enabled in tabletop contact task!) -->
    <body name="table_body" pos="0.52 0.0 {TABLE_Z - 0.025}">
      <geom name="table_top" type="box" size="0.44 0.56 0.025" material="mat_table" friction="0.30 0.005 0.0001" contype="1" conaffinity="1"/>
      <geom name="table_leg_1" type="cylinder" pos="0.34  0.46 -0.15" size="0.03 0.15" rgba="0.25 0.27 0.32 1" contype="0" conaffinity="0"/>
      <geom name="table_leg_2" type="cylinder" pos="0.34 -0.46 -0.15" size="0.03 0.15" rgba="0.25 0.27 0.32 1" contype="0" conaffinity="0"/>
      <geom name="table_leg_3" type="cylinder" pos="-0.34  0.46 -0.15" size="0.03 0.15" rgba="0.25 0.27 0.32 1" contype="0" conaffinity="0"/>
      <geom name="table_leg_4" type="cylinder" pos="-0.34 -0.46 -0.15" size="0.03 0.15" rgba="0.25 0.27 0.32 1" contype="0" conaffinity="0"/>
    </body>

    <!-- Visual goal pad (no collision!) & start pad -->
    <geom name="start_pad" type="cylinder" pos="{START_XY[0]} {START_XY[1]} {TABLE_Z + 0.002}" size="0.095 0.002"
          rgba="0.22 0.55 0.92 0.55" contype="0" conaffinity="0"/>
    <geom name="goal_pad" type="cylinder" pos="{GOAL_XY[0]} {GOAL_XY[1]} {TABLE_Z + 0.002}" size="0.115 0.002"
          rgba="0.18 0.85 0.42 0.65" contype="0" conaffinity="0"/>

    <!-- Solid high-contrast striped obstacle pillar (REAL MuJoCo collision hazard!) -->
    <body name="obs_pillar_body" pos="{OBS_XY[0]} {OBS_XY[1]} {TABLE_Z + 0.14}">
      <geom name="obs_pillar" type="cylinder" size="{OBS_R} 0.14" material="mat_obs" contype="2" conaffinity="2"/>
    </body>

    <!-- Movable free-joint tabletop puck (real Coulomb sliding friction + cradle contact!) -->
    <body name="puck" pos="{START_XY[0]} {START_XY[1]} {PUCK_Z}">
      <freejoint name="puck_free"/>
      <geom name="puck_geom" type="cylinder" size="{PUCK_R} {PUCK_H}" mass="0.35" material="mat_puck"
            friction="0.24 0.005 0.0001" contype="4" conaffinity="7"/>
    </body>

    <!-- Fixed pedestal + 3-DoF coupled articulated arm -->
    <body name="pedestal" pos="0 0 0">
      <geom name="base_cyl" type="cylinder" pos="0 0 0.16" size="0.13 0.16" rgba="0.24 0.28 0.34 1" contype="0" conaffinity="0"/>

      <body name="turret" pos="0 0 0.34">
        <joint name="j0_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8" limited="true" damping="0.25" armature="0.02"/>
        <geom name="turret_geom" type="cylinder" size="0.085 0.07" mass="0.80" rgba="0.20 0.48 0.80 1" contype="0" conaffinity="0"/>

        <body name="upper_arm" pos="0 0 0.07">
          <joint name="j1_shld" type="hinge" axis="0 1 0" range="-2.2 2.2" limited="true" damping="0.25" armature="0.02"/>
          <geom name="upper_geom" type="capsule" fromto="0 0 0 {L1} 0 0" size="0.040" mass="0.65" rgba="0.22 0.56 0.90 1" contype="0" conaffinity="0"/>
          <geom name="j1_pin" type="cylinder" size="0.052 0.058" euler="1.5708 0 0" mass="0" rgba="0.16 0.20 0.25 1" contype="0" conaffinity="0"/>

          <body name="forearm" pos="{L1} 0 0">
            <joint name="j2_elbw" type="hinge" axis="0 1 0" range="-2.4 2.4" limited="true" damping="0.20" armature="0.015"/>
            <geom name="fore_geom" type="capsule" fromto="0 0 0 {L2} 0 0" size="0.032" mass="0.45" rgba="0.34 0.72 0.95 1" contype="0" conaffinity="0"/>
            <geom name="j2_pin" type="cylinder" size="0.044 0.050" euler="1.5708 0 0" mass="0" rgba="0.16 0.20 0.25 1" contype="0" conaffinity="0"/>

            <!-- Variable-mass tip payload + self-leveling passive 6-post contact cradle around the puck -->
            <body name="payload" pos="{L2} 0 0">
              <geom name="payload_geom" type="box" pos="0 0 0.088" size="0.040 0.040 0.024" mass="0.35" rgba="0.92 0.92 0.94 1"
                    contype="2" conaffinity="2"/>
              <body name="level_cradle" pos="0 0 0">
                <joint name="j_level" type="hinge" axis="0 1 0" range="-3.0 3.0" damping="0.15" armature="0.003"/>
                <geom name="cradle_hub" type="cylinder" pos="0 0 0.046" size="0.070 0.006" mass="0.02"
                      rgba="0.96 0.62 0.16 1" contype="2" conaffinity="2"/>
                <geom name="pusher_tip" type="capsule" fromto=" 0.068  0.000 -0.028  0.068  0.000 0.042" size="0.007" mass="0.008"
                      rgba="0.96 0.62 0.16 1" friction="0.18 0.005 0.0001" solref="0.025 1.8" contype="6" conaffinity="6"/>
                <geom name="cradle_1"   type="capsule" fromto=" 0.034  0.059 -0.028  0.034  0.059 0.042" size="0.007" mass="0.008"
                      rgba="0.96 0.62 0.16 1" friction="0.18 0.005 0.0001" solref="0.025 1.8" contype="6" conaffinity="6"/>
                <geom name="cradle_2"   type="capsule" fromto="-0.034  0.059 -0.028 -0.034  0.059 0.042" size="0.007" mass="0.008"
                      rgba="0.96 0.62 0.16 1" friction="0.18 0.005 0.0001" solref="0.025 1.8" contype="6" conaffinity="6"/>
                <geom name="cradle_3"   type="capsule" fromto="-0.068  0.000 -0.028 -0.068  0.000 0.042" size="0.007" mass="0.008"
                      rgba="0.96 0.62 0.16 1" friction="0.18 0.005 0.0001" solref="0.025 1.8" contype="6" conaffinity="6"/>
                <geom name="cradle_4"   type="capsule" fromto="-0.034 -0.059 -0.028 -0.034 -0.059 0.042" size="0.007" mass="0.008"
                      rgba="0.96 0.62 0.16 1" friction="0.18 0.005 0.0001" solref="0.025 1.8" contype="6" conaffinity="6"/>
                <geom name="cradle_5"   type="capsule" fromto=" 0.034 -0.059 -0.028  0.034 -0.059 0.042" size="0.007" mass="0.008"
                      rgba="0.96 0.62 0.16 1" friction="0.18 0.005 0.0001" solref="0.025 1.8" contype="6" conaffinity="6"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="m0" joint="j0_yaw"  gear="1" ctrllimited="true" ctrlrange="-65 65"/>
    <motor name="m1" joint="j1_shld" gear="1" ctrllimited="true" ctrlrange="-85 85"/>
    <motor name="m2" joint="j2_elbw" gear="1" ctrllimited="true" ctrlrange="-50 50"/>
    <position name="m_level" joint="j_level" kp="25" kv="2.5" ctrllimited="true" ctrlrange="-3.0 3.0"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class Step4Regime:
    name: str
    payload_mass: float
    gains: tuple[float, float, float]
    damping: tuple[float, float, float]
    payload_rgba: tuple[float, float, float, float]
    fore_rgba: tuple[float, float, float, float] = (0.34, 0.72, 0.95, 1.0)
    is_composition: bool = False


STEP4_REGIMES = {
    "R0_Nominal":           Step4Regime("R0_Nominal",           0.35,   (1.00,  1.00,  1.00), (0.25, 0.25, 0.20), (0.92, 0.92, 0.94, 1.0)),
    # Atomic training factors (seen singly!)
    "F1_Heavy_2p6kg":       Step4Regime("F1_Heavy_2p6kg",       2.60,   (1.00,  1.00,  1.00), (0.25, 0.25, 0.20), (0.18, 0.20, 0.24, 1.0)),
    "F2_AsymFade_85_45_70": Step4Regime("F2_AsymFade_85_45_70", 0.35,   (0.85,  0.45,  0.70), (0.25, 0.25, 0.20), (0.92, 0.92, 0.94, 1.0), fore_rgba=(0.95, 0.56, 0.22, 1.0)),
    "F3_Visc_7p2x":         Step4Regime("F3_Visc_7p2x",         0.35,   (1.00,  1.00,  1.00), (1.80, 1.80, 1.44), (0.52, 0.36, 0.24, 1.0)),
    # UNSEEN Multi-Factor Compositions (NEVER seen together during factor learning!)
    "C1_Heavy_Fade":        Step4Regime("C1_Heavy_Fade",        2.60,   (0.85,  0.45,  0.70), (0.25, 0.25, 0.20), (0.30, 0.16, 0.36, 1.0), fore_rgba=(0.95, 0.56, 0.22, 1.0), is_composition=True),
    "C2_Heavy_Damp":        Step4Regime("C2_Heavy_Damp",        2.60,   (1.00,  1.00,  1.00), (1.80, 1.80, 1.44), (0.26, 0.22, 0.16, 1.0), is_composition=True),
    "C3_Triple_Unseen":     Step4Regime("C3_Triple_Unseen",     2.60,   (0.85,  0.45,  0.70), (1.80, 1.80, 1.44), (0.62, 0.18, 0.44, 1.0), fore_rgba=(0.95, 0.56, 0.22, 1.0), is_composition=True),
    "C4_Scaled_Unseen":     Step4Regime("C4_Scaled_Unseen",     1.90,   (1.00,  1.00,  1.00), (1.20, 1.20, 0.96), (0.42, 0.38, 0.32, 1.0), is_composition=True),
    # Polarity & Micro-fault regimes
    "R4_PolarityInv":       Step4Regime("R4_PolarityInv",       0.35,   (1.00, -1.00, -1.00), (0.25, 0.25, 0.20), (0.88, 0.24, 0.28, 1.0)),
    "R5_MicroLoad_p15":     Step4Regime("R5_MicroLoad_p15",     0.4025, (1.00,  1.00,  1.00), (0.25, 0.25, 0.20), (0.76, 0.80, 0.88, 1.0)),
    "R6_MicroWear_15":      Step4Regime("R6_MicroWear_15",      0.35,   (0.85,  0.85,  0.85), (0.25, 0.25, 0.20), (0.92, 0.90, 0.72, 1.0)),
}


def arm3_ik_xy_z(x: float, y: float, z: float = EE_TABLE_Z) -> np.ndarray:
    """Exact analytic 3-DoF IK for `(x, y, z)` keeping elbow-up configuration cleanly above tabletop."""
    q0 = math.atan2(y, x)
    r = math.hypot(x, y)
    dz = SHLD_Z - z  # positive downward because +q1 pitches +X toward -Z!
    d = math.hypot(r, dz)
    d = max(0.14, min(L1 + L2 - 0.03, d))
    cos_q2 = max(-1.0, min(1.0, (d * d - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
    q2 = math.acos(cos_q2)  # elbow-up / bent forward (positive pitches forearm down toward table)
    alpha = math.atan2(dz, r)
    beta = math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    q1 = alpha - beta
    return np.array([
        max(-2.7, min(2.7, q0)),
        max(-2.1, min(2.1, q1)),
        max(-2.3, min(2.3, q2)),
    ], dtype=np.float64)


class TexturedTabletopArmEnv:
    """Native `MuJoCo 4.2` textured tabletop arm with real puck contact, solid obstacle & depth camera."""

    SUBSTEPS = 10
    CTRL_DT = SUBSTEPS * 0.002  # 0.02 s (50 Hz)

    def __init__(self, mode: str = "tabletop", q_noise: float = 0.0, qd_noise: float = 0.0,
                 bump_prob: float = 0.0, bump_sigma: float = 2.2, seed: int = 0):
        self.task_mode = mode  # "freespace" (disables puck/pillar contact for pure dynamics) or "tabletop"
        self.model = mujoco.MjModel.from_xml_string(STEP4_XML)
        self.data = mujoco.MjData(self.model)
        self.nom_model = mujoco.MjModel.from_xml_string(STEP4_XML)
        # Pure rigid-body nominal inverse dynamics M0*qdd + C0*qd + g0 (disable ghost contacts in nom_model ONLY!)
        self.nom_model.geom_contype[:] = 0
        self.nom_model.geom_conaffinity[:] = 0
        self.nom_data = mujoco.MjData(self.nom_model)

        self.rng = np.random.default_rng(seed)
        self.q_noise = q_noise
        self.qd_noise = qd_noise
        self.bump_prob = bump_prob
        self.bump_sigma = bump_sigma

        self.payload_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.payload_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "payload_geom")
        self.cradle_gids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm)
            for nm in ("cradle_hub", "pusher_tip", "cradle_1", "cradle_2", "cradle_3", "cradle_4", "cradle_5")
        }
        self.level_qpos_id = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_level")])
        self.pusher_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_tip")
        self.fore_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fore_geom")
        self.obs_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obs_pillar")
        self.puck_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        self.puck_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "puck_geom")
        self.table_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        self.j_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in ("j0_yaw", "j1_shld", "j2_elbw")]
        self.dof_ids = np.array([int(self.model.jnt_dofadr[j]) for j in self.j_ids], dtype=np.int32)
        self.qpos_ids = np.array([int(self.model.jnt_qposadr[j]) for j in self.j_ids], dtype=np.int32)
        self.puck_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "puck_free")])
        self.puck_qvel_adr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "puck_free")])

        if mode == "freespace":
            for gid in (self.obs_gid, self.puck_gid, self.table_gid, self.payload_gid, *self.cradle_gids):
                self.model.geom_contype[gid] = 0
                self.model.geom_conaffinity[gid] = 0

        self.regime = STEP4_REGIMES["R0_Nominal"]
        self._last_obs: dict | None = None
        self._renderer: mujoco.Renderer | None = None
        self._depth_renderer: mujoco.Renderer | None = None
        self.reset("R0_Nominal")

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._depth_renderer is not None:
            self._depth_renderer.close()
            self._depth_renderer = None

    def set_regime(self, name: str):
        r = STEP4_REGIMES[name]
        self.regime = r
        self.model.body_mass[self.payload_bid] = r.payload_mass
        for i, d in enumerate(self.dof_ids):
            self.model.dof_damping[d] = r.damping[i]
        mujoco.mj_setConst(self.model, self.data)
        self.model.geom_rgba[self.payload_gid] = r.payload_rgba
        self.model.geom_rgba[self.fore_gid] = r.fore_rgba

    def set_obstacle_pos(self, obs_xy: np.ndarray):
        oid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obs_pillar_body")
        self.model.body_pos[oid, 0] = float(obs_xy[0])
        self.model.body_pos[oid, 1] = float(obs_xy[1])
        mujoco.mj_forward(self.model, self.data)

    def nominal_r0_tau(self, q: np.ndarray, qd: np.ndarray, qdd_des: np.ndarray) -> np.ndarray:
        """Exact native `MuJoCo` `R0` inverse dynamics `M0*qdd_des + C0*qd + g0` (ZERO test regime info!)."""
        self.nom_data.qpos[self.qpos_ids] = q
        self.nom_data.qvel[self.dof_ids] = qd
        self.nom_data.qacc[self.dof_ids] = qdd_des
        self.nom_data.qpos[self.level_qpos_id] = -(float(q[1]) + float(q[2]))
        mujoco.mj_inverse(self.nom_model, self.nom_data)
        return self.nom_data.qfrc_inverse[self.dof_ids].copy()

    def reset(self, regime_name: str = "R0_Nominal", q0: tuple[float, float, float] | None = None,
              puck_xy: np.ndarray | None = None, obs_xy: np.ndarray | None = None) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        self.set_regime(regime_name)
        if obs_xy is not None:
            self.set_obstacle_pos(obs_xy)
        if q0 is None:
            q0_arr = arm3_ik_xy_z(float(START_XY[0]), float(START_XY[1]), EE_TABLE_Z)
        else:
            q0_arr = np.asarray(q0, dtype=np.float64)
        self.data.qpos[self.qpos_ids] = q0_arr
        self.data.qvel[self.dof_ids] = 0.0
        self.data.qpos[self.level_qpos_id] = -(q0_arr[1] + q0_arr[2])
        self.data.ctrl[3] = -(q0_arr[1] + q0_arr[2])

        # Place free-joint puck on tabletop cleanly inside the passive 4-bar cradle!
        px, py = (float(START_XY[0]), float(START_XY[1])) if puck_xy is None else (float(puck_xy[0]), float(puck_xy[1]))
        adr = self.puck_qpos_adr
        self.data.qpos[adr:adr + 7] = [px, py, PUCK_Z, 1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.puck_qvel_adr:self.puck_qvel_adr + 6] = 0.0

        mujoco.mj_forward(self.model, self.data)
        self._last_obs = None
        return self.read_state(noisy=False)

    def read_state(self, noisy: bool = True) -> dict:
        q = self.data.qpos[self.qpos_ids].copy()
        qd = self.data.qvel[self.dof_ids].copy()
        if noisy:
            if self.q_noise > 0.0:
                q += self.rng.normal(0.0, self.q_noise, size=3)
            if self.qd_noise > 0.0:
                qd += self.rng.normal(0.0, self.qd_noise, size=3)
        ee = self.data.xpos[self.payload_bid].copy()
        puck = self.data.xpos[self.puck_bid].copy()
        obs_pos = self.data.geom_xpos[self.obs_gid][:2].copy()
        return {"q": q, "qd": qd, "ee": ee, "puck": puck, "obs_xy": obs_pos}

    def check_contacts(self) -> dict:
        obs_hit = False
        puck_hit = False
        table_hit = False
        max_f = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            other = None
            if g1 == self.obs_gid:
                other = g2
            elif g2 == self.obs_gid:
                other = g1
            if other is not None and (other == self.payload_gid or other == self.puck_gid or other in self.cradle_gids):
                obs_hit = True
            if (g1 == self.puck_gid and g2 in self.cradle_gids) or (g2 == self.puck_gid and g1 in self.cradle_gids):
                puck_hit = True
            if (g1 == self.puck_gid and g2 == self.table_gid) or (g2 == self.puck_gid and g1 == self.table_gid):
                table_hit = True
            mujoco.mj_contactForce(self.model, self.data, i, cf)
            fn = abs(float(cf[0]))
            if fn > max_f:
                max_f = fn
        return {"obs_hit": obs_hit, "puck_contact": puck_hit, "table_contact": table_hit, "max_contact_N": max_f}

    def step(self, tau_cmd: np.ndarray) -> tuple[dict, dict]:
        s0 = self._last_obs if self._last_obs is not None else self.read_state(noisy=True)
        tc = np.clip(np.asarray(tau_cmd, dtype=np.float64), -TAU_LIMITS, TAU_LIMITS)
        g = np.asarray(self.regime.gains, dtype=np.float64)
        act_tau = tc * g

        bumped = False
        if self.bump_prob > 0.0 and self.rng.random() < self.bump_prob:
            act_tau = act_tau + self.rng.normal(0.0, self.bump_sigma, size=3)
            bumped = True

        self.data.ctrl[:3] = act_tau
        obs_hit_any = False
        puck_contact_any = False
        max_cn = 0.0
        for _ in range(self.SUBSTEPS):
            # Self-leveling palletizer wrist keeps the 6-post cradle parallel to the tabletop
            self.data.ctrl[3] = float(-(self.data.qpos[self.qpos_ids[1]] + self.data.qpos[self.qpos_ids[2]]))
            mujoco.mj_step(self.model, self.data)
            if self.task_mode == "tabletop":
                cc = self.check_contacts()
                obs_hit_any = obs_hit_any or cc["obs_hit"]
                puck_contact_any = puck_contact_any or cc["puck_contact"]
                if cc["max_contact_N"] > max_cn:
                    max_cn = cc["max_contact_N"]
        s1 = self.read_state(noisy=True)
        self._last_obs = s1
        qdd_est = (s1["qd"] - s0["qd"]) / self.CTRL_DT
        obs_dist = float(np.linalg.norm(s1["ee"][:2] - s1["obs_xy"])) - (OBS_R + 0.075)
        return s1, {
            "qdd": qdd_est,
            "tau_cmd": tc,
            "tau_peak": float(np.max(np.abs(tc))),
            "bumped": bumped,
            "obs_hit": obs_hit_any,
            "puck_contact": puck_contact_any,
            "max_contact_N": max_cn,
            "obs_clearance_m": obs_dist,
            "payload_kg": float(self.model.body_mass[self.payload_bid]),
        }

    def render_rgb(self, camera: str = "overview_cam", width: int = 320, height: int = 240) -> np.ndarray:
        if self._renderer is None or self._renderer.width != width or self._renderer.height != height:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def render_depth_m(self, camera: str = "depth_cam", width: int = 128, height: int = 96) -> np.ndarray:
        """Return real native `MuJoCo 4.2` metric depth buffer (meters, `width x height`)."""
        if self._depth_renderer is None or self._depth_renderer.width != width or self._depth_renderer.height != height:
            if self._depth_renderer is not None:
                self._depth_renderer.close()
            self._depth_renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._depth_renderer.enable_depth_rendering()
        self._depth_renderer.update_scene(self.data, camera=camera)
        return self._depth_renderer.render().copy()

    def estimate_obs_dist_from_depth(self, width: int = 128, height: int = 96) -> dict:
        """Project native `depth_cam` pixels to 3D world space using exact camera extrinsics/intrinsics,
        segment obstacle pixels above the tabletop (`z > TABLE_Z + 0.045`) near the arm corridor, and
        return estimated `(obs_xy_est, min_depth_m, n_obs_px)`! (Zero privileged `obs_xy` reading!)"""
        depth = self.render_depth_m("depth_cam", width=width, height=height)
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "depth_cam")
        cam_pos = self.data.cam_xpos[cid]
        cam_mat = self.data.cam_xmat[cid].reshape(3, 3)  # columns: right, up, -forward
        fovy = math.radians(float(self.model.cam_fovy[cid]))
        fy = 0.5 * height / math.tan(0.5 * fovy)
        fx = fy
        cx, cy = 0.5 * width, 0.5 * height

        # Subsample every 2 pixels for <0.5 ms CPU back-projection
        u = np.arange(0, width, 2, dtype=np.float64)
        v = np.arange(0, height, 2, dtype=np.float64)
        uu, vv = np.meshgrid(u, v)
        zz = depth[::2, ::2]
        valid = (zz > 0.15) & (zz < 2.2)
        xc = (uu - cx) / fx * zz
        yc = -(vv - cy) / fy * zz
        zc = -zz
        pts_cam = np.stack([xc[valid], yc[valid], zc[valid]], axis=1)
        pts_w = pts_cam @ cam_mat.T + cam_pos
        # Exclude arm pedestal (`x < 0.25`) and tabletop (`z <= TABLE_Z + 0.055`), isolate pillar band
        ee = self.data.xpos[self.payload_bid]
        in_table = (pts_w[:, 0] > 0.26) & (pts_w[:, 0] < 0.88) & (np.abs(pts_w[:, 1]) < 0.48)
        above_table = (pts_w[:, 2] > TABLE_Z + 0.055) & (pts_w[:, 2] < TABLE_Z + 0.29)
        far_from_ee = np.linalg.norm(pts_w[:, :2] - ee[:2], axis=1) > 0.075
        obs_pts = pts_w[in_table & above_table & far_from_ee]
        if len(obs_pts) < 6:
            return {"found": False, "obs_xy_est": None, "min_dist_m": 1.0, "n_obs_px": int(len(obs_pts))}
        # Isolate obstacle pillar cylinder above tabletop (`z > TABLE_Z + 0.085`), excluding arm links (`x < 0.34`)
        hi_pts = obs_pts[(obs_pts[:, 2] > TABLE_Z + 0.085) & (obs_pts[:, 0] > 0.34)]
        use_pts = hi_pts if len(hi_pts) >= 6 else obs_pts
        c_front = np.median(use_pts[:, :2], axis=0)
        ray = c_front - cam_pos[:2]
        rn = max(1e-6, float(np.linalg.norm(ray)))
        c_est = c_front + (ray / rn) * (OBS_R * 0.65)
        dists = np.linalg.norm(use_pts[:, :2] - ee[:2], axis=1)
        true_obs = self.data.geom_xpos[self.obs_gid][:2]
        return {
            "found": True,
            "obs_xy_est": c_est,
            "min_dist_m": float(np.min(dists)),
            "center_err_m": float(np.linalg.norm(c_est - true_obs)),
            "n_obs_px": int(len(use_pts)),
        }


if __name__ == "__main__":
    env = TexturedTabletopArmEnv(mode="tabletop", seed=0)
    print(f"MuJoCo {mujoco.__version__} | Step 4 Textured Tabletop Arm", flush=True)
    for nm in ("R0_Nominal", "F1_Heavy_2p6kg", "F2_AsymFade_85_45_70", "F3_Visc_7p2x", "C1_Heavy_Fade", "C3_Triple_Unseen"):
        s = env.reset(nm)
        t_nom = env.nominal_r0_tau(s["q"], s["qd"], np.zeros(3))
        print(f"  {nm:21s} | m={env.model.body_mass[env.payload_bid]:.2f}kg | ee={np.round(s['ee'],3)} | puck={np.round(s['puck'],3)} | t_nom={np.round(t_nom,2)}")
    dinfo = env.estimate_obs_dist_from_depth()
    print("Depth obstacle estimate:", dinfo)
    rgb = env.render_rgb("overview_cam", 320, 240)
    print("RGB shape:", rgb.shape, "mean:", round(float(rgb.mean()), 1))
    # Verify real puck contact push!
    env.reset("R0_Nominal")
    contacts = 0
    for k in range(30):
        s = env.read_state(False)
        qt = arm3_ik_xy_z(float(START_XY[0]), float(START_XY[1] + 0.008 * k), EE_TABLE_Z)
        tn = env.nominal_r0_tau(s["q"], s["qd"], np.zeros(3))
        tc = tn + np.array([22.0, 26.0, 14.0]) * (qt - s["q"]) - np.array([2.8, 3.2, 1.8]) * s["qd"]
        sn, inf = env.step(tc)
        contacts += int(inf["puck_contact"])
    print(f"Puck push test: contacts={contacts}/30 | ee={np.round(sn['ee'][:2],3)} | puck={np.round(sn['puck'][:2], 3)} (from {START_XY}) | max_F={inf['max_contact_N']:.2f}N")
    env.close()
