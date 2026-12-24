"""Minimal White-Box Native `MuJoCo 4.2` 3-DoF Coupled Articulated Arm Arena.

ZERO hand-rolled rigid-body physics, gravity, inertia, or Coriolis equations — 100% native `mj_step`
and `mj_inverse` / `qfrc_bias` (`C(q,qd)qd + g(q)`).

Arm topology (real gravity + Coriolis + inertial coupling!):
  - `j0_yaw`  : vertical shoulder turret yaw (`axis="0 0 1"`)
  - `j1_shld` : shoulder pitch (`axis="0 1 0"`, upper-arm length `L1=0.45 m`)
  - `j2_elbw` : elbow pitch (`axis="0 1 0"`, forearm length `L2=0.40 m`)
  - `payload` : tip cargo block (`body_mass` changed live + `mj_setConst`!)

Test regimes deliberately use ODD, UNSEEN magnitudes (zero coincidence with generic `0.5 / swap` hypotheses!):
  - `R0_Nominal`          : `payload=0.35 kg`, gains `[1.00, 1.00, 1.00]`, damping `0.25`
  - `R1_Heavy_3p2kg`      : `payload=3.20 kg` (~9.1x payload, ~3.4x tip inertia & gravity torque!), gains `[1.0, 1.0, 1.0]`
  - `R2_AsymFade_38_71`   : `payload=0.35 kg`, gains `[0.88, 0.38, 0.71]` (62% shoulder & 29% elbow fade!)
  - `R3_Visc8x_Load2p1`   : `payload=2.10 kg`, joint damping `2.00` (8x viscous friction!), gains `[1.0, 1.0, 1.0]`
  - `R4_PolarityInv_j1j2` : `payload=0.35 kg`, shoulder/elbow polarity flipped `[1.0, -1.0, -1.0]` (cable reverse!)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

ARM3_XML = """
<mujoco model="whitebox_arm3_arena">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81" iterations="50"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <rgba haze="0.14 0.17 0.22 1"/>
  </visual>
  <default>
    <joint damping="0.25" armature="0.015"/>
    <geom contype="1" conaffinity="1" condim="3" rgba="0.72 0.75 0.80 1"/>
  </default>
  <worldbody>
    <light pos="1.5 -2.2 3.2" dir="-0.4 0.6 -0.8" diffuse="0.80 0.80 0.82" specular="0.12 0.12 0.12" attenuation="1 0 0"/>
    <light pos="-1.8 2.0 2.8" dir="0.5 -0.5 -0.7" diffuse="0.40 0.42 0.46" specular="0.05 0.05 0.05"/>
    <camera name="overview_cam" pos="1.25 -1.45 1.15" xyaxes="0.76 0.65 0 -0.26 0.30 0.92" fovy="46"/>

    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.82 0.84 0.87 1"/>

    <!-- Fixed pedestal base -->
    <body name="pedestal" pos="0 0 0">
      <geom name="base_cyl" type="cylinder" pos="0 0 0.16" size="0.14 0.16" rgba="0.28 0.32 0.38 1" contype="0" conaffinity="0"/>

      <!-- Joint 0: Shoulder turret yaw -->
      <body name="turret" pos="0 0 0.34">
        <joint name="j0_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8" limited="true" damping="0.25" armature="0.02"/>
        <geom name="turret_geom" type="cylinder" size="0.09 0.07" mass="0.80" rgba="0.20 0.48 0.80 1" contype="0" conaffinity="0"/>

        <!-- Joint 1: Shoulder pitch (upper arm extends along +X at q1=0 -> max gravity torque!) -->
        <body name="upper_arm" pos="0 0 0.07">
          <joint name="j1_shld" type="hinge" axis="0 1 0" range="-2.2 2.2" limited="true" damping="0.25" armature="0.02"/>
          <geom name="upper_geom" type="capsule" fromto="0 0 0 0.45 0 0" size="0.042" mass="0.65" rgba="0.22 0.56 0.90 1" contype="0" conaffinity="0"/>
          <geom name="j1_pin" type="cylinder" size="0.055 0.06" euler="1.5708 0 0" mass="0" rgba="0.16 0.20 0.25 1" contype="0" conaffinity="0"/>

          <!-- Joint 2: Elbow pitch -->
          <body name="forearm" pos="0.45 0 0">
            <joint name="j2_elbw" type="hinge" axis="0 1 0" range="-2.4 2.4" limited="true" damping="0.20" armature="0.015"/>
            <geom name="fore_geom" type="capsule" fromto="0 0 0 0.40 0 0" size="0.034" mass="0.45" rgba="0.34 0.72 0.95 1" contype="0" conaffinity="0"/>
            <geom name="j2_pin" type="cylinder" size="0.046 0.052" euler="1.5708 0 0" mass="0" rgba="0.16 0.20 0.25 1" contype="0" conaffinity="0"/>

            <!-- Variable-mass tip payload cube -->
            <body name="payload" pos="0.42 0 0">
              <geom name="payload_geom" type="box" size="0.062 0.062 0.062" mass="0.35" rgba="0.92 0.92 0.94 1" contype="0" conaffinity="0"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="m0" joint="j0_yaw"  gear="1" ctrllimited="true" ctrlrange="-60 60"/>
    <motor name="m1" joint="j1_shld" gear="1" ctrllimited="true" ctrlrange="-80 80"/>
    <motor name="m2" joint="j2_elbw" gear="1" ctrllimited="true" ctrlrange="-45 45"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class ArmRegime:
    name: str
    payload_mass: float
    gains: tuple[float, float, float]
    damping: tuple[float, float, float]
    payload_rgba: tuple[float, float, float, float]
    fore_rgba: tuple[float, float, float, float] = (0.34, 0.72, 0.95, 1.0)
    tau_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)


ARM_REGIMES = {
    "R0_Nominal":        ArmRegime("R0_Nominal",        0.35, (1.00,  1.00,  1.00), (0.25, 0.25, 0.20), (0.92, 0.92, 0.94, 1.0)),
    "R1_Heavy_3p2kg":    ArmRegime("R1_Heavy_3p2kg",    3.20, (1.00,  1.00,  1.00), (0.25, 0.25, 0.20), (0.18, 0.20, 0.24, 1.0)),
    "R2_AsymFade_38_71": ArmRegime("R2_AsymFade_38_71", 0.35, (0.88,  0.38,  0.71), (0.25, 0.25, 0.20), (0.92, 0.92, 0.94, 1.0), fore_rgba=(0.95, 0.56, 0.22, 1.0)),
    "R3_Visc8x_Load2p1": ArmRegime("R3_Visc8x_Load2p1", 2.10, (1.00,  1.00,  1.00), (2.00, 2.00, 1.60), (0.45, 0.32, 0.22, 1.0)),
    "R4_PolarityInv":    ArmRegime("R4_PolarityInv",    0.35, (1.00, -1.00, -1.00), (0.25, 0.25, 0.20), (0.88, 0.24, 0.28, 1.0)),
    "R5_MicroLoad_p15":  ArmRegime("R5_MicroLoad_p15",  0.4025, (1.00, 1.00, 1.00), (0.25, 0.25, 0.20), (0.76, 0.80, 0.88, 1.0)),
    "R6_MicroWear_15":   ArmRegime("R6_MicroWear_15",   0.35, (0.85,  0.85,  0.85), (0.25, 0.25, 0.20), (0.92, 0.90, 0.72, 1.0)),
}

TAU_LIMITS = np.array([60.0, 80.0, 45.0], dtype=np.float64)


class WhiteboxArm3Env:
    """Thin native `MuJoCo 4.2` 3-DoF coupled arm wrapper (`50 Hz` ctrl = 10 substeps x 0.002s)."""

    SUBSTEPS = 10
    CTRL_DT = SUBSTEPS * 0.002  # 0.02s

    def __init__(self, q_noise: float = 0.0, qd_noise: float = 0.0, bump_prob: float = 0.0, seed: int = 0):
        self.model = mujoco.MjModel.from_xml_string(ARM3_XML)
        self.data = mujoco.MjData(self.model)
        # Nominal model copy strictly for `R0` analytical/native gravity+bias feedforward (`qfrc_bias`)
        self.nom_model = mujoco.MjModel.from_xml_string(ARM3_XML)
        self.nom_data = mujoco.MjData(self.nom_model)

        self.rng = np.random.default_rng(seed)
        self.q_noise = q_noise
        self.qd_noise = qd_noise
        self.bump_prob = bump_prob

        self.payload_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.payload_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "payload_geom")
        self.fore_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fore_geom")
        self.j_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in ("j0_yaw", "j1_shld", "j2_elbw")]
        self.dof_ids = [int(self.model.jnt_dofadr[j]) for j in self.j_ids]

        self.regime = ARM_REGIMES["R0_Nominal"]
        self._last_obs: dict | None = None
        self.reset("R0_Nominal")

    def set_regime(self, name: str):
        r = ARM_REGIMES[name]
        self.regime = r
        self.model.body_mass[self.payload_bid] = r.payload_mass
        for i, d in enumerate(self.dof_ids):
            self.model.dof_damping[d] = r.damping[i]
        mujoco.mj_setConst(self.model, self.data)
        self.model.geom_rgba[self.payload_gid] = r.payload_rgba
        self.model.geom_rgba[self.fore_gid] = r.fore_rgba

    def nominal_r0_tau(self, q: np.ndarray, qd: np.ndarray, qdd_des: np.ndarray) -> np.ndarray:
        """Exact native `MuJoCo` `R0` inverse dynamics `M0(q)*qdd_des + C0(q,qd)qd + g0(q)` (ZERO test regime info!)."""
        self.nom_data.qpos[:] = q
        self.nom_data.qvel[:] = qd
        self.nom_data.qacc[:] = qdd_des
        mujoco.mj_inverse(self.nom_model, self.nom_data)
        return self.nom_data.qfrc_inverse.copy()

    def reset(self, regime_name: str = "R0_Nominal", q0: tuple[float, float, float] = (0.0, -0.35, 0.55)) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        self.set_regime(regime_name)
        self.data.qpos[:] = q0
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._last_obs = None
        return self.read_state(noisy=False)

    def read_state(self, noisy: bool = True) -> dict:
        q = self.data.qpos.copy()
        qd = self.data.qvel.copy()
        if noisy:
            if self.q_noise > 0.0:
                q += self.rng.normal(0.0, self.q_noise, size=3)
            if self.qd_noise > 0.0:
                qd += self.rng.normal(0.0, self.qd_noise, size=3)
        ee = self.data.xpos[self.payload_bid].copy()
        return {"q": q, "qd": qd, "ee": ee}

    def step(self, tau_cmd: np.ndarray) -> tuple[dict, dict]:
        s0 = self._last_obs if self._last_obs is not None else self.read_state(noisy=True)
        tc = np.clip(np.asarray(tau_cmd, dtype=np.float64), -TAU_LIMITS, TAU_LIMITS)
        g = np.asarray(self.regime.gains, dtype=np.float64)
        bias = np.asarray(self.regime.tau_bias, dtype=np.float64)
        act_tau = tc * g + bias

        # Optional benign external impulse bump for S3 robustness audit (simulates brushing an object / cable snag)
        bumped = False
        if self.bump_prob > 0.0 and self.rng.random() < self.bump_prob:
            act_tau = act_tau + self.rng.normal(0.0, 2.2, size=3)
            bumped = True

        self.data.ctrl[:] = act_tau
        sat = bool(np.any(np.abs(tc) >= TAU_LIMITS * 0.999))
        for _ in range(self.SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        s1 = self.read_state(noisy=True)
        self._last_obs = s1
        qdd_est = (s1["qd"] - s0["qd"]) / self.CTRL_DT
        return s1, {
            "qdd": qdd_est,
            "tau_cmd": tc,
            "tau_peak": float(np.max(np.abs(tc))),
            "saturated": sat,
            "bumped": bumped,
            "payload_kg": float(self.model.body_mass[self.payload_bid]),
        }

    def render_rgb(self, width: int = 640, height: int = 480) -> np.ndarray:
        r = mujoco.Renderer(self.model, height=height, width=width)
        r.update_scene(self.data, camera="overview_cam")
        img = r.render().copy()
        r.close()
        return img


if __name__ == "__main__":
    env = WhiteboxArm3Env(seed=0)
    print(f"MuJoCo {mujoco.__version__} | 3-DoF coupled arm", flush=True)
    for nm in ARM_REGIMES:
        env.reset(nm, q0=(0.0, -0.35, 0.55))
        q0 = env.read_state(False)
        t_nom = env.nominal_r0_tau(q0["q"], q0["qd"], np.zeros(3))
        errs = []
        for _ in range(40):
            s = env.read_state(False)
            tn = env.nominal_r0_tau(s["q"], s["qd"], np.zeros(3))
            u = tn + 28.0 * (np.array([0.0, -0.35, 0.55]) - s["q"]) - 5.0 * s["qd"]
            s1, inf = env.step(u)
            errs.append(float(np.linalg.norm(np.array([0.0, -0.35, 0.55]) - s1["q"])))
        print(f"  {nm:18s} | payload={env.model.body_mass[env.payload_bid]:.2f}kg | g_nom={np.round(t_nom,2)} | frozen_hold_err={np.mean(errs):.3f} rad (tail={errs[-1]:.3f})", flush=True)
    im = env.render_rgb(320, 240)
    print("Offscreen RGB:", im.shape, im.dtype, round(float(im.mean()), 1))
