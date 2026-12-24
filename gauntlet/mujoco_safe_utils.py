"""Shared MuJoCo 4.2 Safe State-Preserving Parameter Mutation Utilities.

Why this module exists:
  In MuJoCo 4.2, calling `mujoco.mj_setConst(model, data)` resets `data.qpos` back to
  `model.qpos0` (causing silent mid-episode teleportation up to `Δqpos = 1.6062 m` on Go2
  and joint jumps on Arm3/Step4!). Every mid-episode mass/friction/damping mutation MUST go
  through `mj_set_const_safe(model, data)` with hard `Δqpos == 0.0` & `Δqvel == 0.0` assertions.
"""
from __future__ import annotations

import mujoco
import numpy as np


def mj_set_const_safe(model: mujoco.MjModel, data: mujoco.MjData, verify_zero: bool = True) -> dict:
    """Recompute derived model constants WITHOUT wiping live `(qpos, qvel, ctrl, xfrc_applied)`."""
    qp = data.qpos.copy()
    qv = data.qvel.copy()
    ct = data.ctrl.copy()
    xf = data.xfrc_applied.copy()
    tm = float(data.time)
    act = data.act.copy() if model.na > 0 else None
    qacc_w = data.qacc_warmstart.copy()

    mujoco.mj_setConst(model, data)

    data.qpos[:] = qp
    data.qvel[:] = qv
    data.ctrl[:] = ct
    data.xfrc_applied[:] = xf
    data.time = tm
    if act is not None:
        data.act[:] = act
    data.qacc_warmstart[:] = qacc_w
    mujoco.mj_forward(model, data)

    dq = float(np.max(np.abs(data.qpos - qp))) if qp.size else 0.0
    dv = float(np.max(np.abs(data.qvel - qv))) if qv.size else 0.0
    if verify_zero:
        assert dq == 0.0, f"mj_set_const_safe FAILED: max |Δqpos| = {dq}"
        assert dv == 0.0, f"mj_set_const_safe FAILED: max |Δqvel| = {dv}"
    return {"max_abs_dqpos": dq, "max_abs_dqvel": dv}


def wrap_env_set_regime_safe(env, raw_setter=None):
    """Wrap any legacy arena's `set_regime(name)` so `mj_setConst` NEVER teleports `qpos/qvel`."""
    orig = raw_setter if raw_setter is not None else env.set_regime

    def _safe_set_regime(name: str):
        qp = env.data.qpos.copy()
        qv = env.data.qvel.copy()
        ct = env.data.ctrl.copy()
        xf = env.data.xfrc_applied.copy()
        tm = float(env.data.time)
        act = env.data.act.copy() if env.model.na > 0 else None
        qacc_w = env.data.qacc_warmstart.copy()
        orig(name)
        env.data.qpos[:] = qp
        env.data.qvel[:] = qv
        env.data.ctrl[:] = ct
        env.data.xfrc_applied[:] = xf
        env.data.time = tm
        if act is not None:
            env.data.act[:] = act
        env.data.qacc_warmstart[:] = qacc_w
        mujoco.mj_forward(env.model, env.data)
        dq = float(np.max(np.abs(env.data.qpos - qp))) if qp.size else 0.0
        dv = float(np.max(np.abs(env.data.qvel - qv))) if qv.size else 0.0
        assert dq == 0.0 and dv == 0.0, f"wrap_env_set_regime_safe FAILED: dq={dq}, dv={dv}"

    env.set_regime = _safe_set_regime
    return env
