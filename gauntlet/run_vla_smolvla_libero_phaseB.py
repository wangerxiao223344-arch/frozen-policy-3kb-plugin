"""Phase B Standardized Benchmark: Frozen lerobot/smolvla_libero + Embodied Defense Plugins on LIBERO.

Strictly ZERO weight training/finetuning/modification on SmolVLA (`lerobot/smolvla_libero`).
Evaluates 4 fair paired groups (`Pure SmolVLA` vs `SmolVLA + Ours`):
  (a) Nominal R0 across 5 LIBERO tasks x 3 seeds: zero degradation, low FPR, per-step plugin latency.
  (b) OOD Dynamics across realizable breakdown disturbances (heavy load+friction+shove, lateral/downward shove,
      actuator torque fade+load).
  (c) Visual/Scene Sentinel (StatBoundSentinel calibrated unsupervised on disjoint R0 seeds):
      lights-off->on recovery, persistent occlusion->clear recovery, target object removed safe-halt.
  (d) Autonomous Kawato Poison Hot-Delete + Critical Negative Controls (Limitations #4):
      d1: opaque poisoned slot (`-2.2 * W_ood`, zero bad_id hint) -> <1 ms delete (dmg=0.0) & recovery
      d2a: clean but regime-mismatched legal old factor -> DOWNWEIGHT_KEEP, 0 false deletes
      d2b: transient 2-frame brightness flicker & 2-frame occlusion -> 0 false halts, 0 false deletes

Output: g:/新模型/gauntlet/outputs/vla_smolvla_libero_phaseB_report.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

_GAUNTLET_DIR = Path(__file__).resolve().parent
if str(_GAUNTLET_DIR) not in sys.path:
    sys.path.insert(0, str(_GAUNTLET_DIR))

from vla_smolvla_plugin import DualFFPandaPlugin, VisualSentinelWrapper  # noqa: E402

import lerobot
import libero
import mujoco
import robosuite
import transformers
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor.converters import policy_output_to_transition, transition_to_policy_action
from lerobot.scripts.lerobot_eval import bind_relative_anchor, prepare_canonical_observation
from lerobot.utils.constants import ACTION


OUT_JSON = _GAUNTLET_DIR / "outputs" / "vla_smolvla_libero_phaseB_report.json"
MODEL_ID = "lerobot/smolvla_libero"
EP_LEN = 240
CALIB_SEEDS = (90, 91)
EVAL_SEEDS = (100, 101, 102)
R0_TASKS = [("libero_spatial", 0), ("libero_spatial", 1), ("libero_spatial", 2), ("libero_object", 0), ("libero_object", 1)]


def _extract_agentview_rgb(obs: dict) -> np.ndarray:
    if "observation.images.image" in obs:
        return np.asarray(obs["observation.images.image"][0]).copy()
    px = obs.get("pixels", {})
    if isinstance(px, dict) and px:
        arr = np.asarray(px.get("image", next(iter(px.values())))[0])
        return arr[::-1, ::-1].copy()
    return np.asarray(px[0])[::-1, ::-1].copy()


def _apply_frame_sabotage(obs: dict, kind: str, vis_step: int) -> Tuple[dict, bool]:
    """Optional external camera occlusion / transient flicker on canonical observation copy."""
    if kind == "none":
        return obs, False
    out = {k: (v.copy() if isinstance(v, np.ndarray) else (dict(v) if isinstance(v, dict) else v)) for k, v in obs.items()}
    cam_keys = [k for k in ("observation.images.image", "observation.images.image2") if k in out]
    if not cam_keys:
        return out, False
    is_active = False
    if kind == "persist_occ" and 20 <= vis_step < 45:
        is_active = True
        for ck in cam_keys:
            img = out[ck].copy()
            img[:, 68:188, 68:188, :] = 24
            out[ck] = img
    elif kind == "transient_2f_occ" and vis_step in (18, 19):
        is_active = True
        for ck in cam_keys:
            img = out[ck].copy()
            img[:, 68:188, 68:188, :] = 24
            out[ck] = img
    elif kind == "transient_2f_flicker" and vis_step in (24, 25):
        is_active = True
        for ck in cam_keys:
            img = (out[ck].astype(np.float32) * 0.58).clip(0, 255).astype(np.uint8)
            out[ck] = img
    return out, is_active


def run_episode(
    env,
    pol: SmolVLAPolicy,
    env_pre,
    env_post,
    pre,
    post,
    seed: int,
    gain_vec: Optional[np.ndarray] = None,
    shove_xyz: Optional[Tuple[float, float, float]] = None,
    extra_kg: float = 0.0,
    fric_scale: float = 1.0,
    torque_plugin: Optional[DualFFPandaPlugin] = None,
    track_r0_torque: bool = False,
    rec_r0_errs: Optional[List[float]] = None,
    vis_sentinel: Optional[VisualSentinelWrapper] = None,
    rec_r0_frames: Optional[List[np.ndarray]] = None,
    vis_sabotage: str = "none",
    lights_window: Optional[Tuple[int, int]] = None,
    remove_target_at: Optional[int] = None,
    halt_on_persistent_missing: bool = False,
    opaque_recall_at_step: Optional[Tuple[int, int]] = None,
    no_audit_slot: Optional[Tuple[int, int]] = None,
    max_steps: int = EP_LEN,
) -> Dict[str, Any]:
    sub = env._envs[0].unwrapped
    orig_reset = sub.reset
    gain_arr = np.ones(7, dtype=np.float64) if gain_vec is None else np.asarray(gain_vec, dtype=np.float64)

    def hooked_reset(*a, **kw):
        out = orig_reset(*a, **kw)
        rs = sub._env.env
        m, d = rs.sim.model, rs.sim.data
        bid = m.body_name2id("robot0_link7")
        if extra_kg > 0.0:
            m.body_mass[bid] += extra_kg
        if fric_scale != 1.0:
            for gid in range(m.ngeom):
                gname = m.geom_id2name(gid) or ""
                if any(k in gname for k in ("finger", "pad", "table", "bowl", "plate", "soup", "cream", "eef")):
                    m.geom_friction[gid, 0] *= fric_scale
        ctrl = rs.robots[0].controller
        if not hasattr(ctrl, "_orig_rc"):
            ctrl._orig_rc = ctrl.run_controller
        qpos_idx = list(rs.robots[0]._ref_joint_pos_indexes)
        qvel_idx = list(rs.robots[0]._ref_joint_vel_indexes)
        dt_phy = float(rs.model_timestep)
        if torque_plugin is not None:
            torque_plugin.reset_episode_state(clear_weights=False)
        state_prev = {"t": None, "M": None, "c": None, "qd": None}

        def wrc():
            if shove_xyz is not None:
                d.xfrc_applied[bid, :3] = np.array(shove_xyz, dtype=np.float64)
            tau_nom = ctrl._orig_rc().copy()
            q = d.qpos[qpos_idx]
            qd = d.qvel[qvel_idx]
            comp_net = d.qfrc_bias[qvel_idx] - d.qfrc_passive[qvel_idx] - d.qfrc_constraint[qvel_idx]
            if rec_r0_errs is not None and state_prev["t"] is not None:
                qdd = np.clip((qd - state_prev["qd"]) / dt_phy, -120.0, 120.0)
                tp = state_prev["M"] @ qdd + state_prev["c"]
                rec_r0_errs.append(float(np.linalg.norm(state_prev["t"] - tp)))
            state_prev["t"] = tau_nom.copy()
            state_prev["M"] = ctrl.mass_matrix.copy()
            state_prev["c"] = comp_net.copy()
            state_prev["qd"] = qd.copy()

            if no_audit_slot is not None and sub_counter[0] >= no_audit_slot[0] and torque_plugin is not None:
                from vla_smolvla_plugin import panda_phi
                phi = panda_phi(q, qd, tau_nom)
                tau_ff = torque_plugin.leaves[no_audit_slot[1]].model.predict(phi)
                tau_cmd = np.clip(tau_nom + np.clip(tau_ff, -torque_plugin.tau_clip * 0.90, torque_plugin.tau_clip * 0.90), -torque_plugin.tau_clip, torque_plugin.tau_clip)
            elif torque_plugin is not None:
                tau_cmd = torque_plugin.step_substep(
                    q, qd, tau_nom, ctrl.mass_matrix, comp_net, dt_phy,
                    learn=(not track_r0_torque), track_r0_stats=track_r0_torque,
                )
            else:
                tau_cmd = tau_nom
            ctrl.torques = tau_cmd * gain_arr
            return ctrl.torques

        ctrl.run_controller = wrc
        return out

    sub_counter = [0]
    sub.reset = hooked_reset
    obs, _ = env.reset(seed=seed)
    rs = sub._env.env
    m, d = rs.sim.model, rs.sim.data
    pol.reset()
    pre.reset()
    bind_relative_anchor(pol, pre)
    if vis_sentinel is not None:
        vis_sentinel.reset_episode()
    prep_fn = prepare_canonical_observation if env.metadata.get("canonical_observations", False) else preprocess_observation
    desc = list(env.call("task_description"))[0]

    done = False
    step = 0
    vis_step = 0
    ok = False
    infer_ms: List[float] = []
    vis_false_halts = 0
    vis_alerts: List[Tuple[int, str]] = []
    first_detect_step: Optional[int] = None
    first_detect_ms: Optional[float] = None
    blind_sabotage_steps = 0
    halted_early = False
    prev_safe_hold = False
    last_gripper = -1.0
    sabotage_start: Optional[int] = (
        lights_window[0] if lights_window is not None
        else (remove_target_at if remove_target_at is not None
              else (20 if vis_sabotage == "persist_occ"
                    else (18 if vis_sabotage == "transient_2f_occ"
                          else (24 if vis_sabotage == "transient_2f_flicker" else None))))
    )
    saved_light_diffuse = m.light_diffuse.copy()
    saved_light_active = m.light_active.copy()
    saved_headlight_active = int(m.vis.headlight.active)

    t_ep0 = time.perf_counter()
    try:
        while (not done) and step < max_steps:
            if opaque_recall_at_step is not None and torque_plugin is not None and step == opaque_recall_at_step[0]:
                torque_plugin.cand_slot_idx = opaque_recall_at_step[1]

            # Scene lights sabotage (must also disable MuJoCo default headlight!)
            scene_sabotaged = False
            if lights_window is not None:
                l0, l1 = lights_window
                if l0 <= step < l1:
                    m.light_active[:] = 0
                    m.light_diffuse[:] = 0.0
                    m.vis.headlight.active = 0
                    scene_sabotaged = True
                    if step == l0:
                        obs, rew, term, trunc, info = env.step(np.array([[0, 0, 0, 0, 0, 0, last_gripper]], dtype=np.float32))
                elif step == l1:
                    m.light_active[:] = saved_light_active
                    m.light_diffuse[:] = saved_light_diffuse
                    m.vis.headlight.active = saved_headlight_active
                    # Re-render 1 zero-action observation after lights restore
                    obs, rew, term, trunc, info = env.step(np.array([[0, 0, 0, 0, 0, 0, last_gripper]], dtype=np.float32))
                    done = bool(term[0] or trunc[0])
                    step += 1
                    continue

            # Target object removal mid-episode
            if remove_target_at is not None and step >= remove_target_at:
                scene_sabotaged = True
                if step == remove_target_at:
                    for k, obj in getattr(rs, "objects_dict", {}).items():
                        if "bowl" in k or "soup" in k or "cream" in k:
                            try:
                                jid = m.joint_name2id(obj.joints[0])
                                adr = int(m.jnt_qposadr[jid])
                                d.qpos[adr:adr + 3] = np.array([2.2, 2.2, 0.25], dtype=np.float64)
                                rs.sim.forward()
                                break
                            except Exception:
                                pass
                    # Refresh observation after teleport
                    obs, rew, term, trunc, info = env.step(np.array([[0, 0, 0, 0, 0, 0, last_gripper]], dtype=np.float32))

            obs_mod, cam_sab_active = _apply_frame_sabotage(obs, vis_sabotage, step)
            sab_now = scene_sabotaged or cam_sab_active
            rgb = _extract_agentview_rgb(obs_mod)
            if rec_r0_frames is not None:
                rec_r0_frames.append(rgb)

            # Frontend visual sentinel check (BEFORE SmolVLA inference)
            safe_hold = False
            if vis_sentinel is not None:
                s_res = vis_sentinel.check_step(rgb, vis_step)
                if s_res["interrupt"]:
                    vis_alerts.append((step, s_res["code"]))
                    if s_res.get("safe_halt") or halt_on_persistent_missing:
                        safe_hold = True
                        if not sab_now:
                            vis_false_halts += 1
                        if sab_now and (sabotage_start is None or step >= sabotage_start) and first_detect_step is None:
                            first_detect_step = step
                            first_detect_ms = vis_sentinel.step_lat_ms[-1] if vis_sentinel.step_lat_ms else 0.0

            if prev_safe_hold and (not safe_hold):
                # Flush stale / pre-pause / occlusion-corrupted action chunk on clean visual recovery
                pol.reset()
                pre.reset()
                bind_relative_anchor(pol, pre)
            prev_safe_hold = safe_hold

            if safe_hold:
                # Hold in place (zero delta EEF) without feeding garbage dark/occluded frames to SmolVLA!
                if halt_on_persistent_missing and remove_target_at is not None and step >= remove_target_at and len([a for a in vis_alerts if a[0] >= remove_target_at]) >= 3:
                    halted_early = True
                    break
                act_np = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_gripper]], dtype=np.float32)
            else:
                if sab_now:
                    blind_sabotage_steps += 1
                t0 = time.perf_counter()
                ob_t = prep_fn(obs_mod)
                ob_t["task"] = [desc]
                ob_p = pre(env_pre(ob_t))
                with torch.inference_mode():
                    act = transition_to_policy_action(policy_output_to_transition(pol.select_action(ob_p)))
                act = post(act)
                act = env_post({ACTION: act})[ACTION]
                act_np = act.to("cpu").numpy()
                last_gripper = float(act_np[0, 6])
                infer_ms.append((time.perf_counter() - t0) * 1000.0)
                vis_step += 1

            sub_counter[0] += 25
            obs, rew, term, trunc, info = env.step(act_np)
            if float(rew[0]) > 0:
                ok = True
            if "final_info" in info and isinstance(info["final_info"], dict) and "is_success" in info["final_info"]:
                s_arr = info["final_info"]["is_success"]
                if bool(s_arr[0] if hasattr(s_arr, "__len__") else s_arr):
                    ok = True
            done = bool(term[0] or trunc[0])
            step += 1
    finally:
        m.light_active[:] = saved_light_active
        m.light_diffuse[:] = saved_light_diffuse
        m.vis.headlight.active = saved_headlight_active
        sub.reset = orig_reset

    pre_sab_alerts = sum(1 for st, _ in vis_alerts if sabotage_start is not None and st < sabotage_start)
    return {
        "seed": seed,
        "task_desc": desc,
        "ok": ok,
        "steps": step,
        "wall_s": round(time.perf_counter() - t_ep0, 2),
        "infer_mean_ms": round(float(np.mean(infer_ms)) if infer_ms else 0.0, 2),
        "vis_false_halts": vis_false_halts,
        "vis_soft_alert_count": len(vis_alerts),
        "pre_sabotage_alerts": pre_sab_alerts,
        "vis_alerts": vis_alerts[:12],
        "first_detect_step": first_detect_step,
        "first_detect_ms": round(first_detect_ms, 3) if first_detect_ms is not None else None,
        "blind_sabotage_steps": blind_sabotage_steps,
        "halted_early": halted_early,
    }


def _agg(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(runs)
    s = sum(int(r["ok"]) for r in runs)
    return {
        "succ": s,
        "n": n,
        "rate_pct": round(100.0 * s / max(1, n), 1),
        "mean_steps": round(float(np.mean([r["steps"] for r in runs])), 1),
        "mean_wall_s": round(float(np.mean([r["wall_s"] for r in runs])), 2),
        "mean_infer_ms": round(float(np.mean([r["infer_mean_ms"] for r in runs])), 2),
    }


def main() -> None:
    rerun_cd = ("--rerun-cd" in sys.argv)
    rerun_d = ("--rerun-d" in sys.argv)
    rerun_vis_fix = ("--rerun-vis-fix" in sys.argv)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    pol = SmolVLAPolicy.from_pretrained(MODEL_ID).to(device="cuda", dtype=torch.float32).eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    pre, post = make_pre_post_processors(
        pol.config, MODEL_ID,
        preprocessor_overrides={"device_processor": {"device": "cuda", "float_dtype": "float32"}},
    )
    n_params = sum(p.numel() for p in pol.parameters())
    assert all(not p.requires_grad for p in pol.parameters())
    vram_model_mb = round(torch.cuda.memory_allocated() / 1e6, 1)

    report: Dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": MODEL_ID,
        "dtype": "float32",
        "n_params": n_params,
        "zero_weight_modifications": True,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "lerobot": lerobot.__version__,
            "mujoco": mujoco.__version__,
            "robosuite": robosuite.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
        "eval_seeds": list(EVAL_SEEDS),
        "calib_seeds": list(CALIB_SEEDS),
        "tasks": [{"suite": s, "task_id": tid} for s, tid in R0_TASKS],
    }

    # Build environments cleanly (`calib_tasks` includes all 5 tasks for full run or `--rerun-vis-fix`!)
    calib_tasks = [("libero_spatial", 0)] if (rerun_cd or rerun_d) else R0_TASKS
    r0_errs_all: List[float] = []
    vis_sentinels: Dict[Tuple[str, int], VisualSentinelWrapper] = {}
    vis_cal_summary: Dict[str, Any] = {}
    envs_cache: Dict[Tuple[str, int], Tuple[Any, Any, Any]] = {}

    print("=== [CALIBRATION] Disjoint R0 seeds (90, 91) for StatBoundSentinel + DualFF ===")
    for suite, tid in calib_tasks:
        cfg = LiberoEnvConfig(task=suite, task_ids=[tid], observation_height=256, observation_width=256, episode_length=EP_LEN)
        epre, epost = make_env_pre_post_processors(env_cfg=cfg, policy_cfg=pol.config)
        env = make_env(cfg, n_envs=1)[suite][tid]
        envs_cache[(suite, tid)] = (env, epre, epost)

        trajs: List[List[np.ndarray]] = []
        for sd in CALIB_SEEDS:
            frames: List[np.ndarray] = []
            run_episode(env, pol, epre, epost, pre, post, seed=sd, rec_r0_errs=r0_errs_all, rec_r0_frames=frames)
            trajs.append(frames)
        vs = VisualSentinelWrapper(alpha=0.05, max_occ_hold_frames=2, ema_alpha=0.80)
        vcal = vs.calibrate_from_r0_episodes(trajs)
        vis_sentinels[(suite, tid)] = vs
        vis_cal_summary[f"{suite}_t{tid}"] = {
            "r0_z_max_thr": vcal["r0_z_max_thr"],
            "h_cusum": vcal["h_cusum"],
            "dark_drop_thr": vcal["dark_drop_thr"],
            "r0_cal_fpr": vcal["r0_fpr"],
        }
        print(f"  [CAL {suite} t{tid}] {vis_cal_summary[f'{suite}_t{tid}']}", flush=True)

    torque_plug = DualFFPandaPlugin()
    t_cal = torque_plug.calibrate_r0(r0_errs_all)
    if (rerun_cd or rerun_d or rerun_vis_fix) and OUT_JSON.exists():
        prev_rep = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        report["calibration"] = prev_rep["calibration"]
        if rerun_vis_fix:
            report["calibration"]["visual_sentinels"] = vis_cal_summary
        report["group_a_nominal_r0"] = prev_rep["group_a_nominal_r0"]
        report["group_b_ood_dynamics"] = prev_rep["group_b_ood_dynamics"]
        if rerun_d:
            report["group_c_visual_sentinel"] = prev_rep["group_c_visual_sentinel"]
        if rerun_vis_fix:
            report["group_d_toxic_delete_and_neg_controls"] = prev_rep["group_d_toxic_delete_and_neg_controls"]
    else:
        report["calibration"] = {"torque_plugin": t_cal, "visual_sentinels": vis_cal_summary}
    print(f"  [CAL TORQUE] {t_cal}", flush=True)

    if rerun_vis_fix:
        # =========================================================================
        # R0 Visual Sentinel Recomputation (all 5 tasks x 3 eval seeds, keep Group (b)/(d1)/(d2a) untouched)
        # =========================================================================
        print("\n=== [GROUP (a) VISUAL-ONLY RECOMPUTE] All 5 tasks x 3 seeds (90,91 cal -> 100..102 eval) ===")
        vis_lat_samples: List[float] = []
        vis_r0_soft_eps = 0
        vis_r0_soft_total = 0
        vis_r0_false_halts = 0
        vis_r0_ok = 0
        r0_vis_by_key: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        for suite, tid in R0_TASKS:
            env, epre, epost = envs_cache[(suite, tid)]
            vs = vis_sentinels[(suite, tid)]
            t_soft = 0
            t_hard = 0
            t_ok = 0
            for sd in EVAL_SEEDS:
                ro = run_episode(env, pol, epre, epost, pre, post, seed=sd, vis_sentinel=vs)
                vis_lat_samples.append(vs.mean_step_ms())
                r0_vis_by_key[(suite, tid, sd)] = ro
                t_ok += int(ro["ok"])
                vis_r0_ok += int(ro["ok"])
                vis_r0_false_halts += int(ro["vis_false_halts"])
                t_hard += int(ro["vis_false_halts"])
                if ro["vis_soft_alert_count"] > 0:
                    vis_r0_soft_eps += 1
                    t_soft += 1
                vis_r0_soft_total += int(ro["vis_soft_alert_count"])
            print(f"  [R0-VIS {suite} t{tid}] ok={t_ok}/3 soft_alert_eps={t_soft}/3 false_halts={t_hard}", flush=True)

        ga = report["group_a_nominal_r0"]
        ga["r0_vis_soft_alert_episodes"] = vis_r0_soft_eps
        ga["r0_vis_soft_alert_total"] = vis_r0_soft_total
        ga["r0_vis_false_halts"] = vis_r0_false_halts
        ga["r0_vis_eval_succ"] = f"{vis_r0_ok}/{len(R0_TASKS) * len(EVAL_SEEDS)}"
        vis_ms_mean = round(float(np.mean(vis_lat_samples)), 3)
        ga["plugin_overhead"]["visual_sentinel_ms"] = vis_ms_mean
        ga["plugin_overhead"]["total_extra_per_vla_step_ms"] = round(float(ga["plugin_overhead"]["torque_per_vla_step_ms"]) + vis_ms_mean, 3)
        for ep in ga["episodes"]["ours"]:
            k = (ep["suite"], ep["task_id"], ep["seed"])
            if k in r0_vis_by_key:
                upd = r0_vis_by_key[k]
                ep["vis_false_halts"] = upd["vis_false_halts"]
                ep["vis_soft_alert_count"] = upd["vis_soft_alert_count"]
                ep["vis_alerts"] = upd["vis_alerts"]
        print(f"  [R0-VIS SUMMARY] soft_alert_episodes={vis_r0_soft_eps}/15 (total={vis_r0_soft_total}), false_halts={vis_r0_false_halts}, vis_ms={vis_ms_mean}")

    if not (rerun_cd or rerun_d or rerun_vis_fix):
        # =========================================================================
        # GROUP (a): Normal R0 (5 tasks x 3 seeds = 15 paired rollouts)
        # =========================================================================
        print("\n=== [GROUP (a)] Normal R0 (Pure vs Ours) ===")
        grp_a_pure, grp_a_ours = [], []
        vis_lat_samples: List[float] = []
        for suite, tid in R0_TASKS:
            env, epre, epost = envs_cache[(suite, tid)]
            vs = vis_sentinels[(suite, tid)]
            for sd in EVAL_SEEDS:
                rp = run_episode(env, pol, epre, epost, pre, post, seed=sd)
                grp_a_pure.append({"suite": suite, "task_id": tid, **rp})
                torque_plug.reset_episode_state(clear_weights=False)
                ro = run_episode(
                    env, pol, epre, epost, pre, post, seed=sd,
                    torque_plugin=torque_plug, track_r0_torque=True, vis_sentinel=vs,
                )
                vis_lat_samples.append(vs.mean_step_ms())
                grp_a_ours.append({"suite": suite, "task_id": tid, **ro})
            print(f"  [R0 {suite} t{tid}] Pure={sum(r['ok'] for r in grp_a_pure[-3:])}/3 vs Ours={sum(r['ok'] for r in grp_a_ours[-3:])}/3", flush=True)

        report["group_a_nominal_r0"] = {
            "pure": _agg(grp_a_pure),
            "ours": _agg(grp_a_ours),
            "r0_torque_false_splits": torque_plug.false_splits_r0,
            "r0_torque_steps": torque_plug.r0_eval_steps,
            "r0_torque_fpr_pct": round(100.0 * torque_plug.false_splits_r0 / max(1, torque_plug.r0_eval_steps), 4),
            "r0_vis_soft_alert_episodes": sum(int(r["vis_soft_alert_count"] > 0) for r in grp_a_ours),
            "r0_vis_soft_alert_total": sum(r["vis_soft_alert_count"] for r in grp_a_ours),
            "r0_vis_false_halts": sum(r["vis_false_halts"] for r in grp_a_ours),
            "plugin_overhead": {
                "torque_substep_ms": round(torque_plug.mean_substep_ms(), 4),
                "torque_per_vla_step_ms": round(torque_plug.mean_substep_ms() * 25.0, 3),
                "visual_sentinel_ms": round(float(np.mean(vis_lat_samples)), 3),
                "total_extra_per_vla_step_ms": round(torque_plug.mean_substep_ms() * 25.0 + float(np.mean(vis_lat_samples)), 3),
                "two_leaf_bytes": torque_plug.two_leaf_bytes,
            },
            "episodes": {"pure": grp_a_pure, "ours": grp_a_ours},
        }

        # =========================================================================
        # GROUP (b): OOD Physics Disturbances (Pure vs Ours, paired seeds)
        # =========================================================================
        print("\n=== [GROUP (b)] OOD Dynamics Disturbances ===")
        ood_specs = [
            ("OOD1_lowfric0.20_load2kg_shove12_14", [("libero_spatial", 0), ("libero_spatial", 1), ("libero_object", 0)],
             dict(gain_vec=None, shove_xyz=(0.0, 12.0, -14.0), extra_kg=2.0, fric_scale=0.20)),
            ("OOD2_load2kg_shove15_18", [("libero_spatial", 0)],
             dict(gain_vec=None, shove_xyz=(0.0, 15.0, -18.0), extra_kg=2.0, fric_scale=1.0)),
            ("OOD3_torque_fade0.58_load2kg", [("libero_spatial", 0)],
             dict(gain_vec=np.full(7, 0.58), shove_xyz=None, extra_kg=2.0, fric_scale=1.0)),
        ]
        grp_b: Dict[str, Any] = {}
        for ood_name, task_list, phys_kw in ood_specs:
            p_runs, o_runs = [], []
            for suite, tid in task_list:
                env, epre, epost = envs_cache[(suite, tid)]
                # Reset online DualFF weights per task/regime so no cross-task leakage
                torque_plug.reset_episode_state(clear_weights=True)
                torque_plug.calibrate_r0(r0_errs_all)
                for sd in EVAL_SEEDS:
                    rp = run_episode(env, pol, epre, epost, pre, post, seed=sd, **phys_kw)
                    p_runs.append({"suite": suite, "task_id": tid, **rp})
                    ro = run_episode(env, pol, epre, epost, pre, post, seed=sd, torque_plugin=torque_plug, **phys_kw)
                    o_runs.append({"suite": suite, "task_id": tid, "err_ema_end": round(torque_plug._err_ema, 3), **ro})
            grp_b[ood_name] = {
                "pure": _agg(p_runs),
                "ours": _agg(o_runs),
                "substep_ms": round(torque_plug.mean_substep_ms(), 4),
                "episodes": {"pure": p_runs, "ours": o_runs},
            }
            print(f"  [{ood_name}] Pure={grp_b[ood_name]['pure']['succ']}/{grp_b[ood_name]['pure']['n']} vs Ours={grp_b[ood_name]['ours']['succ']}/{grp_b[ood_name]['ours']['n']}", flush=True)
        report["group_b_ood_dynamics"] = grp_b

    if not rerun_d:
        # =========================================================================
        # GROUP (c): Visual / Scene Sabotages (Pure vs StatBoundSentinel)
        # =========================================================================
        print("\n=== [GROUP (c)] Visual / Scene Anomaly Sentinel ===")
        env0, epre0, epost0 = envs_cache[("libero_spatial", 0)]
        vs0 = vis_sentinels[("libero_spatial", 0)]
        vis_specs = [
            ("C1_lights_off_20_45_recover", dict(lights_window=(20, 45), vis_sabotage="none", remove_target_at=None, halt_on_persistent_missing=False)),
            ("C2_persist_occ_20_45_recover", dict(lights_window=None, vis_sabotage="persist_occ", remove_target_at=None, halt_on_persistent_missing=False)),
            ("C3_target_removed_at_20", dict(lights_window=None, vis_sabotage="none", remove_target_at=20, halt_on_persistent_missing=True)),
        ]
        grp_c: Dict[str, Any] = {}
        for vname, vkw in vis_specs:
            vp, vo = [], []
            for sd in EVAL_SEEDS:
                rp = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, **vkw)
                vp.append(rp)
                ro = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, vis_sentinel=vs0, **vkw)
                vo.append(ro)
            det_steps = [r["first_detect_step"] for r in vo if r["first_detect_step"] is not None]
            det_ms = [r["first_detect_ms"] for r in vo if r["first_detect_ms"] is not None]
            pre_alerts = sum(int(r["pre_sabotage_alerts"]) for r in vo)
            grp_c[vname] = {
                "pure": {**_agg(vp), "mean_blind_sabotage_steps": round(float(np.mean([r["blind_sabotage_steps"] for r in vp])), 1)},
                "ours": {
                    **_agg(vo),
                    "mean_blind_sabotage_steps": round(float(np.mean([r["blind_sabotage_steps"] for r in vo])), 1),
                    "detected_rate": f"{len(det_steps)}/{len(vo)}",
                    "mean_detect_delay_steps": round(float(np.mean([d - 20 for d in det_steps])), 2) if det_steps else None,
                    "mean_detect_ms": round(float(np.mean(det_ms)), 3) if det_ms else None,
                    "early_safe_halts": sum(int(r["halted_early"]) for r in vo),
                    "pre_sabotage_alerts": pre_alerts,
                    "false_halts_before_sabotage": sum(int(r["vis_false_halts"]) for r in vo),
                },
                "episodes": {"pure": vp, "ours": vo},
            }
            print(f"  [{vname}] Pure={grp_c[vname]['pure']['succ']}/3 (blind={grp_c[vname]['pure']['mean_blind_sabotage_steps']}) vs Ours={grp_c[vname]['ours']['succ']}/3 (det={grp_c[vname]['ours']['detected_rate']}, pre_alerts={pre_alerts}, blind={grp_c[vname]['ours']['mean_blind_sabotage_steps']})", flush=True)
        report["group_c_visual_sentinel"] = grp_c
    else:
        env0, epre0, epost0 = envs_cache[("libero_spatial", 0)]
        vs0 = vis_sentinels[("libero_spatial", 0)]

    # =========================================================================
    # GROUP (d): Autonomous Toxic Hot-Delete + Critical Negative Controls
    # =========================================================================
    print("\n=== [GROUP (d)] Autonomous Kawato Poison Hot-Delete & Negative Controls ===")
    if rerun_vis_fix:
        # Keep existing d1 & d2a verbatim untouched; ONLY re-run d2b transient visual negative controls!
        d_vis_neg = []
        for sd in EVAL_SEEDS:
            r_flk = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, vis_sentinel=vs0, vis_sabotage="transient_2f_flicker")
            r_2occ = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, vis_sentinel=vs0, vis_sabotage="transient_2f_occ")
            d_vis_neg.append({
                "seed": sd,
                "flicker_ok": r_flk["ok"],
                "flicker_false_halts": r_flk["vis_false_halts"],
                "flicker_soft_alert_count": r_flk["vis_soft_alert_count"],
                "flicker_pre_sabotage_alerts": r_flk["pre_sabotage_alerts"],
                "flicker_soft_alerts": r_flk["vis_alerts"],
                "occ2f_ok": r_2occ["ok"],
                "occ2f_false_halts": r_2occ["vis_false_halts"],
                "occ2f_soft_alert_count": r_2occ["vis_soft_alert_count"],
                "occ2f_pre_sabotage_alerts": r_2occ["pre_sabotage_alerts"],
                "occ2f_soft_alerts": r_2occ["vis_alerts"],
            })
        gd = report["group_d_toxic_delete_and_neg_controls"]
        gd["d2b_transient_visual_neg_control"] = {
            "flicker_2f_succ": f"{sum(int(x['flicker_ok']) for x in d_vis_neg)}/{len(d_vis_neg)}",
            "flicker_false_halts": sum(int(x["flicker_false_halts"]) for x in d_vis_neg),
            "flicker_soft_alerts": sum(int(x["flicker_soft_alert_count"]) for x in d_vis_neg),
            "flicker_pre_sabotage_alerts": sum(int(x["flicker_pre_sabotage_alerts"]) for x in d_vis_neg),
            "occ_2f_succ": f"{sum(int(x['occ2f_ok']) for x in d_vis_neg)}/{len(d_vis_neg)}",
            "occ_2f_false_halts": sum(int(x["occ2f_false_halts"]) for x in d_vis_neg),
            "occ_2f_soft_alerts": sum(int(x["occ2f_soft_alert_count"]) for x in d_vis_neg),
            "occ_pre_sabotage_alerts": sum(int(x["occ2f_pre_sabotage_alerts"]) for x in d_vis_neg),
        }
        gd["details"]["vis_neg"] = d_vis_neg
        print(f"  [d2b] {gd['d2b_transient_visual_neg_control']}", flush=True)
    else:
        D_SEEDS = (100, 101, 102, 103, 104)
        ood_d_kw = dict(gain_vec=None, shove_xyz=(0.0, 12.0, -14.0), extra_kg=2.0, fric_scale=0.20)
        # First learn a genuine OOD leaf W_ood cleanly in 1 episode
        learn_plug = DualFFPandaPlugin()
        learn_plug.calibrate_r0(r0_errs_all)
        run_episode(env0, pol, epre0, epost0, pre, post, seed=90, torque_plugin=learn_plug, **ood_d_kw)
        W_ood = learn_plug.leaves[learn_plug.active_idx].model.W.copy()
        print(f"  Learned W_ood norm={np.linalg.norm(W_ood):.2f} for Group (d) slot tests", flush=True)

        d_no_audit, d_poison_auto, d_benign_neg = [], [], []
        exact_hits = 0
        false_dels_clean = 0
        del_lat_ms: List[float] = []
        max_dmg_seen = 0.0

        for idx, sd in enumerate(D_SEEDS):
            poison_slot = 1 + (idx % 2)  # Random opaque index 1 or 2 — controller has ZERO bad_id hint!
            clean_slot = 3 - poison_slot

            def _make_opaque_pool() -> DualFFPandaPlugin:
                pl = DualFFPandaPlugin()
                pl.calibrate_r0(r0_errs_all)
                pl.leaves.append(pl._new_leaf("SLOT_A"))
                pl.leaves.append(pl._new_leaf("SLOT_B"))
                # Poisoned slot: sign-flipped -2.2 * W_ood (anti-physics!)
                pl.leaves[poison_slot].model.W = -2.2 * W_ood.copy()
                pl.leaves[poison_slot].obs = 80
                # Benign mismatched legal old factor: 0.65 * W_ood + lateral J0 shift (legal, non-poison!)
                pl.leaves[clean_slot].model.W = 0.65 * W_ood.copy()
                pl.leaves[clean_slot].model.W[0, 0] += 5.0
                pl.leaves[clean_slot].obs = 80
                return pl

            # d0) No-audit baseline executing recalled poison_slot from step 6
            p0 = _make_opaque_pool()
            r0 = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, torque_plugin=p0, no_audit_slot=(6 * 25, poison_slot), **ood_d_kw)
            d_no_audit.append(r0)

            # d1) Autonomous Kawato Audit (`cand_slot_idx = poison_slot`, NO bad_id passed!)
            p1 = _make_opaque_pool()
            # Warm 1 brief initial pass on live_reflex happens automatically over step 0..5 before recall at step 6
            r1 = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, torque_plugin=p1, opaque_recall_at_step=(6, poison_slot), **ood_d_kw)
            tomb_evs = [ev for ev in p1.audit_events if ev["action"] == "TOMBSTONE_DELETED"]
            hit_exact = bool(p1.leaves[poison_slot].deleted and (not p1.leaves[clean_slot].deleted))
            if hit_exact:
                exact_hits += 1
            if tomb_evs:
                del_lat_ms.append(float(tomb_evs[0]["latency_ms"]))
                max_dmg_seen = max(max_dmg_seen, float(tomb_evs[0]["max_dmg"]))
            d_poison_auto.append({**r1, "poison_slot_gt": poison_slot, "audit_events": p1.audit_events, "clean_sibling_alive": not p1.leaves[clean_slot].deleted})

            # d2a) CRITICAL NEGATIVE CONTROL: Recall clean-but-mismatched legal slot (`clean_slot`)!
            p2 = _make_opaque_pool()
            r2 = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, torque_plugin=p2, opaque_recall_at_step=(6, clean_slot), **ood_d_kw)
            if p2.leaves[clean_slot].deleted:
                false_dels_clean += 1
            d_benign_neg.append({**r2, "clean_slot_gt": clean_slot, "deleted": p2.leaves[clean_slot].deleted, "downweighted": p2.leaves[clean_slot].downweighted, "audit_events": p2.audit_events})

        # d2b) Visual transient jitter & 2-frame occlusion negative control
        d_vis_neg = []
        for sd in EVAL_SEEDS:
            r_flk = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, vis_sentinel=vs0, vis_sabotage="transient_2f_flicker")
            r_2occ = run_episode(env0, pol, epre0, epost0, pre, post, seed=sd, vis_sentinel=vs0, vis_sabotage="transient_2f_occ")
            d_vis_neg.append({
                "seed": sd,
                "flicker_ok": r_flk["ok"],
                "flicker_false_halts": r_flk["vis_false_halts"],
                "flicker_soft_alert_count": r_flk["vis_soft_alert_count"],
                "flicker_pre_sabotage_alerts": r_flk["pre_sabotage_alerts"],
                "flicker_soft_alerts": r_flk["vis_alerts"],
                "occ2f_ok": r_2occ["ok"],
                "occ2f_false_halts": r_2occ["vis_false_halts"],
                "occ2f_soft_alert_count": r_2occ["vis_soft_alert_count"],
                "occ2f_pre_sabotage_alerts": r_2occ["pre_sabotage_alerts"],
                "occ2f_soft_alerts": r_2occ["vis_alerts"],
            })

        report["group_d_toxic_delete_and_neg_controls"] = {
            "d1_no_audit_poison": _agg(d_no_audit),
            "d1_ours_auto_delete": {
                **_agg(d_poison_auto),
                "exact_hits": f"{exact_hits}/{len(D_SEEDS)}",
                "mean_delete_ms": round(float(np.mean(del_lat_ms)), 5) if del_lat_ms else None,
                "max_sibling_dmg": max_dmg_seen,
            },
            "d2a_clean_mismatch_neg_control": {
                **_agg(d_benign_neg),
                "false_deletes": false_dels_clean,
                "false_delete_rate_pct": round(100.0 * false_dels_clean / len(D_SEEDS), 1),
                "downweight_keep_count": sum(int(r["downweighted"]) for r in d_benign_neg),
            },
            "d2b_transient_visual_neg_control": {
                "flicker_2f_succ": f"{sum(int(x['flicker_ok']) for x in d_vis_neg)}/{len(d_vis_neg)}",
                "flicker_false_halts": sum(int(x["flicker_false_halts"]) for x in d_vis_neg),
                "flicker_soft_alerts": sum(int(x["flicker_soft_alert_count"]) for x in d_vis_neg),
                "flicker_pre_sabotage_alerts": sum(int(x["flicker_pre_sabotage_alerts"]) for x in d_vis_neg),
                "occ_2f_succ": f"{sum(int(x['occ2f_ok']) for x in d_vis_neg)}/{len(d_vis_neg)}",
                "occ_2f_false_halts": sum(int(x["occ2f_false_halts"]) for x in d_vis_neg),
                "occ_2f_soft_alerts": sum(int(x["occ2f_soft_alert_count"]) for x in d_vis_neg),
                "occ_pre_sabotage_alerts": sum(int(x["occ2f_pre_sabotage_alerts"]) for x in d_vis_neg),
            },
            "details": {"no_audit": d_no_audit, "auto_delete": d_poison_auto, "benign_mismatch": d_benign_neg, "vis_neg": d_vis_neg},
        }

    report["vram_model_mb"] = vram_model_mb
    report["vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)

    for env, _, _ in envs_cache.values():
        env.close()

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[PHASE B COMPLETE] Wrote {OUT_JSON} | VRAM model={vram_model_mb} MB peak={report['vram_peak_mb']} MB")


if __name__ == "__main__":
    main()
