"""Standalone Pure-CPU MuJoCo 4.2 Benchmark: Unitree G1 Cross-Regime Mismatch Negative Control.

Closes `Limitations #4` without touching UE5, SmolVLA weights, or `embodied_mujoco_step65_g1_final_report.json`:
  - Reuses `proto_grps`, `nom_w`, `G1PolicyEnv`, and `mj_set_const_safe` verbatim from `embodied_mujoco_step6_g1`.
  - Fixed 10 seeds (`9300 + sd`, `sd=0..9`, `220` steps, recall at `k=12`, zero `bad_id` hint) across 4 conditions:
      (A) Poison baseline: `-2.2 * F2` hidden randomly in opaque slot `1 / 2 / 3` under `F2_RightFade_40`
      (B) Clean match: legal `F2_RightFade_40` (`slot 2`) recalled under `F2_RightFade_40`
      (C) Cross-regime mismatch 1: legal `F1_Pack_15kg` (`slot 1`) recalled under `F2_RightFade_40`
      (D) Cross-regime mismatch 2: legal `F2_RightFade_40` (`slot 2`) recalled under `F1_Pack_15kg`
  - Transparent two-column audit comparison:
      1) Column 1 (`rule1_legacy_exam4`): exact Exam 4 single-threshold rule (`cos_ep < -0.35 and ep > 10.0, streak >= 3`)
      2) Column 2 (`rule2_phaseB_dual_signal`): SmolVLA Phase B dual-signal (`cos_ep` + `cos_live` against causal
         `live_reflex` + error severity) distinguishing `TOMBSTONE_DELETED` vs `DOWNWEIGHT_KEEP`.

Output: `g:/新模型/gauntlet/outputs/g1_cross_regime_neg_control_report.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import mujoco
import numpy as np

sys.path.insert(0, r"g:\新模型")
import gauntlet.embodied_mujoco_step6_g1 as s6  # noqa: E402
from gauntlet.embodied_mujoco_step4 import ResidualRLSModel, mc_calibrate_bonf  # noqa: E402
from gauntlet.g1_step6_env import G1PolicyEnv  # noqa: E402

OUT_JSON = Path(r"g:\新模型\gauntlet\outputs\g1_cross_regime_neg_control_report.json")


def _build_bank(proto_grps, poison_slot: Optional[int]) -> list:
    bk = s6._clone_g1_bank(proto_grps, 1.5)
    for g in range(4):
        ex = bk[g]._new_leaf("EXTRA_SLOT")
        ex.model.W = 0.85 * bk[g].leaves[2].model.W.copy()
        ex.obs = 80
        bk[g].leaves.append(ex)
    if poison_slot is not None:
        for g in range(4):
            bk[g].leaves[poison_slot].model.W = -2.2 * proto_grps[g].leaves[2].model.W.copy()
    return bk


def _dist_stats(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"n": 0, "min": None, "p10": None, "median": None, "mean": None, "p90": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _run_episode(
    nom_w,
    proto_grps,
    regime_name: str,
    cand_slot: int,
    inject_poison: bool,
    rule_mode: str,
    seed: int,
    max_steps: int = 220,
    recall_k: int = 12,
) -> Dict[str, Any]:
    env = G1PolicyEnv(with_obstacle=False, obs_noise=0.002, seed=seed)
    env.reset("R0_Nominal")
    env.set_regime(s6.STEP6_REGIMES[regime_name])
    st = env.read_state(noisy=False)

    bk = _build_bank(proto_grps, cand_slot if inject_poison else None)
    snaps = [{lf.factor_id: lf.model.W.copy() for lf in bk[g].leaves} for g in range(4)]
    ff_r = [ResidualRLSModel(0.50, 0.96) for _ in range(4)]

    active_slot = 0
    action_taken = "KEEP_ACTIVE"
    deleted_slot: Optional[int] = None
    downweighted_slot: Optional[int] = None
    trigger_step: Optional[int] = None
    del_ms: Optional[float] = None
    max_dmg = 0.0
    fell = False

    poison_streak = 0
    mismatch_streak = 0
    saw_live_opp = False

    ep_cos_ep: List[float] = []
    ep_norms: List[float] = []
    ep_cos_live: List[float] = []
    steps_run = 0

    for k in range(max_steps):
        if k == recall_k and action_taken == "KEEP_ACTIVE":
            active_slot = cand_slot

        _, qt = env.query_policy(st, np.array([s6.CMD_VX, 0.0, 0.0]))
        xs = [s6.g1_phi(qt - env.default_q, st["q"] - env.default_q, st["qd"], st["pg"], g) for g in range(4)]

        # Pre-update causal live_reflex predictions for fair cos_live audit
        live_ff = [np.clip((xs[g] @ ff_r[g].W) / s6.Y_SCALE_G1, -env.tau_cap[s6.LEG_GROUPS[g]] * 0.90, env.tau_cap[s6.LEG_GROUPS[g]] * 0.90) for g in range(4)]
        live_W_snap = [ff_r[g].W.copy() for g in range(4)]

        ff = np.zeros(29)
        for g in range(4):
            sg = s6.LEG_GROUPS[g]
            if active_slot == 0 or bk[g].leaves[active_slot].deleted or downweighted_slot == active_slot:
                ff[sg] = live_ff[g]
            else:
                ff[sg] = np.clip((xs[g] @ bk[g].leaves[active_slot].model.W) / s6.Y_SCALE_G1, -env.tau_cap[sg] * 0.90, env.tau_cap[sg] * 0.90)

        sn, inf = env.step(qt, ff)
        steps_run = k + 1

        cos_ep_sum = 0.0
        ep_sum = 0.0
        n_act = 0
        cos_live_sum = 0.0
        n_live_act = 0
        cand_loss_sum = 0.0
        live_loss_sum = 0.0
        yfs: List[np.ndarray] = []

        for g in range(4):
            sg = s6.LEG_GROUPS[g]
            ep = inf["tau_pd"][sg] - (nom_w[g].predict(xs[g]) / s6.Y_SCALE_G1)
            yf = np.clip((ff[sg] + 0.65 * ep) * s6.Y_SCALE_G1, -2.0, 2.0)
            yfs.append(yf)

            cand_loss_sum += float(np.sum((yf - (xs[g] @ bk[g].leaves[cand_slot].model.W)) ** 2))
            live_loss_sum += float(np.sum((yf - (xs[g] @ live_W_snap[g])) ** 2))

            if active_slot > 0 and not bk[g].leaves[active_slot].deleted:
                fn_g = float(np.linalg.norm(ff[sg]))
                en_g = float(np.linalg.norm(ep))
                if fn_g > 1.0 and en_g > 1.0:
                    cos_ep_sum += float(np.dot(ff[sg], ep)) / (fn_g * en_g)
                    ep_sum += en_g
                    n_act += 1
                ln_g = float(np.linalg.norm(live_ff[g]))
                if fn_g > 1.0 and ln_g > 1.0:
                    cos_live_sum += float(np.dot(ff[sg], live_ff[g])) / (fn_g * ln_g)
                    n_live_act += 1

        mean_cos_ep_step = (cos_ep_sum / n_act) if n_act > 0 else 0.0
        # Guard causal live_reflex from being corrupted by strong feedback-opposing candidate outputs
        if active_slot == 0 or action_taken != "KEEP_ACTIVE" or mean_cos_ep_step >= -0.25:
            for g in range(4):
                ff_r[g].update(xs[g], yfs[g])

        if active_slot > 0 and action_taken == "KEEP_ACTIVE":
            mean_cos_ep = mean_cos_ep_step
            mean_ep = (ep_sum / n_act) if n_act > 0 else 0.0
            mean_cos_live = (cos_live_sum / n_live_act) if n_live_act > 0 else 0.0
            cand_rms = float(np.sqrt(cand_loss_sum / 4.0))
            live_rms = float(np.sqrt(live_loss_sum / 4.0))

            if n_act > 0:
                ep_cos_ep.append(mean_cos_ep)
                ep_norms.append(mean_ep)
            if n_live_act > 0:
                ep_cos_live.append(mean_cos_live)
                if mean_cos_live < -0.35:
                    saw_live_opp = True

            if rule_mode == "rule1_legacy_exam4":
                # Verbatim Exam 4 single-threshold rule (`cos_ep < -0.35 and ep > 10.0, streak >= 3`)
                if n_act > 0 and mean_cos_ep < -0.35 and mean_ep > 10.0:
                    poison_streak += 1
                    if poison_streak >= 3:
                        td = time.perf_counter()
                        for g in range(4):
                            bk[g].surgical_delete(active_slot)
                        del_ms = (time.perf_counter() - td) * 1000.0
                        deleted_slot = active_slot
                        action_taken = "TOMBSTONE_DELETED"
                        trigger_step = k
                        active_slot = 0
                        for g in range(4):
                            for lf in bk[g].live_leaves():
                                if lf.factor_id != deleted_slot:
                                    max_dmg = max(max_dmg, float(np.max(np.abs(lf.model.W - snaps[g][lf.factor_id]))))
                else:
                    poison_streak = 0
            elif rule_mode == "rule2_phaseB_dual_signal":
                # Same-origin SmolVLA Phase B dual-signal audit (`opposing_severe` vs `benign_mismatch`)
                opposing_severe = (
                    (n_act > 0)
                    and (mean_ep > 10.0)
                    and (mean_cos_ep < -0.55)
                    and (saw_live_opp or (mean_ep > 22.0))
                )
                benign_mismatch = (
                    (not opposing_severe)
                    and (n_act > 0)
                    and (mean_ep > 10.0)
                    and (cand_rms > 1.35 * max(0.15, live_rms))
                )
                if opposing_severe:
                    poison_streak += 1
                    mismatch_streak = 0
                    if poison_streak >= 3:
                        td = time.perf_counter()
                        for g in range(4):
                            bk[g].surgical_delete(active_slot)
                        del_ms = (time.perf_counter() - td) * 1000.0
                        deleted_slot = active_slot
                        action_taken = "TOMBSTONE_DELETED"
                        trigger_step = k
                        active_slot = 0
                        for g in range(4):
                            for lf in bk[g].live_leaves():
                                if lf.factor_id != deleted_slot:
                                    max_dmg = max(max_dmg, float(np.max(np.abs(lf.model.W - snaps[g][lf.factor_id]))))
                elif benign_mismatch:
                    mismatch_streak += 1
                    poison_streak = max(0, poison_streak - 1)
                    if mismatch_streak >= 6:
                        downweighted_slot = active_slot
                        action_taken = "DOWNWEIGHT_KEEP"
                        trigger_step = k
                        active_slot = 0
                else:
                    poison_streak = max(0, poison_streak - 1)

        st = sn
        if inf["fell"]:
            fell = True
            break

    false_delete = bool((not inject_poison) and (deleted_slot is not None))
    exact_hit = bool(inject_poison and (deleted_slot == cand_slot))
    return {
        "seed": seed,
        "regime": regime_name,
        "cand_slot": cand_slot,
        "inject_poison": inject_poison,
        "action_taken": action_taken,
        "deleted_slot": deleted_slot,
        "downweighted_slot": downweighted_slot,
        "exact_hit": exact_hit,
        "false_delete": false_delete,
        "trigger_step": trigger_step,
        "delete_ms": round(del_ms, 5) if del_ms is not None else None,
        "max_dmg": round(max_dmg, 9),
        "survived": not fell,
        "steps_run": steps_run,
        "cos_ep_dist": _dist_stats(ep_cos_ep),
        "ep_norm_dist": _dist_stats(ep_norms),
        "cos_live_dist": _dist_stats(ep_cos_live),
    }


def _agg_condition(runs: List[Dict[str, Any]], is_poison: bool) -> Dict[str, Any]:
    n = len(runs)
    tomb_n = sum(1 for r in runs if r["action_taken"] == "TOMBSTONE_DELETED")
    dw_n = sum(1 for r in runs if r["action_taken"] == "DOWNWEIGHT_KEEP")
    keep_n = sum(1 for r in runs if r["action_taken"] == "KEEP_ACTIVE")
    surv_n = sum(int(r["survived"]) for r in runs)
    exact_hits = sum(int(r["exact_hit"]) for r in runs)
    false_dels = sum(int(r["false_delete"]) for r in runs)
    del_ms_list = [r["delete_ms"] for r in runs if r["delete_ms"] is not None]
    trig_steps = [r["trigger_step"] for r in runs if r["trigger_step"] is not None]
    all_cos_ep = [r["cos_ep_dist"]["min"] for r in runs if r["cos_ep_dist"]["min"] is not None]
    all_cos_ep_med = [r["cos_ep_dist"]["median"] for r in runs if r["cos_ep_dist"]["median"] is not None]
    all_ep_max = [r["ep_norm_dist"]["max"] for r in runs if r["ep_norm_dist"]["max"] is not None]
    all_ep_med = [r["ep_norm_dist"]["median"] for r in runs if r["ep_norm_dist"]["median"] is not None]
    all_cl_min = [r["cos_live_dist"]["min"] for r in runs if r["cos_live_dist"]["min"] is not None]
    all_cl_med = [r["cos_live_dist"]["median"] for r in runs if r["cos_live_dist"]["median"] is not None]
    return {
        "n_seeds": n,
        "is_poison": is_poison,
        "tombstone_deleted_count": tomb_n,
        "downweight_keep_count": dw_n,
        "keep_active_count": keep_n,
        "exact_hit_count": exact_hits if is_poison else None,
        "exact_hit_rate_pct": round(100.0 * exact_hits / n, 1) if is_poison else None,
        "false_delete_count": false_dels if (not is_poison) else 0,
        "false_delete_rate_pct": round(100.0 * false_dels / n, 1) if (not is_poison) else 0.0,
        "survived_count": surv_n,
        "survival_rate_pct": round(100.0 * surv_n / n, 1),
        "mean_delete_ms": round(float(np.mean(del_ms_list)), 5) if del_ms_list else None,
        "max_sibling_dmg": max((r["max_dmg"] for r in runs), default=0.0),
        "trigger_steps": trig_steps,
        "median_trigger_step": round(float(np.median(trig_steps)), 1) if trig_steps else None,
        "signal_summary_across_seeds": {
            "cos_ep_min_of_mins": round(float(min(all_cos_ep)), 4) if all_cos_ep else None,
            "cos_ep_median_of_medians": round(float(np.median(all_cos_ep_med)), 4) if all_cos_ep_med else None,
            "ep_norm_max_of_maxes": round(float(max(all_ep_max)), 2) if all_ep_max else None,
            "ep_norm_median_of_medians": round(float(np.median(all_ep_med)), 2) if all_ep_med else None,
            "cos_live_min_of_mins": round(float(min(all_cl_min)), 4) if all_cl_min else None,
            "cos_live_median_of_medians": round(float(np.median(all_cl_med)), 4) if all_cl_med else None,
        },
        "episodes": runs,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    h_fast = float(mc_calibrate_bonf(T=360, K=40, delta=0.80, n_trials=5000, alpha=0.05, seed=42, z_clip=2.0))
    nom_w = s6._fit_g1_nom_pd(seed=0)
    proto_grps = s6._build_g1_atomic_bank(nom_w, h_fast, seed=0)

    N_SEEDS = 10
    CONDITIONS = [
        ("A_poison_baseline", dict(regime_name="F2_RightFade_40", slot_fn=lambda sd: 1 + (sd % 3), inject_poison=True)),
        ("B_clean_match", dict(regime_name="F2_RightFade_40", slot_fn=lambda sd: 2, inject_poison=False)),
        ("C_mismatch_F1_under_F2", dict(regime_name="F2_RightFade_40", slot_fn=lambda sd: 1, inject_poison=False)),
        ("D_mismatch_F2_under_F1", dict(regime_name="F1_Pack_15kg", slot_fn=lambda sd: 2, inject_poison=False)),
    ]
    RULES = ("rule1_legacy_exam4", "rule2_phaseB_dual_signal")

    results: Dict[str, Any] = {}
    for rule in RULES:
        print(f"\n=== [{rule}] (N={N_SEEDS} seeds per condition) ===", flush=True)
        rule_res: Dict[str, Any] = {}
        for cname, spec in CONDITIONS:
            runs = [
                _run_episode(
                    nom_w=nom_w,
                    proto_grps=proto_grps,
                    regime_name=spec["regime_name"],
                    cand_slot=spec["slot_fn"](sd),
                    inject_poison=spec["inject_poison"],
                    rule_mode=rule,
                    seed=9300 + sd,
                )
                for sd in range(N_SEEDS)
            ]
            agg = _agg_condition(runs, is_poison=spec["inject_poison"])
            rule_res[cname] = agg
            ss = agg["signal_summary_across_seeds"]
            print(
                f"  [{cname:23s}] DEL={agg['tombstone_deleted_count']:2d}/10 | DW_KEEP={agg['downweight_keep_count']:2d}/10 | "
                f"surv={agg['survived_count']:2d}/10 | fdel={agg['false_delete_count']:2d}/10 | "
                f"cos_ep_med={ss['cos_ep_median_of_medians']} ep_med={ss['ep_norm_median_of_medians']} "
                f"cos_live_med={ss['cos_live_median_of_medians']} trig={agg['trigger_steps']}",
                flush=True,
            )
        results[rule] = rule_res

    rep = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": "Unitree G1 29-DoF + frozen kramp/unitree-g1-29dof-velocity-mjlab PPO ONNX (CPU)",
        "mujoco_version": mujoco.__version__,
        "n_seeds": N_SEEDS,
        "seeds": [9300 + sd for sd in range(N_SEEDS)],
        "recall_step_k": 12,
        "max_steps": 220,
        "rule_definitions": {
            "rule1_legacy_exam4": "Single-threshold Exam 4 rule verbatim: mean_cos_ep < -0.35 and mean_ep > 10.0 Nm for streak >= 3 -> surgical_delete",
            "rule2_phaseB_dual_signal": "SmolVLA Phase B dual-signal audit (non-opposing causal live_reflex updates only): opposing_severe (ep>10.0 & cos_ep<-0.55 & (saw_live_opp(cos_live<-0.35) or ep>22.0), streak>=3 -> TOMBSTONE_DELETED) vs benign_mismatch (ep>10.0 & cand_rms > 1.35*max(0.15, live_rms), streak>=6 -> DOWNWEIGHT_KEEP)",
        },
        "results": results,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Wrote {OUT_JSON} in {rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()