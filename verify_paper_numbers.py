"""One-command verifier printing all headline paper metrics from the 6 locked JSON logs."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "gauntlet" / "outputs"


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main() -> None:
    a = load("mj_setconst_legacy_clean_audit.json")
    print("[MuJoCo 4.2 Fix]", a["patch_verification"])
    ex1 = a["step35_arm3"]["safe_ex1"]
    ex2 = a["step35_arm3"]["safe_ex2"]
    print(f"[Arm3] Ex1 R0 return: FF-RLS={ex1['ff_rls']['segments'][3]['mean']} vs Dual={ex1['glrt_dual']['segments'][3]['mean']} (br={ex1['glrt_dual']['branches_mean']})")
    print(f"[Arm3] Ex2 R0 return: FF-RLS={ex2['ff_rls']['segments'][3]['mean']} vs Dual={ex2['glrt_dual']['segments'][3]['mean']} (br={ex2['glrt_dual']['branches_mean']})")
    tb = a["step45_tabletop"]
    print(f"[Tabletop MidSwitch] PD={tb['safe_midswitch']['pd_no_cbf']['success']}/10, FixedCBF={tb['safe_midswitch']['factor_fixed_cbf']['success']}/10, Dual+P-CBF={tb['safe_midswitch']['factor_p_cbf']['success']}/10")
    for m in ("ff_rls", "imm_blind", "hard_leaf_dual", "factor_dual"):
        segs = {s["regime"]: s["mean"] for s in tb["safe_ex1"][m]["segments"]}
        print(f"  Tabletop {m:14s}: fac={tb['safe_ex1'][m]['factors_mean']} C3={segs['C3_Triple_Unseen']} C4={segs['C4_Scaled_Unseen']} R0_end={segs['R0_Nominal']}")

    g56 = load("embodied_mujoco_step56_go2_report.json")
    g57 = load("embodied_mujoco_step57_go2_patch.json")
    print(f"\n[Go2] raw_dqpos={g56['mj_setconst_bugfix']['raw_mj_setConst_max_abs_dqpos']} safe={g56['mj_setconst_bugfix']['safe_patch_max_abs_dqpos']} mem={g56['plugin_memory_bytes']['total_per_factor_set_bytes']}B")
    print(f"[Go2 Step57 totals/100]", g57["exam1_totals_of_100"])
    print(f"[Go2 S3 shoves]", {k: (v["raw_4leg"]["rate"], v["gait_ar1_fast"]["rate"]) for k, v in g56["exam3_s3_and_sensitivity_30seed"]["s3_shoves"].items()})
    print(f"[Go2 Exam1B]", {k: v["survived_all_8"] for k, v in g57["exam1b_multiround_10seed"]["methods"].items()})
    print(f"[Go2 Exam4 hot-delete]", {k: g56["exam4_hot_delete"][k] for k in ("delete_ms", "untouched_param_damage", "live_delta_x_m")})

    g65 = load("embodied_mujoco_step65_g1_final_report.json")
    print(f"\n[G1 Exam1B /8]", {k: (v["survived_all_6"], v["first25_rmse"]["F2_2"]) for k, v in g65["exam1b_with_roboada_8seed"]["methods"].items()})
    print(f"[G1 Exam2 OBS]", {r: {m: d[m]["success"] for m in ("raw_no_cbf", "ff_rls_yaw_cbf", "imm4_yaw_cbf", "dual_ff_yaw_cbf")} for r, d in g65["exam2_yaw_obs_10seed"].items()})
    print(f"[G1 S3 gated]", {k: f"{v['count']}/{v['n_seeds']}" for k, v in g65["exam3_s3_gated_30seed"]["shoves"].items()})
    print(f"[G1 Exam4 step65]", g65["exam4_auto_toxic_delete_10seed"])

    nc = load("g1_cross_regime_neg_control_report.json")
    print("\n[G1 4x2 Cross-Regime]")
    for rn in ("rule1_legacy_exam4", "rule2_phaseB_dual_signal"):
        for cn, cv in nc["results"][rn].items():
            print(f"  {rn:24s} | {cn:23s} | DEL={cv['tombstone_deleted_count']}/10 DW={cv['downweight_keep_count']}/10 SURV={cv['survived_count']}/10 ms={cv['mean_delete_ms']}")

    pb = load("vla_smolvla_libero_phaseB_report.json")
    print(f"\n[SmolVLA LIBERO] params={pb['n_params']} frozen={pb['zero_weight_modifications']} dtype={pb['dtype']}")
    ga = pb["group_a_nominal_r0"]
    print(f"  R0: Pure={ga['pure']['succ']}/{ga['pure']['n']} Ours={ga['ours']['succ']}/{ga['ours']['n']} torque_fpr={ga['r0_torque_fpr_pct']}% vis_soft={ga['r0_vis_soft_alert_episodes']}/15")
    for k, v in pb["group_b_ood_dynamics"].items():
        print(f"  {k}: Pure={v['pure']['succ']}/{v['pure']['n']} Ours={v['ours']['succ']}/{v['ours']['n']}")
    for k, v in pb["group_c_visual_sentinel"].items():
        print(f"  {k}: Pure={v['pure']['succ']}/{v['pure']['n']} (blind={v['pure']['mean_blind_sabotage_steps']}) Ours={v['ours']['succ']}/{v['ours']['n']} (det={v['ours']['detected_rate']}, pre={v['ours']['pre_sabotage_alerts']}, blind={v['ours']['mean_blind_sabotage_steps']})")
    gd = pb["group_d_toxic_delete_and_neg_controls"]
    print(f"  d1 poison: no_aud={gd['d1_no_audit_poison']['succ']}/5 ours={gd['d1_ours_auto_delete']['succ']}/5 hits={gd['d1_ours_auto_delete']['exact_hits']} ms={gd['d1_ours_auto_delete']['mean_delete_ms']} dmg={gd['d1_ours_auto_delete']['max_sibling_dmg']}")
    print(f"  d2a benign: succ={gd['d2a_clean_mismatch_neg_control']['succ']}/5 dw={gd['d2a_clean_mismatch_neg_control']['downweight_keep_count']} fdel={gd['d2a_clean_mismatch_neg_control']['false_deletes']}")
    print(f"  d2b transient:", gd["d2b_transient_visual_neg_control"])


if __name__ == "__main__":
    main()
