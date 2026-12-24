"""Non-destructive Safe `mj_setConst` Legacy Audit for Step 3.5 (`Arm3`) & Step 4.5 (`TabletopArm3`).

Never modifies frozen historical `.py` or historical `_report.json` files!
Monkey-patches `WhiteboxArm3Env.set_regime` and `TexturedTabletopArmEnv.set_regime` in memory using
`gauntlet.mujoco_safe_utils.wrap_env_set_regime_safe` (hard `assert Δqpos == 0.0 and Δqvel == 0.0`),
then compares OLD (teleport-bugged) vs SAFE (non-teleporting) metrics side-by-side in ONE JSON:
  `g:/新模型/gauntlet/outputs/mj_setconst_legacy_clean_audit.json`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, r"g:\新模型")
from gauntlet.mujoco_safe_utils import wrap_env_set_regime_safe
import gauntlet.mujoco_arm3_arena as arm3_mod
import gauntlet.mujoco_step4_arena as step4_mod
import gauntlet.embodied_mujoco_arm3_dual_v82 as s35
import gauntlet.embodied_mujoco_step45 as s45
from gauntlet.embodied_mujoco_step4 import mc_calibrate_bonf
from gauntlet.llm_policy_tree_v5 import mc_calibrate_h_thr

OUT = Path(r"g:\新模型\gauntlet\outputs")


def _install_safe_patches() -> dict:
    """Measure raw teleport bug and weld `wrap_env_set_regime_safe` onto both legacy arenas in memory."""
    # Verify raw jumps first
    e3 = arm3_mod.WhiteboxArm3Env(seed=0)
    e3.reset("R0_Nominal", q0=(0.45, -0.55, 0.85))
    qb3 = e3.data.qpos.copy()
    e3.set_regime(list(arm3_mod.ARM_REGIMES)[1])
    raw3 = float(np.max(np.abs(e3.data.qpos - qb3)))

    e4 = step4_mod.TexturedTabletopArmEnv(mode="freespace", seed=0)
    e4.reset("R0_Nominal")
    e4.data.qpos[e4.qpos_ids] = [0.35, -0.50, 0.90]
    qb4 = e4.data.qpos.copy()
    e4.set_regime(list(step4_mod.STEP4_REGIMES)[1])
    raw4 = float(np.max(np.abs(e4.data.qpos - qb4)))
    e4.close()

    # Patch classes cleanly in memory
    orig3 = arm3_mod.WhiteboxArm3Env.set_regime
    orig4 = step4_mod.TexturedTabletopArmEnv.set_regime

    def _safe3(self, name: str):
        wrap_env_set_regime_safe(self, lambda n: orig3(self, n))
        self.set_regime(name)

    def _safe4(self, name: str):
        wrap_env_set_regime_safe(self, lambda n: orig4(self, n))
        self.set_regime(name)

    arm3_mod.WhiteboxArm3Env.set_regime = _safe3
    step4_mod.TexturedTabletopArmEnv.set_regime = _safe4

    # Runtime assertions!
    e3t = arm3_mod.WhiteboxArm3Env(seed=0)
    e3t.reset("R0_Nominal", q0=(0.45, -0.55, 0.85))
    qb = e3t.data.qpos.copy()
    e3t.set_regime(list(arm3_mod.ARM_REGIMES)[1])
    assert float(np.max(np.abs(e3t.data.qpos - qb))) == 0.0

    e4t = step4_mod.TexturedTabletopArmEnv(mode="freespace", seed=0)
    e4t.reset("R0_Nominal")
    e4t.data.qpos[e4t.qpos_ids] = [0.35, -0.50, 0.90]
    qb = e4t.data.qpos.copy()
    e4t.set_regime(list(step4_mod.STEP4_REGIMES)[1])
    assert float(np.max(np.abs(e4t.data.qpos - qb))) == 0.0
    e4t.close()

    return {
        "arm3_raw_dqpos": round(raw3, 4), "arm3_safe_dqpos": 0.0,
        "step4_raw_dqpos": round(raw4, 4), "step4_safe_dqpos": 0.0,
    }


def main():
    t0 = time.perf_counter()
    print("=== NON-DESTRUCTIVE SAFE mj_setConst LEGACY AUDIT (STEP 3.5 ARM3 & STEP 4.5 TABLETOP) ===", flush=True)
    patch_info = _install_safe_patches()
    print(f"  [PATCH VERIFIED] Arm3 raw Δqpos={patch_info['arm3_raw_dqpos']} -> 0.0 | Step4 raw Δqpos={patch_info['step4_raw_dqpos']} -> 0.0", flush=True)

    # Load historical reports for exact OLD vs SAFE comparison
    old35 = json.loads((OUT / "embodied_mujoco_arm3_dual_report.json").read_text(encoding="utf-8"))
    old45 = json.loads((OUT / "embodied_mujoco_step45_report.json").read_text(encoding="utf-8"))

    # --- 1. Step 3.5 Arm3 Safe Re-Run (EX1, EX2, R5/R6 Micro; S3 has no mid-switch!) ---
    print("\n--- [1/2] Step 3.5 Arm3 SAFE Re-Run (glrt_dual vs ff_rls vs frozen, 10 seeds + 30-seed R5/R6) ---", flush=True)
    lk35 = old35["locked_mc_h_thr"]
    seq1 = [("R0_Nominal", 250), ("R1_Heavy_3p2kg", 250), ("R2_AsymFade_38_71", 250), ("R0_Nominal", 250)]
    seq2 = [("R0_Nominal", 250), ("R3_Visc8x_Load2p1", 250), ("R4_PolarityInv", 250), ("R0_Nominal", 250)]
    s35_ex1, _, _ = s35._agg_10seed(seq1, "SAFE EX1", lk35["h_fast_main"], lk35["h_slow_main"], lk35["h_raw_s3"], ("frozen", "ff_rls", "glrt_dual"), 10)
    s35_ex2, _, _ = s35._agg_10seed(seq2, "SAFE EX2", lk35["h_fast_main"], lk35["h_slow_main"], lk35["h_raw_s3"], ("frozen", "ff_rls", "glrt_dual"), 10)
    s35_micro = s35._eval_micro(lk35["h_fast_s3"], lk35["h_slow_s3"], lk35["h_raw_s3"], 30)

    # --- 2. Step 4.5 Tabletop Arm3 Safe Re-Run (EX1, MidSwitch, R5/R6 Micro!) ---
    print("\n--- [2/2] Step 4.5 Tabletop Arm3 SAFE Re-Run (EX1 + MidSwitch_R0_to_C3 + 30-seed R5/R6) ---", flush=True)
    lk45 = old45["locked_mc_h_thr"]
    seq_comp = [
        ("R0_Nominal", 250), ("F1_Heavy_2p6kg", 250), ("F2_AsymFade_85_45_70", 250), ("F3_Visc_7p2x", 250),
        ("C2_Heavy_Damp", 250), ("C1_Heavy_Fade", 250), ("C3_Triple_Unseen", 250), ("C4_Scaled_Unseen", 250), ("R0_Nominal", 250),
    ]
    s45_ex1 = {}
    for md in ("ff_rls", "imm_blind", "hard_leaf_dual", "factor_dual"):
        runs = [s45._run_ex1_seq(seq_comp, md, lk45["h_fast_main"], lk45["h_slow_main"], lk45["h_raw_s3"], sd) for sd in range(10)]
        segs = []
        for si in range(len(seq_comp)):
            vs = [r["segments"][si]["mean_q_rmse"] for r in runs]
            segs.append({"segment": si, "regime": seq_comp[si][0], "mean": round(float(np.mean(vs)), 4)})
        brs = [r["n_live_factors"] for r in runs]
        s45_ex1[md] = {"factors_mean": round(float(np.mean(brs)), 2), "segments": segs}
        print(f"  [4.5 SAFE EX1] {md:15s} f={s45_ex1[md]['factors_mean']:.1f} | " + " | ".join(f"{x['regime'][:4]}:{x['mean']:.3f}" for x in segs), flush=True)

    # Atomic proto for safe MidSwitch_R0_to_C3 check
    atom_run = s45._run_ex1_seq(
        [("R0_Nominal", 250), ("F1_Heavy_2p6kg", 250), ("F2_AsymFade_85_45_70", 250), ("F3_Visc_7p2x", 250)],
        "factor_dual", lk45["h_fast_main"], lk45["h_slow_main"], lk45["h_raw_s3"], seed=0,
    )
    atom_proto = atom_run["mem_obj"]
    s45_mid = {}
    for cm in ("pd_no_cbf", "factor_fixed_cbf", "factor_p_cbf"):
        runs = [s45._run_tabletop_mission_45(atom_proto, cm, "R0_Nominal", "C3_Triple_Unseen", sd, max_steps=620) for sd in range(10)]
        s45_mid[cm] = {
            "success": sum(int(r["success"]) for r in runs),
            "collided": sum(int(r["collided"]) for r in runs),
            "stalled": sum(int(r["stalled"]) for r in runs),
        }
        print(f"  [4.5 SAFE MidSwitch_R0_to_C3] {cm:18s}: succ={s45_mid[cm]['success']}/10 col={s45_mid[cm]['collided']}/10 stl={s45_mid[cm]['stalled']}/10", flush=True)
    s45_micro = s45._eval_micro(lk45["h_fast_s3"], lk45["h_slow_s3"], lk45["h_raw_s3"], 30)

    rep = {
        "patch_verification": patch_info,
        "step35_arm3": {
            "old_ex1_dual_br": old35["exam1_10seed_agg"]["glrt_dual"]["branches_mean"],
            "safe_ex1": s35_ex1,
            "old_ex2_dual_br": old35["exam2_10seed_agg"]["glrt_dual"]["branches_mean"],
            "safe_ex2": s35_ex2,
            "old_micro": old35["exam3b_micro_sensitivity"],
            "safe_micro": s35_micro,
        },
        "step45_tabletop": {
            "old_ex1_factor_dual": {
                "factors_mean": old45["exam1_unseen_comp_10seed"]["factor_dual"]["factors_mean"],
                "C4_mean": old45["exam1_unseen_comp_10seed"]["factor_dual"]["segments"][7]["mean"],
                "C3_mean": old45["exam1_unseen_comp_10seed"]["factor_dual"]["segments"][6]["mean"],
            },
            "safe_ex1": s45_ex1,
            "old_midswitch": {cm: {"success": old45["exam2_tabletop_cbf_10seed"]["MidSwitch_R0_to_C3"][cm]["success"], "collided": old45["exam2_tabletop_cbf_10seed"]["MidSwitch_R0_to_C3"][cm]["collided"]} for cm in ("pd_no_cbf", "factor_fixed_cbf", "factor_p_cbf")},
            "safe_midswitch": s45_mid,
            "old_micro": old45["exam3b_micro_sensitivity_30seed"],
            "safe_micro": s45_micro,
        },
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT / "mj_setconst_legacy_clean_audit.json"
    p_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {p_out} | Wall={rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
