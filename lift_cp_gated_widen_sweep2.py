"""lift_cp_gated_widen_sweep2.py
--------------------------------
2026-12-09 결론의 "다음 단계 1" - 구조를 더 바꾸지 않고, 기존
CP-게이팅 스케줄(`lift_cp_gated_widen.py`)의 파라미터를 더 촘촘하게
스윕해서 지금까지 최선(widen_rate=0.02, 31.21초 쓰러짐/25.41초 진짜
단일지지)을 넘을 수 있는지 확인한다. 구조는 그대로 재사용
(`lift_cp_gated_widen.run`), 1단계로 widen_rate/cp_y_max0/
widen_start_t 3개를 s2_rate=2.0(기존값) 고정하고 넓게 스윕해서
유망한 영역을 찾는다.
"""
import math
import time

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated_widen import run


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu = model.nu
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    A0, B0 = common.linearize(model, qpos_eq0, qvel_eq0)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    K0 = common.solve_dare(A0, B0, Q, R)
    ctrl_limits = np.array([math.radians(30.0)] * nu)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    BASELINE_FELL = 31.21
    BASELINE_SUSTAINED = 25.41

    results = []
    t0 = time.time()
    combos = [(wr, cmax, wst)
              for wr in [0.01, 0.015, 0.02, 0.025, 0.03, 0.04]
              for cmax in [0.35, 0.40, 0.45, 0.50]
              for wst in [2.0, 5.0, 8.0, 12.0]]
    print(f"=== 1단계 스윕: widen_rate x cp_y_max0 x widen_start_t = {len(combos)}개 조합 (s2_rate=2.0 고정) ===")
    for wr, cmax, wst in combos:
        liftoff, fell, full_lift, sustained, s2f, tilt_f = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
            cp_y_min=0.20, cp_y_max0=cmax, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=wst, widen_rate=wr, widen_cap=max(cmax, 0.50),
            duration_s=45.0, verbose=False)
        results.append((wr, cmax, wst, liftoff, fell, full_lift, sustained, s2f, tilt_f))
        tag = ""
        if fell is None:
            tag = "  <<< 안 쓰러짐!"
        elif sustained is not None and (fell - sustained) > (BASELINE_FELL - BASELINE_SUSTAINED):
            tag = "  <<< 기존보다 긴 지속 단일지지"
        print(f"  widen_rate={wr:.3f} cp_y_max0={cmax:.2f} widen_start_t={wst:5.1f}: "
              f"fell={fell} sustained={sustained} full_lift={full_lift} s2f={s2f:.2f} tilt_f={tilt_f:.1f}{tag}")
    print(f"총 소요 {time.time()-t0:.1f}초")

    print("\n=== 상위 10개 (쓰러지지 않음 > 지속시간 긴 순) ===")
    def score(r):
        wr, cmax, wst, liftoff, fell, full_lift, sustained, s2f, tilt_f = r
        if fell is None:
            return (2, 1e9)
        if sustained is not None:
            return (1, fell - sustained)
        return (0, fell)
    results.sort(key=score, reverse=True)
    for r in results[:10]:
        wr, cmax, wst, liftoff, fell, full_lift, sustained, s2f, tilt_f = r
        print(f"  widen_rate={wr:.3f} cp_y_max0={cmax:.2f} widen_start_t={wst:5.1f}: "
              f"fell={fell} sustained={sustained} s2f={s2f:.2f}")


if __name__ == "__main__":
    main()
