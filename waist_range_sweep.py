"""waist_range_sweep.py
-----------------------
waist_roll 가동범위(±25도, 실제 모델)를 메모리에서만 넓혀서(XML
수정 없음, pelvis_width_test.py와 같은 패턴) 체중이동+리프트가
더 잘 되는지 확인.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from waist_budget_sweep import run, build_common

ORIG_RANGE = None


def set_waist_range(model, half_range_deg):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "waist_roll")
    r = math.radians(half_range_deg)
    model.jnt_range[jid] = [-r, r]


def make_model(half_range_deg):
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    global ORIG_RANGE
    if ORIG_RANGE is None:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "waist_roll")
        ORIG_RANGE = [math.degrees(x) for x in model.jnt_range[jid]]
    set_waist_range(model, half_range_deg)
    return model


def main():
    print("=== waist_roll 가동범위 스윕 (WEIGHT_SHIFT_DEG=12, Q 기본) ===")
    for half_deg in [25.0, 35.0, 45.0, 60.0, 90.0]:
        model = make_model(half_deg)
        (qpos_eq0, qvel_eq0, A0, B0, ctrl_limits, a_abduct_R, a_sh_L, a_hip_R, a_knee_R,
         foot_red_id, foot_blue_id, q_waist_roll, n_sub) = build_common(model)
        Q, R = common.build_cost_two_leg(model)
        R = R * 2.0
        K0 = common.solve_dare(A0, B0, Q, R)
        fell, sustained, s2f, tilt_f, waist_max = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id, q_waist_roll,
            weight_shift_deg=12.0, duration_s=45.0)
        status = "생존" if fell is None else f"fell@{fell:.2f}s"
        print(f"  waist_range=±{half_deg:4.0f}deg: {status} sustained_liftoff={sustained} "
              f"s2_final={s2f:.3f} tilt_final={tilt_f:.2f} waist_roll_max={waist_max:.2f}deg")
    print("원래 waist_roll jnt_range(deg):", ORIG_RANGE)


if __name__ == "__main__":
    main()
