"""lift_switch_to_k1.py
------------------------
핵심 발견(2026-12-16): qpos_eq1(한발 자세)에서 qvel=0으로 "순간이동"해서
시작하면, 그 지점에서 제대로 재선형화한 K1(+ctrl0_1 bias)만으로
30초+ 완벽하게 버티고 80N push까지 흡수한다 - 초기 속도 섭동도
~0.5~0.7m/s까지 버틴다. 즉 "한발 평형점이 없다"는 기존 결론은
**열린루프(ctrl=0) 평형점이 없다는 것**이었을 뿐, **닫힌루프
(K1)로는 완전히 안정화 가능**하다 - 범인은 전이(transition) 그 자체.

이 스크립트는 그 가설을 실제로 검증한다: 기존 lift_cp_gated_widen.py의
검증된 전이(K0+ff_weight/arm/knee/hip, CP게이팅)를 s2가 1.0에 도달할
때까지 그대로 쓰고, 그 다음 완전히 K1(+ctrl0_1)으로 전환해서 그 뒤로도
계속 버티는지 본다.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full, linearize_at

GRAVITY = 9.81


def run(model, K0, K1, ctrl0_1, qpos_eq0, qvel_eq0, qpos_eq1, qvel_eq1, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, duration_s=60.0, verbose=False):
    nv = model.nv
    WEIGHT_SHIFT_DEG = 12.0
    SHOULDER_BASE_DEG = 45.0
    PHASE1_RAMP_T = 2.0
    PHASE1_SETTLE_T = 13.0
    PHASE1_END = PHASE1_RAMP_T + PHASE1_SETTLE_T
    LIFT_KNEE_DEG = 30.0
    LIFT_HIP_DEG = 20.0

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    com_prev = data.subtree_com[1].copy()
    dt_outer = n_sub * model.opt.timestep

    cp_y = 0.0
    cp_y_prev = 0.0
    s2 = 0.0
    liftoff_t = None
    fell_t = None
    full_lift_t = None
    switched_t = None
    switched_vy = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
    switched = False
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)

        if not switched:
            ff_weight = math.radians(WEIGHT_SHIFT_DEG) * s1
            ff_arm = math.radians(SHOULDER_BASE_DEG) * s1

            if t >= PHASE1_END:
                widen_t = max(0.0, t - PHASE1_END - widen_start_t)
                cp_y_max = min(widen_cap, cp_y_max0 + widen_rate * widen_t)
                cp_vel_y = (cp_y - cp_y_prev) / 0.01
                predicted_cp_y = cp_y + cp_vel_y * lookahead_T
                if cp_y_min <= predicted_cp_y <= cp_y_max:
                    s2 = min(1.0, s2 + s2_rate * 0.01)
                else:
                    s2 = max(0.0, s2 - s2_rate * 0.01)
                if s2 >= 1.0 and full_lift_t is None:
                    full_lift_t = t
                    switched = True
                    switched_t = t
                    switched_vy = com_prev  # placeholder, will log actual vy below
            ff_knee = math.radians(LIFT_KNEE_DEG) * s2
            ff_hip = math.radians(LIFT_HIP_DEG) * s2

        for _ in range(n_sub):
            dq = np.zeros(nv)
            if switched:
                mujoco.mj_differentiatePos(model, dq, 1.0, qpos_eq1, data.qpos)
                dv = data.qvel - qvel_eq1
                x = np.concatenate([dq, dv])
                u = ctrl0_1 - K1 @ x
            else:
                mujoco.mj_differentiatePos(model, dq, 1.0, qpos_eq0, data.qpos)
                dv = data.qvel - qvel_eq0
                x = np.concatenate([dq, dv])
                u = -K0 @ x
                u[a_abduct_R] += ff_weight
                u[a_sh_L] += ff_arm
                u[a_knee_R] += ff_knee
                u[a_hip_R] += ff_hip
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        com_now = data.subtree_com[1].copy()
        com_vel = (com_now - com_prev) / dt_outer
        com_prev = com_now
        omega0 = math.sqrt(GRAVITY / com_now[2])
        cp_y_prev = cp_y
        cp_y = com_now[1] + com_vel[1] / omega0

        tilt = common.tilt_deg(data.qpos)
        fz_red = foot_fz(model, data, foot_red_id)
        if verbose and tick % 50 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} s2={s2:.3f} switched={switched} "
                  f"com_vel_y={com_vel[1]:+.3f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
        if liftoff_t is None and t > PHASE1_END and fz_red < 0.5:
            liftoff_t = data.time
        if fz_red < 0.5:
            if liftoff_streak_start is None:
                liftoff_streak_start = t
            elif sustained_liftoff_t is None and t - liftoff_streak_start > 1.0:
                sustained_liftoff_t = liftoff_streak_start
        else:
            liftoff_streak_start = None
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print(f"  >>> 쓰러짐! t={fell_t:.3f}")
            break
    return (liftoff_t, fell_t, full_lift_t, switched_t, sustained_liftoff_t, s2,
            common.tilt_deg(data.qpos))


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

    print("한발 평형점 계산 중...")
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1 = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1)
    K1 = common.solve_dare(A1, B1, Q, R)

    ctrl_limits = np.array([math.radians(30.0)] * nu)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== 기존 전이(baseline)로 s2=1.0까지 리프트 후 K1(한발 전용)로 전환 ===")
    liftoff, fell, full_lift, switched_t, sustained, s2f, tilt_f = run(
        model, K0, K1, ctrl0_1, qpos_eq0, qvel_eq0, qpos_eq1, qvel_eq1, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
        widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50, duration_s=60.0, verbose=True)
    print(f"liftoff={liftoff} switched_t(s2=1.0)={switched_t} fell={fell} "
          f"sustained={sustained} s2f={s2f:.3f} tilt_f={tilt_f:.2f}")


if __name__ == "__main__":
    main()
