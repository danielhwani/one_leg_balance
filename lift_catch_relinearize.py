"""lift_catch_relinearize.py
-----------------------------
lift_switch_to_k1.py의 문제: baseline 전이는 s2=1.0(완전 리프트)에
절대 도달하지 못한다(0.3~0.4 근방에서 맴돈다 - 기존에 알려진 사실).
그래서 미리 정해둔 qpos_eq1(ABDUCT_R=0,KNEE_R=30,HIP_R=20 등 "완전
리프트" 가정)로 전환하면 실제 도달한 자세와 너무 달라서 못 쓴다.

대신 "완전 리프트까지 기다렸다 미리 정한 목표로 전환"이 아니라,
**진짜 지속 단일지지가 시작된 순간(fz_red<0.5가 1초 이상 지속된
시점)의 실제 현재 자세/속도를 그대로 스냅샷**해서, 그 지점에서
새로 선형화한 K_catch(+ctrl0_catch, 그 순간의 실제 관절각을 목표로)로
전환한다 - qvel 목표는 0(잔류 속도를 적극적으로 눌러없앤다).

이게 성공하면: "전이 자체의 운동량/오버슈트가 문제였다"는 가설이
더 강하게 확인됨 - 특정 목표 포즈가 아니라 "제대로 재선형화된 닫힌
루프로 전환하는 것 자체"가 핵심이라는 뜻.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import build_ctrl0_full, linearize_at

GRAVITY = 9.81


def run(model, K0, qpos_eq0, qvel_eq0, Q, R, ctrl_limits, n_sub,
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
    sustained_liftoff_t = None
    liftoff_streak_start = None
    caught = False
    caught_t = None
    K_catch = None
    ctrl0_catch = None
    qpos_catch = None
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)

        if not caught:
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
            ff_knee = math.radians(LIFT_KNEE_DEG) * s2
            ff_hip = math.radians(LIFT_HIP_DEG) * s2

            if sustained_liftoff_t is not None and not caught:
                qpos_catch = data.qpos.copy()
                qvel_catch = np.zeros_like(qvel_eq0)
                ctrl0_catch = build_ctrl0_full(model, qpos_catch)
                A_c, B_c = linearize_at(model, qpos_catch, qvel_catch, ctrl0_catch)
                K_catch = common.solve_dare(A_c, B_c, Q, R)
                caught = True
                caught_t = t
                if verbose:
                    print(f"  >>> catch! t={t:.3f}, 재선형화 완료")

        for _ in range(n_sub):
            dq = np.zeros(nv)
            if caught:
                mujoco.mj_differentiatePos(model, dq, 1.0, qpos_catch, data.qpos)
                dv = data.qvel - 0.0
                x = np.concatenate([dq, dv])
                u = ctrl0_catch - K_catch @ x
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
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} s2={s2:.3f} caught={caught} "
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
    return liftoff_t, fell_t, caught_t, sustained_liftoff_t, s2, common.tilt_deg(data.qpos)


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

    print("=== 지속 단일지지(1초+) 시작 순간의 실제 자세를 스냅샷, 그 지점에서 재선형화한 K_catch로 전환 ===")
    liftoff, fell, caught_t, sustained, s2f, tilt_f = run(
        model, K0, qpos_eq0, qvel_eq0, Q, R, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
        widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50, duration_s=90.0, verbose=True)
    print(f"liftoff={liftoff} sustained(catch 기준점)={sustained} caught_t={caught_t} "
          f"fell={fell} s2f={s2f:.3f} tilt_f={tilt_f:.2f}")


if __name__ == "__main__":
    main()
