"""lift_cp_widen_stance_kp.py
------------------------------
lift_cp_widen_diagnose.py에서 찾은 원인: 지지발(foot_L)의 무릎이
하중이 늘 때마다 "새로운 더 높은 평평한 수준"으로 서서히 밀려
올라가다(정상상태 오차, P-only 피드백의 전형적 증상) 결국 t=29.2s
근처에서 좌굴처럼 폭주해 쓰러진다(knee_L 5도->31도, com_h 1.93m
->1.75m가 1초 안에 벌어짐).

이미 LEG_ACTUATORS 전체에 kp/kv x3.0이 걸려있다(lift_cp_gated*.py
공통) - 이번엔 지지 다리(knee_L/hip_L/hip_abduct_L, "서서 버티는"
세 관절)만 추가로 더 강하게(x1.5~x3 추가) 올려서 서서히 커지는
오차 자체가 줄어드는지 직접 확인한다.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz

GRAVITY = 9.81

STANCE_ACTUATORS = ["act_knee_L"]


def run(model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        q_knee_L,
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, duration_s=45.0, verbose=False):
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
    sustained_liftoff_t = None
    liftoff_streak_start = None
    knee_L_max = 0.0
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)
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
        ff_knee = math.radians(LIFT_KNEE_DEG) * s2
        ff_hip = math.radians(LIFT_HIP_DEG) * s2

        for _ in range(n_sub):
            dq = np.zeros(nv)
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
        knee_L_deg = math.degrees(data.qpos[q_knee_L])
        knee_L_max = max(knee_L_max, knee_L_deg)
        if verbose and tick % 200 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} CP_y={cp_y:+.3f} s2={s2:.3f} "
                  f"knee_L={knee_L_deg:5.1f} fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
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
            break
    return liftoff_t, fell_t, full_lift_t, sustained_liftoff_t, s2, common.tilt_deg(data.qpos), knee_L_max


def main():
    print("=== 지지무릎(knee_L만) kp/kv 추가 배율 스윕 (hip_L/hip_abduct_L은 안 건드림) ===")
    print("(기본 전체 x3.0 위에 추가로 더 - widen_rate=0.02 고정)")
    for extra_scale in [1.0, 1.5, 2.0, 3.0, 5.0]:
        model = common.load_model()
        widen_pelvis(model, 0.40)
        set_feet(model, 0.28, 0.16, 0.0)
        scale_kp_kv(model, LEG_ACTUATORS, 3.0)
        if extra_scale != 1.0:
            scale_kp_kv(model, STANCE_ACTUATORS, extra_scale)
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
        q_knee_L = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_L")]

        liftoff, fell, full_lift, sustained, s2f, tilt_f, knee_max = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id, q_knee_L,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50,
            duration_s=45.0, verbose=False)
        tag = ""
        if sustained is not None and fell is None:
            tag = "  <<< 완전/지속 이륙 하고도 생존!"
        elif fell is not None:
            tag = "  (쓰러짐)"
        print(f"  extra_scale={extra_scale:.1f}: liftoff={liftoff} fell={fell} "
              f"full_lift={full_lift} sustained={sustained} s2_final={s2f:.3f} "
              f"tilt_final={tilt_f:.2f}도 knee_L_max={knee_max:.1f}도{tag}")


if __name__ == "__main__":
    main()
