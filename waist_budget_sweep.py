"""waist_budget_sweep.py
------------------------
근본 원인: waist_roll(허리 좌우 비틀림, 가동범위 ±25도)이 순수
체중이동(WEIGHT_SHIFT_DEG=12도)만으로도 거의 -25도까지 눌어붙는다.
리프트를 시도할 여유가 없다.

두 가지를 빠르게 스윕:
(A) WEIGHT_SHIFT_DEG를 줄여서 waist_roll에 여유를 남기면 더 오래/
    제대로 버티는지.
(B) Q[waist_roll 각도]를 올려서 waist_roll이 덜 돌게(=부담을 다른
    관절로 분산하게) 만들면 더 나은지.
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


def run(model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id, q_waist_roll,
        weight_shift_deg, duration_s=45.0):
    nv = model.nv
    SHOULDER_BASE_DEG = 45.0
    PHASE1_RAMP_T = 2.0
    PHASE1_SETTLE_T = 13.0
    PHASE1_END = PHASE1_RAMP_T + PHASE1_SETTLE_T
    LIFT_KNEE_DEG = 30.0
    LIFT_HIP_DEG = 20.0
    cp_y_min, cp_y_max0, s2_rate, lookahead_T = 0.20, 0.40, 2.0, 0.1
    widen_start_t, widen_rate, widen_cap = 5.0, 0.02, 0.50

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    com_prev = data.subtree_com[1].copy()
    dt_outer = n_sub * model.opt.timestep

    cp_y, cp_y_prev, s2 = 0.0, 0.0, 0.0
    fell_t = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
    waist_roll_max_abs = 0.0
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)
        ff_weight = math.radians(weight_shift_deg) * s1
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
        waist_roll_max_abs = max(waist_roll_max_abs, abs(math.degrees(data.qpos[q_waist_roll])))
        if fz_red < 0.5:
            if liftoff_streak_start is None:
                liftoff_streak_start = t
            elif sustained_liftoff_t is None and t - liftoff_streak_start > 1.0:
                sustained_liftoff_t = liftoff_streak_start
        else:
            liftoff_streak_start = None
        if tilt > 55 and fell_t is None:
            fell_t = t
            break
    return fell_t, sustained_liftoff_t, s2, common.tilt_deg(data.qpos), waist_roll_max_abs


def build_common(model):
    nu, nv = model.nu, model.nv
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    A0, B0 = common.linearize(model, qpos_eq0, qvel_eq0)
    ctrl_limits = np.array([math.radians(30.0)] * nu)
    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    q_waist_roll = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "waist_roll")]
    n_sub = round(0.01 / model.opt.timestep)
    return (qpos_eq0, qvel_eq0, A0, B0, ctrl_limits, a_abduct_R, a_sh_L, a_hip_R, a_knee_R,
            foot_red_id, foot_blue_id, q_waist_roll, n_sub)


def make_model():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    return model


def main():
    print("=== (A) WEIGHT_SHIFT_DEG 스윕 (Q 기본) ===")
    model = make_model()
    (qpos_eq0, qvel_eq0, A0, B0, ctrl_limits, a_abduct_R, a_sh_L, a_hip_R, a_knee_R,
     foot_red_id, foot_blue_id, q_waist_roll, n_sub) = build_common(model)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    K0 = common.solve_dare(A0, B0, Q, R)
    for wsd in [12.0, 10.0, 8.0, 6.0, 4.0]:
        fell, sustained, s2f, tilt_f, waist_max = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id, q_waist_roll,
            weight_shift_deg=wsd, duration_s=45.0)
        status = "생존" if fell is None else f"fell@{fell:.2f}s"
        print(f"  WEIGHT_SHIFT_DEG={wsd:5.1f}: {status} sustained_liftoff={sustained} "
              f"s2_final={s2f:.3f} tilt_final={tilt_f:.2f} waist_roll_max={waist_max:.2f}deg")

    print()
    print("=== (B) Q[waist_roll] 가중치 스윕 (WEIGHT_SHIFT_DEG=12 고정) ===")
    jid_wr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "waist_roll")
    dof_wr = model.jnt_dofadr[jid_wr]
    for wq in [0.01, 1.0, 10.0, 50.0, 200.0]:
        Qb, Rb = common.build_cost_two_leg(model)
        Rb = Rb * 2.0
        Qb[dof_wr, dof_wr] = wq
        Kb = common.solve_dare(A0, B0, Qb, Rb)
        fell, sustained, s2f, tilt_f, waist_max = run(
            model, Kb, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id, q_waist_roll,
            weight_shift_deg=12.0, duration_s=45.0)
        status = "생존" if fell is None else f"fell@{fell:.2f}s"
        print(f"  Q[waist_roll]={wq:7.2f}: {status} sustained_liftoff={sustained} "
              f"s2_final={s2f:.3f} tilt_final={tilt_f:.2f} waist_roll_max={waist_max:.2f}deg")


if __name__ == "__main__":
    main()
