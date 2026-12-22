"""lift_cp_widen_diagnose.py
-----------------------------
MPC+CoM비용 전환은 기존(lift_cp_gated_widen.py, widen_rate=0.02 ->
5.8초 지속 이륙) 결과보다 못했다(2026-12-04 확인) - 그래서 다시
이 더 단순한 경로로 돌아왔다. widen_rate=0.02가 "결국 쓰러지는"
구체적 원인을 아직 모른다(CP가 허용범위를 못 지켰는지, 관절이
한계에 걸렸는지, 지지발 무릎이 꺾였는지 등) - 쓰러지기 직전
구간을 촘촘히 로그로 찍어서 직접 확인한다.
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


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu = model.nu
    nv = model.nv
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
    q_hip_L = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_L")]
    q_abduct_L = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_abduct_L")]
    q_knee_R = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_R")]
    q_hip_R = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_R")]
    a_knee_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_L")
    q_ankle_L = None
    for jn in ["ankle_L", "ankle_pitch_L", "ankle_roll_L"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            if q_ankle_L is None:
                q_ankle_L = {}
            q_ankle_L[jn] = model.jnt_qposadr[jid]

    WEIGHT_SHIFT_DEG = 12.0
    SHOULDER_BASE_DEG = 45.0
    PHASE1_RAMP_T = 2.0
    PHASE1_SETTLE_T = 13.0
    PHASE1_END = PHASE1_RAMP_T + PHASE1_SETTLE_T
    LIFT_KNEE_DEG = 30.0
    LIFT_HIP_DEG = 20.0
    cp_y_min, cp_y_max0, s2_rate, lookahead_T = 0.20, 0.40, 2.0, 0.1
    widen_start_t, widen_rate, widen_cap = 5.0, 0.02, 0.50
    duration_s = 45.0

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    com_prev = data.subtree_com[1].copy()
    dt_outer = n_sub * model.opt.timestep

    cp_y = 0.0
    cp_y_prev = 0.0
    s2 = 0.0
    fell_t = None
    log = []
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)
        ff_weight = math.radians(WEIGHT_SHIFT_DEG) * s1
        ff_arm = math.radians(SHOULDER_BASE_DEG) * s1
        cp_y_max = cp_y_max0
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

        u_knee_L_cmd = 0.0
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
            u_knee_L_cmd = u[a_knee_L]

        com_now = data.subtree_com[1].copy()
        com_vel = (com_now - com_prev) / dt_outer
        com_prev = com_now
        omega0 = math.sqrt(GRAVITY / com_now[2])
        cp_y_prev = cp_y
        cp_y = com_now[1] + com_vel[1] / omega0

        tilt = common.tilt_deg(data.qpos)
        fz_red = foot_fz(model, data, foot_red_id)
        fz_blue = foot_fz(model, data, foot_blue_id)
        knee_L_deg = math.degrees(data.qpos[q_knee_L])
        hip_L_deg = math.degrees(data.qpos[q_hip_L])
        abduct_L_deg = math.degrees(data.qpos[q_abduct_L])
        knee_R_deg = math.degrees(data.qpos[q_knee_R])
        hip_R_deg = math.degrees(data.qpos[q_hip_R])
        ff_hip_deg = math.degrees(ff_hip)
        foot_R_h = data.xpos[foot_red_id][2]
        com_h = com_now[2]
        u_knee_L_deg = math.degrees(u_knee_L_cmd)
        log.append((t, tilt, cp_y, cp_y_max, s2, fz_red, fz_blue, knee_L_deg, hip_L_deg,
                     abduct_L_deg, com_h, knee_R_deg, hip_R_deg, ff_hip_deg, foot_R_h, u_knee_L_deg))

        if tilt > 55 and fell_t is None:
            fell_t = data.time
            break

    print(f"fell_t={fell_t}")
    print(f"{'t':>6} {'tilt':>7} {'knee_L':>7} {'u_kneeL':>8} {'fz_L':>8} {'com_h':>7}")
    # 전체 구간은 2초 간격, 쓰러지기 직전 4초는 0.1초 간격으로
    printed = set()
    for row in log:
        t = row[0]
        key = round(t * 5)  # 0.2초 단위
        show = False
        if t < (fell_t - 4.0 if fell_t else duration_s) and key % 10 == 0:
            show = True
        elif fell_t and t >= fell_t - 4.0 and key % 1 == 0 and round(t * 10) not in printed:
            show = True
            printed.add(round(t * 10))
        if show:
            (t_, tilt_, cpy_, cpmax_, s2_, fzr_, fzl_, kl_, hl_, al_, ch_, krd_, hrd_, ffhd_,
             frh_, uklq_) = row
            print(f"{t_:6.2f} {tilt_:7.2f} {kl_:7.2f} {uklq_:8.2f} {fzl_:8.1f} {ch_:7.4f}")


if __name__ == "__main__":
    main()
