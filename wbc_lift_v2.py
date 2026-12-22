"""wbc_lift_v2.py
------------------
v1(중력보상+관절PD, 교정없음)은 처음부터(s2=0인 두 발 단계부터도)
tilt가 꾸준히 커지며 t=9.84s에 쓰러졌다 - 교정(커플링) 없이는 아예
서있지도 못한다. 이번엔 지지다리(hip_abduct_L/hip_L/knee_L/
ankle_roll_L/ankle_pitch_L) 쪽에, 매 틱 그 순간의 실제 자코비안
(mj_jac, 절대 안 얼림)으로 "몸통 기울기 오차를 상쇄하려면 지지다리
관절을 얼마나 움직여야 하는지"를 역운동학(자코비안 전치/유사역행렬)
식으로 풀어서 목표각에 더한다 - K0 같은 고정 선형 상태피드백이
아니라 매 순간 다시 계산하는 교정.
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
STANCE_JOINTS = ["hip_abduct_L", "hip_L", "knee_L", "ankle_roll_L", "ankle_pitch_L"]


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu, nv = model.nu, model.nv
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    pelvis_id = 1  # subtree_com[1] 관례와 동일(루트/자유관절 바디)

    act_dof = np.zeros(nu, dtype=int)
    act_kp = np.zeros(nu)
    act_base_target = np.zeros(nu)
    for i in range(nu):
        jid = model.actuator_trnid[i, 0]
        qadr = model.jnt_qposadr[jid]
        act_dof[i] = model.jnt_dofadr[jid]
        act_kp[i] = model.actuator_gainprm[i, 0]
        act_base_target[i] = qpos_eq0[qadr]

    stance_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in STANCE_JOINTS]
    stance_dof = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in STANCE_JOINTS]

    ctrl_limits = np.array([math.radians(30.0)] * nu)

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
    KP_ORIENT = 1.0  # 자코비안 기반 교정 비율(1.0=오차를 한 스텝에 전부 상쇄)

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    com_prev = data.subtree_com[1].copy()
    dt_outer = n_sub * model.opt.timestep

    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))

    cp_y = 0.0
    cp_y_prev = 0.0
    s2 = 0.0
    fell_t = None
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
        ff_knee = math.radians(LIFT_KNEE_DEG) * s2
        ff_hip = math.radians(LIFT_HIP_DEG) * s2

        target = act_base_target.copy()
        target[a_abduct_R] += ff_weight
        target[a_sh_L] += ff_arm
        target[a_knee_R] += ff_knee
        target[a_hip_R] += ff_hip

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_eq0, data.qpos)
            rot_error = dq[3:6]  # 몸통 기울기 오차(탄젠트, qpos_eq0 기준)

            mujoco.mj_jac(model, data, jacp, jacr, data.xpos[pelvis_id], pelvis_id)
            J_rot_stance = jacr[:, stance_dof]  # 3x5
            delta_stance = np.linalg.pinv(J_rot_stance) @ (-KP_ORIENT * rot_error)

            u = target.copy()
            for k, aid in enumerate(stance_act):
                u[aid] += delta_stance[k]
            u = u + data.qfrc_bias[act_dof] / act_kp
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
        if tick % 100 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} s2={s2:.3f} "
                  f"fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            print(f">>> 쓰러짐 t={fell_t:.3f}")
            break
    if fell_t is None:
        print(f">>> {duration_s}s 끝까지 생존! tilt_final={common.tilt_deg(data.qpos):.2f}")


if __name__ == "__main__":
    main()
