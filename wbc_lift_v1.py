"""wbc_lift_v1.py
------------------
전신제어 방향 1단계: K0(고정 선형 상태피드백)를 완전히 빼고, 매 틱
그 순간의 진짜 비선형 중력/코리올리 편향력(data.qfrc_bias, 절대
낡지 않음 - K0처럼 한 지점에서 얼려두지 않음)을 각 관절의 목표각
PD 위에 피드포워드로 얹는다. 아직 몸통자세/CoM 교정(커플링)은
없음 - "교정 없이 중력보상+관절PD만으로 얼마나 버티는지"가 1단계
베이스라인.

목표각 스케줄은 widen.py와 동일(체중이동 ff_weight/ff_arm + CP게이트
s2 기반 ff_knee/ff_hip), 나머지 관절은 전부 qpos_eq0 유지.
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
    nu, nv = model.nu, model.nv
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    # 각 액추에이터 -> (관절 dof 인덱스, kp, qpos_eq0에서의 목표각)
    act_dof = np.zeros(nu, dtype=int)
    act_kp = np.zeros(nu)
    act_base_target = np.zeros(nu)
    for i in range(nu):
        jid = model.actuator_trnid[i, 0]
        qadr = model.jnt_qposadr[jid]
        act_dof[i] = model.jnt_dofadr[jid]
        act_kp[i] = model.actuator_gainprm[i, 0]
        act_base_target[i] = qpos_eq0[qadr]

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
            u = target + data.qfrc_bias[act_dof] / act_kp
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
