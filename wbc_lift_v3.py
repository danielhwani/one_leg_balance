"""wbc_lift_v3.py
------------------
v2의 버그 수정판. v2는 torso(자유관절, body=1)를 루트로 삼은 자코비안
을 다리 관절 열로 잘라서 썼는데, 트리 구조상 부모(torso)는 자식
(다리 관절)에 전혀 영향을 안 받으니 항상 0이었다(의미없는 교정).

진짜 관계는 "발이 고정됐다"는 접촉 제약을 통해서 나온다: 발(foot_L)
자코비안을 [자유관절 6열 | 다리관절 열]로 쪼개면
    Jc_free @ dq_free + Jc_stance @ dq_stance = 0  (발이 안 움직임)
자유관절(몸통) 쪽 원하는 교정(dq_free_des, 기울기 오차를 상쇄하는
방향)을 정하면, 다리관절이 그걸 만들어내려면 얼마나 움직여야
하는지를 역으로 풀 수 있다:
    dq_stance = -pinv(Jc_stance) @ Jc_free @ dq_free_des
(pinv에 rcond=1e-3을 명시 - hip_L/knee_L/ankle_pitch_L이 평행축이라
거의-0인 특이값이 하나 있어서, 기본 rcond로는 그걸 뒤집어서
delta_stance가 수만 단위로 폭발하는 버그가 있었다 - 고쳤다.)

KP_CORRECT=1.0(오차를 한 스텝에 전부 상쇄)로는 45초 내내 안 쓰러지고
버텼지만, s2가 끝까지 0 - 교정이 체중이동(ff_weight로 일부러 만드는
기울임)까지 다 눌러버려서 애초에 리프트를 시도조차 못 했다. 더
약한 KP_CORRECT로 스윕해서, 기울임은 허용하면서 안정화만 하는
지점을 찾는다.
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


def build_model():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    return model


def run(model, qpos_eq0, qvel_eq0, kp_correct, filter_rate=0.0, duration_s=45.0, verbose=False):
    nu, nv = model.nu, model.nv
    n_sub = round(0.01 / model.opt.timestep)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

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

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    com_prev = data.subtree_com[1].copy()
    dt_outer = n_sub * model.opt.timestep

    qpos_ref = qpos_eq0.copy()  # 천천히 실제 자세를 따라가는 교정 기준점(의도된 느린 기울임은 용서)
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))

    cp_y = 0.0
    cp_y_prev = 0.0
    s2 = 0.0
    fell_t = None
    liftoff_t = None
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
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dq_free_des = -kp_correct * dq[0:6]
            if filter_rate > 0.0:
                mujoco.mj_integratePos(model, qpos_ref, filter_rate * dq, 1.0)

            mujoco.mj_jac(model, data, jacp, jacr, data.xpos[foot_blue_id], foot_blue_id)
            Jc = np.vstack([jacp, jacr])
            Jc_free = Jc[:, 0:6]
            Jc_stance = Jc[:, stance_dof]
            delta_stance = -np.linalg.pinv(Jc_stance, rcond=1e-3) @ (Jc_free @ dq_free_des)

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
        fz_blue = foot_fz(model, data, foot_blue_id)
        if liftoff_t is None and t > PHASE1_END and fz_red < 0.5:
            liftoff_t = data.time
        if verbose and tick % 100 == 0:
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} s2={s2:.3f} "
                  f"fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            break
    return fell_t, liftoff_t, s2, common.tilt_deg(data.qpos), fz_red, fz_blue


def main():
    model = build_model()
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    print("=== KP_CORRECT=1.0 고정, filter_rate(기준점이 실제자세를 얼마나 "
          "빨리 따라갈지) 스윕 ===")
    for filter_rate in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]:
        fell, liftoff, s2f, tilt_f, fz_r, fz_b = run(model, qpos_eq0, qvel_eq0, kp_correct=1.0,
                                                       filter_rate=filter_rate,
                                                       duration_s=45.0, verbose=False)
        status = "생존" if fell is None else f"fell@{fell:.2f}s"
        print(f"  filter_rate={filter_rate:.3f}: {status} liftoff={liftoff} s2_final={s2f:.3f} "
              f"tilt_final={tilt_f:.2f}도 fz_R={fz_r:.1f} fz_L={fz_b:.1f}")


if __name__ == "__main__":
    main()
