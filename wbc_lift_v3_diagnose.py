"""wbc_lift_v3_diagnose.py
--------------------------
wbc_lift_v3의 filter_rate>0(기울임 허용) 케이스가 왜 매번 t~8-9.5s
근방에서 쓰러지는지 추적. tilt, 몸통 각속도(qvel[3:6]), delta_stance
각 관절, dq_free_des 를 매 틱 로그해서 "서서히 자라는 진동"인지
확인한다.
"""
import math

import numpy as np
import mujoco

import common
from wbc_lift_v3 import build_model, STANCE_JOINTS
from lift_cp_gated import foot_fz

VERBOSE = False


def run_diag(model, qpos_eq0, qvel_eq0, kp_correct, filter_rate, kd_correct=0.0, duration_s=15.0):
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

    WEIGHT_SHIFT_DEG, SHOULDER_BASE_DEG = 12.0, 45.0
    PHASE1_RAMP_T = 2.0

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)

    qpos_ref = qpos_eq0.copy()
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))

    fell_t = None
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)
        ff_weight = math.radians(WEIGHT_SHIFT_DEG) * s1
        ff_arm = math.radians(SHOULDER_BASE_DEG) * s1

        target = act_base_target.copy()
        target[a_abduct_R] += ff_weight
        target[a_sh_L] += ff_arm

        last_delta = None
        last_dqfree = None
        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dq_free_des = -kp_correct * dq[0:6] - kd_correct * data.qvel[0:6]
            if filter_rate > 0.0:
                mujoco.mj_integratePos(model, qpos_ref, filter_rate * dq, 1.0)

            mujoco.mj_jac(model, data, jacp, jacr, data.xpos[foot_blue_id], foot_blue_id)
            Jc = np.vstack([jacp, jacr])
            Jc_free = Jc[:, 0:6]
            Jc_stance = Jc[:, stance_dof]
            delta_stance = -np.linalg.pinv(Jc_stance, rcond=1e-3) @ (Jc_free @ dq_free_des)
            last_delta = delta_stance
            last_dqfree = dq_free_des

            u = target.copy()
            for k, aid in enumerate(stance_act):
                u[aid] += delta_stance[k]
            u = u + data.qfrc_bias[act_dof] / act_kp
            u_raw = u.copy()
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        tilt = common.tilt_deg(data.qpos)
        fz_red = foot_fz(model, data, foot_red_id)
        fz_blue = foot_fz(model, data, foot_blue_id)
        ang_vel = data.qvel[3:6].copy()
        dq_ref_vs_eq = np.zeros(nv)
        mujoco.mj_differentiatePos(model, dq_ref_vs_eq, 1.0, qpos_eq0, qpos_ref)

        show = (tick % 500 == 0) or (fell_t is None and tilt > 30)
        if show and VERBOSE:
            print(f"t={t:5.2f} tilt={tilt:6.2f} |ang_vel|={np.linalg.norm(ang_vel):6.3f} "
                  f"fz_R={fz_red:6.1f} fz_L={fz_blue:6.1f} "
                  f"delta_stance={np.round(last_delta,4)} "
                  f"dq_free_des={np.round(last_dqfree,4)} "
                  f"ref_drift={np.round(dq_ref_vs_eq[0:6],4)}")
        if tilt > 55 and fell_t is None:
            fell_t = t
            break
    return fell_t, tilt


def main():
    model = build_model()
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    print("=== kd_correct 스윕 (filter_rate=0.01, kp_correct=1.0 고정) ===")
    for kd_correct in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]:
        fell_t, tilt_f = run_diag(model, qpos_eq0, qvel_eq0, kp_correct=1.0, filter_rate=0.01,
                                   kd_correct=kd_correct, duration_s=45.0)
        status = "생존" if fell_t is None else f"fell@{fell_t:.2f}s"
        print(f"  kd_correct={kd_correct:.2f}: {status} tilt_final={tilt_f:.2f}도")


if __name__ == "__main__":
    main()
