"""measure_vy_at_liftoff.py
----------------------------
2026-11-24 세션 마지막에 찾은 핵심 메커니즘: 실제 이륙 전부터 좌측
속도(vy)가 계속 쌓이다가, 접촉이 끊기는 순간 그걸 막던 스탠스발의
지지 반력이 사라지면서 폭발한다. 리언(체중이동)의 명령 속도 프로파일
(smoothstep)은 중간에서 최고 속도를 찍는데, 실제 이륙은 그 "중간"
근처(s_global≈0.3)에서 일어난다 - 즉 리언이 아직 속도를 줄이기도
전에 접촉이 끊기는 셈이다.

이 스크립트는 T_transition/LEAN_FRAC을 바꿔가며 "실제 이륙 순간의
vy"만 직접 측정한다 - 전체 생존시간이 아니라, 이 근본 원인 자체를
얼마나 줄일 수 있는지를 본다.
"""
import math

import numpy as np
import mujoco

import common
from find_one_leg_equilibrium_v2 import mat2quat
from find_one_leg_eq_current import solve_torso_for_lean_general
from tvlqr_lift_v1 import smoothstep, linearize_at, foot_fz
from tvlqr_step_return import build_model


def measure(T_transition, LEAN_FRAC, duration_s=8.0, eq_path="best_one_leg_qpos_current_gn.npy"):
    model = build_model()
    nv, nu = model.nv, model.nu
    n_sub = round(0.01 / model.opt.timestep)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    qpos_eq1 = np.load(eq_path)
    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    target_foot_pos = data0.xpos[foot_L_id].copy()
    target_foot_mat = data0.xmat[foot_L_id].copy().reshape(3, 3)
    leg_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leg_L")
    pelvis_offset = model.body_pos[leg_L_id].copy()

    def jq(name):
        return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]

    q_abduct_L = jq("hip_abduct_L")
    q_hip_L, q_knee_L = jq("hip_L"), jq("knee_L")
    q_ankle_roll_L, q_ankle_pitch_L = jq("ankle_roll_L"), jq("ankle_pitch_L")
    q_abduct_R, q_hip_R, q_knee_R = jq("hip_abduct_R"), jq("hip_R"), jq("knee_R")
    q_waist_roll, q_waist_pitch = jq("waist_roll"), jq("waist_pitch")
    theta2 = qpos_eq0[q_hip_L]
    theta3 = qpos_eq0[q_knee_L]
    theta4 = qpos_eq0[q_ankle_roll_L]
    theta5 = qpos_eq0[q_ankle_pitch_L]
    theta1_final = qpos_eq1[q_abduct_L]
    waist_roll_0, waist_roll_final = qpos_eq0[q_waist_roll], qpos_eq1[q_waist_roll]
    waist_pitch_0, waist_pitch_final = qpos_eq0[q_waist_pitch], qpos_eq1[q_waist_pitch]
    abduct_R_final = qpos_eq1[q_abduct_R]
    hip_R_final = qpos_eq1[q_hip_R]
    knee_R_final = qpos_eq1[q_knee_R]

    def build_qpos_at(s):
        lean_s = smoothstep(min(1.0, s / LEAN_FRAC))
        swing_s = smoothstep(s)
        theta1 = theta1_final * lean_s
        P0, R0 = solve_torso_for_lean_general(theta1, theta2, theta3, theta4, theta5,
                                               target_foot_pos, target_foot_mat, pelvis_offset)
        quat0 = mat2quat(R0)
        qpos = qpos_eq0.copy()
        qpos[0:3] = P0
        qpos[3:7] = quat0
        qpos[q_abduct_L] = theta1
        qpos[q_waist_roll] = waist_roll_0 + (waist_roll_final - waist_roll_0) * lean_s
        qpos[q_waist_pitch] = waist_pitch_0 + (waist_pitch_final - waist_pitch_0) * lean_s
        qpos[q_abduct_R] = abduct_R_final * swing_s
        qpos[q_hip_R] = hip_R_final * swing_s
        qpos[q_knee_R] = knee_R_final * swing_s
        return qpos

    def ctrl_of(qpos):
        c = np.zeros(nu)
        for i in range(nu):
            jid = model.actuator_trnid[i, 0]
            qadr = model.jnt_qposadr[jid]
            c[i] = qpos[qadr]
        return c

    Q, R = common.build_cost_two_leg(model)
    ctrl_limits = np.array([math.radians(30.0)] * nu)
    for jname in ["hip_R", "hip_L", "knee_R", "knee_L"]:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        jrange = model.jnt_range[jid]
        ctrl_limits[aid] = max(abs(jrange[0]), abs(jrange[1]))
    for jname in ["hip_abduct_R", "hip_R", "knee_R"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        dofadr = model.jnt_dofadr[jid]
        Q[dofadr, dofadr] *= 30.0
        Q[nv + dofadr, nv + dofadr] *= 30.0

    n_wp = 40
    wps = [build_qpos_at(i / n_wp) for i in range(n_wp + 1)]
    ctrl_wps = [ctrl_of(q) for q in wps]
    A_list, B_list = [], []
    for q, c in zip(wps, ctrl_wps):
        A, B = linearize_at(model, q, c, nv, nu)
        A_list.append(A)
        B_list.append(B)
    P = Q.copy()
    K_list = [None] * (n_wp + 1)
    A_end, B_end = A_list[-1], B_list[-1]
    for _ in range(200):
        BtP = B_end.T @ P
        K_end = np.linalg.solve(R + BtP @ B_end, BtP @ A_end)
        P = Q + A_end.T @ P @ A_end - A_end.T @ P @ B_end @ K_end
    K_list[n_wp] = K_end
    for k in range(n_wp - 1, -1, -1):
        A, B = A_list[k], B_list[k]
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P = Q + A.T @ P @ A - A.T @ P @ B @ K
        K_list[k] = K

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    liftoff = None
    vy_at_liftoff = None
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s = min(1.0, t / T_transition)
        k = min(n_wp - 1, int(s * n_wp))
        s_local = s * n_wp - k
        qpos_ref = (1 - s_local) * wps[k] + s_local * wps[k + 1]
        qpos_ref[3:7] = wps[k][3:7] * (1 - s_local) + wps[k + 1][3:7] * s_local
        n = np.linalg.norm(qpos_ref[3:7])
        if n > 1e-9:
            qpos_ref[3:7] /= n
        ctrl_ref = (1 - s_local) * ctrl_wps[k] + s_local * ctrl_wps[k + 1]
        K = K_list[k]
        fz_R = foot_fz(model, data, foot_R_id)
        if liftoff is None and fz_R < 0.5 and t > 0.3 * T_transition:
            liftoff = t
            vy_at_liftoff = data.qvel[1]
            break
        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dv = data.qvel - 0.0
            x = np.concatenate([dq, dv])
            u = ctrl_ref - K @ x
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)
    return liftoff, vy_at_liftoff


def main():
    print("=== T_transition x LEAN_FRAC 2D 그리드: 이륙 순간 vy 측정 ===")
    best = None
    for T in [8.0, 10.0, 12.0, 14.0, 16.0]:
        for lf in [0.5, 0.6, 0.7, 0.8]:
            liftoff, vy = measure(T, lf)
            if liftoff is None:
                print(f"T={T},LF={lf}: 8초 내 이륙 없음")
                continue
            print(f"T={T},LF={lf}: liftoff={liftoff:.2f} vy_at_liftoff={vy:+.4f}")
            if best is None or abs(vy) < abs(best[0]):
                best = (vy, T, lf, liftoff)
    print("BEST (|vy| 최소):", best)


if __name__ == "__main__":
    main()
