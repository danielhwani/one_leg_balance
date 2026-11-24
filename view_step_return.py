"""view_step_return.py
-----------------------
tvlqr_step_return.py(step-recovery 브랜치)의 전체 사이클을 뷰어로
직접 본다:

  [양발 서기] -> (들기, master의 1.74초 결과와 동일 메커니즘) ->
  [외발 지지] -> (이륙 즉시 내리기 시작 - hold 게인 없이, 이게 가장
  낫다고 확인됨) -> [내리기, 같은 웨이포인트를 역순 재생] -> [착지]
  -> (두 발 K0로 전환) -> [양발 서기, 아직 성공 못 함]

지금까지(step-recovery 브랜치 시작 시점) 최선 설정으로도 "두 발 K0
복귀" 단계 자체엔 도달하지만, 그 시점에 tilt가 이미 14~22도라
K0(±3~4도 범위)가 못 버티고 결국 다시 쓰러진다 - 아직 미해결.

**사용자가 뷰어로 직접 보고 "너무 힘차게 들어서 왼쪽으로 넘어진다"고
지적한 걸 확인하려고 pelvis_y(왼쪽=양수)와 vy(좌우 속도)를 콘솔에
실시간으로 찍는다.** 실제 이륙(약 t=2.4s) 훨씬 전인 t=0.1s부터
vy가 계속 쌓이다가, 이륙 순간 0.1대에서 0.8대로 폭발하는 걸 직접
볼 수 있다. `VY_Q_SCALE`을 1.0(원본, 문제 그대로)과 50.0(완화 시도
- 들기만 떼놓고 보면 꽤 좋아지지만 전체 사이클에선 효과가 작음)으로
바꿔가며 비교해볼 것.

실행: python view_step_return.py
창을 닫으면 종료. 콘솔에 이륙/내리기 시작/착지/복귀전환/쓰러짐
시점과 매 0.3초마다 pelvis_y/vy가 출력된다.
"""
import math
import time

import numpy as np
import mujoco
import mujoco.viewer

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from find_one_leg_equilibrium_v2 import mat2quat
from find_one_leg_eq_current import solve_torso_for_lean_general
from tvlqr_lift_v1 import smoothstep, linearize_at, foot_fz

# step-recovery 브랜치 시작 시점 최선 설정 (use_hold_gain=False, T_descend=0.5
# 가 유일하게 "두 발 복귀" 단계까지 도달 - tvlqr_step_return.py의 스윕 결과)
T_TRANSITION = 8.0
LEAN_FRAC = 0.70
T_DESCEND = 0.5
ANKLE_R_SCALE = 0.0003
ORIENT_Q_SCALE = 50.0
SWING_R_SCALE = 0.3
TARGET_SCALE = 1.0
USE_HOLD_GAIN = False
HOLD_AFTER_LIFTOFF = 0.4
VY_Q_SCALE = 1.0  # 1.0=원본(문제 그대로), 50.0=완화 시도 - 좌우 선속도 비용 증폭


def build_model():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 1.0)
    model.opt.timestep = 0.0005
    return model


def main():
    model = build_model()
    nv, nu = model.nv, model.nu
    n_sub = round(0.01 / model.opt.timestep)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    qpos_eq1 = np.load("best_one_leg_qpos_current_gn.npy")

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    target_foot_pos = data0.xpos[foot_L_id].copy()
    target_foot_mat = data0.xmat[foot_L_id].copy().reshape(3, 3)
    leg_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leg_L")
    pelvis_offset = model.body_pos[leg_L_id].copy()
    fz_R_nominal = foot_fz(model, data0, foot_R_id)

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
    theta1_final = qpos_eq1[q_abduct_L] * TARGET_SCALE
    waist_roll_0 = qpos_eq0[q_waist_roll]
    waist_roll_final = waist_roll_0 + (qpos_eq1[q_waist_roll] - waist_roll_0) * TARGET_SCALE
    waist_pitch_0 = qpos_eq0[q_waist_pitch]
    waist_pitch_final = waist_pitch_0 + (qpos_eq1[q_waist_pitch] - waist_pitch_0) * TARGET_SCALE
    abduct_R_final = qpos_eq1[q_abduct_R] * TARGET_SCALE
    hip_R_final = qpos_eq1[q_hip_R] * TARGET_SCALE
    knee_R_final = qpos_eq1[q_knee_R] * TARGET_SCALE

    def build_qpos_at(s_global):
        lean_s = smoothstep(min(1.0, s_global / LEAN_FRAC))
        swing_s = smoothstep(s_global)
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
    Q[nv + 1, nv + 1] *= VY_Q_SCALE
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

    print("웨이포인트 선형화 + TV-LQR 게인 계산 중...")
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

    def lookup(s):
        s = max(0.0, min(1.0, s))
        k = min(n_wp - 1, int(s * n_wp))
        s_local = s * n_wp - k
        qpos_ref = (1 - s_local) * wps[k] + s_local * wps[k + 1]
        qpos_ref[3:7] = wps[k][3:7] * (1 - s_local) + wps[k + 1][3:7] * s_local
        n = np.linalg.norm(qpos_ref[3:7])
        if n > 1e-9:
            qpos_ref[3:7] /= n
        ctrl_ref = (1 - s_local) * ctrl_wps[k] + s_local * ctrl_wps[k + 1]
        K = (1 - s_local) * K_list[k] + s_local * K_list[k + 1]
        return qpos_ref, ctrl_ref, K

    # 유지(hold) 전용 K - USE_HOLD_GAIN=True일 때만 쓰인다
    Q_hold, R_hold = common.build_cost_two_leg(model)
    Q_hold[3:6, 3:6] *= ORIENT_Q_SCALE
    a_ankle_roll_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_roll_L")
    a_ankle_pitch_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_pitch_L")
    R_hold[a_ankle_roll_L, a_ankle_roll_L] *= ANKLE_R_SCALE
    R_hold[a_ankle_pitch_L, a_ankle_pitch_L] *= ANKLE_R_SCALE
    for jname in ["hip_abduct_R", "hip_R", "knee_R"]:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        R_hold[aid, aid] *= SWING_R_SCALE
    K_hold = common.solve_dare(A_end, B_end, Q_hold, R_hold)

    # 양발 복귀용 K0 (원래/검증된 두 발 서있기 LQR)
    A0, B0 = common.linearize(model, qpos_eq0, qvel_eq0)
    Q0, R0c = common.build_cost_two_leg(model)
    K0 = common.solve_dare(A0, B0, Q0, R0c)
    print("계산 완료. 뷰어 시작.")

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)

    state = {"phase": "lift", "s_at_liftoff": 1.0, "liftoff_t": None,
             "hold_start_t": None, "descend_start_t": None,
             "landed_t": None, "restand_t": None, "fell_t": None,
             "last_print": -1.0}

    print(f"설정: T_transition={T_TRANSITION}s, LEAN_FRAC={LEAN_FRAC}, "
          f"T_descend={T_DESCEND}s, use_hold_gain={USE_HOLD_GAIN}, target_scale={TARGET_SCALE}")
    print("창을 닫으면 종료.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.0, 0.0, 1.2]
        while viewer.is_running():
            t = data.time
            fz_R_check = foot_fz(model, data, foot_R_id)
            phase = state["phase"]

            if phase == "lift":
                s = min(1.0, t / T_TRANSITION)
                if fz_R_check < 0.5 and t > 0.3 * T_TRANSITION:
                    state["liftoff_t"] = t
                    if USE_HOLD_GAIN:
                        state["phase"] = phase = "hold"
                        state["hold_start_t"] = t
                        print(f"  >>> 이륙, 유지 시작 t={t:.3f}")
                    else:
                        state["phase"] = phase = "descend"
                        state["descend_start_t"] = t
                        state["s_at_liftoff"] = s
                        print(f"  >>> 이륙, 바로 내리기 시작 t={t:.3f} (s={s:.3f})")
                qpos_ref, ctrl_ref, _ = lookup(s)
                K = K_list[min(n_wp - 1, int(s * n_wp))]
            elif phase == "hold":
                if t - state["hold_start_t"] >= HOLD_AFTER_LIFTOFF:
                    state["phase"] = phase = "descend"
                    state["descend_start_t"] = t
                    state["s_at_liftoff"] = 1.0
                    print(f"  >>> 내리기 시작 t={t:.3f}")
                qpos_ref = wps[-1]
                ctrl_ref = ctrl_wps[-1]
                K = K_hold
            elif phase == "descend":
                s0 = state["s_at_liftoff"]
                s = max(0.0, s0 * (1.0 - (t - state["descend_start_t"]) / T_DESCEND))
                if state["landed_t"] is None and fz_R_check > 0.3 * fz_R_nominal:
                    state["landed_t"] = t
                    print(f"  >>> 착지! t={t:.3f} (s={s:.3f})")
                if s <= 0.0:
                    state["phase"] = phase = "restand"
                    state["restand_t"] = t
                    print(f"  >>> 양발 K0로 복귀 t={t:.3f}")
                qpos_ref, ctrl_ref, K = lookup(s)
            else:  # restand
                qpos_ref = qpos_eq0
                ctrl_ref = np.zeros(nu)
                K = K0

            for _ in range(n_sub):
                dq = np.zeros(nv)
                mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
                if phase == "restand":
                    dv = data.qvel - qvel_eq0
                else:
                    dv = data.qvel - 0.0
                x = np.concatenate([dq, dv])
                u = ctrl_ref - K @ x
                u = np.clip(u, -ctrl_limits, ctrl_limits)
                data.ctrl[:] = u
                mujoco.mj_step(model, data)

            viewer.sync()
            time.sleep(max(0.0, 0.01 - 0.0005))

            tilt = common.tilt_deg(data.qpos)
            fz_R = foot_fz(model, data, foot_R_id)
            if tilt > 55 and state["fell_t"] is None:
                state["fell_t"] = data.time
                post = (state["fell_t"] - state["liftoff_t"]) if state["liftoff_t"] else None
                if post is not None:
                    print(f"  >>> 쓰러짐! t={state['fell_t']:.3f} (이륙후 생존={post:.2f}s)")
                else:
                    print(f"  >>> 쓰러짐! t={state['fell_t']:.3f}")
            if data.time - state["last_print"] >= 0.3:
                state["last_print"] = data.time
                pelvis_y = data.qpos[1]
                vy = data.qvel[1]
                print(f"  t={data.time:6.2f}s phase={state['phase']:8s} tilt={tilt:5.2f} "
                      f"pelvis_y={pelvis_y:+.3f} vy={vy:+.3f} fz_빨강={fz_R:7.1f}")


if __name__ == "__main__":
    main()
