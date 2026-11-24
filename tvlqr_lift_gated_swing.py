"""tvlqr_lift_gated_swing.py
-----------------------------
오늘 발견: 실제 이륙 순간 발이 올라간 양의 95.7%가 리언(펠비스가
기울며 내려앉는 것)만으로 설명되고, 스윙(무릎/고관절) 자체는 거의
기여가 없다 - "드는 것"이 사실상 "쓰러지는 것"과 같은 동작이었다.
반대로 스윙을 먼저 빨리 끝내봤더니(SWING_FRAC<LEAN_FRAC) 오히려 더
빨리 무너졌다 - 아직 체중을 받고 있는 다리의 무릎을 구부리면 그냥
붕괴한다(2026-11-20에 이미 확인된 패턴의 재현).

이번엔 둘 다 고정 스케줄로 묶지 않고 분리한다:
  - 리언(체중이동)은 시간 기준 그대로(이게 자연스러운 흐름이라 안
    바꿈).
  - 스윙(무릎/고관절/외전)은 **실제 측정된 접촉력이 충분히 빠진
    뒤에만** 전진하도록 게이팅한다 - 체중이 아직 많이 남아있으면
    무릎을 굽히지 않고 대기(또는 후퇴), 충분히 빠지면 그만큼만
    진행한다.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from find_one_leg_equilibrium_v2 import mat2quat
from find_one_leg_eq_current import solve_torso_for_lean_general
from tvlqr_lift_v1 import smoothstep, linearize_at, foot_fz


def build_model():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 1.0)
    model.opt.timestep = 0.0005
    return model


def run(T_transition=8.0, LEAN_FRAC=0.70, gate_fz_frac=0.3, swing_rate=1.0,
        duration_s=15.0, verbose=False, tag="", eq_path="best_one_leg_qpos_current_gn.npy",
        use_hold_gain=False, ankle_r_scale=0.0003, orient_q_scale=50.0, swing_r_scale=0.3,
        hold_switch_swing_s=0.95):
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
    theta1_final = qpos_eq1[q_abduct_L]
    waist_roll_0, waist_roll_final = qpos_eq0[q_waist_roll], qpos_eq1[q_waist_roll]
    waist_pitch_0, waist_pitch_final = qpos_eq0[q_waist_pitch], qpos_eq1[q_waist_pitch]
    abduct_R_final = qpos_eq1[q_abduct_R]
    hip_R_final = qpos_eq1[q_hip_R]
    knee_R_final = qpos_eq1[q_knee_R]

    def build_qpos(lean_s, swing_s):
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

    def build_qpos_at(s_global):  # 원래(결합) 스케줄 - 웨이포인트/K 테이블 생성용으로만 사용
        lean_s = smoothstep(min(1.0, s_global / LEAN_FRAC))
        swing_s = smoothstep(s_global)
        return build_qpos(lean_s, swing_s)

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

    # 유지(hold) 전용 K - use_hold_gain=True일 때만 쓰인다 (master의 1.74초
    # 결과와 동일한 발목전략+상체자세+스윙다리 권한 설계)
    Q_hold, R_hold = common.build_cost_two_leg(model)
    Q_hold[3:6, 3:6] *= orient_q_scale
    a_ankle_roll_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_roll_L")
    a_ankle_pitch_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_pitch_L")
    R_hold[a_ankle_roll_L, a_ankle_roll_L] *= ankle_r_scale
    R_hold[a_ankle_pitch_L, a_ankle_pitch_L] *= ankle_r_scale
    for jname in ["hip_abduct_R", "hip_R", "knee_R"]:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        R_hold[aid, aid] *= swing_r_scale
    K_hold = common.solve_dare(A_end, B_end, Q_hold, R_hold)
    qpos_full = build_qpos(1.0, 1.0)
    ctrl_full = ctrl_of(qpos_full)

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)

    liftoff_t = None
    fell_t = None
    swing_s = 0.0
    switched_to_hold = False
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        fz_R = foot_fz(model, data, foot_R_id)

        lean_s = smoothstep(min(1.0, t / (LEAN_FRAC * T_transition)))

        if fz_R < gate_fz_frac * fz_R_nominal:
            swing_s = min(1.0, swing_s + swing_rate * 0.01)
        else:
            swing_s = max(0.0, swing_s - swing_rate * 0.01)

        if use_hold_gain and (switched_to_hold or (fz_R < 0.5 and swing_s >= hold_switch_swing_s)):
            if not switched_to_hold and verbose:
                print(f"  [{tag}] >>> 유지게인으로 전환 t={t:.3f} swing_s={swing_s:.3f}")
            switched_to_hold = True
            qpos_ref = qpos_full
            ctrl_ref = ctrl_full
            K = K_hold
        else:
            qpos_ref = build_qpos(lean_s, swing_s)
            ctrl_ref = ctrl_of(qpos_ref)
            # K는 결합 스케줄(s_global)과 가장 가까운 전체 진행도로 근사 색인
            s_approx = max(lean_s * LEAN_FRAC, swing_s)
            K = K_list[min(n_wp - 1, int(s_approx * n_wp))]

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dv = data.qvel - 0.0
            x = np.concatenate([dq, dv])
            u = ctrl_ref - K @ x
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        tilt = common.tilt_deg(data.qpos)
        fz_R_after = foot_fz(model, data, foot_R_id)
        if verbose and tick % 10 == 0:
            fz_L = foot_fz(model, data, foot_L_id)
            print(f"  [{tag}] t={data.time:5.2f} tilt={tilt:6.2f} lean_s={lean_s:.3f} "
                  f"swing_s={swing_s:.3f} fz_빨강={fz_R_after:7.1f} fz_파랑={fz_L:7.1f}")
        if liftoff_t is None and fz_R_after < 0.5 and t > 1.0:
            liftoff_t = data.time
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print(f"  [{tag}] >>> 쓰러짐! t={fell_t:.3f}")
            break

    if fell_t is None:
        print(f"[{tag}] {duration_s}초 동안 버팀! swing_s_final={swing_s:.3f}")
    print(f"[{tag}] liftoff={liftoff_t} fell={fell_t} swing_s_final={swing_s:.3f}")
    return liftoff_t, fell_t, swing_s


def main():
    print("=== 접촉력 게이트 스윙 - gate_fz_frac/swing_rate 스윕 ===")
    best = None
    for gate in [0.1, 0.2, 0.3, 0.5]:
        for rate in [0.3, 0.5, 1.0, 2.0]:
            liftoff, fell, s_final = run(gate_fz_frac=gate, swing_rate=rate,
                                          verbose=False, tag=f"gate={gate},rate={rate}")
            if fell is None and (best is None or s_final > best[0]):
                best = (s_final, gate, rate)
    print("BEST (안 쓰러지면서 swing_s 가장 큰):", best)


if __name__ == "__main__":
    main()
