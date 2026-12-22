"""lift_cp_widen_holdgain.py
-----------------------------
오늘 진단: K0(두 발 평형점에서 고정)로 끝까지 버티는 lift_cp_gated_
widen.py는 t≈28.8s부터 hip_R 명령이 폭주하며 전신이 무너진다 -
"상태가 K0의 선형화 지점에서 너무 멀어지면 전체 게인 자체가
그 지점에서 더는 안정적이지 않다"는 게 핵심 진단이었다.

master 브랜치(view_tvlqr_lift_final.py)가 "진짜 이륙하면 전용
유지(hold) 게인으로 전환"하는 아이디어를 썼었다(1.74초 생존 - 이
브랜치의 25초+보다는 못하지만, 아이디어 자체는 독립적으로 유효).
그 핵심(Q/R을 다시 설계: 지지발목 R을 낮춰 더 적극적으로 쓰게 하고,
상체자세 Q를 올리고, 스윙다리에도 약간 권한을 줌)만 이식한다.

선형화 기준점: best_one_leg_qpos_current_gn.npy는 확인 결과 여전히
무효(foot_R이 접촉 켜면 16cm 파묻힘)라서 못 쓴다 - 대신 widen.py를
실제로 돌려서 안정적으로 유지되는 시점(t=20.0s, 접촉까지 전부
검증된 진짜 동역학 상태)의 (qpos,qvel,ctrl)을 그대로 샘플해서 그걸
기준점으로 쓴다(one_leg_hold_diagnose2.py에서 썼던 것과 같은 패턴).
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
SAMPLE_T = 20.0


def build_model():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    return model


def run_to_sample(model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
                   a_abduct_R, a_sh_L, a_hip_R, a_knee_R,
                   cp_y_min, cp_y_max0, s2_rate, lookahead_T,
                   widen_start_t, widen_rate, widen_cap, sample_t):
    """widen.py와 동일한 로직으로 sample_t까지 돌리고 그 시점 상태를 반환."""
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
    u_last = None
    for tick in range(int(sample_t / 0.01)):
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
            u_last = u.copy()

        com_now = data.subtree_com[1].copy()
        com_vel = (com_now - com_prev) / dt_outer
        com_prev = com_now
        omega0 = math.sqrt(GRAVITY / com_now[2])
        cp_y_prev = cp_y
        cp_y = com_now[1] + com_vel[1] / omega0

    return data.qpos.copy(), data.qvel.copy(), u_last.copy(), s2


def run_with_holdgain(model, K0, K_hold, qpos_eq0, qvel_eq0, qpos_hold, qvel_hold, ctrl_hold,
                       ctrl_limits, n_sub,
                       a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
                       cp_y_min, cp_y_max0, s2_rate, lookahead_T,
                       widen_start_t, widen_rate, widen_cap, switch_t,
                       duration_s=45.0, verbose=False):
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
    fell_t = None
    switched = False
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

        use_hold = t >= switch_t
        if use_hold and not switched:
            switched = True
            if verbose:
                print(f"  >>> hold 게인으로 전환 t={t:.3f}")

        for _ in range(n_sub):
            if use_hold:
                dq = np.zeros(nv)
                mujoco.mj_differentiatePos(model, dq, 1.0, qpos_hold, data.qpos)
                dv = data.qvel - qvel_hold
                x = np.concatenate([dq, dv])
                u = ctrl_hold - K_hold @ x
            else:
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
        if verbose and tick % 200 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} s2={s2:.3f} "
                  f"fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            break
    return fell_t, common.tilt_deg(data.qpos)


def main():
    model = build_model()
    nv, nu = model.nv, model.nu
    n_sub = round(0.01 / model.opt.timestep)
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

    print(f"=== t={SAMPLE_T}s까지 widen.py 로직으로 돌려서 '진짜 유효한' 한발서기 상태 샘플 ===")
    qpos_hold, qvel_hold, ctrl_hold, s2_at_sample = run_to_sample(
        model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R,
        cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
        widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50, sample_t=SAMPLE_T)
    print(f"  샘플 완료: s2={s2_at_sample:.3f}, tilt={common.tilt_deg(qpos_hold):.2f}도")

    print("=== 샘플 지점에서 선형화 + hold 게인(Q/R 재설계) 계산 ===")
    A_h, B_h = common.linearize(model, qpos_hold, qvel_hold)
    Q_hold, R_hold = common.build_cost_two_leg(model)
    Q_hold[0:3, 0:3] *= 1.0
    Q_hold[3:6, 3:6] *= 50.0
    a_ankle_roll_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_roll_L")
    a_ankle_pitch_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_pitch_L")
    R_hold[a_ankle_roll_L, a_ankle_roll_L] *= 0.0003
    R_hold[a_ankle_pitch_L, a_ankle_pitch_L] *= 0.0003
    for jname in ["hip_abduct_R", "hip_R", "knee_R"]:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        R_hold[aid, aid] *= 0.3
    K_hold = common.solve_dare(A_h, B_h, Q_hold, R_hold)
    print("  계산 완료.")

    print("=== hold 게인 전환 시점 스윕 (기준: 전환 없음 -> fell@31.21s) ===")
    for switch_t in [1e9, 18.0, 22.0, 26.0]:
        fell, tilt_f = run_with_holdgain(
            model, K0, K_hold, qpos_eq0, qvel_eq0, qpos_hold, qvel_hold, ctrl_hold,
            ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50, switch_t=switch_t,
            duration_s=45.0, verbose=False)
        label = "전환없음(기준)" if switch_t > 1e8 else f"switch_t={switch_t:.1f}s"
        tag = "  <<< 생존!" if fell is None else "  (쓰러짐)"
        print(f"  {label}: fell={fell} tilt_final={tilt_f:.2f}도{tag}")


if __name__ == "__main__":
    main()
