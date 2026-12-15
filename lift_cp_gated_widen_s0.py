"""lift_cp_gated_widen_s0.py
----------------------------
2026-12-15 결론: CP 신호를 `s2`(스윙 리프트 진행률)에서 완전히 분리해
연속 피드백(발목, hip_abduct_R)으로 대체해봤지만 전부 기존(31.21s/
25.41s 지속)보다 나빴다 - `kp_fb=0`(순수 시간기반 리프트)조차 리프트
직후 0.5~1.6초 안에 쓰러졌다. 즉 기존 구조의 핵심 가치는 "위험하면
`s2`를 되돌려 스윙다리를 다시 내리는" 되돌리기 능력 자체에 있었다 -
이건 연속 토크 보정으로 흉내낼 수 없는, 지지 구성을 바꾸는 더 강한
복구 동작이다.

그래서 이번엔 그 되돌리기 능력을 "없애고 대체"하는 대신 "넓힌다":
지금은 스윙다리 리프트(`s2`)만 CP로 게이팅되고, 체중이동량
(`ff_weight`, hip_abduct_R 토크오프셋)은 한번 올라가면 끝까지 고정
(`s1`, 시간기반, 절대 안 되돌아감)이었다. 체중이동량도 같은 CP
신호로 되돌릴 수 있는 `s0`를 새로 둔다 - `s2`와 독립된 축적값이지만
*같은* predicted_cp_y 신호에 반응하므로(새 신호를 얹는 게 아니라
기존 게이트의 적용범위를 넓히는 것), 서로 다른 신호에 반응하는 두
루프가 간섭하던 이전 실패 패턴과는 다르다.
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
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        cp_y_min, cp_y_max0, s2_rate, s0_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, duration_s=45.0, verbose=False):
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
    s0 = 0.0
    s2 = 0.0
    liftoff_t = None
    fell_t = None
    full_lift_t = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)

        if t < PHASE1_END:
            # phase1 동안은 기존과 동일(시간기반 램프) - 두 발 서있는
            # 동안은 CP 위험이 없으므로 그대로 둔다.
            s0 = s1
            cp_y_max = cp_y_max0
        else:
            widen_t = max(0.0, t - PHASE1_END - widen_start_t)
            cp_y_max = min(widen_cap, cp_y_max0 + widen_rate * widen_t)
            cp_vel_y = (cp_y - cp_y_prev) / 0.01
            predicted_cp_y = cp_y + cp_vel_y * lookahead_T
            safe = cp_y_min <= predicted_cp_y <= cp_y_max
            if safe:
                s2 = min(1.0, s2 + s2_rate * 0.01)
                s0 = min(1.0, s0 + s0_rate * 0.01)
            else:
                s2 = max(0.0, s2 - s2_rate * 0.01)
                s0 = max(0.0, s0 - s0_rate * 0.01)
            if s2 >= 1.0 and full_lift_t is None:
                full_lift_t = t

        ff_weight = math.radians(WEIGHT_SHIFT_DEG) * s0
        ff_arm = math.radians(SHOULDER_BASE_DEG) * s0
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
        if verbose and tick % 50 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} CP_y={cp_y:+.3f} s0={s0:.3f} s2={s2:.3f} "
                  f"comY={com_now[1]:+.4f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
        if liftoff_t is None and t > PHASE1_END and fz_red < 0.5:
            liftoff_t = data.time
        if fz_red < 0.5:
            if liftoff_streak_start is None:
                liftoff_streak_start = t
            elif sustained_liftoff_t is None and t - liftoff_streak_start > 1.0:
                sustained_liftoff_t = liftoff_streak_start
        else:
            liftoff_streak_start = None
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print(f"  >>> 쓰러짐! t={fell_t:.3f}")
            break
    return liftoff_t, fell_t, full_lift_t, sustained_liftoff_t, s2, common.tilt_deg(data.qpos)


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu = model.nu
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

    print("=== s0(체중이동량도 CP로 되돌림) 도입, widen_rate x s0_rate 스윕 ===")
    for widen_rate in [0.0, 0.01, 0.02, 0.03]:
        for s0_rate in [0.0, 0.5, 1.0, 2.0, 4.0]:
            liftoff, fell, full_lift, sustained, s2f, tilt_f = run(
                model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
                a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
                cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, s0_rate=s0_rate, lookahead_T=0.1,
                widen_start_t=5.0, widen_rate=widen_rate, widen_cap=0.50,
                duration_s=45.0, verbose=False)
            dur = (fell - sustained) if (fell is not None and sustained is not None) else None
            tag = ""
            if fell is None:
                tag = "  <<< 안 쓰러짐!"
            print(f"  widen_rate={widen_rate:.3f} s0_rate={s0_rate:.2f}: fell={fell} sustained={sustained} "
                  f"dur={dur} s2f={s2f:.2f} tilt_f={tilt_f:.1f}{tag}")


if __name__ == "__main__":
    main()
