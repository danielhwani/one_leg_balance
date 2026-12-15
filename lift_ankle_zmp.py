"""lift_ankle_zmp.py
--------------------
2026-12-15: 파라미터 튜닝(sweep2/sweep3)으로는 5.80초(기존 baseline)를
못 넘었다 - 그 공간 안에서 찾은 유일한 더 나은 점(13.83초)도 바로
옆 격자점에서 전부 5초대로 떨어지는 고립된 스파이크였다(이산 시간
게이팅의 우연한 타이밍 일치로 보임, 설계로 못 씀). 사용자 확인: 이제
구조적인 개선이 필요하다.

기존 구조의 핵심 문제(2026-12-09 결론): `s2`(스윙 진행률) 하나가
"리프트 속도"와 "CP 안전 게이팅" 두 역할을 동시에 하고 있어서, 거기에
뭘 더 얹으면(WBC 가드레일 등) 같은 신호에 반응하는 두 번째 루프가
되어 자기간섭을 일으켰다.

이번 설계: 그 결합을 아예 끊는다.
1. `s2`는 순수 시간 기반 램프로 되돌린다(CP 게이팅 없음) - "스윙을
   얼마나 들지"는 더 이상 CP를 보지 않는다.
2. 대신 **진짜 고전적인 "발목 전략"(ankle strategy)**을 새로
   추가한다: 매 틱 실시간으로 CP_y를 재고, 목표(cp_target, 지지발
   풋프린트 중앙 쪽 안전한 값)와의 오차에 비례해서 `ankle_roll_L`
   (로봇 왼발목, 좌우 균형의 주 축) 액추에이터에 연속적인 피드백
   보정을 더한다. 이 보정은 `s2`를 전혀 건드리지 않으므로(1번과
   완전히 분리) 같은 신호를 공유하는 자기간섭이 구조적으로
   불가능하다 - 2026-12-09에 실패했던 가드레일들과의 핵심 차이.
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
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, a_ankle_roll_L, foot_red_id, foot_blue_id,
        lift_t, cp_target, kp_ankle, kd_ankle, duration_s=45.0, verbose=False):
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
    liftoff_t = None
    fell_t = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)
        ff_weight = math.radians(WEIGHT_SHIFT_DEG) * s1
        ff_arm = math.radians(SHOULDER_BASE_DEG) * s1

        # 1) s2: 순수 시간 기반, CP를 전혀 보지 않는다.
        s2 = min(1.0, max(0.0, (t - PHASE1_END) / lift_t))
        ff_knee = math.radians(LIFT_KNEE_DEG) * s2
        ff_hip = math.radians(LIFT_HIP_DEG) * s2

        # 2) 발목 전략: PHASE1_END 이후부터 CP_y 오차에 비례한 연속
        # 피드백을 ankle_roll_L에 얹는다 - s2와 완전히 분리된 신호.
        if t >= PHASE1_END:
            cp_vel_y = (cp_y - cp_y_prev) / 0.01
            ankle_fb = kp_ankle * (cp_target - cp_y) - kd_ankle * cp_vel_y
        else:
            ankle_fb = 0.0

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
            u[a_ankle_roll_L] += ankle_fb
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
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} CP_y={cp_y:+.3f} s2={s2:.3f} "
                  f"comY={com_now[1]:+.4f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f} ankle_fb={ankle_fb:+.4f}")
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
    return liftoff_t, fell_t, sustained_liftoff_t, s2, common.tilt_deg(data.qpos)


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
    a_ankle_roll_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_roll_L")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== 발목 전략(ankle strategy) 1차 탐색: kp_ankle 스윕, lift_t=10, cp_target=0.40 ===")
    for kp_ankle in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        liftoff, fell, sustained, s2f, tilt_f = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, a_ankle_roll_L, foot_red_id, foot_blue_id,
            lift_t=10.0, cp_target=0.40, kp_ankle=kp_ankle, kd_ankle=0.0,
            duration_s=45.0, verbose=False)
        tag = "  <<< 생존!" if fell is None else ""
        print(f"  kp_ankle={kp_ankle:5.2f}: liftoff={liftoff} fell={fell} sustained={sustained} "
              f"s2f={s2f:.2f} tilt_f={tilt_f:.1f}{tag}")


if __name__ == "__main__":
    main()
