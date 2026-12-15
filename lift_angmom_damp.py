"""lift_angmom_damp.py
----------------------
구조적 개선 방향 전환: 파라미터 튜닝(sweep2/3)과 "CP 신호에 반응하는 연속
피드백으로 s2 게이트를 대체"(lift_ankle_zmp.py, s0 확장 lift_cp_gated_widen_s0.py)
둘 다 실패. 다음은 문헌 조사 결과를 반영한 시도:

Herzog/Righetti/Schaal, "Balancing experiments on a torque-controlled humanoid
with hierarchical inverse dynamics" (arXiv:1305.2042) - 실제 로봇(Sarcos
Humanoid, 발 크기 0.09x0.25m)으로 한 발 서기 + 150N push 복원에 성공한
모멘텀 기반 균형 제어의 핵심은:

    h_dot_ref = P*(com_des - com) + D*(h_des - h)

즉 CoM 위치 오차뿐 아니라 "전신 각운동량(angular momentum) 자체를 명시적으로
댐핑"하는 항이 핵심이다. 지금까지의 K0(LQR)는 일반적인 상태오차(조인트
위치/속도)만 줄이지, 전신 각운동량이라는 물리량을 직접 겨냥한 적이 없다.

이번 시도는 기존에 이미 검증된 lift_cp_gated_widen.py의 구조(K0 + ff_weight/
ff_arm(s1) + ff_knee/ff_hip(CP-게이트 s2) + widen 스케줄)를 전혀 건드리지
않고, 그 위에 "전신 각운동량의 로봇-로컬 roll(x) 성분을 댐핑하는 토크"
하나만 추가한다. predicted_cp_y 신호와는 무관한 완전히 새로운 물리량(각운동량
자체의 미분/적분 관계)이므로, 이전에 반복 확인된 "같은 신호에 반응하는 두
루프의 자기간섭" 패턴에 해당하지 않는다는 것이 핵심 가설이다.

L_world = data.subtree_angmom[1] (전신, 월드 프레임)
R = xmat(torso), L_local = R^T @ L_world
roll 성분 L_local[0] (robot local x축 = 전후축 둘레 회전 = 좌우로 넘어지는
회전)에 비례하는 토크를 act_ankle_roll_L(지지발 발목)에 추가:

    u_ankle_roll_L += -kd_L * L_local[0]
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
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, a_ankle_roll_L,
        torso_id, foot_red_id, foot_blue_id,
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, kd_L, duration_s=45.0, verbose=False):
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
    liftoff_t = None
    fell_t = None
    full_lift_t = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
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
            if s2 >= 1.0 and full_lift_t is None:
                full_lift_t = t
        ff_knee = math.radians(LIFT_KNEE_DEG) * s2
        ff_hip = math.radians(LIFT_HIP_DEG) * s2

        mujoco.mj_subtreeVel(model, data)
        L_world = data.subtree_angmom[torso_id].copy()
        R = data.xmat[torso_id].reshape(3, 3)
        L_local = R.T @ L_world
        ankle_fb = -kd_L * L_local[0] if t >= PHASE1_END else 0.0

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
                  f"L_roll={L_local[0]:+.3f} ankle_fb={ankle_fb:+.3f} "
                  f"fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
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
    a_ankle_roll_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_roll_L")
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== 전신 각운동량(roll) 댐핑 토크를 ankle_roll_L에 추가, kd_L 스윕 ===")
    print("(baseline: widen_rate=0.02, cp_y_max0=0.40, widen_start_t=5.0, s2_rate=2.0 -> 기존 fell=31.21 sustained=25.41 dur=5.80)")
    for kd_L in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, -0.5, -1.0, -2.0, -4.0, -8.0, -16.0]:
        liftoff, fell, full_lift, sustained, s2f, tilt_f = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, a_ankle_roll_L,
            torso_id, foot_red_id, foot_blue_id,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50, kd_L=kd_L,
            duration_s=45.0, verbose=False)
        dur = None if (fell is None or sustained is None) else fell - sustained
        tag = ""
        if fell is None:
            tag = "  <<< 안 쓰러짐!"
        elif dur is not None and dur > 5.80:
            tag = "  <<< baseline(5.80s)보다 김!"
        print(f"  kd_L={kd_L:+6.2f}: liftoff={liftoff} fell={fell} sustained={sustained} "
              f"dur={dur} s2f={s2f:.2f} tilt_f={tilt_f:.1f}{tag}")


if __name__ == "__main__":
    main()
