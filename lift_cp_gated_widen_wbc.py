"""lift_cp_gated_widen_wbc.py
----------------------------
lift_cp_gated_widen.py(기존 최고 성적: widen_rate=0.02 -> 31.21s, 단일지지
지속 25.41s)를 베이스로 두고, 오늘 wbc_lift_v4.py에서 만든 "발을 고정한
채 자유관절을 교정하는 자코비안-pinv" 메커니즘을 가드레일로 추가한다.

관찰된 실제 실패 원인(widen_rate=0.02 run 직접 추적): 단일지지에 들어간
뒤(t>~26s) CP_y/com_y가 cp_y_max(그때그때 허용 상한, widen 스케줄로 서서히
넓어짐)를 넘어 계속 커진다(t=26: CPy=+0.50 -> t=30: CPy=+0.74, com_y도
0.50->0.62로 지지발 풋프린트 바깥쪽 가장자리(0.56)를 넘어선다) - LQR(K0)은
두 다리로 서있는 평형점 주변에서 선형화된 것이라 이 시프트된 단일지지
상태에서는 "너무 멀리 간 CoM을 능동적으로 당겨오는" 피드백을 충분히
제공하지 못한다. 그래서 cp_y가 cp_y_max를 넘어서는 "초과분(overshoot)"에
비례해서, 자코비안-pinv로 "발을 그대로 고정한 채 골반을 안쪽으로 당기는"
보정을 스탠스 관절(hip_L, knee_L, ankle_roll_L, ankle_pitch_L)에 추가한다.
hip_abduct_L은 이 스크립트에선 따로 feedforward가 없고 K0 피드백에만
들어있으니 wbc_lift_v4처럼 뺄 필요가 없다(이중계산 걱정 없음) - 그대로
포함시킨다.

가드레일이라서 cp_y <= cp_y_max인 평상시(phase1, 정상 리프트 진행 중)에는
overshoot=0이라 보정이 전혀 개입하지 않고, 기존 동작을 그대로 재현한다.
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


def run(model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, kp_guard, duration_s=45.0, verbose=False):
    nv = model.nv
    WEIGHT_SHIFT_DEG = 12.0
    SHOULDER_BASE_DEG = 45.0
    PHASE1_RAMP_T = 2.0
    PHASE1_SETTLE_T = 13.0
    PHASE1_END = PHASE1_RAMP_T + PHASE1_SETTLE_T
    LIFT_KNEE_DEG = 30.0
    LIFT_HIP_DEG = 20.0

    stance_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in STANCE_JOINTS]
    stance_dof = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in STANCE_JOINTS]

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    com_prev = data.subtree_com[1].copy()
    dt_outer = n_sub * model.opt.timestep

    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))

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

        cp_y_max = cp_y_max0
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

        # 가드레일: cp_y가 cp_y_max를 넘어선 초과분에 비례해서, 발을 고정한
        # 채 골반을 안쪽(-y)으로 당기는 교정을 스탠스 관절에 얹는다.
        # 평상시(overshoot=0)엔 완전히 비활성.
        overshoot_y = max(0.0, cp_y - cp_y_max)
        dq_free_des = np.zeros(6)
        dq_free_des[1] = -kp_guard * overshoot_y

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

            if overshoot_y > 0.0:
                mujoco.mj_jac(model, data, jacp, jacr, data.xpos[foot_blue_id], foot_blue_id)
                Jc = np.vstack([jacp, jacr])
                Jc_free = Jc[:, 0:6]
                Jc_stance = Jc[:, stance_dof]
                delta_stance = -np.linalg.pinv(Jc_stance, rcond=1e-3) @ (Jc_free @ dq_free_des)
                for k, aid in enumerate(stance_act):
                    u[aid] += delta_stance[k]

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
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} CP_y={cp_y:+.3f} cp_y_max={cp_y_max:.3f} "
                  f"s2={s2:.3f} comY={com_now[1]:+.4f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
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

    print("=== widen(0.02) 고정, WBC 가드레일(kp_guard) 스윕 ===")
    for kp_guard in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]:
        liftoff, fell, full_lift, sustained, s2f, tilt_f = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50,
            kp_guard=kp_guard, duration_s=50.0, verbose=False)
        tag = ""
        if sustained is not None and fell is None:
            tag = "  <<< 완전/지속 이륙(1초+) 하고도 생존!"
        elif fell is not None:
            tag = "  (쓰러짐)"
        print(f"  kp_guard={kp_guard:.2f}: liftoff={liftoff} fell={fell} "
              f"full_lift(s2=1.0)={full_lift} sustained_liftoff(1s+)={sustained} "
              f"s2_final={s2f:.3f} tilt_final={tilt_f:.2f}도{tag}")


if __name__ == "__main__":
    main()
