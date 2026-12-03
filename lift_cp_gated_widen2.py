"""lift_cp_gated_widen2.py
---------------------------
lift_cp_gated_widen.py에서 cp_y_max(허용범위)만 넓혔더니 3~6초간
진짜로 발이 뜨긴 했지만 결국 쓰러졌다 - 범위만 넓히고 그 범위를
실제로 "버틸 수 있는" 체중이동 각도(WEIGHT_SHIFT_DEG)/팔 각도는
원래 값(12도/45도, phase1에서 쓴 고정값)에 묶여 있었기 때문이다.
차선만 넓히고 핸들 꺾는 양은 그대로였던 것 - 운동량으로 잠깐
그 범위까지 가지만 거기서 버틸 평형점이 아니라 되돌아와 무너진다.

이번엔 cp_y_max가 넓어지는 만큼 체중이동/팔 각도도 같은 비율로
커지게 한다: weight_shift_deg(t) = 12도 * (cp_y_max(t)/0.40),
shoulder_deg(t)도 같은 비율(상한 60도).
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
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, duration_s=60.0, verbose=False):
    nv = model.nv
    WEIGHT_SHIFT_DEG0 = 12.0
    SHOULDER_BASE_DEG0 = 45.0
    SHOULDER_MAX_DEG = 60.0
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
    cp_y_max_final = cp_y_max0
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)

        if t >= PHASE1_END:
            widen_t = max(0.0, t - PHASE1_END - widen_start_t)
            cp_y_max = min(widen_cap, cp_y_max0 + widen_rate * widen_t)
            cp_y_max_final = cp_y_max
            ratio = cp_y_max / cp_y_max0
            weight_shift_deg = WEIGHT_SHIFT_DEG0 * ratio
            shoulder_deg = min(SHOULDER_MAX_DEG, SHOULDER_BASE_DEG0 * ratio)
            cp_vel_y = (cp_y - cp_y_prev) / 0.01
            predicted_cp_y = cp_y + cp_vel_y * lookahead_T
            if cp_y_min <= predicted_cp_y <= cp_y_max:
                s2 = min(1.0, s2 + s2_rate * 0.01)
            else:
                s2 = max(0.0, s2 - s2_rate * 0.01)
            if s2 >= 1.0 and full_lift_t is None:
                full_lift_t = t
        else:
            weight_shift_deg = WEIGHT_SHIFT_DEG0 * s1
            shoulder_deg = SHOULDER_BASE_DEG0 * s1
        ff_weight = math.radians(weight_shift_deg)
        ff_arm = math.radians(shoulder_deg)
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
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} CP_y={cp_y:+.3f} cp_max={cp_y_max_final:.3f} "
                  f"s2={s2:.3f} fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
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
    return liftoff_t, fell_t, full_lift_t, sustained_liftoff_t, s2, common.tilt_deg(data.qpos), cp_y_max_final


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

    print("=== cp_y_max 넓어지는 만큼 체중이동/팔 각도도 같은 비율로 키우는 스케줄 ===")
    print("(cp_y_min=0.20, cp_y_max0=0.40, widen_cap=0.50, lookahead_T=0.1, s2_rate=2.0, widen_start_t=5.0)")
    for widen_rate in [0.005, 0.01, 0.02, 0.05]:
        liftoff, fell, full_lift, sustained, s2f, tilt_f, cpmax_f = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=widen_rate, widen_cap=0.50,
            duration_s=60.0, verbose=False)
        tag = ""
        if sustained is not None and fell is None:
            tag = "  <<< 끝까지 생존(60s)하면서 지속 이륙!"
        elif fell is not None:
            tag = "  (쓰러짐)"
        print(f"  widen_rate={widen_rate:.3f}m/s: liftoff={liftoff} fell={fell} "
              f"full_lift(s2=1.0)={full_lift} sustained_liftoff(1s+)={sustained} "
              f"s2_final={s2f:.3f} tilt_final={tilt_f:.2f}도 cp_max_final={cpmax_f:.3f}{tag}")


if __name__ == "__main__":
    main()
