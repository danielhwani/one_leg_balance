"""view_lift_cp_widen_live.py
------------------------------
지금까지 확보한 가장 좋은 결과(widen_rate=0.02, 25초 이상 지속
이륙 후 31.2초에 쓰러짐)를 뷰어로 직접 보는 데모. view_lift_cp_live.py
와 같은 패턴(뷰어 안에서 실제 컨트롤러를 그대로 돌림, 녹화-재생
아님)에 widen 스케줄(lift_cp_gated_widen.py와 동일 로직)을 얹었다.

phase1(체중이동+팔) 0~15초 -> 안정화 5초 -> 그 뒤부터 cp_y_max를
서서히 넓히면서(0.02 m/s) 다리를 완전히 들어올리려 시도.
창을 닫으면 종료.
"""
import math
import time

import numpy as np
import mujoco
import mujoco.viewer

import common
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from lift_cp_gated import foot_fz

GRAVITY = 9.81


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu, nv = model.nu, model.nv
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

    WEIGHT_SHIFT_DEG = 12.0
    SHOULDER_BASE_DEG = 45.0
    PHASE1_RAMP_T = 2.0
    PHASE1_SETTLE_T = 13.0
    PHASE1_END = PHASE1_RAMP_T + PHASE1_SETTLE_T
    LIFT_KNEE_DEG = 30.0
    LIFT_HIP_DEG = 20.0
    cp_y_min, cp_y_max0 = 0.20, 0.40
    s2_rate = 2.0
    lookahead_T = 0.1
    widen_start_t, widen_rate, widen_cap = 5.0, 0.02, 0.50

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
    last_print = -1.0

    print("뷰어 창을 닫으면 종료.")
    print("phase1(체중이동+팔) 0~15초 -> 5초 안정화 -> 그 뒤 CP 허용범위를 "
          "서서히 넓히며(0.02 m/s, 상한 0.50) 완전 이륙 시도.")
    print("지금까지 최선: 25초+ 지속 이륙, 31.2초에 쓰러짐(지지무릎 좌굴).")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 5.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.0, 0.0, 1.2]
        while viewer.is_running():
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

            viewer.sync()
            time.sleep(max(0.0, 0.01 - 0.003))

            tilt = common.tilt_deg(data.qpos)
            fz_red = foot_fz(model, data, foot_red_id)
            if liftoff_t is None and t > PHASE1_END and fz_red < 0.5:
                liftoff_t = data.time
                print(f"  >>> 이륙! t={liftoff_t:.3f}")
            if tilt > 55 and fell_t is None:
                fell_t = data.time
                print(f"  >>> 쓰러짐! t={fell_t:.3f}")
            if data.time - last_print >= 0.5:
                last_print = data.time
                print(f"  t={data.time:5.2f}s tilt={tilt:5.2f}도 CP_y={cp_y:+.3f} "
                      f"cp_max={cp_y_max:.3f} s2={s2:.3f}")
        print("창이 닫혔습니다. 종료.")


if __name__ == "__main__":
    main()
