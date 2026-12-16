"""view_coldstart_k1.py
------------------------
2026-12-16 핵심 발견 데모: 두 발 서있기에서 체중이동->리프트라는
전이(transition) 없이, 처음부터(t=0, qvel=0) 한발 자세(qpos_eq1)로
"순간이동"해서 시작해서, 그 지점에서 제대로 재선형화한 K1(+ctrl0_1
bias)만으로 버틴다. 전이 과정 자체가 지금까지 25~31초 벽의 숨은
원인이었다는 가설을 뷰어로 직접 보여준다.

5초마다 번갈아 다른 방향으로 80N, 0.1초짜리 push를 토르소에 가해서
교란 회복력도 같이 보여준다.

실행: python view_coldstart_k1.py
창을 닫으면 종료.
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
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full, linearize_at

PUSH_PERIOD = 5.0
PUSH_DUR = 0.1
PUSH_MAG = 80.0
PUSH_DIRS = [
    np.array([1.0, 0.0, 0.0]),
    np.array([-1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, -1.0, 0.0]),
]


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu, nv = model.nu, model.nv
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0

    print("한발 평형점(부호 수정, 여유있는 고정값) 계산 중...")
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1 = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1)
    K1 = common.solve_dare(A1, B1, Q, R)
    print("계산 완료. 뷰어 시작.")

    ctrl_limits = np.array([math.radians(30.0)] * nu)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = qvel_eq1
    mujoco.mj_forward(model, data)

    last_print = -1.0
    push_idx = 0
    print(f"설정: push 80N/0.1s를 {PUSH_PERIOD}초마다 방향을 바꿔가며 토르소에 가함.")
    print("창을 닫으면 종료.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.0, 0.0, 1.2]
        while viewer.is_running():
            t = data.time
            in_push_window = (t % PUSH_PERIOD) < PUSH_DUR and t > 2.0
            for _ in range(n_sub):
                dq = np.zeros(nv)
                mujoco.mj_differentiatePos(model, dq, 1.0, qpos_eq1, data.qpos)
                dv = data.qvel - 0.0
                x = np.concatenate([dq, dv])
                u = ctrl0_1 - K1 @ x
                u = np.clip(u, -ctrl_limits, ctrl_limits)
                data.ctrl[:] = u
                if in_push_window:
                    d = PUSH_DIRS[push_idx % len(PUSH_DIRS)]
                    data.xfrc_applied[torso_id, :3] = PUSH_MAG * d
                else:
                    data.xfrc_applied[torso_id, :3] = 0.0
                mujoco.mj_step(model, data)

            viewer.sync()
            time.sleep(max(0.0, 0.01 - 0.0005))

            if in_push_window and (t % PUSH_PERIOD) < 0.01:
                print(f"  >>> push! t={t:.2f} dir={PUSH_DIRS[push_idx % len(PUSH_DIRS)]}")
                push_idx += 1

            tilt = common.tilt_deg(data.qpos)
            if data.time - last_print >= 0.5:
                last_print = data.time
                fz_red = foot_fz(model, data, foot_red_id)
                fz_blue = foot_fz(model, data, foot_blue_id)
                print(f"  t={data.time:6.2f}s tilt={tilt:5.2f} fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
            if tilt > 55:
                print(f"  >>> 쓰러짐! t={data.time:.3f}")


if __name__ == "__main__":
    main()
