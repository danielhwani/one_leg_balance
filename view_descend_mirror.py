"""view_descend_mirror.py
------------------------
2026-12-17: 한발 서기(K1, qpos_eq1)에서 두발 서기(K0, qpos_eq0)로
"조용히 내려놓기"를 시도하는 데모. lift_descend_mirror.py와 같은
궤적(스윙다리 외전각을 기울기 theta1(t)에 거울처럼 맞춰서, 발이
기울기가 0으로 줄어들 때만 자연스럽게 땅에 닿도록 설계)을 사용.

알려진 결과: 기하학적으로는 발이 공중에 영원히 떠있는 버그는
고쳐졌지만, 지지발 발목(ankle_roll_L)이 착지보다 훨씬 전부터
서서히 틀어지기 시작해서 결국 착지 직후 쓰러진다(모든 T_total에서
동일). 이 데모로 그 과정을 직접 눈으로 확인한다.

실행: python view_descend_mirror.py
창을 닫으면 종료. 쓰러지면 한 번만 메시지 찍고 멈춘다.
"""
import math
import time

import numpy as np
import mujoco
import mujoco.viewer

import common
from lift_descend_mirror import build_model, MirrorDescendTrajectory, build_ctrl0, smoothstep
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full, linearize_at

T_TOTAL = 8.0  # 몇 초에 걸쳐 내려놓을지 (기존 테스트에서 전부 실패하는 설정)


def main():
    model = build_model()
    nu, nv = model.nu, model.nv
    n_sub = round(0.01 / model.opt.timestep)

    print("두 발/한 발 평형점과 게인 계산 중...")
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    A0, B0 = common.linearize(model, qpos_eq0, qvel_eq0)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    K0 = common.solve_dare(A0, B0, Q, R)

    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1_full = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1_full)
    K1 = common.solve_dare(A1, B1, Q, R)

    traj = MirrorDescendTrajectory(model, qpos_eq0, qpos_eq1)
    ctrl_limits = np.array([math.radians(30.0)] * nu)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    print(f"계산 완료. T_total={T_TOTAL}초에 걸쳐 한발->두발 내려놓기 시작. 뷰어 시작.")

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = np.zeros_like(qvel_eq0)
    mujoco.mj_forward(model, data)

    qpos_prev_ref = qpos_eq1.copy()
    last_print = -1.0
    fallen = False
    landed_printed = False

    print("창을 닫으면 종료.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.0, 0.0, 1.2]
        while viewer.is_running():
            t = data.time
            s = smoothstep(min(1.0, t / T_TOTAL))
            qpos_ref = traj.qpos_at(s)
            K = (1 - s) * K1 + s * K0
            qvel_ref = np.zeros(nv)
            mujoco.mj_differentiatePos(model, qvel_ref, 0.01, qpos_prev_ref, qpos_ref)
            qpos_prev_ref = qpos_ref
            ctrl0 = build_ctrl0(model, qpos_ref)

            if not fallen:
                for _ in range(n_sub):
                    dq = np.zeros(nv)
                    mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
                    dv = data.qvel - qvel_ref
                    x = np.concatenate([dq, dv])
                    u = ctrl0 - K @ x
                    u = np.clip(u, -ctrl_limits, ctrl_limits)
                    data.ctrl[:] = u
                    mujoco.mj_step(model, data)

            viewer.sync()
            time.sleep(max(0.0, 0.01 - 0.0005))

            tilt = common.tilt_deg(data.qpos)
            fz_red = foot_fz(model, data, foot_red_id)
            fz_blue = foot_fz(model, data, foot_blue_id)

            if not landed_printed and fz_red > 50.0:
                print(f"  >>> 스윙발 착지(fz_R>50N) t={data.time:.3f} fz_R={fz_red:.1f}")
                landed_printed = True

            if data.time - last_print >= 0.2:
                last_print = data.time
                print(f"  t={data.time:6.2f}s s={s:.3f} tilt={tilt:5.2f} fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")

            if tilt > 55 and not fallen:
                print(f"  >>> 쓰러짐! t={data.time:.3f} (더 이상 제어 안 함, 창은 열어둠)")
                fallen = True


if __name__ == "__main__":
    main()
