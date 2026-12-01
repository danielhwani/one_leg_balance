"""view_mpc_step_recovery.py
-----------------------------
mpc_step_recovery_demo.py가 저장한 mpc_full_us.npy(실제 강성 모델
위에서 MPC로 찾은, 쓰러지지 않는 전체 사이클의 제어열)를 뷰어에서
그대로 재생한다. MPC 자체(반복적인 iLQR 재최적화)는 매 스텝 몇 초씩
걸려서 뷰어 루프 안에서 실시간으로 돌릴 수 없으므로, 미리 계산해
저장해 둔 제어열을 재생하는 방식이다.

실행 순서:
  1) python mpc_step_recovery_demo.py   (최초 1회, 몇 분 걸림 - mpc_full_us.npy 생성)
  2) python view_mpc_step_recovery.py [파일경로]   (그 결과를 뷰어로 재생,
     파일경로를 안 주면 mpc_full_us.npy)

예: python view_mpc_step_recovery.py mpc_hilift_20cm_us.npy

창을 닫으면 종료. 콘솔에 0.3초마다 tilt를 출력한다.
"""
import os
import sys
import time

import numpy as np
import mujoco
import mujoco.viewer

import common
from ilqr_step_return import build_model, DT_OUTER


def main():
    us_path = sys.argv[1] if len(sys.argv) > 1 else "mpc_full_us.npy"
    if not os.path.exists(us_path):
        print(f"{us_path}가 없습니다. 먼저 'python mpc_step_recovery_demo.py'를 실행해서 생성하세요.")
        return
    us = np.load(us_path)
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    nv = model.nv
    n_sub = round(DT_OUTER / model.opt.timestep)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)

    print(f"{us_path}: {len(us)}틱({len(us)*DT_OUTER:.2f}초) 재생. 창을 닫으면 종료.")
    last_print = -1.0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.0, 0.0, 1.2]
        for k in range(len(us)):
            if not viewer.is_running():
                break
            data.ctrl[:] = us[k]
            for _ in range(n_sub):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, DT_OUTER - 0.003))
            tilt = common.tilt_deg(data.qpos)
            if data.time - last_print >= 0.3:
                last_print = data.time
                print(f"  t={data.time:5.2f}s tilt={tilt:5.2f}도")
        print("재생 종료.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
