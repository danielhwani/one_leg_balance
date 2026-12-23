"""replay_descend_mpc.py
------------------------
`run_descend_mpc_headless.py`가 저장한 `descend_mpc_us.npz`(실제로
적용된 제어입력 시퀀스 + 초기 상태)를 불러와서, 재계획(iLQR) 없이
순수 물리 스텝만으로 뷰어에 재생한다. MPC 라이브 재생(view_descend_mpc.py)은
0.1초(10틱)만큼 매끄럽게 움직이고 나서 다음 0.4초 호라이즌을 다시
최적화하는 동안 수십 초씩 멈추는 끊김이 있는데, 이 스크립트는 이미
계산이 끝난 결과이므로 그런 멈춤 없이 실제 4초 그대로 매끄럽게
재생된다.

실행 전: python run_descend_mpc_headless.py 를 먼저 돌려서
descend_mpc_us.npz를 생성해야 한다.

실행: python replay_descend_mpc.py
창을 닫으면 종료.
"""
import sys
import time

import numpy as np
import mujoco
import mujoco.viewer

sys.path.insert(0, r"D:\claude_test\one_leg_balance")
import common
from ilqr_step_return import DT_OUTER
from view_descend_mpc import build_model_cfg


def main():
    data_path = r"D:\claude_test\one_leg_balance\descend_mpc_us.npz"
    saved = np.load(data_path)
    us = saved["us"]
    qpos0 = saved["qpos0"]
    n_applied = int(saved["n_applied"])

    model = build_model_cfg()
    nv = model.nv
    n_sub = round(DT_OUTER / model.opt.timestep)

    data = mujoco.MjData(model)
    data.qpos[:] = qpos0
    data.qvel[:] = np.zeros(nv)
    mujoco.mj_forward(model, data)

    print(f"저장된 틱 수: {n_applied} ({n_applied * DT_OUTER:.2f}초). 뷰어에서 순수 재생(재계획 없음).")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.0, 0.0, 1.2]
        t = 0
        while viewer.is_running() and t < n_applied:
            tick_t0 = time.time()
            data.ctrl[:] = us[t]
            for _ in range(n_sub):
                mujoco.mj_step(model, data)
            viewer.sync()
            t += 1
            remaining = DT_OUTER - (time.time() - tick_t0)
            if remaining > 0:
                time.sleep(remaining)

        print(f"재생 끝. 최종 tilt={common.tilt_deg(data.qpos):.4f}도")
        print("창을 닫으면 종료.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
