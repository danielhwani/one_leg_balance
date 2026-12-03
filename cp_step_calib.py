"""cp_step_calib.py
-------------------
캡처포인트 기반 동적 착지 타겟을 만들기 전에, 가정 없이 직접 측정한다:
  1. 서있을 때 foot_L/foot_R의 실제 world y 위치(어느 쪽이 +y인지).
  2. hip_abduct_R 각도 -> foot_R의 실제 world y 위치 매핑(부호 가정 없이).
  3. push(+y축 힘)가 실제로 어느 방향 속도를 만드는지(낙상 후가 아니라
     push 직후, 아직 발산하기 전의 깨끗한 신호로).
  4. 전신 CoM 높이(omega0 계산용).
이 프로젝트에서 hip_abduct_R/L 부호를 여러 번 잘못 가정했던 전례(2026-
11-20/23) 때문에 - 매번 실측으로 확인한다.
"""
import math

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, DT_OUTER


def main():
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    chest_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chest")
    q_abduct_R = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_abduct_R")]

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    foot_L_y = data0.xpos[foot_L_id][1]
    foot_R_y = data0.xpos[foot_R_id][1]
    com_height = data0.subtree_com[0][2]
    print(f"1) 서있을 때 foot_L_y={foot_L_y*100:.2f}cm, foot_R_y={foot_R_y*100:.2f}cm "
          f"(foot_R은 foot_L보다 {'+y' if foot_R_y > foot_L_y else '-y'} 쪽)")
    print(f"   전신 CoM 높이={com_height*100:.2f}cm")

    print("\n2) hip_abduct_R 각도 -> foot_R world y 위치 매핑 (qpos_eq0에 직접 덮어쓰기+forward):")
    angle_to_y = {}
    for deg in [-30, -20, -12, -6, 0, 6, 12, 20, 30]:
        qpos = qpos_eq0.copy()
        qpos[q_abduct_R] = math.radians(deg)
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        y = data.xpos[foot_R_id][1]
        angle_to_y[deg] = y
        print(f"   abduct_R={deg:+.0f}도 -> foot_R_y={y*100:.2f}cm (기준 대비 {(y-foot_R_y)*100:+.2f}cm)")

    print("\n3) push(+y축 힘, chest) 직후(발산 전) 실제 속도 방향:")
    total_mass = sum(model.body_mass)
    push_duration = 0.1
    n_sub = round(DT_OUTER / model.opt.timestep)
    for push_mps in [0.5, 1.0]:
        data = mujoco.MjData(model)
        data.qpos[:] = qpos_eq0
        data.qvel[:] = qvel_eq0
        mujoco.mj_forward(model, data)
        force_vec = np.zeros(3)
        force_vec[1] = push_mps * total_mass / push_duration
        # push 지속시간(0.1s)만큼만 힘을 주고 피드백 없이(ctrl=0) 순수 반응 확인
        for tick in range(int(push_duration / DT_OUTER) + 2):
            if tick * DT_OUTER < push_duration:
                data.xfrc_applied[chest_id, 0:3] = force_vec
            else:
                data.xfrc_applied[chest_id, 0:3] = 0.0
            data.ctrl[:] = 0.0
            for _ in range(n_sub):
                mujoco.mj_step(model, data)
        com_vel_y = data.subtree_linvel[0][1] if hasattr(data, "subtree_linvel") else None
        pelvis_vy = data.qvel[1]
        print(f"   push={push_mps:.2f} m/s: push직후 pelvis qvel[1](y속도)={pelvis_vy:.3f} m/s")

    print("\n4) 캡처포인트 예측치(omega0=sqrt(g/h), CP_y ~= push_mps/omega0):")
    omega0 = math.sqrt(common.GRAVITY / com_height)
    print(f"   omega0={omega0:.3f} rad/s")
    for push_mps in [0.7, 1.0, 1.3, 1.6, 2.0]:
        cp_y = push_mps / omega0
        print(f"   push={push_mps:.2f} m/s -> 예측 CP_y 변위={cp_y*100:.2f}cm")


if __name__ == "__main__":
    main()
