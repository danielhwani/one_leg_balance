"""one_leg_hold_diagnose.py
---------------------------
"한 발 서기가 push 없이도 ~1.7초를 못 넘긴다"는 기존 결과(master
브랜치)가 지금 MPC 설정(kp_scale=1.0)에서도 재현되는지, 그리고
쓰러지는 원인이 (A)기구학적/기계적(이 자세에서 CoM이 지지발 바닥
위에 못 들어감), (B)액추에이터 제약(토크 한계에 부딪힘), (C)제어
알고리즘 한계(평형점은 존재하는데 못 지킴) 중 어느 쪽인지 가른다.

순서:
  1) best_one_leg_qpos_current_gn.npy(GN으로 |qacc_free|<0.05로 찾은
     한발 평형점)가 지금 kp_scale=1.0 모델에서도 여전히 거의 평형인지
     재확인(정적 평형은 kp에 무관해야 함 - ctrl==qpos면 오차=0이라
     kp가 기여하는 힘이 0이기 때문).
  2) 그 자세에서 지지발(발바닥) 풋프린트 대비 CoM/ZMP의 실제 여유
     (margin)를 측정 - 평형점 자체가 지지발 가장자리에 붙어있으면
     아주 작은 외란에도 못 버티는 게 당연하다.
  3) 액추에이터 forcerange(토크 한계)를 확인 - 한계가 아예 없다면
     "토크 포화" 자체가 발생할 수 없다는 뜻.
  4) 순수 위치홀드(피드백 없이 ctrl=qpos_eq1 고정)만으로 얼마나
     버티는지 - 이건 "제어 알고리즘"이 전혀 개입하지 않은 베이스라인
     이라, 여기서부터 이미 쓰러진다면 문제가 (C)가 아니라 (A)/(B)
     쪽에 더 가깝다는 뜻.
  5) 간단한 LQR 피드백(그 평형점에서 선형화+DARE)을 추가했을 때
     버티는 시간 - (4)보다 훨씬 길어지면 "피드백이 있으면 되는
     문제"(C), 그래도 비슷하게 짧으면 (A)/(B) 쪽에 더 무게가 실린다.
"""
import math

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, DT_OUTER

EQ_PATH = "best_one_leg_qpos_current_gn.npy"


def ctrl_of(model, qpos):
    nu = model.nu
    c = np.zeros(nu)
    for i in range(nu):
        jid = model.actuator_trnid[i, 0]
        qadr = model.jnt_qposadr[jid]
        c[i] = qpos[qadr]
    return c


def main():
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    nv, nu = model.nv, model.nu
    qpos_eq1 = np.load(EQ_PATH)

    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")

    print("=== 1) |qacc_free| 재확인 (kp_scale=1.0) ===")
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = 0.0
    data.ctrl[:] = ctrl_of(model, qpos_eq1)
    mujoco.mj_forward(model, data)
    qacc_free = data.qacc[0:6].copy()
    print(f"  |qacc_free|={np.linalg.norm(qacc_free):.5f} (성분: {np.round(qacc_free,3)})")
    fz_L = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        bodies = (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])
        if foot_L_id in bodies:
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, force)
            frame = c.frame.reshape(3, 3)
            fz_L += (frame.T @ force[:3])[2]
    total_weight = sum(model.body_mass) * 9.81
    print(f"  foot_L 접촉력(수직)={fz_L:.2f} N (전체 체중={total_weight:.2f} N)")

    print("\n=== 2) 지지발(foot_L) 풋프린트 대비 CoM/ZMP 여유 ===")
    foot_L_geom = model.body_geomadr[foot_L_id]
    half_x, half_y = model.geom_size[foot_L_geom][0], model.geom_size[foot_L_geom][1]
    foot_L_xy = data.xpos[foot_L_id][:2]
    com_xy = data.subtree_com[0][:2]
    zmp_xy = np.array(common.contact_zmp(model, data))
    com_rel = com_xy - foot_L_xy
    zmp_rel = zmp_xy - foot_L_xy
    print(f"  foot_L 풋프린트 half_size=({half_x*100:.1f}cm, {half_y*100:.1f}cm)")
    print(f"  CoM 상대위치=({com_rel[0]*100:+.2f}, {com_rel[1]*100:+.2f})cm -> "
          f"여유 x={half_x*100-abs(com_rel[0])*100:+.2f}cm, y={half_y*100-abs(com_rel[1])*100:+.2f}cm")
    print(f"  ZMP 상대위치=({zmp_rel[0]*100:+.2f}, {zmp_rel[1]*100:+.2f})cm -> "
          f"여유 x={half_x*100-abs(zmp_rel[0])*100:+.2f}cm, y={half_y*100-abs(zmp_rel[1])*100:+.2f}cm")

    print("\n=== 3) 액추에이터 토크 한계(forcerange) ===")
    any_limited = False
    for i in range(nu):
        if model.actuator_forcelimited[i]:
            any_limited = True
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            print(f"  {name}: forcerange={model.actuator_forcerange[i]}")
    if not any_limited:
        print("  전체 액추에이터 forcelimited=0, forcerange=[0,0] -> 토크 한계 자체가 모델에 없음 "
              "(토크 '포화'는 이 시뮬레이션에서 원천적으로 발생할 수 없음)")

    print("\n=== 4) 순수 위치홀드(피드백 없음, ctrl=qpos_eq1 고정) 버티는 시간 ===")
    data2 = mujoco.MjData(model)
    data2.qpos[:] = qpos_eq1
    data2.qvel[:] = 0.0
    mujoco.mj_forward(model, data2)
    ctrl_fixed = ctrl_of(model, qpos_eq1)
    n_sub = round(DT_OUTER / model.opt.timestep)
    N = 400
    fell_at = None
    max_tilt = 0.0
    for k in range(N):
        data2.ctrl[:] = ctrl_fixed
        for _ in range(n_sub):
            mujoco.mj_step(model, data2)
        tilt = common.tilt_deg(data2.qpos)
        max_tilt = max(max_tilt, tilt)
        if tilt > 45.0 and fell_at is None:
            fell_at = k
            break
    status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
    print(f"  {status} (max tilt={max_tilt:.1f}도) - 피드백 전혀 없이 고정 타겟만 추종")

    print("\n=== 5) 그 평형점에서 선형화 + LQR 피드백 추가 시 버티는 시간 ===")
    A, B = common.linearize(model, qpos_eq1, np.zeros(nv))
    Q, R = common.build_cost_two_leg(model)
    K = common.solve_dare(A, B, Q, R)

    data3 = mujoco.MjData(model)
    data3.qpos[:] = qpos_eq1
    data3.qvel[:] = 0.0
    mujoco.mj_forward(model, data3)
    fell_at2 = None
    max_tilt2 = 0.0
    for k in range(N):
        dqpos = np.zeros(nv)
        mujoco.mj_differentiatePos(model, dqpos, 1.0, qpos_eq1, data3.qpos)
        dx = np.concatenate([dqpos, data3.qvel])
        u = ctrl_fixed - K @ dx
        data3.ctrl[:] = u
        for _ in range(n_sub):
            mujoco.mj_step(model, data3)
        tilt = common.tilt_deg(data3.qpos)
        max_tilt2 = max(max_tilt2, tilt)
        if tilt > 45.0 and fell_at2 is None:
            fell_at2 = k
            break
    status2 = "생존" if fell_at2 is None else f"fell@tick{fell_at2}({fell_at2*DT_OUTER:.2f}s)"
    print(f"  {status2} (max tilt={max_tilt2:.1f}도) - 그 평형점에서 선형화한 LQR 피드백 추가")


if __name__ == "__main__":
    main()
