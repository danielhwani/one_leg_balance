"""lift_coldstart_k1.py
-----------------------
사용자 제안: "애초부터 한발 서기를 시도한다면?" - 지금까지는 전부
두 발 서있기(qpos_eq0)에서 출발해서 체중이동->리프트라는 전이(transition)
과정을 거쳤다. 이 전이 자체가 큰 운동량/교란을 만들어서 그 뒤의
버티기를 더 어렵게 만드는 게 아닐까?

이 실험은 전이를 완전히 빼고, 처음부터(t=0, qvel=0) 이미 한발 자세
(qpos_eq1, build_conservative_one_leg_qpos와 동일 포즈)로 "순간이동"
해서 시작한다. 그 자세에서 재선형화한 K1(+ctrl0_1 bias)만으로 얼마나
버티는지 측정한다 - 전이로 인한 잔류 운동량이 전혀 없는, 가장 유리한
초기조건이다.

결과 해석:
- 이것도 몇 초 안에 금방 쓰러진다면 -> "평형점이 아예 없다"는 기존
  결론이 다시 확인되는 것(전이의 운동량 문제가 아니라 애초에 버틸 수
  없는 자세).
- 반대로 훨씬 오래(예: 10초 이상) 버틴다면 -> 전이 과정의 운동량이
  지금까지의 25~31초 벽의 숨은 원인이었다는 뜻 - "부드러운 착지"(전이
  끝에 CoM 속도를 0에 가깝게 맞추는 것)에 집중해야 한다는 새로운
  방향을 시사.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import (
    build_conservative_one_leg_qpos, build_ctrl0_full, linearize_at,
)


def run(model, K1, ctrl0_1, qpos_eq1, qvel_eq1, ctrl_limits, n_sub,
        foot_red_id, foot_blue_id, duration_s=30.0, verbose=False):
    nv = model.nv
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = qvel_eq1
    mujoco.mj_forward(model, data)

    fell_t = None
    for tick in range(int(duration_s / 0.01)):
        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_eq1, data.qpos)
            dv = data.qvel - qvel_eq1
            x = np.concatenate([dq, dv])
            u = ctrl0_1 - K1 @ x
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        tilt = common.tilt_deg(data.qpos)
        if verbose and tick % 50 == 0:
            fz_red = foot_fz(model, data, foot_red_id)
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print(f"  >>> 쓰러짐! t={fell_t:.3f}")
            break
    return fell_t, common.tilt_deg(data.qpos)


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu = model.nu
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0

    print("한발 평형점(부호 수정, 여유있는 고정값) 계산 중...")
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1 = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1)
    K1 = common.solve_dare(A1, B1, Q, R)

    ctrl_limits = np.array([math.radians(30.0)] * nu)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== 전이 없이 처음부터(qvel=0) 한발 자세로 시작, K1(+ctrl0_1)만으로 버티기 ===")
    fell_t, tilt_f = run(model, K1, ctrl0_1, qpos_eq1, qvel_eq1, ctrl_limits, n_sub,
                          foot_red_id, foot_blue_id, duration_s=30.0, verbose=True)
    print(f"  fell_t={fell_t} tilt_final={tilt_f:.2f}")


if __name__ == "__main__":
    main()
