"""lift_descend_blend.py
-------------------------
사용자 제안: 올라가는 방향(두발->한발)은 전이 설계가 계속 실패했지만,
지금은 한발로 이미 완벽하게 안정한 상태(qpos_eq1, K1)에서 출발하니까,
반대 방향(한발->두발, 들어올린 발을 조용히 내려놓기)은 유리한 출발점을
갖고 시작한다 - 전이가 "불안정한 곳으로 가는 길"이 아니라 "안정한
곳에서 더 안전한 곳(두발 지지, 지지면이 넓어짐)으로 가는 길"이기
때문에 훨씬 쉬울 수 있다는 가설.

가장 간단한 버전부터: (qpos_eq1, qvel=0, K1, ctrl0_1) -> (qpos_eq0,
qvel_eq0, K0, ctrl0=0)로 순수 시간기반 역블렌드, T_descend 스윕.
(주의: lift_clean_blend_k1.py에서 같은 naive 선형보간 blend_qpos가
올라가는 방향에서 실패했던 것과 같은 한계 - 중간 지점 자세가
IK로 지지발 고정을 다시 푼 게 아니라서 물리적으로 비일관적일 수
있음 - 가 이 방향에서도 있을 수 있다. 일단 그래도 되는지부터 확인.)
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full, linearize_at, blend_qpos


def run(model, K0, K1, ctrl0_1_full, qpos_eq0, qvel_eq0, qpos_eq1, qvel_eq1,
        ctrl_limits, n_sub, foot_red_id, foot_blue_id, T_descend, duration_s=30.0, verbose=False):
    nv = model.nv
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = qvel_eq1
    mujoco.mj_forward(model, data)

    fell_t = None
    landed_t = None  # foot_R가 다시 땅에 닿은 시각(fz_red>=50% 체중)
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        w = max(0.0, 1.0 - t / T_descend)  # 1(한발)->0(두발)
        qpos_ref = blend_qpos(qpos_eq0, qpos_eq1, w)
        qvel_ref = (1 - w) * qvel_eq0 + w * qvel_eq1
        K_blend = (1 - w) * K0 + w * K1
        ctrl0_blend = w * ctrl0_1_full

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dv = data.qvel - qvel_ref
            x = np.concatenate([dq, dv])
            u = ctrl0_blend - K_blend @ x
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        tilt = common.tilt_deg(data.qpos)
        fz_red = foot_fz(model, data, foot_red_id)
        if verbose and tick % 20 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} w={w:.2f} tilt={tilt:6.2f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
        if landed_t is None and fz_red > 50.0:
            landed_t = t
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print(f"  >>> 쓰러짐! t={fell_t:.3f}")
            break
    return fell_t, landed_t, common.tilt_deg(data.qpos)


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

    print("한발 평형점 계산 중...")
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1_full = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1_full)
    K1 = common.solve_dare(A1, B1, Q, R)

    ctrl_limits = np.array([math.radians(30.0)] * nu)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== 한발(K1, 안정) -> 두발(K0) 역블렌드, T_descend 스윕 ===")
    for T_descend in [1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0]:
        fell, landed, tilt_f = run(
            model, K0, K1, ctrl0_1_full, qpos_eq0, qvel_eq0, qpos_eq1, qvel_eq1,
            ctrl_limits, n_sub, foot_red_id, foot_blue_id, T_descend, duration_s=30.0, verbose=False)
        tag = "  <<< 성공(안 쓰러지고 착지)!" if (fell is None and landed is not None) else ""
        print(f"  T_descend={T_descend:5.1f}s: fell={fell} landed={landed} tilt_f={tilt_f:.2f}{tag}")


if __name__ == "__main__":
    main()
