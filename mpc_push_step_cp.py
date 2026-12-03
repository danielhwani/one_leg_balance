"""mpc_push_step_cp.py
-----------------------
(c) 캡처포인트 기반 동적 착지 타겟. 이전 두 테스트(mpc_push_step_test.py/
test2.py)에서 고정 +-12도 오프셋은 효과가 없었는데, cp_step_calib.py로
직접 측정해보니 원인이 밝혀졌다: +y축으로 밀면 CoM이 **foot_L(+40cm)
쪽**으로 쏠리는데, 이 코드베이스는 항상 foot_R만 움직일 수 있게
짜여 있어서 - 엉뚱한 다리를 테스트하고 있었다. 이번엔 -y축으로 밀어서
CoM이 **foot_R(-40cm) 쪽**, 즉 실제로 움직일 수 있는 다리 방향으로
쏠리게 하고, 캡처포인트 공식(CP_y = push_mps/omega0)으로 "얼마나
벌려야 하는지"를 push 세기에서 바로 계산해 hip_abduct_R 목표각으로
변환한다(고정 오프셋이 아니라 push 크기에 비례).

3way 비교(같은 push에서):
  (C) MPC, 스텝 없음.
  (D) MPC, 리프트+디센트, 원래 자리로 재기립(고정, 스텝 있지만 위치 無변화).
  (F) MPC, 리프트+디센트, **캡처포인트로 계산한 위치**로 재기립.
"""
import math

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, run_mpc, DT_OUTER
from mpc_push_step_test import make_stepped_restand


def build_angle_to_y_table(model, qpos_eq0, foot_R_id, q_abduct_R, degs):
    ys = []
    for deg in degs:
        qpos = qpos_eq0.copy()
        qpos[q_abduct_R] = math.radians(deg)
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        ys.append(data.xpos[foot_R_id][1])
    return np.array(degs, dtype=float), np.array(ys)


def compute_cp_step_angle(model, qpos_eq0, push_mps_signed, margin=0.05):
    """push_mps_signed(부호 포함, y축) -> 필요한 hip_abduct_R 목표각(도).
    CP_y = push_mps/omega0, omega0=sqrt(g/com_height). foot_R의 바깥쪽
    가장자리(half_width만큼)가 CP_y보다 margin만큼 더 바깥에 오도록
    각도를 역산(실측 angle->y 테이블을 선형보간)."""
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    q_abduct_R = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_abduct_R")]
    half_width = model.geom_size[model.body_geomadr[foot_R_id]][1]

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    com_height = data0.subtree_com[0][2]
    omega0 = math.sqrt(common.GRAVITY / com_height)
    cp_y = push_mps_signed / omega0

    sign = -1.0 if cp_y < 0 else 1.0
    target_edge = cp_y - sign * margin
    target_center = target_edge - sign * half_width  # 가장자리에서 half_width만큼 안쪽이 중심

    degs, ys = build_angle_to_y_table(model, qpos_eq0, foot_R_id, q_abduct_R,
                                       list(range(-40, 41, 2)))
    order = np.argsort(ys)
    angle_deg = float(np.interp(target_center, ys[order], degs[order]))
    angle_deg = max(-35.0, min(35.0, angle_deg))
    return angle_deg, cp_y, target_center


def main():
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    total_mass = sum(model.body_mass)
    push_duration = 0.1
    push_axis = 1

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    base_foot_h = data0.xpos[foot_R_id][2]
    foot_target_h = base_foot_h + 0.08

    def make_force(push_mps):
        f = np.zeros(3)
        f[push_axis] = push_mps * total_mass / push_duration
        return f

    print("=== (C) MPC, 스텝 없음 - -y축(foot_R 방향) push 스윕 ===")
    push_mps_list = [-1.3, -1.6, -2.0, -2.4]
    c_fall_mps = None
    for push_mps in push_mps_list:
        force_vec = make_force(push_mps)
        _, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(300, 300), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=force_vec, push_duration=push_duration,
            verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        print(f"  push={push_mps:.2f} m/s: {status} (max tilt={max(tilt_hist):.1f}도)")
        if fell_at is not None and c_fall_mps is None:
            c_fall_mps = push_mps

    if c_fall_mps is None:
        print("(C)가 테스트 범위 내에서 전부 생존 - push_mps_list를 더 키워야 함")
        return

    print(f"\n(C) 낙상 임계값: push={c_fall_mps:.2f} m/s - 이 세기에서 (C)/(D)/(F) 3way 비교")
    force_vec_test = make_force(c_fall_mps)

    angle_deg, cp_y, target_center = compute_cp_step_angle(model, qpos_eq0, c_fall_mps)
    print(f"캡처포인트 계산: CP_y={cp_y*100:.1f}cm, 목표 foot_R_y={target_center*100:.1f}cm "
          f"-> hip_abduct_R={angle_deg:.1f}도")

    print("\n=== (D) MPC, 리프트+디센트, 원래 자리로 재기립 ===")
    _, tilt_hist_d, fell_d = run_mpc(
        N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
        lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
        push_tick=0, push_force_vec=force_vec_test, push_duration=push_duration,
        verbose=False)
    status_d = "생존" if fell_d is None else f"fell@tick{fell_d}({fell_d*DT_OUTER:.2f}s)"
    print(f"  {status_d} (max tilt={max(tilt_hist_d):.1f}도)")

    print("\n=== (F) MPC, 리프트+디센트, 캡처포인트로 계산한 위치로 재기립 ===")
    restand_qpos = make_stepped_restand(model, qpos_eq0, abduct_R_deg=angle_deg)
    _, tilt_hist_f, fell_f = run_mpc(
        N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
        lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
        push_tick=0, push_force_vec=force_vec_test, push_duration=push_duration,
        restand_qpos_override=restand_qpos, verbose=False)
    status_f = "생존" if fell_f is None else f"fell@tick{fell_f}({fell_f*DT_OUTER:.2f}s)"
    print(f"  {status_f} (max tilt={max(tilt_hist_f):.1f}도)")

    print("\n=== 요약 ===")
    print(f"push={c_fall_mps:.2f} m/s: (C)스텝없음=쓰러짐, (D)제자리재기립={status_d}, "
          f"(F)CP기반재기립({angle_deg:.1f}도)={status_f}")


if __name__ == "__main__":
    main()
