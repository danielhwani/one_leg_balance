"""mpc_push_step_test2.py
--------------------------
mpc_push_step_test.py의 1차 결과(push=0.70m/s에서 "밀린 방향으로 내딛기"
와 "반대 방향으로 내딛기"가 둘 다 max tilt=2.3도로 동일)는 방향이
중요하지 않다는 뜻이 아니라, 그 세기의 외력에서는 **MPC의 비선형
재계획 능력 자체**가 이미 충분해서 "어디로 내딛는지"가 결과에 전혀
영향을 못 준 것일 수 있다 - 이걸 가르는 대조군이 빠졌었다.

이번엔 3way 비교를 제대로 한다(같은 push 세기에서):
  (C) MPC, 리프트/스텝 자체를 비활성화(lift_window 없음) - "MPC
      자체의 비선형 재계획"만으로 얼마나 버티는지.
  (D) MPC, 리프트+디센트는 하되 "원래 자리로" 재기립(restand override
      없음, 기본값) - "제자리에 다시 내려놓기"가 (C)보다 나은지.
  (E) MPC, 리프트+디센트 + "밀린 방향으로" 재기립 - 진짜 step-strategy
      가설.

먼저 (C)가 쓰러지는 지점을 찾고, 그 지점(또는 바로 위)에서 (C)/(D)/(E)를
직접 비교한다.
"""
import math

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, run_mpc, DT_OUTER
from mpc_push_step_test import make_stepped_restand


def main():
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    total_mass = sum(model.body_mass)
    push_duration = 0.1
    push_axis = 1  # lateral(+y), 1차 테스트에서 이 방향이 - 방향으로 쓰러짐을 확인함
    fall_dir = -1.0

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    base_foot_h = data0.xpos[foot_R_id][2]
    foot_target_h = base_foot_h + 0.08

    def make_force(push_mps):
        f = np.zeros(3)
        f[push_axis] = push_mps * total_mass / push_duration
        return f

    print("=== (C) MPC, 스텝 비활성화(리프트 없음) - 이것만으로 어디까지 버티나 ===")
    push_mps_list = [0.7, 0.9, 1.1, 1.3, 1.6, 2.0, 2.5]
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
            break

    if c_fall_mps is None:
        print("(C)가 테스트 범위 내에서 전부 생존 - push_mps_list를 더 키워야 함")
        return

    print(f"\n(C) 낙상 임계값: push={c_fall_mps:.2f} m/s - 이 세기에서 (C)/(D)/(E) 3way 비교")
    force_vec_test = make_force(c_fall_mps)

    print("\n=== (D) MPC, 리프트+디센트, 원래 자리로 재기립 ===")
    _, tilt_hist_d, fell_d = run_mpc(
        N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
        lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
        push_tick=0, push_force_vec=force_vec_test, push_duration=push_duration,
        verbose=False)
    status_d = "생존" if fell_d is None else f"fell@tick{fell_d}({fell_d*DT_OUTER:.2f}s)"
    print(f"  {status_d} (max tilt={max(tilt_hist_d):.1f}도, 최종 tilt={tilt_hist_d[-1]:.2f}도)")

    print("\n=== (E) MPC, 리프트+디센트, 밀린 방향으로 재기립(진짜 step-strategy) ===")
    restand_qpos = make_stepped_restand(model, qpos_eq0, abduct_R_deg=fall_dir * 12.0)
    _, tilt_hist_e, fell_e = run_mpc(
        N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
        lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
        push_tick=0, push_force_vec=force_vec_test, push_duration=push_duration,
        restand_qpos_override=restand_qpos, verbose=False)
    status_e = "생존" if fell_e is None else f"fell@tick{fell_e}({fell_e*DT_OUTER:.2f}s)"
    print(f"  {status_e} (max tilt={max(tilt_hist_e):.1f}도, 최종 tilt={tilt_hist_e[-1]:.2f}도)")

    print("\n=== 요약 ===")
    print(f"push={c_fall_mps:.2f} m/s: (C)스텝없음=쓰러짐, (D)제자리재기립={status_d}, (E)내딛어재기립={status_e}")


if __name__ == "__main__":
    main()
