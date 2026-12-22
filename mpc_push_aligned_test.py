"""mpc_push_aligned_test.py
---------------------------
어제까지의 모든 push-step 테스트는 -y축(foot_R, 스윙다리 쪽)으로
밀었다 - "제어 가능한 다리 쪽으로 밀어야 그 다리로 받는 게 말이
된다"는 추론이었다. 그런데 make_warm_start()의 체중이동(theta1=
hip_abduct_L 기준 lean)은 push와 무관하게 항상 foot_L(고정 지지발)
쪽으로 기울이도록 하드코딩돼 있다 - 즉 -y push는 이 아키텍처의
평소 체중이동 방향과 정반대였다.

이번엔 +y축(foot_L 쪽, 체중이동과 "같은" 방향)으로 밀어서 스텝이
있는 경우(D)가 달라지는지 확인한다. (C, 스텝 없음)도 같은 방향으로
같이 재서 기준을 맞춘다.
"""
import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, run_mpc, DT_OUTER


def main():
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    total_mass = sum(model.body_mass)
    push_duration = 0.1

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    base_foot_h = data0.xpos[foot_R_id][2]
    foot_target_h = base_foot_h + 0.08

    def make_force(push_mps):
        f = np.zeros(3)
        f[1] = push_mps * total_mass / push_duration
        return f

    push_list = [1.00, 1.30, 1.60]
    print("=== (C) 스텝 없음 - +y축(foot_L, 체중이동과 같은 방향) push ===")
    c_results = {}
    for push_mps in push_list:
        _, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(300, 300), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=make_force(push_mps), push_duration=push_duration,
            verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        c_results[push_mps] = fell_at
        print(f"  push={push_mps:.2f} m/s: {status} (max tilt={max(tilt_hist):.1f}도)")

    print("\n=== (D) 빠른 캐치스텝(T_transition=1.0, 제자리 재기립) - 같은 +y push ===")
    for push_mps in push_list:
        _, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=make_force(push_mps), push_duration=push_duration,
            T_transition=1.0, T_descend=0.5,
            verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        c_fell = c_results[push_mps]
        c_status = "생존" if c_fell is None else f"fell@tick{c_fell}"
        tag = ""
        if c_fell is not None and fell_at is None:
            tag = "  <<< 스텝이 생존으로 바꿈"
        elif c_fell is None and fell_at is not None:
            tag = "  <<< 스텝이 오히려 더 나쁘게 만듦"
        elif fell_at is not None and c_fell is not None and fell_at > c_fell:
            tag = "  <<< 스텝이 더 오래 버티게 함"
        print(f"  push={push_mps:.2f} m/s: {status} (max tilt={max(tilt_hist):.1f}도) "
              f"[(C)는 {c_status}]{tag}")


if __name__ == "__main__":
    main()
