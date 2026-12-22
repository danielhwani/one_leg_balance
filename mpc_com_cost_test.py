"""mpc_com_cost_test.py
-----------------------
2026-12-03 진단: ilqr_step_return.py 비용함수에 CoM/ZMP/캡처포인트
항이 전혀 없어서, MPC가 실제 이륙 시점에 CoM이 지지발 밖(22cm/10cm)
으로 나가 있어도 전혀 몰랐다 - push-step 실험(어제)에서 약한
push(-1.00 m/s, (C)는 멀쩍이 생존)에서도 스텝을 시도하면 오히려
쓰러지는(fell@tick279) 구체적 회귀가 있었다.

cost_derivs_state/run_ilqr에 w_com(지지발 foot_L 기준 CoM x/y 허용
범위 밖 페널티)을 새로 추가했다 - 이 테스트는 그 회귀 사례
(push=-1.00m/s, T_transition=1.0, 제자리 재기립)에서 w_com을
0->여러 값으로 올리면 결과가 바뀌는지 직접 확인한다.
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
    push_mps = -1.00  # (C)는 멀쩍이 생존(tilt~14도)하는데 (D)는 fell@tick279였던 회귀 사례

    force_vec = np.zeros(3)
    force_vec[1] = push_mps * total_mass / push_duration

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    base_foot_h = data0.xpos[foot_R_id][2]
    foot_target_h = base_foot_h + 0.08

    print(f"push={push_mps:.2f} m/s 고정, T_transition=1.0, 제자리 재기립 - w_com 스윕")
    print("((C) 참고: 스텝 없이는 생존, tilt~14도 / 어제 (D, w_com=0): fell@tick279)")
    for w_com in [0.0, 10000.0, 50000.0, 200000.0]:
        _, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=force_vec, push_duration=push_duration,
            T_transition=1.0, T_descend=0.5, w_com=w_com,
            verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        print(f"  w_com={w_com:.0f}: {status} (max tilt={max(tilt_hist):.1f}도)")


if __name__ == "__main__":
    main()
