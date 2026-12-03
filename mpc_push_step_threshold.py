"""mpc_push_step_threshold.py
-----------------------------
mpc_push_step_fast.py에서 push=-1.30(=（C）가 이미 쓰러지는 세기)으로
타이밍만 고쳐봤더니 쓰러지는 시점이 10틱(0.1s) 늦춰지는 정도였다 -
의미 있는 비교가 아니다(이미 (C)의 생존 한계를 넘은 세기라, 거기서
"스텝이 조금 더 버티게 하는지"를 보는 건 당연히 미미할 수밖에 없다).

제대로 비교하려면: (C)가 "생존하는 마지막 지점"과 "쓰러지는 첫 지점"을
먼저 찾고, 그 경계 바로 아래/위에서 (D) 빠른 캐치스텝(T_transition=1.0s,
앞서 가장 나았던 설정)이 생존 범위를 실제로 넓히는지 비교한다.
"""
import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, run_mpc, DT_OUTER


def make_force(total_mass, push_mps, push_duration, axis=1):
    f = np.zeros(3)
    f[axis] = push_mps * total_mass / push_duration
    return f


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

    print("=== (C) 스텝 없음 - -y축(foot_R 방향) push 세밀 스윕, 생존 경계 탐색 ===")
    push_list = [-0.8, -0.9, -1.0, -1.1, -1.2, -1.3]
    c_results = {}
    for push_mps in push_list:
        force_vec = make_force(total_mass, push_mps, push_duration)
        _, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(300, 300), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=force_vec, push_duration=push_duration,
            verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        c_results[push_mps] = fell_at
        print(f"  push={push_mps:.2f} m/s: {status} (max tilt={max(tilt_hist):.1f}도)")

    print("\n=== (D) 빠른 캐치스텝(T_transition=1.0s, 같은 자리 재기립) - 같은 push 스윕 ===")
    for push_mps in push_list:
        force_vec = make_force(total_mass, push_mps, push_duration)
        _, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=force_vec, push_duration=push_duration,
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
        print(f"  push={push_mps:.2f} m/s: {status} (max tilt={max(tilt_hist):.1f}도) "
              f"[(C)는 {c_status}]{tag}")


if __name__ == "__main__":
    main()
