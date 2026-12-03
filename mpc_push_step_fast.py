"""mpc_push_step_fast.py
------------------------
mpc_push_step_sweep.py에서 재기립 위치를 0~-30도까지 바꿔도 전혀
차이가 없었던 원인은 restand 위치가 아니라 **타이밍**이었다:
make_warm_start 내부의 lean/swing 스케줄이 T_transition=8.0s(조용한
무외력 상황용) 기본값을 그대로 썼고, lift_window_global(발 높이 비용
스케줄)만 1.0s로 좁혀놔서 두 비용이 서로 다른 타임스케일로 상충했다
(tick100 시점에 swing_s=smoothstep(1.0/8.0)=0.046 - 거의 안 움직인
상태인데 발은 벌써 떠 있으라고 요구).

이제 T_transition/T_descend을 run_mpc에 노출했으니, lift_window_global과
같은 타임스케일로 맞춰서(T_transition을 1.0s 근처로) 다시 테스트한다.

1단계: push=-1.30 m/s 고정, T_transition을 [8.0(기존/대조), 2.0, 1.0, 0.5]로
       바꿔가며 같은 자리 재기립(step은 있지만 위치 변화 없음)이 (C)
       스텝없음보다 나아지는지 확인.
2단계: 1단계에서 가장 나은 T_transition으로, 재기립 오프셋을 다시
       스윕해서 이번엔 위치가 실제로 영향을 주는지 확인.
"""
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
    push_mps = -1.30  # (C)가 쓰러지는 지점(mpc_push_step_cp.py에서 확인)

    force_vec = np.zeros(3)
    force_vec[1] = push_mps * total_mass / push_duration

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    base_foot_h = data0.xpos[foot_R_id][2]
    foot_target_h = base_foot_h + 0.08

    print(f"push={push_mps:.2f} m/s (-y, foot_R쪽) 고정, T_transition 스윕 "
          f"(같은 자리 재기립, lift_window_global=(0,100)=1.0s 고정)")
    print("  (C) 스텝 없음(대조):")
    _, tilt_c, fell_c = run_mpc(
        N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
        lift_window_global=(300, 300), foot_target_h=foot_target_h, w_foot=30000.0,
        push_tick=0, push_force_vec=force_vec, push_duration=push_duration,
        verbose=False)
    status_c = "생존" if fell_c is None else f"fell@tick{fell_c}({fell_c*DT_OUTER:.2f}s)"
    print(f"    {status_c} (max tilt={max(tilt_c):.1f}도)")

    for T_transition in [8.0, 2.0, 1.0, 0.5]:
        T_descend = min(0.5, T_transition * 0.5)
        _, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=force_vec, push_duration=push_duration,
            T_transition=T_transition, T_descend=T_descend,
            verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        print(f"  T_transition={T_transition:.1f}s (T_descend={T_descend:.2f}s): "
              f"{status} (max tilt={max(tilt_hist):.1f}도)")


if __name__ == "__main__":
    main()
