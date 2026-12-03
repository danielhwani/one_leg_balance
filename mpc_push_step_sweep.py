"""mpc_push_step_sweep.py
--------------------------
mpc_push_step_cp.py의 캡처포인트 공식에 부호 버그가 있어 계산된
오프셋이 거의 0(+1.3도)이었다 - 그래서 "CP 공식이 틀렸다"와 "스텝
자체가 효과 없다"를 구분할 수 없었다. 공식을 고치기 전에, 이제는
방향이 맞는(push가 -y로, foot_R쪽으로 쏠리는) 상황에서 고정 오프셋
크기를 직접 스윕해 "얼마나 벌려야 실제로 효과가 나는지" 먼저 측정한다.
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

    print(f"push={push_mps:.2f} m/s (-y, foot_R쪽) 고정, hip_abduct_R 오프셋 스윕")
    for abduct_deg in [0.0, -6.0, -12.0, -20.0, -25.0, -30.0]:
        restand_qpos = None if abduct_deg == 0.0 else make_stepped_restand(model, qpos_eq0, abduct_deg)
        _, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=force_vec, push_duration=push_duration,
            restand_qpos_override=restand_qpos, verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        label = "원래자리" if abduct_deg == 0.0 else f"abduct_R={abduct_deg:.0f}도"
        print(f"  {label}: {status} (max tilt={max(tilt_hist):.1f}도)")


if __name__ == "__main__":
    main()
