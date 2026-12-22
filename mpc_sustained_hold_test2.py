"""mpc_sustained_hold_test2.py
-------------------------------
mpc_sustained_hold_test.py(T_transition=1.0, 1.9~2.0s에 쓰러짐)는
체중이동을 1초만에 급하게 시켜서 실패했을 가능성이 높다 -
lift_cp_gated_widen.py(K0+피드포워드)는 체중이동 자체에 15초 가까이
썼다. 더 현실적인 T_transition(8.0, ilqr_step_return 기본값)으로
다시 시도.
"""
import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, run_mpc, DT_OUTER


def main():
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    base_foot_h = data0.xpos[foot_R_id][2]
    foot_target_h = base_foot_h + 0.08

    N_total = 800
    print(f"N_total={N_total}({N_total*DT_OUTER:.1f}s), lift_window=(0,{N_total}), "
          f"T_transition=8.0, T_descend=1000(거의 무한) - w_com 스윕")
    for w_com in [0.0, 100000.0]:
        us, tilt_hist, fell_at = run_mpc(
            N_total=N_total, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(0, N_total), foot_target_h=foot_target_h, w_foot=30000.0,
            T_transition=8.0, T_descend=1000.0, w_com=w_com,
            verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        np.save(f"mpc_sustained_hold2_wcom{int(w_com)}_us.npy", us)
        print(f"  w_com={w_com:.0f}: {status} (max tilt={max(tilt_hist):.1f}도, "
              f"final tilt={tilt_hist[-1]:.1f}도)")


if __name__ == "__main__":
    main()
