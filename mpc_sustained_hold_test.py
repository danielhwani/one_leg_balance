"""mpc_sustained_hold_test.py
------------------------------
push 회복은 보류하고(지금까지 다섯 가지 레버를 바꿔봐도 전부 같은
벽에 부딪힘), 더 근본적인 전제조건부터: push 없이 MPC(iLQR)로
**한 발을 들어올린 뒤 오래 유지**할 수 있는지 확인한다 - 지금까지
(step-recovery의 "해결됨") 리프트+디센트+재기립은 사실 발이 뜬
채로 '오래 버티는' 게 아니라 '금방 다시 내려놓는' 짧은 사이클이었다.
lift_cp_gated*.py(고정K0+피드포워드+CP게이트)는 3~6초 진짜 이륙을
얻었지만 결국 쓰러졌다 - 같은 과업을 비선형 MPC + CoM 비용함수로
다시 시도한다.

lift_window_global=(0, N_total): 전체 구간을 "리프트 중"으로 취급
(발 높이 비용이 계속 유지 목표를 향함).
T_transition=1.0(빨리 들기), T_descend=1000.0(디센트 램프를 거의
무한히 느리게 - 웜스타트 참조 자체가 테스트 구간 내내 "다 든" 자세
근처에 머물게 함).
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

    N_total = 400
    print(f"push 없음, N_total={N_total}({N_total*DT_OUTER:.1f}s), lift_window=(0,{N_total}), "
          f"T_transition=1.0, T_descend=1000(거의 무한) - w_com 스윕")
    for w_com in [0.0, 100000.0]:
        us, tilt_hist, fell_at = run_mpc(
            N_total=N_total, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(0, N_total), foot_target_h=foot_target_h, w_foot=30000.0,
            T_transition=1.0, T_descend=1000.0, w_com=w_com,
            verbose=False)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        np.save(f"mpc_sustained_hold_wcom{int(w_com)}_us.npy", us)
        print(f"  w_com={w_com:.0f}: {status} (max tilt={max(tilt_hist):.1f}도, "
              f"final tilt={tilt_hist[-1]:.1f}도)")


if __name__ == "__main__":
    main()
