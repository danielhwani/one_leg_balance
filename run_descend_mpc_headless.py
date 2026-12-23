"""run_descend_mpc_headless.py
-------------------------------
`view_descend_mpc.py`와 동일한 수용-호라이즌 MPC 디센트(깊은 한발 서기
-> 두발 서기)를 뷰어 없이 일반 터미널에서 빠르게 돌려서 확인하는 스크립트.
모델 설정(HALF_WIDTH=0.20, FOOT_SIZE_Y=0.16)과 MPC 파라미터는
view_descend_mpc.py와 동일하다.

실행: python run_descend_mpc_headless.py
매 틱마다 tilt을 출력하고, 끝나면 최종 결과(완주 여부/최종 tilt/최대
tilt/걸린 시간)를 요약 출력한다.

2026-12-23: 실제로 적용된 제어입력 시퀀스를 `descend_mpc_us.npz`에
저장한다 - MPC 자체는 매 0.1초마다 수십 초씩 걸리는 재계획 때문에
뷰어로 라이브 재생하면 "매끄럽게 조금 움직이다 뚝 멈췄다"를 반복하는
끊김이 생기는데, 한 번 계산해서 저장해두면 `replay_descend_mpc.py`로
그 결과만 순수 재생(물리 스텝만, 재계획 없음)해서 실제 4초 그대로
매끄럽게 볼 수 있다."""
import sys
import time

import numpy as np
import mujoco

sys.path.insert(0, r"D:\claude_test\one_leg_balance")
import common
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full
from lift_descend_mirror import smoothstep

from view_descend_contact_aware import LeveledTrajectory
from ilqr_step_return import run_ilqr, DT_OUTER
from view_descend_mpc import build_model_cfg, HALF_WIDTH, FOOT_SIZE_Y

N_TOTAL = 400
H = 20  # 2026-12-23: 40->20으로 축소해도 품질 동일 (horizon_sweep.py, view_descend_mpc.py 참고)
REPLAN_EVERY = 10
N_ITER_PER_REPLAN = 6
EARLY_STOP_REL_TOL = 0.3  # 2026-12-23: 재계획 조기종료 임계값 30% (스레드풀 병렬화 후 재검증, view_descend_mpc.py 참고)
T_DESCEND_WARM = 0.1  # 2026-12-22: 1.2->0.1초로 단축해도 안정성 동일 (view_descend_mpc.py 참고)


def main():
    model = build_model_cfg()
    nv, nu = model.nv, model.nu
    n_sub = round(DT_OUTER / model.opt.timestep)

    print(f"모델: half_width={HALF_WIDTH} foot_size_y={FOOT_SIZE_Y}")
    print("두 발/한 발 평형점 계산 중...")
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    traj = LeveledTrajectory(model, qpos_eq0, qpos_eq1)

    print("전역 웜스타트/추종기준 궤적 생성 중...")
    us_ref = np.zeros((N_TOTAL, nu))
    qpos_ref_traj = np.zeros((N_TOTAL + 1, model.nq))
    qpos_ref_traj[0] = qpos_eq1
    N_descend_ticks = int(T_DESCEND_WARM / DT_OUTER)
    for k in range(N_TOTAL):
        if k < N_descend_ticks:
            s = smoothstep(min(1.0, k / N_descend_ticks))
        else:
            s = 1.0
        qpos_ref = traj.qpos_at(s)
        us_ref[k] = build_ctrl0_full(model, qpos_ref)
        s_next = smoothstep(min(1.0, (k + 1) / N_descend_ticks)) if (k + 1) < N_descend_ticks else 1.0
        qpos_ref_traj[k + 1] = traj.qpos_at(s_next)

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = np.zeros(nv)
    mujoco.mj_forward(model, data)

    plan_us = us_ref[:H].copy()
    t = 0
    fallen = False
    fell_at = None
    max_tilt = 0.0
    t0 = time.time()
    us_applied = np.zeros((N_TOTAL, nu))
    qpos0_save = qpos_eq1.copy()

    print(f"MPC 시작 (N_TOTAL={N_TOTAL}, H={H}, replan_every={REPLAN_EVERY})...")
    while t < N_TOTAL and not fallen:
        H_cur = min(H, N_TOTAL - t)
        qpos_track_slice = qpos_ref_traj[t:t + H_cur + 1].copy()
        term_target = qpos_eq0

        qpos_now = data.qpos.copy()
        qvel_now = data.qvel.copy()

        us_init = plan_us[:H_cur].copy()
        if us_init.shape[0] < H_cur:
            pad_val = us_ref[min(t + us_init.shape[0], N_TOTAL - 1)]
            pad = np.tile(pad_val, (H_cur - us_init.shape[0], 1))
            us_init = np.concatenate([us_init, pad], axis=0)

        us_plan, qpos_plan, qvel_plan, cost_hist_mpc, _, _, _ = run_ilqr(
            N=H_cur, n_iter=N_ITER_PER_REPLAN, us_init=us_init, model=model,
            qpos_eq0=qpos_now, qvel_eq0=qvel_now,
            lift_window=(0, 0), foot_target_h=0.0,
            qpos_track_traj_override=qpos_track_slice,
            terminal_target_override=term_target,
            w_tilt=400.0, w_vel=2.0, w_ctrl=0.05,
            w_term_pos=50.0, w_term_orient=20000.0, w_term_vel=200.0,
            w_track=5.0, verbose=False, early_stop_rel_tol=EARLY_STOP_REL_TOL)

        n_apply = min(REPLAN_EVERY, H_cur)
        for i in range(n_apply):
            u = us_plan[i]
            us_applied[t + i] = u
            data.ctrl[:] = u
            for _ in range(n_sub):
                mujoco.mj_step(model, data)
            tilt = common.tilt_deg(data.qpos)
            max_tilt = max(max_tilt, tilt)
            if tilt > 55 and not fallen:
                fallen = True
                fell_at = data.time
                break

        plan_us = us_plan[n_apply:]
        t += n_apply
        print(f"t={t}/{N_TOTAL} ({t*DT_OUTER:.2f}s) tilt={common.tilt_deg(data.qpos):.2f}도 "
              f"(replan cost {cost_hist_mpc[0]:.2f}->{cost_hist_mpc[-1]:.2f})")
        if fallen:
            print(f"  >>> 쓰러짐! t={fell_at:.3f}s")

    elapsed = time.time() - t0
    print()
    print("=== 결과 ===")
    if fallen:
        print(f"쓰러짐: t={fell_at:.3f}s")
    else:
        print(f"완주: {N_TOTAL}틱 ({N_TOTAL*DT_OUTER:.1f}초), 최종 tilt={common.tilt_deg(data.qpos):.4f}도")
    print(f"최대 tilt={max_tilt:.2f}도")
    print(f"계산 시간: {elapsed:.1f}s")

    save_path = r"D:\claude_test\one_leg_balance\descend_mpc_us.npy"
    np.savez(save_path.replace(".npy", ".npz"), us=us_applied[:t], qpos0=qpos0_save, n_applied=t)
    print(f"재생용 제어입력 저장: {save_path.replace('.npy', '.npz')} (replay_descend_mpc.py로 매끄럽게 재생 가능)")


if __name__ == "__main__":
    main()
