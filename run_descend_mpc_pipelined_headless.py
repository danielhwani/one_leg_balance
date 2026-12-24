"""run_descend_mpc_pipelined_headless.py
-----------------------------------------
`view_descend_mpc.py`의 백그라운드 파이프라이닝(지금 구간을 실시간으로
재생하는 동안 다음 구간 재계획을 별도 스레드에서 미리 계산)을 뷰어 없이
일반 터미널에서 확인하는 스크립트. 로직은 view_descend_mpc.py의 main()과
동일하고, 뷰어 호출(viewer.sync())만 빠졌다 - time.sleep으로 실시간
페이싱은 그대로 유지해서, 전체 걸린 시간이 "진짜 4.0초"에 얼마나 가까운지
숫자로 보여준다.

실행: python run_descend_mpc_pipelined_headless.py
끝나면 파이프라인 적중/대기/초과(블로킹 폴백) 횟수와 총 걸린 시간(4.0초
대비)을 출력한다."""
import sys
import time
import concurrent.futures

import numpy as np
import mujoco

sys.path.insert(0, r"D:\claude_test\one_leg_balance")
import common
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full
from lift_descend_mirror import smoothstep

from view_descend_contact_aware import LeveledTrajectory
from ilqr_step_return import run_ilqr, DT_OUTER
from view_descend_mpc import (build_model_cfg, N_TOTAL, H, REPLAN_EVERY,
                               N_ITER_PER_REPLAN, EARLY_STOP_REL_TOL, T_DESCEND_WARM)


def main():
    model = build_model_cfg()
    nv, nu = model.nv, model.nu
    n_sub = round(DT_OUTER / model.opt.timestep)

    print(f"모델 준비 완료. N_TOTAL={N_TOTAL} H={H} REPLAN_EVERY={REPLAN_EVERY} "
          f"EARLY_STOP_REL_TOL={EARLY_STOP_REL_TOL}")
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    traj = LeveledTrajectory(model, qpos_eq0, qpos_eq1)

    us_ref = np.zeros((N_TOTAL, nu))
    qpos_ref_traj = np.zeros((N_TOTAL + 1, model.nq))
    qpos_ref_traj[0] = qpos_eq1
    N_descend_ticks = int(T_DESCEND_WARM / DT_OUTER)
    for k in range(N_TOTAL):
        s = smoothstep(min(1.0, k / N_descend_ticks)) if k < N_descend_ticks else 1.0
        qpos_ref = traj.qpos_at(s)
        us_ref[k] = build_ctrl0_full(model, qpos_ref)
        s_next = smoothstep(min(1.0, (k + 1) / N_descend_ticks)) if (k + 1) < N_descend_ticks else 1.0
        qpos_ref_traj[k + 1] = traj.qpos_at(s_next)

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = np.zeros(nv)
    mujoco.mj_forward(model, data)

    def replan(qpos_now, qvel_now, t_start, H_use):
        qpos_track_slice = qpos_ref_traj[t_start:t_start + H_use + 1].copy()
        us_init = us_ref[t_start:t_start + H_use].copy()
        if us_init.shape[0] < H_use:
            pad_val = us_ref[min(t_start + us_init.shape[0], N_TOTAL - 1)]
            pad = np.tile(pad_val, (H_use - us_init.shape[0], 1))
            us_init = np.concatenate([us_init, pad], axis=0)
        return run_ilqr(
            N=H_use, n_iter=N_ITER_PER_REPLAN, us_init=us_init, model=model,
            qpos_eq0=qpos_now.copy(), qvel_eq0=qvel_now.copy(),
            lift_window=(0, 0), foot_target_h=0.0,
            qpos_track_traj_override=qpos_track_slice,
            terminal_target_override=qpos_eq0,
            w_tilt=400.0, w_vel=2.0, w_ctrl=0.05,
            w_term_pos=50.0, w_term_orient=20000.0, w_term_vel=200.0,
            w_track=5.0, verbose=False, early_stop_rel_tol=EARLY_STOP_REL_TOL)

    # view_descend_mpc.py와 동일한(2026-12-24에 수정된) 설계: 이번에 받은
    # plan을 끝까지(H_cur틱 전부) 다 쓴 뒤에만 다음 plan으로 갈아탄다 -
    # "일부만 쓰고 중간에 갈아타는" 이전 방식은 실제로 발산 버그가 있었음
    # (최종 tilt 0.003->18.9도로 악화되는 걸 이 스크립트로 직접 확인).
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    t = 0
    fallen = False
    fell_at = None
    max_tilt = 0.0
    H_cur = min(H, N_TOTAL - t)
    t_wall0 = time.time()
    us_plan, qpos_plan, qvel_plan, cost_hist_mpc, _, _, _ = replan(data.qpos, data.qvel, t, H_cur)

    n_hits = n_blocks = 0

    def step_tick(u):
        nonlocal fallen, fell_at, max_tilt
        data.ctrl[:] = u
        for _ in range(n_sub):
            mujoco.mj_step(model, data)
        time.sleep(0.01)
        tilt = common.tilt_deg(data.qpos)
        max_tilt = max(max_tilt, tilt)
        if tilt > 55 and not fallen:
            fallen = True
            fell_at = data.time

    print(f"MPC 시작(백그라운드 파이프라이닝)...")
    while t < N_TOTAL and not fallen:
        t_next = t + H_cur
        H_next = min(H, N_TOTAL - t_next)
        pending = None
        if H_next > 0:
            pending = executor.submit(replan, qpos_plan[H_cur], qvel_plan[H_cur], t_next, H_next)

        for i in range(H_cur):
            if fallen:
                break
            step_tick(us_plan[i])
        t = t_next
        if fallen or pending is None:
            break

        was_hit = pending.done()
        if was_hit:
            n_hits += 1
        else:
            n_blocks += 1
        us_plan, qpos_plan, qvel_plan, cost_hist_mpc, _, _, _ = pending.result()
        H_cur = H_next
        print(f"t={t}/{N_TOTAL} ({t*DT_OUTER:.2f}s, wall={time.time()-t_wall0:.2f}s) "
              f"tilt={common.tilt_deg(data.qpos):.2f}도 (replan cost {cost_hist_mpc[0]:.2f}->{cost_hist_mpc[-1]:.2f}, "
              f"{'끊김없음' if was_hit else '블로킹대기'})")

    wall_elapsed = time.time() - t_wall0
    print()
    print("=== 결과 ===")
    if fallen:
        print(f"쓰러짐: t={fell_at:.3f}s")
    else:
        print(f"완주: {N_TOTAL}틱 ({N_TOTAL*DT_OUTER:.1f}초 분량), 최종 tilt={common.tilt_deg(data.qpos):.4f}도")
    print(f"최대 tilt={max_tilt:.2f}도")
    print(f"실제 걸린 시간(wall-clock): {wall_elapsed:.2f}s (이상적인 실시간은 {N_TOTAL*DT_OUTER:.1f}s)")
    print(f"파이프라인 통계: 끊김없이바로적중={n_hits} 블로킹대기(끊김)={n_blocks}")


if __name__ == "__main__":
    main()
