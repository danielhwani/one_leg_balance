"""view_descend_mpc.py
---------------------
2026-12-22 (세션11): 깊은 한발 서기(qpos_eq1, 45cm 클리어런스, hip_R=20°/
knee_R=30°) -> 두발 서기 디센트+정착을, 고정 게인 LQR 스케줄 대신
수용-호라이즌 MPC(iLQR, 매 0.1초마다 "진짜 현재 상태"에서 0.4초짜리
짧은 호라이즌을 다시 최적화하고 앞 0.1초만 적용)로 푼 결과를 뷰어로
직접 재생한다.

배경: 지난 세션들에서 고정 게인 LQR 스케줄 방식(Q/R 재설계 + 11앵커
조밀 스케줄 + 발목 레벨링 + 접촉-인지 앵커 등 10가지 넘는 변형)으로는
25.16초/30초에서 결국 쓰러졌다 - 공통 원인은 "착지 순간 실제 상태
(특히 발목 각속도 수 rad/s급 충격)에 안 맞는, 다른 지점에서
선형화된 게인을 쓰는 것"이었다. MPC는 매 0.1초마다 실제 상태에서
실제(접촉 포함) 비선형 동역학으로 다시 최적화하므로 이 문제 자체가
구조적으로 없다.

결과(mpc_descend_receding.py, 헤드리스): 4초 전체 완주, 최종
tilt=0.005도, 최대 tilt=18.00도(착지 직후 과도상태). 이 스크립트는
그 결과를 뷰어로 재생해서 시각적으로 확인한다 - 매 리플랜(0.1초)
구간마다 실제로 다시 최적화하면서 그만큼씩 뷰어를 갱신하므로
실시간보다는 느리게 재생된다(계산 자체가 오래 걸림).

실행: python view_descend_mpc.py
창을 닫으면 종료.
"""
import sys
import time
import concurrent.futures

import numpy as np
import mujoco
import mujoco.viewer

sys.path.insert(0, r"D:\claude_test\one_leg_balance")
import common
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full
from lift_descend_mirror import smoothstep

from view_descend_contact_aware import LeveledTrajectory
from ilqr_step_return import run_ilqr, DT_OUTER
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv

N_TOTAL = 400   # 4초: 디센트(~1~1.5초) + 정착(~2.5~3초)
H = 20          # 0.2초짜리 재계획 호라이즌
# 2026-12-23: horizon_sweep.py로 H=40,30,25,20,15,10을 전체 4초로 스윕.
# 선형화 비용이 거의 H*n_sub에 비례해서 H를 줄이면 직접 더 빨라짐 -
# H=20까지는 end_tilt가 0.001->0.003도로 사실상 그대로인데(elapsed
# 23.3s->14.4s, 1.62배), H=15부터 눈에 띄게 나빠지기 시작(end_tilt
# 0.013도)하고 H=10(=REPLAN_EVERY, 재계획-적용 간 여유분 0)은 0.140도로
# 뚜렷이 나빠짐 - H=20을 채택(REPLAN_EVERY 대비 10틱=0.1초 여유분이
# 남아서, 나중에 백그라운드 파이프라이닝에 쓸 버퍼도 확보됨).
REPLAN_EVERY = 10  # 0.1초마다 재계획
N_ITER_PER_REPLAN = 6
EARLY_STOP_REL_TOL = 0.3  # 재계획 중 cost 개선율이 30% 미만이면 n_iter 다 안 돌고 바로 멈춤
# 2026-12-23: 재생 끊김(재계획 한 번에 수십 초) 문제를 더 줄이려고 로그를
# 보니, 디센트 후반부(웜스타트가 이미 수렴에 가까운 구간)는 n_iter=6을 다
# 돌려도 cost가 거의 안 줄어드는데도 매번 끝까지 돌고 있었다(순수 낭비).
# early_stop_sweep.py로 0~30% 임계값을 스윕해보니 30%까지도 STABLE(최대
# 5.7배 빠름)이었지만, 2초 스크리닝이라 노이즈가 있어 처음엔 보수적으로
# 10%를 전체 4초로 재검증(elapsed 463.5s->197.3s) 후 채택.
# 이어서 선형화를 스레드풀로 병렬화(아래 참고)한 뒤 다시 40~70%까지
# 전체 4초로 밀어봤는데 70%까지도 STABLE(평균 iter가 거의 1.0/6,
# 즉 "실시간 반복(real-time iteration)" MPC처럼 매 재계획마다 딱 1번만
# 고쳐도 다음 재계획이 또 고쳐주니 누적으로 충분히 수렴함을 확인) -
# 40% 이후로는 속도 개선이 평평해지길래(17.9~21.9s) 안전 마진을 두고
# 30%(elapsed 41.2s->26.4s, end_tilt=0.003->0.001도 - 품질 동일,
# 약 1.56배 추가 가속)로 채택.
T_DESCEND_WARM = 0.1  # 웜스타트 기준 궤적이 s=0->1로 가는 데 걸리는 시간
# 2026-12-22(이어서): 사용자가 "발 내리는 속도가 너무 느리다"고 지적 -
# T_DESCEND_WARM을 1.2->0.1초로 스윕해보니(mpc_descend_speed_sweep.py)
# 0.01초(사실상 즉시)까지 줄여도 max_tilt/final_tilt이 전혀 나빠지지
# 않았다(전부 final_tilt<0.04도, 4초 전체 재검증 포함) - MPC가 매
# 순간 실제 상태에서 재최적화하므로 디센트 속도 자체에 거의
# 무감각하다. 약간의 여유를 두고 0.1초(기존 대비 12배 빠름)로 채택.

# 2026-12-22: MPC는 고정 게인 LQR 스케줄과 달리 넓은 발(0.35/0.35)이
# 필요 없음을 확인 (mpc_narrow_foot_sweep.py / mpc_narrow_foot_full4s.py).
# half_width=0.20, foot_size_y=0.16(원래 기본 발 폭)으로 4초 전체 깔끔하게
# 수렴(final_tilt=0.001도). half_width=0.16(펠비스까지 좁힘)은 tilt이
# 2~8도대에서 안 가라앉아 채택하지 않음.
HALF_WIDTH = 0.20
FOOT_SIZE_Y = 0.16
# 2026-12-24: 외란(push) 테스트에서 한발서기 초반(t=0) +Y(지지발쪽으로
# 더 기우는 방향) 측방 push 생존 한계가 10N/15N(생존/쓰러짐)으로 매우
# 낮았다 - 원인 추적 결과 스윙발(foot_R) 착지(두 번째 지지점 생성)가
# tick23(0.23s)에야 일어나서 그 전까지는 사실상 외발 지지뿐이었다.
# w_track(추종비용 가중치)을 5->80까지 올려도 착지 시점은 전혀 안
# 당겨져서(비용 문제가 아니라 물리적 한계) 다리 액추에이터 kp/kv
# 자체를 스윕(kp_kv_landing_sweep.py): 3.0->8.0에서 착지가 tick23->19로
# 당겨지면서 품질은 그대로(end_tilt 0.0026->0.0023도) - 그 결과 +Y push
# 생존 한계가 10N/15N -> 25N/30N(생존/쓰러짐)으로 2배 이상 좋아짐
# (push_test_kp8.py). 12.0/20.0은 오히려 착지가 늦어져(비단조) 8.0을 채택.
LEG_KP_SCALE = 8.0


def build_model_cfg():
    model = common.load_model()
    widen_pelvis(model, HALF_WIDTH)
    set_feet(model, 0.28, FOOT_SIZE_Y, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, LEG_KP_SCALE)
    model.opt.timestep = 0.0005
    return model


def main():
    model = build_model_cfg()
    nv, nu = model.nv, model.nu
    n_sub = round(DT_OUTER / model.opt.timestep)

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

    # 2026-12-23: 백그라운드 파이프라이닝 - "지금 구간 재생하는 동안 다음
    # 구간을 미리 계산"해서, 재계획이 끝나길 기다리느라 화면이 멈추는 일을
    # 없앤다. 2026-12-24에 "REPLAN_EVERY(10틱)만 쓰고 여유분으로 갈아타기"
    # 방식을 먼저 시도했는데, 터미널 데모에서 실제로 발산 버그를 발견함
    # (최종 tilt 0.003->18.9도): 여유분을 j틱 쓰는 동안 실제로 적용된
    # 제어는 "옛 plan"의 것인데, 새 plan은 "새 plan 자체의 첫 j틱을 다
    # 썼다"고 가정한 상태에서 출발하므로 둘이 어긋나고, 이 어긋남이
    # 매 사이클 누적됨. 고쳐서 지금은 훨씬 단순하고 틀릴 수 없는 방식:
    # 이번에 받은 plan을 "끝까지(H_cur틱 전부)" 다 쓴 뒤에만 다음 plan으로
    # 갈아탄다 - 그래서 다음 재계획이 예측하는 상태(qpos_plan[H_cur])는
    # "이 plan을 끝까지 다 쓰면 정확히 도달하는 상태"와 결정론적으로
    # 일치한다(교란이 없는 한). 대신 재계획 주기가 REPLAN_EVERY(0.1초)가
    # 아니라 H(0.2초)당 한 번이 되고, 계산이 그 안에 안 끝나면 그냥
    # 블로킹 대기한다(원래 방식으로 자연스럽게 폴백, 틀린 결과는 없음).
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    t = 0
    fallen = False
    H_cur = min(H, N_TOTAL - t)
    us_plan, qpos_plan, qvel_plan, cost_hist_mpc, _, _, _ = replan(data.qpos, data.qvel, t, H_cur)

    n_hits = n_blocks = 0

    print("뷰어 시작(백그라운드 파이프라이닝으로 재계획). 창을 닫으면 종료.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.0, 0.0, 1.2]

        def step_tick(u):
            nonlocal fallen
            data.ctrl[:] = u
            for _ in range(n_sub):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.01)
            tilt = common.tilt_deg(data.qpos)
            if tilt > 55 and not fallen:
                print(f"  >>> 쓰러짐! t={data.time:.3f}")
                fallen = True

        while viewer.is_running() and t < N_TOTAL and not fallen:
            t_next = t + H_cur
            H_next = min(H, N_TOTAL - t_next)
            pending = None
            if H_next > 0:
                pending = executor.submit(replan, qpos_plan[H_cur], qvel_plan[H_cur], t_next, H_next)

            for i in range(H_cur):
                if not viewer.is_running() or fallen:
                    break
                step_tick(us_plan[i])
            t = t_next
            if fallen or not viewer.is_running() or pending is None:
                break

            was_hit = pending.done()
            if was_hit:
                n_hits += 1
            else:
                n_blocks += 1
            us_plan, qpos_plan, qvel_plan, cost_hist_mpc, _, _, _ = pending.result()
            H_cur = H_next
            print(f"t={t}/{N_TOTAL} ({t*DT_OUTER:.2f}s) tilt={common.tilt_deg(data.qpos):.2f}도 "
                  f"(replan cost {cost_hist_mpc[0]:.2f}->{cost_hist_mpc[-1]:.2f}, "
                  f"{'끊김없음' if was_hit else '블로킹대기'})")

        print(f"\n파이프라인 통계: 끊김없이바로적중={n_hits} 블로킹대기(끊김)={n_blocks}")

        if not fallen and t >= N_TOTAL:
            print(f"\n성공! 전체 {N_TOTAL}틱({N_TOTAL*DT_OUTER:.1f}초) 완주, 최종 tilt={common.tilt_deg(data.qpos):.3f}도")
            print("창을 닫으면 종료.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)


if __name__ == "__main__":
    main()
