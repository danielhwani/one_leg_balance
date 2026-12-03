"""one_leg_hold_diagnose2.py
----------------------------
one_leg_hold_diagnose.py에서 쓴 best_one_leg_qpos_current_gn.npy가
실제로는 foot_R이 땅에 16cm 박혀 체중의 40%를 떠받치는 가짜 평형점
이었다(GN 솔브 때 foot_R 접촉을 꺼놓고 풀어서 - 접촉을 다시 켜면
무효). 진짜 "공중에 뜬 한 발 서기" 상태를 얻으려면 make_warm_start의
실제 롤아웃(접촉 ON)에서 foot_R이 실제로 뜨는(fz_R<0.5) 첫 시점의
qpos를 써야 한다 - 그게 이 아키텍처가 실제로 도달하는 유일하게
검증된 "한 발 서기" 상태다.
"""
import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, make_warm_start, rollout, DT_OUTER

EQ_PATH = "best_one_leg_qpos_current_gn.npy"


def main():
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    nv, nu = model.nv, model.nu
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    N = 150  # 1.5s, T_transition=1.0에 맞춰 충분히 길게
    us = make_warm_start(model, qpos_eq0, qvel_eq0, N, T_transition=1.0, T_descend=0.5, eq_path=EQ_PATH)
    qpos_traj, qvel_traj = rollout(model, qpos_eq0, qvel_eq0, us)

    # 실제 접촉 기준 liftoff 시점 찾기(fz_R<0.5), 그 직후 "한 발로 뜬" 상태 샘플
    n_sub = round(DT_OUTER / model.opt.timestep)
    data = mujoco.MjData(model)
    liftoff_k = None
    fz_hist = []
    for k in range(N + 1):
        data.qpos[:] = qpos_traj[k]
        data.qvel[:] = qvel_traj[k]
        mujoco.mj_forward(model, data)
        fz_R = 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            bodies = (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])
            if foot_R_id in bodies:
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, force)
                frame = c.frame.reshape(3, 3)
                fz_R += (frame.T @ force[:3])[2]
        fz_hist.append(fz_R)
        if fz_R < 0.5 and liftoff_k is None and k > 5:
            liftoff_k = k

    print(f"liftoff(fz_R<0.5N) 시점: tick{liftoff_k} ({'없음(끝까지 안 뜸)' if liftoff_k is None else f'{liftoff_k*DT_OUTER:.2f}s'})")
    print(f"fz_R 추이(10틱마다): {[round(f,1) for f in fz_hist[::10]]}")

    if liftoff_k is None:
        print("이 설정(T_transition=1.0, N=150)에서는 foot_R이 끝까지 땅에서 안 뜬다 - "
              "T_transition을 더 키워서 다시 확인 필요")
        return

    k_sample = min(liftoff_k + 5, N)  # 뜬 직후(안정적으로 떠있는) 시점
    qpos_s = qpos_traj[k_sample]
    qvel_s = qvel_traj[k_sample]
    tilt_s = common.tilt_deg(qpos_s)
    print(f"\n샘플 시점 tick{k_sample} ({k_sample*DT_OUTER:.2f}s): tilt={tilt_s:.1f}도")

    data_s = mujoco.MjData(model)
    data_s.qpos[:] = qpos_s
    data_s.qvel[:] = qvel_s
    mujoco.mj_forward(model, data_s)

    print(f"\n=== foot_R world z={data_s.xpos[foot_R_id][2]:.4f}m "
          f"(foot_L world z={data_s.xpos[foot_L_id][2]:.4f}m) - 음수면 지면 관통 ===")

    foot_L_geom = model.body_geomadr[foot_L_id]
    half_x, half_y = model.geom_size[foot_L_geom][0], model.geom_size[foot_L_geom][1]
    foot_L_xy = data_s.xpos[foot_L_id][:2]
    com_xy = data_s.subtree_com[0][:2]
    zmp_xy = np.array(common.contact_zmp(model, data_s))
    com_rel = com_xy - foot_L_xy
    zmp_rel = zmp_xy - foot_L_xy
    print(f"\n=== foot_L 풋프린트 half_size=({half_x*100:.1f}, {half_y*100:.1f})cm 대비 여유 ===")
    print(f"  CoM 상대=({com_rel[0]*100:+.2f},{com_rel[1]*100:+.2f})cm -> "
          f"여유 x={half_x*100-abs(com_rel[0])*100:+.2f}cm, y={half_y*100-abs(com_rel[1])*100:+.2f}cm")
    print(f"  ZMP 상대=({zmp_rel[0]*100:+.2f},{zmp_rel[1]*100:+.2f})cm -> "
          f"여유 x={half_x*100-abs(zmp_rel[0])*100:+.2f}cm, y={half_y*100-abs(zmp_rel[1])*100:+.2f}cm")

    print(f"\n=== 이 시점 qvel 크기(몸 전체 속도, 떠 있는 상태라 정적이 아님) ===")
    print(f"  펠비스 선속도={np.round(qvel_s[0:3],3)} m/s, 각속도={np.round(qvel_s[3:6],3)} rad/s")

    # 이 시점부터: (A) 피드백 없이 현재 ctrl 그대로 유지, (B) 그 시점에서 선형화한
    # LQR 피드백 추가 - 둘 다 얼마나 버티는지
    print("\n=== 이 시점부터 (A) 피드백 없음 vs (B) 이 시점 선형화 LQR ===")
    ctrl_hold = us[min(k_sample, N - 1)].copy()

    def run_hold(use_lqr):
        d = mujoco.MjData(model)
        d.qpos[:] = qpos_s
        d.qvel[:] = qvel_s
        mujoco.mj_forward(model, d)
        if use_lqr:
            A, B = common.linearize(model, qpos_s, qvel_s)
            Q, R = common.build_cost_two_leg(model)
            K = common.solve_dare(A, B, Q, R)
        fell_at = None
        max_tilt = tilt_s
        for k in range(200):
            if use_lqr:
                dqpos = np.zeros(nv)
                mujoco.mj_differentiatePos(model, dqpos, 1.0, qpos_s, d.qpos)
                dx = np.concatenate([dqpos, d.qvel - qvel_s])
                u = ctrl_hold - K @ dx
            else:
                u = ctrl_hold
            d.ctrl[:] = u
            for _ in range(n_sub):
                mujoco.mj_step(model, d)
            tilt = common.tilt_deg(d.qpos)
            max_tilt = max(max_tilt, tilt)
            if tilt > 45.0 and fell_at is None:
                fell_at = k
                break
        return fell_at, max_tilt

    fell_a, tilt_a = run_hold(False)
    status_a = "생존" if fell_a is None else f"fell@tick{fell_a}({fell_a*DT_OUTER:.2f}s, 샘플 이후)"
    print(f"  (A) 피드백 없음: {status_a} (max tilt={tilt_a:.1f}도)")

    fell_b, tilt_b = run_hold(True)
    status_b = "생존" if fell_b is None else f"fell@tick{fell_b}({fell_b*DT_OUTER:.2f}s, 샘플 이후)"
    print(f"  (B) 그 시점 LQR: {status_b} (max tilt={tilt_b:.1f}도)")


if __name__ == "__main__":
    main()
