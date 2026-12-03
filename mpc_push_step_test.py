"""mpc_push_step_test.py
-------------------------
Step-strategy 실험 1단계(2026-12-03): 외력을 받았을 때 "같은 자리로 발을
내려놓기"가 아니라 "밀린 방향으로 발을 내딛어 새 지지면을 만들기"가
실제로 도움이 되는지 테스트한다.

최종 목표(사용자 지정): 걷기 -> 더 나아가 외력에 밀렸을 때 밀린 방향으로
발을 내딛고 버티기, 팔도 보조로 사용. 지금까지 유일하게 완전한 사이클로
성공한 "MPC 리프트->디센트->재기립"(step-recovery 브랜치, 2026-11-30)을
확장하는 첫 단계.

비교:
  (A) 베이스라인: 두 발 서기 LQR(K0) - 발목/고관절 전략만, 스텝 없음.
  (B) 테스트: 같은 외력을 MPC 리프트+디센트 사이클과 동시에 받고,
      재기립 목표 자세를 원래 자리(qpos_eq0)가 아니라 밀린 방향으로
      고관절을 벌린(hip_abduct_R 오프셋) 자세로 바꾼다 - "발을 내딛어
      새 지지면을 만든다"의 가장 단순한 근사(완벽한 평형점을 새로
      풀지 않고, MPC 자신의 피드백 교정에 맡긴다).

이전(이번 세션 전반부) "전방 스탠스" 실험과의 핵심적 차이: 거기선 외력이
없는 인위적 과제였고 "성공"을 숫자 지표(전방 변위)로 판단해야 해서 그
지표 자체가 4번이나 게임당했다. 여기는 성공 기준이 "쓰러지나
안쓰러지나"라는 물리적으로 명확한 결과라 지표 게이밍 문제가 원천적으로
없다.
"""
import math

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, run_mpc, DT_OUTER


def baseline_lqr_push(model, qpos_eq0, qvel_eq0, chest_id, force_vec, push_duration, n_sub, duration=4.0):
    nv, nu = model.nv, model.nu
    A0, B0 = common.linearize(model, qpos_eq0, qvel_eq0)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    K0 = common.solve_dare(A0, B0, Q, R)
    ctrl_limits = np.array([math.radians(30.0)] * nu)

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    tilt_hist = [common.tilt_deg(data.qpos)]
    pelvis_y_hist = [data.qpos[1]]
    fell_at = None
    for tick in range(int(duration / DT_OUTER)):
        if tick * DT_OUTER < push_duration:
            data.xfrc_applied[chest_id, 0:3] = force_vec
        else:
            data.xfrc_applied[chest_id, 0:3] = 0.0
        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_eq0, data.qpos)
            dv = data.qvel - qvel_eq0
            x = np.concatenate([dq, dv])
            u = np.clip(-K0 @ x, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)
        t = common.tilt_deg(data.qpos)
        tilt_hist.append(t)
        pelvis_y_hist.append(data.qpos[1])
        if t > 55 and fell_at is None:
            fell_at = tick
            break
    return tilt_hist, pelvis_y_hist, fell_at


def make_stepped_restand(model, qpos_eq0, abduct_R_deg):
    qpos = qpos_eq0.copy()
    q_abduct_R = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_abduct_R")]
    qpos[q_abduct_R] = math.radians(abduct_R_deg)
    return qpos


def main():
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    n_sub = round(DT_OUTER / model.opt.timestep)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    chest_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chest")
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    total_mass = sum(model.body_mass)
    push_duration = 0.1

    print(f"총 질량={total_mass:.2f}kg, 가슴 바디 id={chest_id}")
    print("=== (A) 베이스라인: 두 발 서기 LQR(K0), 스텝 없음 (lateral +y push) ===")
    push_mps_list = [0.3, 0.4, 0.45, 0.5, 0.6, 0.7]
    fall_threshold = None
    for push_mps in push_mps_list:
        force_vec = np.zeros(3)
        force_vec[1] = push_mps * total_mass / push_duration
        tilt_hist, pelvis_y_hist, fell_at = baseline_lqr_push(
            model, qpos_eq0, qvel_eq0, chest_id, force_vec, push_duration, n_sub)
        status = "생존" if fell_at is None else f"fell@tick{fell_at}({fell_at*DT_OUTER:.2f}s)"
        dy = pelvis_y_hist[-1] - pelvis_y_hist[0]
        print(f"  push={push_mps:.2f} m/s: {status} (max tilt={max(tilt_hist):.1f}도, "
              f"pelvis_y 변화={dy*100:.1f}cm)")
        if fell_at is not None and fall_threshold is None:
            fall_threshold = push_mps

    if fall_threshold is None:
        print("베이스라인이 테스트한 범위 내에서 전부 생존함 - push_mps_list를 늘려야 함")
        return

    print(f"\n베이스라인 낙상 임계값: push={fall_threshold:.2f} m/s - 이 값으로 (B) 테스트")
    force_vec_test = np.zeros(3)
    force_vec_test[1] = fall_threshold * total_mass / push_duration

    # 베이스라인 낙상 방향(pelvis_y 변화 부호)을 보고, 그 방향으로 발을
    # 내딛도록 hip_abduct_R 부호를 정한다(가정하지 않고 측정해서 결정 -
    # 이 프로젝트에서 abduct 부호를 여러 번 잘못 가정했던 전례 때문).
    _, pelvis_y_fall, _ = baseline_lqr_push(model, qpos_eq0, qvel_eq0, chest_id,
                                             force_vec_test, push_duration, n_sub)
    fall_dir = 1.0 if (pelvis_y_fall[-1] - pelvis_y_fall[0]) > 0 else -1.0
    print(f"낙상 방향: pelvis_y가 {'+' if fall_dir > 0 else '-'} 방향으로 쓰러짐")

    for abduct_sign, label in [(-1.0, "낙상 방향으로 내딛음(가설: 도움됨)"),
                                (1.0, "반대 방향으로 내딛음(대조군: 도움 안 될 것)")]:
        print(f"\n=== (B) MPC 스텝 반응: {label} ===")
        data0 = mujoco.MjData(model)
        data0.qpos[:] = qpos_eq0
        mujoco.mj_forward(model, data0)
        base_foot_h = data0.xpos[foot_R_id][2]
        foot_target_h = base_foot_h + 0.08
        restand_qpos = make_stepped_restand(model, qpos_eq0, abduct_R_deg=abduct_sign * fall_dir * 12.0)

        applied_us, tilt_hist, fell_at = run_mpc(
            N_total=300, H=30, replan_every=10, n_iter_per_replan=5,
            lift_window_global=(0, 100), foot_target_h=foot_target_h, w_foot=30000.0,
            push_tick=0, push_force_vec=force_vec_test, push_duration=push_duration,
            restand_qpos_override=restand_qpos, verbose=False)
        if fell_at is not None:
            print(f"  쓰러짐 @ tick{fell_at} ({fell_at*DT_OUTER:.2f}s), max tilt={max(tilt_hist):.1f}도")
        else:
            print(f"  생존! max tilt={max(tilt_hist):.1f}도, 최종 tilt={tilt_hist[-1]:.2f}도")

    np.save("mpc_push_step_test_us.npy", applied_us)


if __name__ == "__main__":
    main()
