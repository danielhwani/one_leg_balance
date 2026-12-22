"""lift_cp_gated_relin.py
--------------------------
lift_cp_gated_widen2.py까지의 결론: cp_y_max를 넓히고 그에 맞춰
체중이동/팔 목표까지 키워도 3~6초 진짜 이륙 후 결국 쓰러진다 -
가설은 "고정 K0 자체가 문제"(원래 두 발 평형점에서 한 번만
선형화된 게인이라, 다리를 거의 다 들고 크게 기울인 지점은 그
기준점에서 너무 멀다).

이번엔 K를 고정하지 않고, `relin_period`마다 "지금 상태"에서
다시 선형화+DARE를 푼다(이 프로젝트가 2026-11-18/19에 쓴
`continuous_relinearize3.py` 패턴과 동일: 매번 그 순간 전체 ctrl을
새 trim으로 캡처, x는 그 relin 시점 상태로부터의 편차).

주의(2026-11-20 교훈): 재선형화를 계속하면서 무릎처럼 "계속
움직이는" 액추에이터가 있으면, 그 미세한 영향이 누적되다가 절대
시간대(그 실험에서는 6~9초)에 갑자기 무너지는 현상이 있었다 -
그때는 CP 게이트가 없었다는 차이가 있어서, 이번엔 게이트가 그
누적을 막아주는지 직접 확인해야 한다(가정하지 말고 실측).
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz

GRAVITY = 9.81


def run(model, qpos_eq0, qvel_eq0, ctrl_limits, n_sub, Q, R,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, relin_period,
        duration_s=60.0, verbose=False):
    nv = model.nv
    WEIGHT_SHIFT_DEG0 = 12.0
    SHOULDER_BASE_DEG0 = 45.0
    SHOULDER_MAX_DEG = 60.0
    PHASE1_RAMP_T = 2.0
    PHASE1_SETTLE_T = 13.0
    PHASE1_END = PHASE1_RAMP_T + PHASE1_SETTLE_T
    LIFT_KNEE_DEG = 30.0
    LIFT_HIP_DEG = 20.0

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    com_prev = data.subtree_com[1].copy()
    dt_outer = n_sub * model.opt.timestep

    # 현재 유효한 선형화 기준점 + 게인 + 그 시점에서 캡처한 ctrl trim.
    # ff_*_at_relin: 재선형화 "그 순간"의 피드포워드 절대값 - 다음 relin까지는
    # ff(t)-ff_at_relin(이번 relin 이후의 "증분"만)을 trim 위에 얹는다.
    # ctrl_trim에 이미 그 순간의 ff가 녹아있으므로, 절대값 ff를 또 더하면
    # 중복으로 더해지는 버그가 된다(처음 구현에서 실수했다가 여기서 수정).
    K = None
    qpos_relin = qpos_eq0.copy()
    qvel_relin = qvel_eq0.copy()
    ctrl_trim = np.zeros(model.nu)
    ff_weight_at_relin = 0.0
    ff_arm_at_relin = 0.0
    ff_knee_at_relin = 0.0
    ff_hip_at_relin = 0.0
    last_relin_t = None

    cp_y = 0.0
    cp_y_prev = 0.0
    s2 = 0.0
    liftoff_t = None
    fell_t = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
    n_relin = 0
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)

        if t >= PHASE1_END:
            widen_t = max(0.0, t - PHASE1_END - widen_start_t)
            cp_y_max = min(widen_cap, cp_y_max0 + widen_rate * widen_t)
            ratio = cp_y_max / cp_y_max0
            weight_shift_deg = WEIGHT_SHIFT_DEG0 * ratio
            shoulder_deg = min(SHOULDER_MAX_DEG, SHOULDER_BASE_DEG0 * ratio)
            cp_vel_y = (cp_y - cp_y_prev) / 0.01
            predicted_cp_y = cp_y + cp_vel_y * lookahead_T
            if cp_y_min <= predicted_cp_y <= cp_y_max:
                s2 = min(1.0, s2 + s2_rate * 0.01)
            else:
                s2 = max(0.0, s2 - s2_rate * 0.01)
        else:
            weight_shift_deg = WEIGHT_SHIFT_DEG0 * s1
            shoulder_deg = SHOULDER_BASE_DEG0 * s1
        ff_weight = math.radians(weight_shift_deg)
        ff_arm = math.radians(shoulder_deg)
        ff_knee = math.radians(LIFT_KNEE_DEG) * s2
        ff_hip = math.radians(LIFT_HIP_DEG) * s2

        # phase1이 끝나고 처음 한 번, 그리고 그 뒤 relin_period마다 재선형화
        need_relin = (K is None) or (t >= PHASE1_END and
                                      (last_relin_t is None or t - last_relin_t >= relin_period))
        if need_relin:
            A, B = common.linearize(model, data.qpos, data.qvel)
            K = common.solve_dare(A, B, Q, R)
            qpos_relin = data.qpos.copy()
            qvel_relin = data.qvel.copy()
            ctrl_trim = data.ctrl.copy()
            ff_weight_at_relin = ff_weight
            ff_arm_at_relin = ff_arm
            ff_knee_at_relin = ff_knee
            ff_hip_at_relin = ff_hip
            last_relin_t = t
            n_relin += 1

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_relin, data.qpos)
            dv = data.qvel - qvel_relin
            x = np.concatenate([dq, dv])
            u = ctrl_trim - K @ x
            u[a_abduct_R] += ff_weight - ff_weight_at_relin
            u[a_sh_L] += ff_arm - ff_arm_at_relin
            u[a_knee_R] += ff_knee - ff_knee_at_relin
            u[a_hip_R] += ff_hip - ff_hip_at_relin
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        com_now = data.subtree_com[1].copy()
        com_vel = (com_now - com_prev) / dt_outer
        com_prev = com_now
        omega0 = math.sqrt(GRAVITY / com_now[2])
        cp_y_prev = cp_y
        cp_y = com_now[1] + com_vel[1] / omega0

        tilt = common.tilt_deg(data.qpos)
        fz_red = foot_fz(model, data, foot_red_id)
        if verbose and tick % 50 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} CP_y={cp_y:+.3f} s2={s2:.3f} "
                  f"n_relin={n_relin} fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
        if liftoff_t is None and t > PHASE1_END and fz_red < 0.5:
            liftoff_t = data.time
        if fz_red < 0.5:
            if liftoff_streak_start is None:
                liftoff_streak_start = t
            elif sustained_liftoff_t is None and t - liftoff_streak_start > 1.0:
                sustained_liftoff_t = liftoff_streak_start
        else:
            liftoff_streak_start = None
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print(f"  >>> 쓰러짐! t={fell_t:.3f}")
            break
    return liftoff_t, fell_t, sustained_liftoff_t, s2, common.tilt_deg(data.qpos), n_relin


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu = model.nu
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    ctrl_limits = np.array([math.radians(30.0)] * nu)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== 주기적 재선형화(gain-scheduling) + CP 게이트 위젠 - relin_period 스윕 ===")
    print("(widen_rate=0.01, widen_cap=0.50, lookahead_T=0.1, s2_rate=2.0)")
    for relin_period in [1.0, 0.5, 0.2, 0.1]:
        liftoff, fell, sustained, s2f, tilt_f, n_relin = run(
            model, qpos_eq0, qvel_eq0, ctrl_limits, n_sub, Q, R,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=0.01, widen_cap=0.50,
            relin_period=relin_period, duration_s=60.0, verbose=False)
        tag = "  <<< 60초 끝까지 생존!" if fell is None else "  (쓰러짐)"
        print(f"  relin_period={relin_period:.2f}s (n_relin={n_relin}): liftoff={liftoff} "
              f"fell={fell} sustained_liftoff(1s+)={sustained} s2_final={s2f:.3f} "
              f"tilt_final={tilt_f:.2f}도{tag}")


if __name__ == "__main__":
    main()
