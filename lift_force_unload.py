"""lift_force_unload.py
------------------------
2026-12-15에 합의한 다음 단계: Herzog et al.의 "명시적 언로딩 단계"
(스윙발 접촉력을 0으로 적극적으로 몰고, 그게 끝난 뒤에야 스윙발
모션 태스크를 추가)를 실제 접촉력(fz_red)으로 구현/테스트한다.

실험 1 (unload_only 실험, 이 파일에서 아래 main_phase1 계열로 수행
했던 사전 조사 - 결과는 README/메모리에 기록): 순수 lean(힙 외전)만
으로 fz_red를 0 가까이로 적분(integrator)해서 천천히 몰아가면,
아무리 느리게(quasi-static) 다가가도 **완전히 언로드된 순간
(무릎/엉덩이를 아직 하나도 안 구부린 채로) 자체가 이미 불안정**해서
1.4초 안에 쓰러진다 - "완전 언로드 후 리프트"라는 분리된 2단계
자체가 이 아키텍처(단일 액추에이터 lean + 고정 K0)로는 불가능.

실험 2 (이 파일의 핵심): 그래도 "시간"이 아니라 "측정된 접촉력"을
전환 트리거로 쓰는 것 자체는 테스트해볼 가치가 있다 - 기존
PHASE1_END=15.0(고정 시간)를 fz_red가 어떤 임계값 밑으로 떨어지는
순간으로 대체(완전히 0일 필요는 없음, 기존 자연 감쇠 궤적 위의
어떤 지점). force_trigger_thresh를 스윕해서 고정시간 트리거보다
나은지 확인한다.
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


def run(model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, force_trigger_thresh,
        duration_s=45.0, verbose=False):
    nv = model.nv
    WEIGHT_SHIFT_DEG = 12.0
    SHOULDER_BASE_DEG = 45.0
    PHASE1_RAMP_T = 2.0
    LIFT_KNEE_DEG = 30.0
    LIFT_HIP_DEG = 20.0

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    com_prev = data.subtree_com[1].copy()
    dt_outer = n_sub * model.opt.timestep

    cp_y = 0.0
    cp_y_prev = 0.0
    s2 = 0.0
    unloaded_t = None  # fz_red가 처음 force_trigger_thresh 밑으로 떨어진 시각
    liftoff_t = None
    fell_t = None
    full_lift_t = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
    fz_red = foot_fz(model, data, foot_red_id)
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)
        ff_weight = math.radians(WEIGHT_SHIFT_DEG) * s1
        ff_arm = math.radians(SHOULDER_BASE_DEG) * s1

        if unloaded_t is None and s1 >= 1.0 and fz_red <= force_trigger_thresh:
            unloaded_t = t
        phase2_active = unloaded_t is not None

        if phase2_active:
            widen_t = max(0.0, t - unloaded_t - widen_start_t)
            cp_y_max = min(widen_cap, cp_y_max0 + widen_rate * widen_t)
            cp_vel_y = (cp_y - cp_y_prev) / 0.01
            predicted_cp_y = cp_y + cp_vel_y * lookahead_T
            if cp_y_min <= predicted_cp_y <= cp_y_max:
                s2 = min(1.0, s2 + s2_rate * 0.01)
            else:
                s2 = max(0.0, s2 - s2_rate * 0.01)
            if s2 >= 1.0 and full_lift_t is None:
                full_lift_t = t
        ff_knee = math.radians(LIFT_KNEE_DEG) * s2
        ff_hip = math.radians(LIFT_HIP_DEG) * s2

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_eq0, data.qpos)
            dv = data.qvel - qvel_eq0
            x = np.concatenate([dq, dv])
            u = -K0 @ x
            u[a_abduct_R] += ff_weight
            u[a_sh_L] += ff_arm
            u[a_knee_R] += ff_knee
            u[a_hip_R] += ff_hip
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
                  f"fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f} unloaded_t={unloaded_t}")
        if liftoff_t is None and phase2_active and fz_red < 0.5:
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
    return (unloaded_t, liftoff_t, fell_t, full_lift_t, sustained_liftoff_t, s2,
            common.tilt_deg(data.qpos))


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu = model.nu
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    A0, B0 = common.linearize(model, qpos_eq0, qvel_eq0)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    K0 = common.solve_dare(A0, B0, Q, R)
    ctrl_limits = np.array([math.radians(30.0)] * nu)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== 시간(PHASE1_END=15.0) 대신 측정된 fz_red(접촉력)로 phase2 전환 트리거 ===")
    print("(baseline: fell=31.21 sustained=25.41 dur=5.80, 자연 fz_red 궤적: t=15->63N, t=20->60N)")
    for force_trigger_thresh in [90, 80, 70, 65, 60, 55, 50, 45, 40]:
        unloaded_t, liftoff, fell, full_lift, sustained, s2f, tilt_f = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50,
            force_trigger_thresh=force_trigger_thresh, duration_s=45.0, verbose=False)
        dur = None if (fell is None or sustained is None) else fell - sustained
        tag = ""
        if fell is None:
            tag = "  <<< 안 쓰러짐!"
        elif dur is not None and dur > 5.80:
            tag = "  <<< baseline(5.80s)보다 김!"
        print(f"  thresh={force_trigger_thresh:3d}N: unloaded_t={unloaded_t} liftoff={liftoff} "
              f"fell={fell} sustained={sustained} dur={dur} s2f={s2f:.2f} tilt_f={tilt_f:.1f}{tag}")


if __name__ == "__main__":
    main()
