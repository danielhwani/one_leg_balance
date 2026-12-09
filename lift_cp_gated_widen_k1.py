"""lift_cp_gated_widen_k1.py
----------------------------
사용자 제안: K0(두 발 서있기 평형점 기준 LQR)를 "단일지지(한발 서기)
운영점" 기준으로 재선형화해보자. 오늘 부호 버그를 고친
find_one_leg_eq_fixed.py의 one-leg 평형점(qpos_eq1, theta1=+18도)을
새 선형화 기준점으로 쓴다 - 예전에 (버그 있던 포즈로) 시도했던 것과
같은 아이디어지만 이번엔 포즈가 올바르다.

qpos_eq1은 수동 평형점이 아니다(|qacc_free|≈13~23, 이미 확인됨) - 그래서
"ctrl=0이 그 포즈를 지지한다"고 가정할 수 없다. common.linearize()는
ctrl=0을 선형화 기준 제어로 고정하는데(두 발 서있기는 전부 0이라
우연히 맞았음), one-leg 포즈는 ctrl0_one_leg(=qpos_eq1의 관절각)을
명시적으로 넣어줘야 한다 - 그래서 linearize_at()를 새로 만든다.

이중계산 방지: swing다리(hip_R/knee_R/hip_abduct_R)와 어깨(shoulder_L)는
이미 기존 스크립트의 ff_* feedforward가 s1/s2 스케줄로 명시적으로
담당하므로, ctrl0_one_leg에서 그 네 액추에이터는 0으로 비워서
"피드백(K1@x) 교정"만 작동하게 하고 "기준 제어값(bias)"은 중복으로
더하지 않는다.

블렌딩: s2(기존 리프트 진행도, 0~1)로 (qpos_eq0,K0,ctrl0=0)과
(qpos_eq1,K1,ctrl0_one_leg)를 선형 블렌드한다 - 새 트리거 신호를 따로
만들지 않고 기존 스케줄 변수를 재사용해서, 지난번 가드레일 실패
원인(같은 cp_y 신호에 반응하는 두 번째 루프가 기존 CP 게이팅과
간섭)을 피한다.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz
from find_one_leg_eq_fixed import HIP_R_DEG, KNEE_R_DEG, ABDUCT_R_DEG
from find_one_leg_eq_current import solve_torso_for_lean_general
from find_one_leg_equilibrium_v2 import mat2quat

GRAVITY = 9.81
# 이 네 액추에이터는 ff_weight/ff_arm/ff_knee/ff_hip가 이미 명시적으로
# 담당하므로 ctrl0_one_leg에서는 제외(0)한다 - 포함시키면 같은 목표를
# 두 번 더하는 이중계산이 된다.
FF_HANDLED_JOINTS = ["hip_abduct_R", "hip_R", "knee_R", "shoulder_abduct_L"]


def linearize_at(model, qpos_eq, qvel_eq, ctrl0):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq
    data.qvel[:] = qvel_eq
    data.ctrl[:] = ctrl0
    mujoco.mj_forward(model, data)
    nv, nu = model.nv, model.nu
    A = np.zeros((2 * nv, 2 * nv))
    B = np.zeros((2 * nv, nu))
    mujoco.mjd_transitionFD(model, data, 1e-6, True, A, B, None, None)
    return A, B


def build_conservative_one_leg_qpos(model, qpos_eq0, theta1_deg=18.0, waist_roll_deg=-5.0, sh_abduct_deg=10.0):
    """GN(solve_equilibrium)으로 재최적화하면 theta1이 한계(25도)까지
    밀려서 풋프린트 가장자리에 붙는 공격적인 포즈가 나온다(이번 실행에서
    실제로 확인: p=[25,-17.1,0.2], hip_abduct_L 한계초과 플래그까지 뜸).
    그래서 GN을 돌리지 않고, 이전 세션에서 직접 고른 여유 있는 고정값
    (theta1=18도)을 solve_torso_for_lean_general로 한 번만 평가해서 쓴다."""
    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    target_foot_pos = data0.xpos[foot_L_id].copy()
    target_foot_mat = data0.xmat[foot_L_id].copy().reshape(3, 3)
    leg_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leg_L")
    pelvis_offset = model.body_pos[leg_L_id].copy()

    def jq(name):
        return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
    q_hip_L, q_knee_L = jq("hip_L"), jq("knee_L")
    q_ankle_roll_L, q_ankle_pitch_L = jq("ankle_roll_L"), jq("ankle_pitch_L")
    theta2, theta3 = qpos_eq0[q_hip_L], qpos_eq0[q_knee_L]
    theta4, theta5 = qpos_eq0[q_ankle_roll_L], qpos_eq0[q_ankle_pitch_L]

    theta1 = math.radians(theta1_deg)
    P0, R0 = solve_torso_for_lean_general(theta1, theta2, theta3, theta4, theta5,
                                           target_foot_pos, target_foot_mat, pelvis_offset)
    qpos = qpos_eq0.copy()
    qpos[0:3] = P0
    qpos[3:7] = mat2quat(R0)
    qpos[jq("hip_abduct_L")] = theta1
    qpos[jq("waist_roll")] = math.radians(waist_roll_deg)
    qpos[jq("shoulder_abduct_L")] = math.radians(sh_abduct_deg)
    qpos[jq("hip_R")] = math.radians(HIP_R_DEG)
    qpos[jq("knee_R")] = math.radians(KNEE_R_DEG)
    qpos[jq("hip_abduct_R")] = math.radians(ABDUCT_R_DEG)
    return qpos


def build_ctrl0_full(model, qpos_eq):
    """선형화 기준점용 - 액추에이터 목표가 실제 자세와 정확히 일치해야
    한다(안 그러면 그 자체로 큰 토크가 걸린 상태에서 선형화하게 되어
    A,B가 터진다 - 처음에 FF_HANDLED_JOINTS를 여기서도 빼서 A1 노름이
    26633까지 폭발했던 버그)."""
    nu = model.nu
    ctrl0 = np.zeros(nu)
    for i in range(nu):
        jid = model.actuator_trnid[i, 0]
        qadr = model.jnt_qposadr[jid]
        ctrl0[i] = qpos_eq[qadr]
    return ctrl0


def mask_ff_handled(model, ctrl0):
    """제어 루프의 bias 항에서만 쓰는 버전 - ff_* feedforward가 이미
    담당하는 액추에이터는 0으로 비워서 이중계산을 피한다."""
    ctrl0 = ctrl0.copy()
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        joint_name = name[len("act_"):]
        if joint_name in FF_HANDLED_JOINTS:
            ctrl0[i] = 0.0
    return ctrl0


def blend_qpos(qpos_a, qpos_b, w):
    q = (1 - w) * qpos_a + w * qpos_b
    quat = q[3:7]
    n = np.linalg.norm(quat)
    if n > 1e-8:
        q[3:7] = quat / n
    return q


def run(model, K0, K1, ctrl0_1, qpos_eq0, qvel_eq0, qpos_eq1, ctrl_limits, n_sub,
        a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, k1_blend_t=5.0, duration_s=45.0, verbose=False):
    nv = model.nv
    WEIGHT_SHIFT_DEG = 12.0
    SHOULDER_BASE_DEG = 45.0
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

    cp_y = 0.0
    cp_y_prev = 0.0
    s2 = 0.0
    liftoff_t = None
    fell_t = None
    full_lift_t = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        s1 = min(1.0, t / PHASE1_RAMP_T)
        ff_weight = math.radians(WEIGHT_SHIFT_DEG) * s1
        ff_arm = math.radians(SHOULDER_BASE_DEG) * s1

        if t >= PHASE1_END:
            widen_t = max(0.0, t - PHASE1_END - widen_start_t)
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

        # K1 블렌드 비율(w)은 s2(CP 게이팅 변수)와 분리한다 - 같은 신호를
        # 공유하면 블렌드가 CP_y를 살짝 흔들 때마다 게이팅이 s2를 다시
        # 깎아버리고, 그러면 w도 줄어 블렌드가 약해지는 자기간섭 루프가
        # 생겨서 리프트가 0.02~0.04 근처에서 영원히 맴돌았다(실측).
        # 대신 PHASE1_END 이후 고정된 시간(k1_blend_t)에 걸쳐서만 램프.
        w = min(1.0, max(0.0, (t - PHASE1_END) / k1_blend_t))
        qpos_ref = blend_qpos(qpos_eq0, qpos_eq1, w)
        K_blend = (1 - w) * K0 + w * K1
        ctrl0_blend = w * ctrl0_1

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dv = data.qvel - qvel_eq0
            x = np.concatenate([dq, dv])
            u = ctrl0_blend - K_blend @ x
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
                  f"comY={com_now[1]:+.4f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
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
    return liftoff_t, fell_t, full_lift_t, sustained_liftoff_t, s2, common.tilt_deg(data.qpos)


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

    print("한발 평형점(부호 수정, 여유있는 고정값) 계산 중...")
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1_full = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1_full)
    K1 = common.solve_dare(A1, B1, Q, R)
    ctrl0_1 = mask_ff_handled(model, ctrl0_1_full)

    ctrl_limits = np.array([math.radians(30.0)] * nu)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== K0(두발)->K1(한발, 재선형화) 시간기반 블렌드(k1_blend_t), widen_rate=0.02 고정 ===")
    for k1_blend_t in [1.0, 2.0, 3.0, 5.0, 8.0, 15.0]:
        liftoff, fell, full_lift, sustained, s2f, tilt_f = run(
            model, K0, K1, ctrl0_1, qpos_eq0, qvel_eq0, qpos_eq1, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50,
            k1_blend_t=k1_blend_t, duration_s=45.0, verbose=False)
        tag = ""
        if sustained is not None and fell is None:
            tag = "  <<< 완전/지속 이륙(1초+) 하고도 생존!"
        elif fell is not None:
            tag = "  (쓰러짐)"
        print(f"  k1_blend_t={k1_blend_t:.1f}s: liftoff={liftoff} fell={fell} "
              f"full_lift(s2=1.0)={full_lift} sustained_liftoff(1s+)={sustained} "
              f"s2_final={s2f:.3f} tilt_final={tilt_f:.2f}도{tag}")


if __name__ == "__main__":
    main()
