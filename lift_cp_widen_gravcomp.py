"""lift_cp_widen_gravcomp.py
-----------------------------
knee_L만 따로 kp/kv를 올려봐도 효과가 없었다(2026-12-04 확인) -
"액추에이터가 약해서"가 아니라, K0(두 발 평형점에서 고정한 선형
상태피드백)가 원천적으로 이 적분항 없는 구조라서, 하중이 늘어도
무릎이 "약간 굽은 상태"로 남아있어야만 그 굽음(오차) x kp만큼의
토크를 공급할 수 있다 - 이게 커지다 결국 좌굴한다(고전적인 P-only
정상상태 오차).

이번엔 선형화에 기대지 않고, MuJoCo 역동역학이 매 순간 "지금 이
자세에서 중력을 버티려면 얼마의 토크가 필요한지"를 직접 알려주는
data.qfrc_bias(중력+코리올리 편향력, mj_forward/mj_step이 자동으로
계산)를 피드포워드로 얹는다. position 액추에이터는 토크를 직접 못
걸고 "목표각"만 거니까, kp로 나눠서 ctrl 오프셋으로 변환한다:
F = kp*(ctrl-qpos) 이 -qfrc_bias와 같아지도록
    delta_ctrl = -qfrc_bias[dof] / kp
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
        gravcomp_actuators,  # [(actuator_id, dof_id, kp), ...]
        cp_y_min, cp_y_max0, s2_rate, lookahead_T,
        widen_start_t, widen_rate, widen_cap, duration_s=45.0, verbose=False):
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
            for aid, dof, kp in gravcomp_actuators:
                u[aid] += -data.qfrc_bias[dof] / kp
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
        if verbose and tick % 200 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} tilt={tilt:6.2f} CP_y={cp_y:+.3f} s2={s2:.3f} "
                  f"fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")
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
    ctrl_limits = np.array([math.radians(30.0)] * nu)

    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    def actuator_dof_kp(aname, jname):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        dof = model.jnt_dofadr[jid]
        kp = model.actuator_gainprm[aid, 0]
        return aid, dof, kp

    knee_L_triplet = actuator_dof_kp("act_knee_L", "knee_L")
    hip_L_triplet = actuator_dof_kp("act_hip_L", "hip_L")
    abduct_L_triplet = actuator_dof_kp("act_hip_abduct_L", "hip_abduct_L")

    configs = {
        "none(기준, 재확인)": [],
        "knee_L만": [knee_L_triplet],
        "knee_L+hip_L": [knee_L_triplet, hip_L_triplet],
        "knee_L+hip_L+abduct_L": [knee_L_triplet, hip_L_triplet, abduct_L_triplet],
    }

    print("=== 중력보상 피드포워드(qfrc_bias 기반) - 적용 관절 스윕 ===")
    print("(widen_rate=0.02 고정)")
    for label, gravcomp_list in configs.items():
        liftoff, fell, full_lift, sustained, s2f, tilt_f = run(
            model, K0, qpos_eq0, qvel_eq0, ctrl_limits, n_sub,
            a_abduct_R, a_sh_L, a_hip_R, a_knee_R, foot_red_id, foot_blue_id,
            gravcomp_list,
            cp_y_min=0.20, cp_y_max0=0.40, s2_rate=2.0, lookahead_T=0.1,
            widen_start_t=5.0, widen_rate=0.02, widen_cap=0.50,
            duration_s=45.0, verbose=False)
        tag = ""
        if sustained is not None and fell is None:
            tag = "  <<< 완전/지속 이륙 하고도 생존!"
        elif fell is not None:
            tag = "  (쓰러짐)"
        print(f"  {label}: liftoff={liftoff} fell={fell} full_lift={full_lift} "
              f"sustained={sustained} s2_final={s2f:.3f} tilt_final={tilt_f:.2f}도{tag}")


if __name__ == "__main__":
    main()
