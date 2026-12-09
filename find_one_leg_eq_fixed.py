"""find_one_leg_eq_fixed.py
---------------------------
find_one_leg_eq_gn.py가 생성한 best_one_leg_qpos_current_gn.npy는 완전히
잘못된 평형점이었다: theta1(hip_abduct_L, 로봇 왼쪽 엉덩이 벌림각)을 음수
구간(-30~-5deg, GN 시작점도 -9deg)에서만 찾았는데, 실제로는 theta1을
양수로 줘야 com_y가 지지발(로봇 왼발, foot_L, y=+0.40)쪽으로 움직인다.
음수 방향으로는 com_y가 반대쪽(로봇 오른발)으로 더 멀어지기만 해서,
GN은 "그나마 덜 나쁜" 엉뚱한 지점(로봇 오른발 위에 서 있고 왼발이
바닥을 뚫는 포즈)에 수렴했었다.

이 스크립트는 theta1을 양수 쪽에서 시작해서(p0 부호 수정) 다시 GN으로
풀고, 매 스텝 관절한계를 clip해서 한계를 넘지 않게 하며, 최종 결과의
지지발 접촉(뚫림 없음)과 스윙발 클리어런스를 직접 검증한다.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from find_one_leg_equilibrium_v2 import mat2quat, foot_fz
from find_one_leg_eq_current import solve_torso_for_lean_general

# 스윙다리(로봇 오른다리) 목표 자세 - lift_cp_gated_widen.py와 동일한
# "무릎만 굽히는" 조합을 기본으로 쓴다 (단순하고 클리어런스도 충분함을 확인).
HIP_R_DEG = 20.0
KNEE_R_DEG = 30.0
ABDUCT_R_DEG = 0.0

THETA1_LIMIT_DEG = 25.0
WAIST_ROLL_LIMIT_DEG = 25.0


def build_model():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    return model


def solve_equilibrium(model, out_path, p0=(18.0, -5.0, 0.0)):
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)

    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    shin_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shin_R")
    target_foot_pos = data0.xpos[foot_L_id].copy()
    target_foot_mat = data0.xmat[foot_L_id].copy().reshape(3, 3)
    base_foot_z = target_foot_pos[2]

    # 탐색 중에는 스윙다리(로봇 오른다리) 충돌을 끄고 순수 토크밸런스만 본다.
    # (최종 결과는 아래에서 충돌 ON 상태로 다시 검증한다)
    foot_R_geom = model.body_geomadr[foot_R_id]
    shin_R_geom = model.body_geomadr[shin_R_id]
    saved_contype = (model.geom_contype[foot_R_geom], model.geom_contype[shin_R_geom])
    saved_conaff = (model.geom_conaffinity[foot_R_geom], model.geom_conaffinity[shin_R_geom])
    model.geom_contype[foot_R_geom] = 0
    model.geom_conaffinity[foot_R_geom] = 0
    model.geom_contype[shin_R_geom] = 0
    model.geom_conaffinity[shin_R_geom] = 0

    leg_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leg_L")
    pelvis_offset = model.body_pos[leg_L_id].copy()

    def jq(name):
        return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]

    q_abduct_L = jq("hip_abduct_L")
    q_hip_L, q_knee_L = jq("hip_L"), jq("knee_L")
    q_ankle_roll_L, q_ankle_pitch_L = jq("ankle_roll_L"), jq("ankle_pitch_L")
    q_abduct_R, q_hip_R, q_knee_R = jq("hip_abduct_R"), jq("hip_R"), jq("knee_R")
    q_ankle_pitch_R, q_ankle_roll_R = jq("ankle_pitch_R"), jq("ankle_roll_R")
    q_waist_roll, q_waist_pitch = jq("waist_roll"), jq("waist_pitch")

    theta2 = qpos_eq0[q_hip_L]
    theta3 = qpos_eq0[q_knee_L]
    theta4 = qpos_eq0[q_ankle_roll_L]
    theta5 = qpos_eq0[q_ankle_pitch_L]
    waist_pitch_0 = qpos_eq0[q_waist_pitch]

    def clip_p(p):
        return np.array([
            np.clip(p[0], -THETA1_LIMIT_DEG, THETA1_LIMIT_DEG),
            np.clip(p[1], -WAIST_ROLL_LIMIT_DEG, WAIST_ROLL_LIMIT_DEG),
            np.clip(p[2], -25.0, 25.0),
        ])

    def build_qpos(p):
        theta1_deg, wroll_deg, wpitch_deg = p
        theta1 = math.radians(theta1_deg)
        P0, R0 = solve_torso_for_lean_general(theta1, theta2, theta3, theta4, theta5,
                                               target_foot_pos, target_foot_mat, pelvis_offset)
        quat0 = mat2quat(R0)
        qpos = qpos_eq0.copy()
        qpos[0:3] = P0
        qpos[3:7] = quat0
        qpos[q_abduct_L] = theta1
        qpos[q_waist_roll] = math.radians(wroll_deg)
        qpos[q_waist_pitch] = waist_pitch_0 + math.radians(wpitch_deg)
        qpos[q_knee_R] = math.radians(KNEE_R_DEG)
        qpos[q_hip_R] = math.radians(HIP_R_DEG)
        qpos[q_abduct_R] = math.radians(ABDUCT_R_DEG)
        qpos[q_ankle_pitch_R] = 0.0
        qpos[q_ankle_roll_R] = 0.0
        return qpos

    def qacc_free_of(p):
        qpos = build_qpos(p)
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        data.qvel[:] = 0.0
        for i in range(model.nu):
            jid = model.actuator_trnid[i, 0]
            qadr = model.jnt_qposadr[jid]
            data.ctrl[i] = qpos[qadr]
        mujoco.mj_forward(model, data)
        return data.qacc[0:6].copy(), qpos, data

    p = clip_p(np.array(p0))
    h = np.array([0.3, 0.3, 0.3])
    f0, _, _ = qacc_free_of(p)
    norm0 = np.linalg.norm(f0)
    print(f"  시작: p={p} |qacc_free|={norm0:.4f}")
    for it in range(30):
        J = np.zeros((6, 3))
        for j in range(3):
            pp = p.copy()
            pp[j] += h[j]
            fp, _, _ = qacc_free_of(pp)
            J[:, j] = (fp - f0) / h[j]
        dp, *_ = np.linalg.lstsq(J, -f0, rcond=None)
        scale = 1.0
        p_try = p
        for _ in range(6):
            p_try = clip_p(p + scale * dp)
            f_try, _, _ = qacc_free_of(p_try)
            if np.linalg.norm(f_try) < norm0:
                break
            scale *= 0.5
        p = p_try
        f0 = f_try
        norm0 = np.linalg.norm(f0)
        if norm0 < 0.05:
            break
    f_final, qpos_final, data_final = qacc_free_of(p)
    fz_L = foot_fz(model, data_final, foot_L_id)
    total_weight_N = sum(model.body_mass) * 9.81
    print(f"  최종: p={np.round(p,3)} |qacc_free|={np.linalg.norm(f_final):.5f} "
          f"fz_stance(왼발)={fz_L:.2f} (목표={total_weight_N:.2f})")

    # 탐색용 충돌 끄기 원복하고 실제 모델에서 검증
    model.geom_contype[foot_R_geom], model.geom_contype[shin_R_geom] = saved_contype
    model.geom_conaffinity[foot_R_geom], model.geom_conaffinity[shin_R_geom] = saved_conaff

    data_v = mujoco.MjData(model)
    data_v.qpos[:] = qpos_final
    mujoco.mj_forward(model, data_v)
    com_y = data_v.subtree_com[1][1]
    foot_R_z = data_v.xpos[foot_R_id][2]
    clearance = foot_R_z - base_foot_z
    deep_pen = [c for c in data_v.contact[:data_v.ncon] if c.dist < -0.01]
    print(f"  검증(충돌 ON): com_y={com_y:+.4f} (목표범위 [0.24,0.56]) "
          f"오른발 클리어런스={clearance:+.4f}m  깊은침투contact수={len(deep_pen)}")
    for name in ["hip_abduct_L", "hip_abduct_R", "waist_roll", "waist_pitch"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        rng = model.jnt_range[jid]
        val = qpos_final[model.jnt_qposadr[jid]]
        within = rng[0] <= val <= rng[1]
        print(f"    {name}: {math.degrees(val):+7.3f}deg range=[{math.degrees(rng[0]):.1f},{math.degrees(rng[1]):.1f}] "
              f"{'OK' if within else '!!한계초과!!'}")

    np.save(out_path, qpos_final)
    print(f"  저장: {out_path}")
    return qpos_final


def main():
    print("=== 현재(넓은) 설정, 부호 수정판 ===")
    solve_equilibrium(build_model(), "best_one_leg_qpos_fixed.npy")


if __name__ == "__main__":
    main()
