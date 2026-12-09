"""wbc_lift_v4.py
------------------
v3는 교정 기준점(qpos_ref)이 고정(또는 실제자세를 뒤늦게 필터링)이라
"의도된 기울임"과 "교정"이 서로 싸웠다. 오늘 find_one_leg_eq_fixed.py에서
확인한 핵심 발견 두 가지를 반영해서 다시 만든다:

1. theta1(hip_abduct_L, 로봇 왼쪽 엉덩이 벌림각)을 "양수"로 직접 리드해야
   com_y가 지지발(로봇 왼발) 쪽으로 간다 (기존 ff_weight on
   act_hip_abduct_R 방식은 간접적이고 방향도 반대로 해석되고 있었다).
2. 팔(shoulder_abduct_L)도 능동 균형 자유도로 쓸 수 있다 - 자기충돌
   방지용 고정 오프셋 대신, 체중이동 스케줄에 맞춰 같이 움직인다.

그래서 qpos_ref를 "미리 계획된" 시간함수로 직접 생성한다
(solve_torso_for_lean_general로 theta1(t)에 대응하는 자유관절 목표를
역기구학으로 계산) - WBC 자코비안 교정은 이제 "의도된 기울임을 막는"
역할이 아니라 "계획궤적을 추종하면서 생기는 잔차를 잡는" 역할만 한다.
"""
import math

import numpy as np
import mujoco

import common
from find_one_leg_eq_fixed import build_model, HIP_R_DEG, KNEE_R_DEG, ABDUCT_R_DEG
from find_one_leg_equilibrium_v2 import mat2quat
from find_one_leg_eq_current import solve_torso_for_lean_general
from lift_cp_gated import foot_fz
from kp_kv_test import scale_kp_kv

GRAVITY = 9.81
# hip_abduct_L은 계획된 feedforward(theta1_ref)로 직접 리드하므로 WBC 교정의
# 자유도에서 뺀다 - 포함시키면 pinv가 "hip_abduct_L도 같이 움직여서 교정"하는
# 해를 내놓는데 실제로는 그 몫을 feedforward가 이미 담당하고 있어 이중계산
# 또는 (더 나쁘게) 나머지 4개 관절이 그 몫까지 억지로 떠안는 불일치가 생겼다.
#
# ankle_roll_L도 같은 이유로 뺐다: 접촉력을 직접 재보면 마찰한계(tan/normal)의
# 2~24%밖에 안 써서 "미끄러짐"이 아니라, ankle_roll_L 관절 자체가 하중을 받으며
# 수동적으로 돌아버리고(발목 힌지는 바닥보다 높이 있어 지레팔 효과로 접촉점이
# 끌려간다), WBC pinv가 거기에 또 보정을 얹어 이중화/불일치를 일으키고 있었다.
# solve_torso_for_lean_general은 theta4(ankle_roll_L)를 "고정된 입력"으로 받아
# 발이 정확히 target_foot_pos/mat에 고정된다고 가정하므로, theta4는 hip_abduct_L과
# 같이 순수 feedforward로 그 값을 끝까지 지켜야 그 가정이 깨지지 않는다.
STANCE_JOINTS = ["hip_L", "knee_L", "ankle_pitch_L"]
# ankle_roll_L은 이제 WBC 보정 없이 순수 feedforward(theta4 고정)로 버텨야 하므로
# 그만큼 액추에이터 권한(kp/kv)을 올려준다.
ANKLE_ROLL_L_KP_BOOST = 5.0

THETA1_FINAL_DEG = 18.0
WAIST_ROLL_FINAL_DEG = -5.0
SHOULDER_FINAL_DEG = 10.0
T_SHIFT = 15.0
T_LIFT = 5.0


def planned_qpos(t, qpos_eq0, theta2, theta3, theta4, theta5,
                  target_foot_pos, target_foot_mat, pelvis_offset,
                  q_abduct_L, q_waist_roll, q_sh_abduct_L, q_hip_R, q_knee_R, q_abduct_R):
    s_shift = min(1.0, t / T_SHIFT)
    theta1_deg = THETA1_FINAL_DEG * s_shift
    wroll_deg = WAIST_ROLL_FINAL_DEG * s_shift
    sh_deg = SHOULDER_FINAL_DEG * s_shift
    s_lift = min(1.0, max(0.0, (t - T_SHIFT) / T_LIFT))
    hip_r_deg = HIP_R_DEG * s_lift
    knee_r_deg = KNEE_R_DEG * s_lift

    theta1 = math.radians(theta1_deg)
    P0, R0 = solve_torso_for_lean_general(theta1, theta2, theta3, theta4, theta5,
                                           target_foot_pos, target_foot_mat, pelvis_offset)
    qpos = qpos_eq0.copy()
    qpos[0:3] = P0
    qpos[3:7] = mat2quat(R0)
    qpos[q_abduct_L] = theta1
    qpos[q_waist_roll] = math.radians(wroll_deg)
    qpos[q_sh_abduct_L] = math.radians(sh_deg)
    qpos[q_hip_R] = math.radians(hip_r_deg)
    qpos[q_knee_R] = math.radians(knee_r_deg)
    qpos[q_abduct_R] = math.radians(ABDUCT_R_DEG)
    return qpos, s_lift


def run(model, qpos_eq0, qvel_eq0, kp_correct, duration_s=45.0, verbose=False):
    nu, nv = model.nu, model.nv
    n_sub = round(0.01 / model.opt.timestep)

    a_abduct_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_L")
    a_ankle_roll_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_ankle_roll_L")
    a_waist_roll = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_waist_roll")
    a_sh_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_shoulder_abduct_L")
    a_hip_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_R")
    a_knee_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_knee_R")
    a_abduct_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hip_abduct_R")
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    act_dof = np.zeros(nu, dtype=int)
    act_kp = np.zeros(nu)
    act_base_target = np.zeros(nu)
    for i in range(nu):
        jid = model.actuator_trnid[i, 0]
        qadr = model.jnt_qposadr[jid]
        act_dof[i] = model.jnt_dofadr[jid]
        act_kp[i] = model.actuator_gainprm[i, 0]
        act_base_target[i] = qpos_eq0[qadr]

    stance_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in STANCE_JOINTS]
    stance_dof = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in STANCE_JOINTS]

    ctrl_limits = np.array([math.radians(30.0)] * nu)

    def jq(name):
        return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
    q_abduct_L, q_hip_L, q_knee_L = jq("hip_abduct_L"), jq("hip_L"), jq("knee_L")
    q_ankle_roll_L, q_ankle_pitch_L = jq("ankle_roll_L"), jq("ankle_pitch_L")
    q_waist_roll, q_sh_abduct_L = jq("waist_roll"), jq("shoulder_abduct_L")
    q_hip_R, q_knee_R, q_abduct_R = jq("hip_R"), jq("knee_R"), jq("hip_abduct_R")

    theta2, theta3 = qpos_eq0[q_hip_L], qpos_eq0[q_knee_L]
    theta4, theta5 = qpos_eq0[q_ankle_roll_L], qpos_eq0[q_ankle_pitch_L]

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    target_foot_pos = data0.xpos[foot_blue_id].copy()
    target_foot_mat = data0.xmat[foot_blue_id].copy().reshape(3, 3)
    leg_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leg_L")
    pelvis_offset = model.body_pos[leg_L_id].copy()

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)

    # 골반(free joint) "자세" 추종이 아니라 실제 "질량중심" 추종으로 교정
    # 목표를 바꾼다 - torso(몸통) 원점과 전신 무게중심(subtree_com)은 다른
    # 점이라서, 골반 pose 오차를 0으로 만들어도 com_y는 계획과 다르게 갈
    # 수 있었다 (실측: fz_L은 올바르게 올라가는데 com_y는 반대로 가는
    # 역설이 나왔다). 번역(위치) 성분만 com 오차로 바꾸고, 회전(자세)
    # 성분은 기존처럼 골반 pose 오차를 그대로 쓴다(틸트 안정성 유지용).
    torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    data_ref = mujoco.MjData(model)

    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    fell_t = None
    liftoff_t = None
    s_lift_final = 0.0

    for tick in range(int(duration_s / 0.01)):
        t = data.time
        qpos_ref, s_lift = planned_qpos(t, qpos_eq0, theta2, theta3, theta4, theta5,
                                         target_foot_pos, target_foot_mat, pelvis_offset,
                                         q_abduct_L, q_waist_roll, q_sh_abduct_L, q_hip_R, q_knee_R, q_abduct_R)
        s_lift_final = s_lift

        target = act_base_target.copy()
        target[a_abduct_L] = qpos_ref[q_abduct_L]
        target[a_ankle_roll_L] = qpos_ref[q_ankle_roll_L]
        target[a_waist_roll] = qpos_ref[q_waist_roll]
        target[a_sh_L] = qpos_ref[q_sh_abduct_L]
        target[a_hip_R] = qpos_ref[q_hip_R]
        target[a_knee_R] = qpos_ref[q_knee_R]
        target[a_abduct_R] = qpos_ref[q_abduct_R]

        data_ref.qpos[:] = qpos_ref
        mujoco.mj_kinematics(model, data_ref)
        mujoco.mj_comPos(model, data_ref)
        com_ref = data_ref.subtree_com[torso_body_id].copy()

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dq_free_des = -kp_correct * dq[0:6]
            com_err = com_ref - data.subtree_com[torso_body_id]
            # 자유관절(torso 원점)을 평행이동시키면 몸 전체가 그만큼 그대로
            # 평행이동하므로(다른 관절각은 안 바뀜), com도 정확히 같은 양만큼
            # 움직인다 - 그래서 Jacobian 없이 바로 com 오차를 넣어도 정확하다.
            dq_free_des[0:3] = kp_correct * com_err

            mujoco.mj_jac(model, data, jacp, jacr, data.xpos[foot_blue_id], foot_blue_id)
            Jc = np.vstack([jacp, jacr])
            Jc_free = Jc[:, 0:6]
            Jc_stance = Jc[:, stance_dof]
            delta_stance = -np.linalg.pinv(Jc_stance, rcond=1e-3) @ (Jc_free @ dq_free_des)

            u = target.copy()
            for k, aid in enumerate(stance_act):
                u[aid] += delta_stance[k]
            u = u + data.qfrc_bias[act_dof] / act_kp
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        tilt = common.tilt_deg(data.qpos)
        fz_red = foot_fz(model, data, foot_red_id)
        fz_blue = foot_fz(model, data, foot_blue_id)
        if liftoff_t is None and s_lift > 0.9 and fz_red < 0.5:
            liftoff_t = data.time
        if verbose and tick % 100 == 0:
            com_y = data.subtree_com[1][1]
            print(f"  t={t:5.2f} tilt={tilt:6.2f} s_lift={s_lift:.2f} com_y={com_y:+.3f} "
                  f"fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            break
    return fell_t, liftoff_t, s_lift_final, common.tilt_deg(data.qpos), fz_red, fz_blue


def main():
    model = build_model()
    scale_kp_kv(model, ["act_ankle_roll_L"], ANKLE_ROLL_L_KP_BOOST)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    print("=== 계획궤적(theta1 양수 리드) + WBC 잔차교정, kp_correct 스윕 ===")
    for kp_correct in [0.0, 0.3, 0.6, 1.0]:
        fell, liftoff, s_lift_f, tilt_f, fz_r, fz_b = run(model, qpos_eq0, qvel_eq0,
                                                           kp_correct=kp_correct,
                                                           duration_s=45.0, verbose=False)
        status = "생존" if fell is None else f"fell@{fell:.2f}s"
        print(f"  kp_correct={kp_correct:.2f}: {status} liftoff={liftoff} s_lift_final={s_lift_f:.3f} "
              f"tilt_final={tilt_f:.2f}도 fz_R={fz_r:.1f} fz_L={fz_b:.1f}")


if __name__ == "__main__":
    main()
