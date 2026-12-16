"""lift_descend_ik.py
----------------------
lift_descend_blend.py의 실패 원인(naive qpos 선형보간이 중간 지점에서
"양발 다 허공" 같은 물리적으로 말이 안 되는 자세를 요구 -> 자유낙하 ->
쾅 착지 -> 전도)을 IK 기반 경로로 고친다.

2단계 안무:
  Phase A (스윙다리 내리기, lean은 full로 고정): 골반은
  solve_torso_for_lean_general(theta1=theta1_final, ...)로 계속
  지지발(foot_L)을 정확히 고정한 채, 스윙다리(hip_abduct_R/hip_R/
  knee_R)만 "든 각도"->0으로 smoothstep 램프. 발이 땅에 거의 닿을
  때 속도가 0에 가까워지도록.
  Phase B (체중 되돌리기, 스윙다리는 0으로 고정): theta1을
  theta1_final->0으로 smoothstep 램프, 매 순간 solve_torso_for_lean_
  general로 골반을 다시 풀어서 지지발을 계속 고정 - 이게 naive
  블렌드와의 핵심 차이(매 순간 물리적으로 일관된 자세).

게인은 K1(스윙 full, lean full) -> K_mid(스윙 0, lean full, phase A끝
=phase B시작) -> K0(두발) 순으로 블렌드. qvel_ref는 0이 아니라
mj_differentiatePos로 기준 경로 자체의 속도를 유한차분해서 넣는다
(참조가 움직이는데 속도목표를 0으로 고정하면 자기 자신과 싸우게 됨).
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full, linearize_at
from find_one_leg_eq_current import solve_torso_for_lean_general
from find_one_leg_equilibrium_v2 import mat2quat
from find_one_leg_eq_fixed import HIP_R_DEG, KNEE_R_DEG, ABDUCT_R_DEG


def smoothstep(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class DescendTrajectory:
    def __init__(self, model, qpos_eq0, qpos_eq1):
        self.model = model

        def jq(name):
            return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        self.q_abduct_L = jq("hip_abduct_L")
        self.q_hip_L, self.q_knee_L = jq("hip_L"), jq("knee_L")
        self.q_ankle_roll_L, self.q_ankle_pitch_L = jq("ankle_roll_L"), jq("ankle_pitch_L")
        self.q_abduct_R, self.q_hip_R, self.q_knee_R = jq("hip_abduct_R"), jq("hip_R"), jq("knee_R")
        self.q_waist_roll, self.q_sh_abduct_L = jq("waist_roll"), jq("shoulder_abduct_L")

        data0 = mujoco.MjData(model)
        data0.qpos[:] = qpos_eq0
        mujoco.mj_forward(model, data0)
        foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
        self.target_foot_pos = data0.xpos[foot_L_id].copy()
        self.target_foot_mat = data0.xmat[foot_L_id].copy().reshape(3, 3)
        leg_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leg_L")
        self.pelvis_offset = model.body_pos[leg_L_id].copy()

        self.theta2 = qpos_eq0[self.q_hip_L]
        self.theta3 = qpos_eq0[self.q_knee_L]
        self.theta4 = qpos_eq0[self.q_ankle_roll_L]
        self.theta5 = qpos_eq0[self.q_ankle_pitch_L]

        self.theta1_final = qpos_eq1[self.q_abduct_L]
        self.waist_roll_final = qpos_eq1[self.q_waist_roll]
        self.sh_abduct_final = qpos_eq1[self.q_sh_abduct_L]
        self.swing_abduct_final = math.radians(ABDUCT_R_DEG)
        self.swing_hip_final = math.radians(HIP_R_DEG)
        self.swing_knee_final = math.radians(KNEE_R_DEG)
        self.qpos_eq0 = qpos_eq0.copy()

    def _base_pose(self, theta1):
        P0, R0 = solve_torso_for_lean_general(
            theta1, self.theta2, self.theta3, self.theta4, self.theta5,
            self.target_foot_pos, self.target_foot_mat, self.pelvis_offset)
        return P0, mat2quat(R0)

    def qpos_at(self, phase, s):
        """phase='A'(스윙 내리기, lean=full 고정) 또는 'B'(체중 되돌리기, 스윙=0 고정).
        s는 0~1 (해당 phase 내 smoothstep 진행률 그대로, 호출자가 smoothstep 적용)."""
        qpos = self.qpos_eq0.copy()
        if phase == "A":
            theta1 = self.theta1_final
            swing_s = 1.0 - s  # 1(든 상태)->0(내림)
        else:
            theta1 = self.theta1_final * (1.0 - s)
            swing_s = 0.0
        P0, quat0 = self._base_pose(theta1)
        qpos[0:3] = P0
        qpos[3:7] = quat0
        qpos[self.q_abduct_L] = theta1
        lean_frac = theta1 / self.theta1_final if self.theta1_final != 0 else 0.0
        qpos[self.q_waist_roll] = self.waist_roll_final * lean_frac
        qpos[self.q_sh_abduct_L] = self.sh_abduct_final * lean_frac
        qpos[self.q_abduct_R] = self.swing_abduct_final * swing_s
        qpos[self.q_hip_R] = self.swing_hip_final * swing_s
        qpos[self.q_knee_R] = self.swing_knee_final * swing_s
        return qpos

    def qpos_mid(self):
        return self.qpos_at("A", 1.0)


def build_ctrl0(model, qpos):
    nu = model.nu
    c = np.zeros(nu)
    for i in range(nu):
        jid = model.actuator_trnid[i, 0]
        qadr = model.jnt_qposadr[jid]
        c[i] = qpos[qadr]
    return c


def run(model, K1, K_mid, K0, qpos_eq0, qvel_eq0, qpos_eq1, traj, ctrl_limits, n_sub,
        foot_red_id, foot_blue_id, T_A, T_B, duration_s=20.0, verbose=False):
    nv = model.nv
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = np.zeros_like(qvel_eq0)
    mujoco.mj_forward(model, data)

    qpos_prev_ref = qpos_eq1.copy()
    fell_t = None
    landed_t = None
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        if t < T_A:
            s = smoothstep(t / T_A)
            qpos_ref = traj.qpos_at("A", s)
            K = (1 - s) * K1 + s * K_mid
        else:
            s = smoothstep(min(1.0, (t - T_A) / T_B))
            qpos_ref = traj.qpos_at("B", s)
            K = (1 - s) * K_mid + s * K0
        qvel_ref = np.zeros(nv)
        mujoco.mj_differentiatePos(model, qvel_ref, 0.01, qpos_prev_ref, qpos_ref)
        qpos_prev_ref = qpos_ref
        ctrl0 = build_ctrl0(model, qpos_ref)

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dv = data.qvel - qvel_ref
            x = np.concatenate([dq, dv])
            u = ctrl0 - K @ x
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        tilt = common.tilt_deg(data.qpos)
        fz_red = foot_fz(model, data, foot_red_id)
        if verbose and tick % 10 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} phase={'A' if t<T_A else 'B'} s={s:.2f} tilt={tilt:6.2f} "
                  f"fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
        if landed_t is None and fz_red > 50.0:
            landed_t = t
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print(f"  >>> 쓰러짐! t={fell_t:.3f}")
            break
    return fell_t, landed_t, common.tilt_deg(data.qpos)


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

    print("한발 평형점 계산 중...")
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1_full = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1_full)
    K1 = common.solve_dare(A1, B1, Q, R)

    traj = DescendTrajectory(model, qpos_eq0, qpos_eq1)
    qpos_mid = traj.qpos_mid()
    ctrl0_mid = build_ctrl0(model, qpos_mid)
    A_mid, B_mid = linearize_at(model, qpos_mid, np.zeros_like(qvel_eq0), ctrl0_mid)
    K_mid = common.solve_dare(A_mid, B_mid, Q, R)

    ctrl_limits = np.array([math.radians(30.0)] * nu)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== IK 기반 내려놓기 경로 (Phase A: 스윙다리 내리기, Phase B: 체중 되돌리기) ===")
    for T_A, T_B in [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (5.0, 5.0), (3.0, 8.0), (8.0, 3.0), (5.0, 10.0)]:
        fell, landed, tilt_f = run(
            model, K1, K_mid, K0, qpos_eq0, qvel_eq0, qpos_eq1, traj, ctrl_limits, n_sub,
            foot_red_id, foot_blue_id, T_A, T_B, duration_s=T_A + T_B + 10.0, verbose=False)
        tag = "  <<< 성공(안 쓰러지고 착지)!" if (fell is None and landed is not None) else ""
        print(f"  T_A={T_A:.1f} T_B={T_B:.1f}: fell={fell} landed={landed} tilt_f={tilt_f:.2f}{tag}")


if __name__ == "__main__":
    main()
