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


def smoothstep(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def jq(model, name):
    return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]


class MirrorDescendTrajectory:
    """theta1(lean)이 줄어드는 만큼 스윙다리 외전각(abduct_R)을 거울처럼
    그대로 따라가게 해서(abduct_R(t)=theta1(t)), 발이 일찍부터 땅에
    닿으려 하지 않고 theta1->0이 될 때만 자연스럽게 착지하도록 한다.
    hip_R/knee_R는 들어올린 값에서 0으로 줄어들며 발을 더 들어올리는
    역할만 하므로(절대 땅에 닿는 데 방해 안 됨) 안전하다."""

    def __init__(self, model, qpos_eq0, qpos_eq1):
        self.q_abduct_L = jq(model, 'hip_abduct_L')
        self.q_hip_L = jq(model, 'hip_L')
        self.q_knee_L = jq(model, 'knee_L')
        self.q_ankle_roll_L = jq(model, 'ankle_roll_L')
        self.q_ankle_pitch_L = jq(model, 'ankle_pitch_L')
        self.q_abduct_R = jq(model, 'hip_abduct_R')
        self.q_hip_R = jq(model, 'hip_R')
        self.q_knee_R = jq(model, 'knee_R')
        self.q_waist_roll = jq(model, 'waist_roll')
        self.q_sh_abduct_L = jq(model, 'shoulder_abduct_L')

        data0 = mujoco.MjData(model)
        data0.qpos[:] = qpos_eq0
        mujoco.mj_forward(model, data0)
        foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'foot_L')
        self.target_foot_pos = data0.xpos[foot_L_id].copy()
        self.target_foot_mat = data0.xmat[foot_L_id].copy().reshape(3, 3)
        leg_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'leg_L')
        self.pelvis_offset = model.body_pos[leg_L_id].copy()

        self.theta2 = qpos_eq0[self.q_hip_L]
        self.theta3 = qpos_eq0[self.q_knee_L]
        self.theta4 = qpos_eq0[self.q_ankle_roll_L]
        self.theta5 = qpos_eq0[self.q_ankle_pitch_L]

        self.theta1_final = qpos_eq1[self.q_abduct_L]
        self.waist_roll_final = qpos_eq1[self.q_waist_roll]
        self.sh_abduct_final = qpos_eq1[self.q_sh_abduct_L]
        self.swing_hip_final = qpos_eq1[self.q_hip_R]
        self.swing_knee_final = qpos_eq1[self.q_knee_R]
        self.swing_abduct_final = qpos_eq1[self.q_abduct_R]

        self.qpos_eq0 = qpos_eq0.copy()

    def _base_pose(self, theta1):
        P0, R0 = solve_torso_for_lean_general(
            theta1, self.theta2, self.theta3, self.theta4, self.theta5,
            self.target_foot_pos, self.target_foot_mat, self.pelvis_offset)
        return P0, mat2quat(R0)

    def qpos_at(self, s):
        """s=0: qpos_eq1(완전 기울임+들어올림), s=1: qpos_eq0(두발, 수평)."""
        qpos = self.qpos_eq0.copy()
        theta1 = self.theta1_final * (1.0 - s)
        P0, quat0 = self._base_pose(theta1)
        qpos[0:3] = P0
        qpos[3:7] = quat0
        qpos[self.q_abduct_L] = theta1
        qpos[self.q_waist_roll] = self.waist_roll_final * (1.0 - s)
        qpos[self.q_sh_abduct_L] = self.sh_abduct_final * (1.0 - s)
        # 핵심: 스윙다리 외전각을 theta1에 그대로 거울처럼 맞춘다
        qpos[self.q_abduct_R] = theta1
        qpos[self.q_hip_R] = self.swing_hip_final * (1.0 - s)
        qpos[self.q_knee_R] = self.swing_knee_final * (1.0 - s)
        return qpos

    def qpos_mid(self, s):
        return self.qpos_at(s)


def build_ctrl0(model, qpos):
    ctrl0 = np.zeros(model.nu)
    for i in range(model.nu):
        jid = model.actuator_trnid[i, 0]
        qadr = model.jnt_qposadr[jid]
        ctrl0[i] = qpos[qadr]
    return ctrl0


def build_model():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    return model


def run(model, K1, K0, qpos_eq0, qvel_eq0, qpos_eq1, traj, ctrl_limits, n_sub,
        foot_red_id, foot_blue_id, T_total, duration_s=15.0, verbose=False):
    nv = model.nv
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = np.zeros_like(qvel_eq0)
    mujoco.mj_forward(model, data)

    qpos_prev_ref = qpos_eq1.copy()
    fell_t = None
    landed_t = None
    n_ticks = int((T_total + duration_s) / 0.01)
    for tick in range(n_ticks):
        t = data.time
        s = smoothstep(min(1.0, t / T_total))
        qpos_ref = traj.qpos_at(s)
        K = (1 - s) * K1 + s * K0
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
        fz_blue = foot_fz(model, data, foot_blue_id)
        if verbose and tick % 10 == 0:
            print(f't={data.time:5.2f} s={s:.3f} tilt={tilt:6.2f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}')
        if landed_t is None and fz_red > 50.0:
            landed_t = t
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print('FELL at', fell_t)
            break
    return fell_t, landed_t, common.tilt_deg(data.qpos)


def main():
    model = build_model()
    nu, nv = model.nu, model.nv
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    A0, B0 = common.linearize(model, qpos_eq0, qvel_eq0)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    K0 = common.solve_dare(A0, B0, Q, R)

    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1_full = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1_full)
    K1 = common.solve_dare(A1, B1, Q, R)

    traj = MirrorDescendTrajectory(model, qpos_eq0, qpos_eq1)
    ctrl_limits = np.array([math.radians(30.0)] * nu)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'foot_R')
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'foot_L')

    for T in [1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0]:
        fell, landed, tf = run(model, K1, K0, qpos_eq0, qvel_eq0, qpos_eq1, traj,
                                ctrl_limits, round(0.01 / model.opt.timestep),
                                foot_red_id, foot_blue_id, T)
        tag = '  <<< 성공!' if fell is None else ''
        print(f'T_total={T:5.1f}s: fell={fell} landed={landed} tilt_f={tf:.2f}{tag}')


if __name__ == '__main__':
    main()
