"""view_descend_contact_aware.py
--------------------------------
2026-12-21 (세션10): view_descend_qr_redesign.py(세션7~9: 0.35/0.35 +
Q/R 재설계 + 11-앵커 조밀 스케줄)에 이번 세션 두 가지를 추가로 얹은 데모.

적용한 추가 수정:
  1. 발목 레벨링(LeveledTrajectory._level_swing_foot) - 기존
     UnifiedNoAbdTrajectory는 ankle_pitch_R/ankle_roll_R을 건드리지
     않아서 스윙발이 기울어진 채로 내려오다 "코너 착지"를 했다(진짜
     접촉이 계획(s~0.98)보다 훨씬 이른 s~0.52~0.62에 발생 - 이게
     세션7~8의 "움직이는 궤적 고유의 조기접촉 효과" 미스터리의 정체였다,
     측정 버그였지 실제 동역학 효과가 아니었음). ankle_roll_R/
     ankle_pitch_R을 매 s마다 2x2 뉴턴 보정해서 스윙발을 평평하게
     유지하면 충격력이 981~1099N -> 728.7N으로 ~30% 줄고 착지가 계획한
     시점(s~0.87~0.98) 근처로 돌아온다.
  2. 접촉-인지 앵커(contact-aware anchors) - 레벨링 후에도 여전히
     s~0.87에서 실제로 접지가 시작되는데, 기존 11-앵커는 전부
     "접촉 없는 자유 스윙" 가정으로 재선형화되어 있어서 접촉이 실제로
     걸리는 순간 K가 틀린 모델을 근거로 계산된 상태가 된다(진짜
     불안정: 0.2도짜리 작은 오차가 매 틱 거의 두 배씩 자라나는 걸
     sub-step 단위로 직접 확인함). 그래서 1차로 11-앵커 스케줄을
     돌려 실제 fz_R>0.5인 접촉 틱들(qpos/qvel)을 캡처하고, 그 실제
     접촉 상태에서 재선형화한 K들을 스케줄에 추가로 끼워넣는다.

알려진 결과(T_total=30초): 7.80초(원래 기준선) -> 16.78초(Q/R
재설계+0.35/0.35) -> 23.88초(+발목 레벨링) -> 25.16초(+접촉-인지
앵커 6개, 실제 fz_R>0.5인 틱만 선별). 접촉 구간(s~0.87~0.89) 직후
tilt가 눌려있다가(1~2도) 접촉이 끝나는 구간(s~0.90~1.0, 여전히
접촉 미반영 앵커)에서 다시 미스매치가 생겨 결국 쓰러진다 - 다음
개선 방향은 s~0.87~1.0 전체를 접촉-인지 앵커로 촘촘히 덮는 것.

실행: python view_descend_contact_aware.py
창을 닫으면 종료. 쓰러지면 한 번만 메시지 찍고 멈춘다(창은 열어둠).
"""
import math
import time

import numpy as np
import mujoco
import mujoco.viewer

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full, linearize_at
from find_one_leg_eq_current import solve_torso_for_lean_general
from find_one_leg_equilibrium_v2 import mat2quat
from lift_descend_mirror import smoothstep, jq, build_ctrl0

T_TOTAL = 30.0
N_ANCHORS = 11
N_CONTACT_ANCHORS = 6
BOOST_DOFS = ['hip_abduct_L', 'hip_abduct_R', 'ankle_roll_L', 'ankle_roll_R']
Q_BOOST = 1000.0
R_SCALE = 0.01
HALF_WIDTH = 0.35
FOOT_SIZE_Y = 0.35


def build_model_cfg():
    model = common.load_model()
    widen_pelvis(model, HALF_WIDTH)
    set_feet(model, 0.28, FOOT_SIZE_Y, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    return model


def build_cost_boosted(model):
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    nv = model.nv
    for name in BOOST_DOFS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        dof = model.jnt_dofadr[jid]
        Q[dof, dof] *= Q_BOOST
        Q[nv + dof, nv + dof] *= Q_BOOST
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if name in [f'act_{d}' for d in BOOST_DOFS]:
            R[i, i] *= R_SCALE
    return Q, R


class LeveledTrajectory:
    """UnifiedNoAbdTrajectory + 스윙발(ankle_pitch_R, ankle_roll_R)을
    능동 보정해서 땅에 평행하게(코너 착지 대신 평평한 착지) 유지."""

    def __init__(self, model, qpos_eq0, qpos_eq1):
        self.model = model
        self.q_hip_L = jq(model, 'hip_L')
        self.q_knee_L = jq(model, 'knee_L')
        self.q_ankle_roll_L = jq(model, 'ankle_roll_L')
        self.q_ankle_pitch_L = jq(model, 'ankle_pitch_L')
        self.q_abduct_L = jq(model, 'hip_abduct_L')
        self.q_abduct_R = jq(model, 'hip_abduct_R')
        self.q_hip_R = jq(model, 'hip_R')
        self.q_knee_R = jq(model, 'knee_R')
        self.q_ankle_roll_R = jq(model, 'ankle_roll_R')
        self.q_ankle_pitch_R = jq(model, 'ankle_pitch_R')
        self.q_waist_roll = jq(model, 'waist_roll')
        self.q_sh_abduct_L = jq(model, 'shoulder_abduct_L')

        data0 = mujoco.MjData(model)
        data0.qpos[:] = qpos_eq0
        mujoco.mj_forward(model, data0)
        foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'foot_L')
        self.foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'foot_R')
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
        self.abduct_R_final = qpos_eq1[self.q_abduct_R]
        self.ankle_roll_R_0 = qpos_eq0[self.q_ankle_roll_R]
        self.ankle_pitch_R_0 = qpos_eq0[self.q_ankle_pitch_R]

        self.qpos_eq0 = qpos_eq0.copy()
        self._data_tmp = mujoco.MjData(model)
        self._last_ankle_guess = np.array([self.ankle_roll_R_0, self.ankle_pitch_R_0])

    def _foot_R_mat(self, qpos):
        self._data_tmp.qpos[:] = qpos
        mujoco.mj_forward(self.model, self._data_tmp)
        return self._data_tmp.xmat[self.foot_R_id].copy().reshape(3, 3)

    def _level_swing_foot(self, qpos):
        ar, ap = self._last_ankle_guess
        for _ in range(4):
            qpos[self.q_ankle_roll_R] = ar
            qpos[self.q_ankle_pitch_R] = ap
            mat0 = self._foot_R_mat(qpos)
            err0 = mat0[:, 2] - self.target_foot_mat[:, 2]
            if np.linalg.norm(err0) < 1e-5:
                break
            d = 0.01
            qpos[self.q_ankle_roll_R] = ar + d
            mat_ar = self._foot_R_mat(qpos)
            err_ar = mat_ar[:, 2] - self.target_foot_mat[:, 2]
            qpos[self.q_ankle_roll_R] = ar
            qpos[self.q_ankle_pitch_R] = ap + d
            mat_ap = self._foot_R_mat(qpos)
            err_ap = mat_ap[:, 2] - self.target_foot_mat[:, 2]
            qpos[self.q_ankle_pitch_R] = ap

            J = np.zeros((3, 2))
            J[:, 0] = (err_ar - err0) / d
            J[:, 1] = (err_ap - err0) / d
            delta, *_ = np.linalg.lstsq(J, -err0, rcond=None)
            ar += delta[0]
            ap += delta[1]
            ar = np.clip(ar, -0.34, 0.34)
            ap = np.clip(ap, -0.43, 0.43)
        self._last_ankle_guess = np.array([ar, ap])
        qpos[self.q_ankle_roll_R] = ar
        qpos[self.q_ankle_pitch_R] = ap
        return qpos

    def qpos_at(self, s):
        qpos = self.qpos_eq0.copy()
        theta1 = self.theta1_final * (1.0 - s)
        P0, R0 = solve_torso_for_lean_general(
            theta1, self.theta2, self.theta3, self.theta4, self.theta5,
            self.target_foot_pos, self.target_foot_mat, self.pelvis_offset)
        qpos[0:3] = P0
        qpos[3:7] = mat2quat(R0)
        qpos[self.q_abduct_L] = theta1
        qpos[self.q_waist_roll] = self.waist_roll_final * (1.0 - s)
        qpos[self.q_sh_abduct_L] = self.sh_abduct_final * (1.0 - s)
        qpos[self.q_abduct_R] = self.abduct_R_final
        qpos[self.q_hip_R] = self.swing_hip_final * (1.0 - s)
        qpos[self.q_knee_R] = self.swing_knee_final * (1.0 - s)
        qpos = self._level_swing_foot(qpos)
        return qpos


def make_K_at(anchors_s, anchors_K):
    anchors_s_arr = np.array(anchors_s)

    def K_at(s):
        idx = np.searchsorted(anchors_s_arr, s)
        if idx <= 0:
            return anchors_K[0]
        if idx >= len(anchors_s_arr):
            return anchors_K[-1]
        s0, s1 = anchors_s_arr[idx - 1], anchors_s_arr[idx]
        w = (s - s0) / (s1 - s0)
        return (1 - w) * anchors_K[idx - 1] + w * anchors_K[idx]
    return K_at


def run_headless(model, traj, qpos_eq1, qvel_eq0, K_at, n_sub, nv, nu, capture=False):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = np.zeros_like(qvel_eq0)
    mujoco.mj_forward(model, data)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    ctrl_limits = np.array([math.radians(30.0)] * nu)
    qpos_prev_ref = qpos_eq1.copy()
    contact_samples = []
    fell_t = None
    while data.time < T_TOTAL + 10.0:
        t = data.time
        s = smoothstep(min(1.0, t / T_TOTAL))
        qpos_ref = traj.qpos_at(s)
        K = K_at(s)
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
        if capture and fz_red > 0.5:
            contact_samples.append((data.qpos.copy(), data.qvel.copy(), s, data.time, fz_red))
        if tilt > 55:
            fell_t = data.time
            break
    return fell_t, contact_samples


def main():
    model = build_model_cfg()
    nu, nv = model.nu, model.nv
    n_sub = round(0.01 / model.opt.timestep)

    print("두 발/한 발 평형점, Q/R, 조밀 게인 스케줄 계산 중... (몇 초 걸릴 수 있음)")
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    Q, R = build_cost_boosted(model)

    traj = LeveledTrajectory(model, qpos_eq0, qpos_eq1)

    anchors_s = list(np.linspace(0.0, 1.0, N_ANCHORS))
    anchors_K = []
    for sa in anchors_s:
        qpos_a = traj.qpos_at(sa)
        ctrl0_a = build_ctrl0_full(model, qpos_a)
        Aa, Ba = linearize_at(model, qpos_a, np.zeros(nv), ctrl0_a)
        Ka = common.solve_dare(Aa, Ba, Q, R)
        anchors_K.append(Ka)
    print("  기본 11-앵커 스케줄 완료.")

    K_at_base = make_K_at(anchors_s, anchors_K)

    print("접촉 상태 캡처용 헤드리스 사전 시뮬레이션 중...")
    _, contact_samples = run_headless(model, traj, qpos_eq1, qvel_eq0, K_at_base, n_sub, nv, nu, capture=True)
    print(f"  접촉틱 {len(contact_samples)}개 캡처됨.")

    anchors_s2 = list(anchors_s)
    anchors_K2 = list(anchors_K)
    if len(contact_samples) > 0:
        n_pick = min(N_CONTACT_ANCHORS, len(contact_samples))
        pick_idx = sorted(set(np.linspace(0, len(contact_samples) - 1, n_pick).astype(int)))
        for i in pick_idx:
            qp, qv, s_s, t_s, fz_s = contact_samples[i]
            ctrl0_c = build_ctrl0_full(model, qp)
            A_c, B_c = linearize_at(model, qp, qv, ctrl0_c)
            K_c = common.solve_dare(A_c, B_c, Q, R)
            idx = np.searchsorted(np.array(anchors_s2), s_s)
            anchors_s2.insert(idx, s_s)
            anchors_K2.insert(idx, K_c)
            print(f"  접촉-인지 앵커 추가: s={s_s:.4f} t={t_s:.3f} fz_R={fz_s:.1f}")

    K_at = make_K_at(anchors_s2, anchors_K2)

    ctrl_limits = np.array([math.radians(30.0)] * nu)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    print(f"계산 완료. T_total={T_TOTAL}초에 걸쳐 한발->두발 내려놓기 시작. 뷰어 시작.")

    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq1
    data.qvel[:] = np.zeros_like(qvel_eq0)
    mujoco.mj_forward(model, data)

    qpos_prev_ref = qpos_eq1.copy()
    last_print = -1.0
    fallen = False
    landed_printed = False

    print("창을 닫으면 종료.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.0, 0.0, 1.2]
        while viewer.is_running():
            t = data.time
            s = smoothstep(min(1.0, t / T_TOTAL))
            qpos_ref = traj.qpos_at(s)
            K = K_at(s)
            qvel_ref = np.zeros(nv)
            mujoco.mj_differentiatePos(model, qvel_ref, 0.01, qpos_prev_ref, qpos_ref)
            qpos_prev_ref = qpos_ref
            ctrl0 = build_ctrl0(model, qpos_ref)

            if not fallen:
                for _ in range(n_sub):
                    dq = np.zeros(nv)
                    mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
                    dv = data.qvel - qvel_ref
                    x = np.concatenate([dq, dv])
                    u = ctrl0 - K @ x
                    u = np.clip(u, -ctrl_limits, ctrl_limits)
                    data.ctrl[:] = u
                    mujoco.mj_step(model, data)

            viewer.sync()
            time.sleep(max(0.0, 0.01 - 0.0005))

            tilt = common.tilt_deg(data.qpos)
            fz_red = foot_fz(model, data, foot_red_id)
            fz_blue = foot_fz(model, data, foot_blue_id)

            if not landed_printed and fz_red > 50.0:
                print(f"  >>> 스윙발 착지(fz_R>50N) t={data.time:.3f} fz_R={fz_red:.1f}")
                landed_printed = True

            if data.time - last_print >= 0.2:
                last_print = data.time
                print(f"  t={data.time:6.2f}s s={s:.3f} tilt={tilt:5.2f} fz_빨강={fz_red:7.1f} fz_파랑={fz_blue:7.1f}")

            if tilt > 55 and not fallen:
                print(f"  >>> 쓰러짐! t={data.time:.3f} (더 이상 제어 안 함, 창은 열어둠)")
                fallen = True


if __name__ == "__main__":
    main()
