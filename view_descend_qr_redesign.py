"""view_descend_qr_redesign.py
-----------------------------
2026-12-17 (세션7) ~ 2026-12-18 (세션9): 한발 서기 -> 두발 서기
내려놓기, 이번 세션들에서 찾은 최선의 설정을 모두 적용한 데모.

적용한 수정:
  1. 골반 반폭과 발 좌우 반폭을 둘 다 0.35로(기존 골반 0.40 / 발
     0.16) - ZMP/지지다각형 마진 문제를 해결(디센드 중반
     s~0.2-0.25에서 CoM이 발 밖으로 나가는 문제). 세션9에서
     "발 전체폭=다리 벌림 폭"이 이 궤적에서 항상 마진 해소의
     임계조건이라는 걸 확인했고(0.40/0.40도 가능하지만 발이
     0.80m로 "스키"처럼 비현실적이라 더 보수적인 0.35/0.35를
     채택 - 좌우 push 내구성은 오히려 이 폭에서 최고치 1.2 m/s).
  2. hip_abduct_L/R, ankle_roll_L/R 네 자유도에 대해 Q(상태비용)를
     1000배 올리고 그 액추에이터들의 R(제어비용)을 100배 낮춤 -
     세션2에서 찾은 근접-특이 좌우 불안정 모드를 s=0~0.8 구간에서
     거의 완전히 잡음(static-hold 테스트 기준).
  3. K0/K1 두 점만 선형보간하는 대신, 11개 지점에서 각각 새로
     재선형화한 "조밀한 진짜 게인 스케줄"을 사용 - Q/R을 이렇게
     공격적으로 바꾸면 단순 2점 보간의 오차가 커져서 오히려
     불안정해지는 문제를 해결.

알려진 결과(이 설정 0.35/0.35, T_total=30초): 7.80초(원래 기준선,
수정 전) -> 16.78초(이 설정 전체 적용). 극단적인 0.40/0.40
설정(18.68초)보다는 조금 못하지만 발 크기가 훨씬 덜 과장된다.
여전히 매번 쓰러지며, 세션7에서 찾은 두 가지 미해결 문제(접지
직전 전후방향 접촉-떨림, 움직이는 궤적 고유의 조기접촉 효과 -
세션8에서 실제 접촉이 계획보다 훨씬 이른 s~0.6대에 발생함을
확인)가 남아있다.

실행: python view_descend_qr_redesign.py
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

T_TOTAL = 30.0  # 이 설정에서 가장 오래(~16.8초) 버티는 구간
N_ANCHORS = 11  # 조밀한 게인 스케줄 앵커 개수
BOOST_DOFS = ['hip_abduct_L', 'hip_abduct_R', 'ankle_roll_L', 'ankle_roll_R']
Q_BOOST = 1000.0
R_SCALE = 0.01
HALF_WIDTH = 0.35  # 골반 반폭 (기존 0.40에서 세션9에 보수적으로 좁힘)
FOOT_SIZE_Y = 0.35  # 발 좌우 반폭 (기존 0.16에서 넓힘; = HALF_WIDTH가 이 궤적의 마진 해소 임계조건)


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


class UnifiedNoAbdTrajectory:
    """비거울(단순) 디센드 궤적: theta1(외전각)만 s에 따라 0으로
    줄이고, 나머지 스윙다리/허리/어깨 자유도도 같이 s에 따라 선형
    보간한다."""

    def __init__(self, model, qpos_eq0, qpos_eq1):
        self.q_hip_L = jq(model, 'hip_L')
        self.q_knee_L = jq(model, 'knee_L')
        self.q_ankle_roll_L = jq(model, 'ankle_roll_L')
        self.q_ankle_pitch_L = jq(model, 'ankle_pitch_L')
        self.q_abduct_L = jq(model, 'hip_abduct_L')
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
        self.abduct_R_final = qpos_eq1[self.q_abduct_R]

        self.qpos_eq0 = qpos_eq0.copy()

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
        return qpos


def main():
    model = build_model_cfg()
    nu, nv = model.nu, model.nv
    n_sub = round(0.01 / model.opt.timestep)

    print("두 발/한 발 평형점, Q/R, 조밀 게인 스케줄 계산 중... (몇 초 걸릴 수 있음)")
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    Q, R = build_cost_boosted(model)

    traj = UnifiedNoAbdTrajectory(model, qpos_eq0, qpos_eq1)

    anchors_s = np.linspace(0.0, 1.0, N_ANCHORS)
    anchors_K = []
    for sa in anchors_s:
        qpos_a = traj.qpos_at(sa)
        ctrl0_a = build_ctrl0_full(model, qpos_a)
        Aa, Ba = linearize_at(model, qpos_a, np.zeros(nv), ctrl0_a)
        Ka = common.solve_dare(Aa, Ba, Q, R)
        anchors_K.append(Ka)
        print(f"  앵커 s={sa:.2f} 재선형화 완료")

    def K_at(s):
        idx = np.searchsorted(anchors_s, s)
        if idx <= 0:
            return anchors_K[0]
        if idx >= len(anchors_s):
            return anchors_K[-1]
        s0, s1 = anchors_s[idx - 1], anchors_s[idx]
        w = (s - s0) / (s1 - s0)
        return (1 - w) * anchors_K[idx - 1] + w * anchors_K[idx]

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
