"""ilqr_step_return.py
-----------------------
선형 피드백(고정 K0, 손으로 디자인한 웨이포인트 + TV-LQR)로는 "들고
다시 내려놓기"가 이륙후 ~1~1.4초 천장에서 반복적으로 막혔다(여러
독립적인 시도가 전부 같은 결과). 오늘부터 비선형 궤적최적화(iLQR)로
전환한다 - crocoddyl/pydrake/casadi/mujoco_mpc 등 성숙한 라이브러리는
이 환경에 설치돼있지 않고 인터넷 접근도 없어서 설치 불가 (확인함) -
그래서 오늘까지 계속 쓴 `mjd_transitionFD`(선형화)를 그대로 재사용해서
iLQR을 직접 구현한다.

핵심 차이(지금까지의 TV-LQR과):
  - 지금까지: 사람이 고른 웨이포인트(리언+스윙 각도)를 보간한 "궤적"
    위에서 K(t)만 풀었다 - 궤적 자체는 최적화 대상이 아니었다.
  - iLQR: 궤적(u_t)과 피드백(K_t)을 "실제 MuJoCo 동역학(접촉 포함)"에
    대해 반복적으로 동시에 최적화한다. 접촉 모드를 미리 고정하지
    않고, MuJoCo가 실제 기하구조로 접촉을 그대로 판정하게 두고
    비용함수로만 "들어라/내려라/똑바로 서라"를 유도한다.

워밍스타트: 완전히 처음부터 최적화하지 않고, tvlqr_step_return.py의
"들기(T=8,LF=0.7) -> 즉시 내리기(T_descend=0.5, hold 게인 없음)"
궤적(우리가 이미 알고 있는, 결국 쓰러지는 궤적)을 초기 궤적으로 삼아
iLQR이 그걸 "안 쓰러지게" 고치도록 한다.
"""
import math
import concurrent.futures

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from find_one_leg_equilibrium_v2 import mat2quat
from find_one_leg_eq_current import solve_torso_for_lean_general
from tvlqr_lift_v1 import smoothstep, foot_fz

DT_OUTER = 0.01
DU_CAP = math.radians(5.0)  # 한 스텝 피드백 보정의 최대 크기(trust region 안전장치)

_EXECUTOR = None


def _get_executor():
    # linearize_outer_step/cost_derivs_state는 매 호출마다 자기만의
    # MjData를 새로 만들어 쓰므로(model은 읽기 전용 공유) 서로 다른 k에
    # 대한 호출은 완전히 독립적이다. mujoco의 C 함수(mjd_transitionFD,
    # mj_step 등)가 GIL을 놓아줘서(2026-12-23 직접 벤치마크로 확인:
    # 40개 스레드풀 submit이 순차 대비 ~8.8배 빠르고 결과는 bit-identical)
    # 스레드풀만으로 코어 수만큼 선형으로 빨라진다 - 프로세스 분리/IPC
    # 오버헤드 없이 공짜로 병렬화 가능.
    global _EXECUTOR
    if _EXECUTOR is None:
        import os
        _EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=min(20, os.cpu_count() or 4))
    return _EXECUTOR


def build_model(kp_scale=1.0, contact_soften=1.0):
    """kp_scale<1: 다리 액추에이터를 원래(150)보다 더 부드럽게 - 역방향
    패스가 실패하는 근본 원인(뻣뻣한 액추에이터 때문에 A 행렬이 매우
    비정규/non-normal해짐)을 완화하려는 시도. contact_soften>1: 발-바닥
    접촉도 더 부드럽게(접촉 전환 자체의 비선형성 완화) - solref의 시간
    상수를 늘린다. 둘 다 "최적화용 완화 모델"에서만 쓰고, 최종 검증은
    항상 원래(뻣뻣한) 모델로 한다."""
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, kp_scale)
    if contact_soften != 1.0:
        model.geom_solref[:, 0] *= contact_soften  # 시간상수(time constant) 확대 = 더 부드러운 접촉
    model.opt.timestep = 0.0005
    return model


def make_warm_start(model, qpos_eq0, qvel_eq0, N, T_transition=8.0, LEAN_FRAC=0.70, T_descend=0.5,
                     eq_path="best_one_leg_qpos_current_gn.npy",
                     swing_abduct_scale=1.0, swing_hip_scale=1.0, swing_knee_scale=1.0,
                     swing_arm_deg=0.0, arm_spread_deg=0.0):
    """tvlqr_step_return.py의 lift(no-hold)->즉시 descend 로직을 그대로
    재생해서, N스텝짜리 u 시퀀스(워밍스타트)와 그 결과 qpos/qvel 궤적을
    만든다.

    swing_*_scale: 공유 평형점 파일(best_one_leg_qpos_current_gn.npy,
    abduct=-25/hip=10/knee=35도)을 직접 고치지 않고, 이 웜스타트에서만
    스윙다리 관절별 목표를 독립적으로 조절한다(2026-12-01, 사용자가
    뷰어로 보고 "무릎을 거의 안 굽히고 고관절만 벌린다"고 지적 -
    고관절 비중을 줄이고 무릎 비중을 늘리는 용도. 테스트 결과는
    역효과였음, mpc_knee_bias_test.py 참고).

    swing_arm_deg: 스탠스 쪽 팔(shoulder_abduct_L)을 스윙과 같은 타이밍
    (swing_s)으로 흔든다 - 예전(마스터 브랜치, 2026-11-23) 캡처포인트
    분석에서 "스탠스 쪽 팔을 흔들면 CP_y가 넓어진다"고 확인한 것과
    같은 메커니즘을 MPC에서 다시 시도.

    arm_spread_deg: 양팔을 대칭으로(타이트로프 워커처럼) 벌린다 - swing_arm_deg와
    달리 스윙 타이밍이 아니라 체중이동 타이밍(lean_s)에 맞춰 벌리고 다시
    서면서 접는다. CoM 이동이 아니라 롤 축 관성모멘트를 늘려 외란에 대한
    각가속도를 줄이는 걸 기대하는 실험(2026-12-01, 사용자 제안)."""
    nv, nu = model.nv, model.nu
    n_sub = round(DT_OUTER / model.opt.timestep)
    qpos_eq1 = np.load(eq_path)
    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    target_foot_pos = data0.xpos[foot_L_id].copy()
    target_foot_mat = data0.xmat[foot_L_id].copy().reshape(3, 3)
    leg_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leg_L")
    pelvis_offset = model.body_pos[leg_L_id].copy()

    def jq(name):
        return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]

    q_abduct_L = jq("hip_abduct_L")
    q_hip_L, q_knee_L = jq("hip_L"), jq("knee_L")
    q_ankle_roll_L, q_ankle_pitch_L = jq("ankle_roll_L"), jq("ankle_pitch_L")
    q_abduct_R, q_hip_R, q_knee_R = jq("hip_abduct_R"), jq("hip_R"), jq("knee_R")
    q_waist_roll, q_waist_pitch = jq("waist_roll"), jq("waist_pitch")
    q_shoulder_abduct_L = jq("shoulder_abduct_L")
    q_shoulder_abduct_R = jq("shoulder_abduct_R")
    shoulder_abduct_L_0 = qpos_eq0[q_shoulder_abduct_L]
    shoulder_abduct_R_0 = qpos_eq0[q_shoulder_abduct_R]
    theta2 = qpos_eq0[q_hip_L]
    theta3 = qpos_eq0[q_knee_L]
    theta4 = qpos_eq0[q_ankle_roll_L]
    theta5 = qpos_eq0[q_ankle_pitch_L]
    theta1_final = qpos_eq1[q_abduct_L]
    waist_roll_0, waist_roll_final = qpos_eq0[q_waist_roll], qpos_eq1[q_waist_roll]
    waist_pitch_0, waist_pitch_final = qpos_eq0[q_waist_pitch], qpos_eq1[q_waist_pitch]
    abduct_R_final = qpos_eq1[q_abduct_R] * swing_abduct_scale
    hip_R_final = qpos_eq1[q_hip_R] * swing_hip_scale
    knee_R_final = qpos_eq1[q_knee_R] * swing_knee_scale

    def build_qpos(lean_s, swing_s):
        theta1 = theta1_final * lean_s
        P0, R0 = solve_torso_for_lean_general(theta1, theta2, theta3, theta4, theta5,
                                               target_foot_pos, target_foot_mat, pelvis_offset)
        quat0 = mat2quat(R0)
        qpos = qpos_eq0.copy()
        qpos[0:3] = P0
        qpos[3:7] = quat0
        qpos[q_abduct_L] = theta1
        qpos[q_waist_roll] = waist_roll_0 + (waist_roll_final - waist_roll_0) * lean_s
        qpos[q_waist_pitch] = waist_pitch_0 + (waist_pitch_final - waist_pitch_0) * lean_s
        qpos[q_abduct_R] = abduct_R_final * swing_s
        qpos[q_hip_R] = hip_R_final * swing_s
        qpos[q_knee_R] = knee_R_final * swing_s
        qpos[q_shoulder_abduct_L] = (shoulder_abduct_L_0 + math.radians(swing_arm_deg) * swing_s
                                     + math.radians(arm_spread_deg) * lean_s)
        qpos[q_shoulder_abduct_R] = shoulder_abduct_R_0 - math.radians(arm_spread_deg) * lean_s
        return qpos

    def ctrl_of(qpos):
        c = np.zeros(nu)
        for i in range(nu):
            jid = model.actuator_trnid[i, 0]
            qadr = model.jnt_qposadr[jid]
            c[i] = qpos[qadr]
        return c

    us = np.zeros((N, nu))
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)
    phase = "lift"
    descend_start_t = None
    for k in range(N):
        t = k * DT_OUTER
        fz_R = foot_fz(model, data, foot_R_id)
        if phase == "lift":
            s = min(1.0, t / T_transition)
            if fz_R < 0.5 and t > 0.3 * T_transition:
                phase = "descend"
                descend_start_t = t
            qpos_ref = build_qpos(smoothstep(min(1.0, s / LEAN_FRAC)), smoothstep(s))
        elif phase == "descend":
            s0 = min(1.0, (descend_start_t) / T_transition)
            s = max(0.0, s0 * (1.0 - (t - descend_start_t) / T_descend))
            if s <= 0.0:
                phase = "restand"
            qpos_ref = build_qpos(smoothstep(min(1.0, s / LEAN_FRAC)), smoothstep(s))
        else:
            qpos_ref = qpos_eq0
        u = ctrl_of(qpos_ref)
        us[k] = u
        for _ in range(n_sub):
            data.ctrl[:] = u
            mujoco.mj_step(model, data)
    return us


def rollout(model, qpos0, qvel0, us):
    """us: (N, nu) -> qpos_traj (N+1, nq), qvel_traj (N+1, nv)."""
    nv = model.nv
    nq = model.nq
    N = us.shape[0]
    n_sub = round(DT_OUTER / model.opt.timestep)
    qpos_traj = np.zeros((N + 1, nq))
    qvel_traj = np.zeros((N + 1, nv))
    data = mujoco.MjData(model)
    data.qpos[:] = qpos0
    data.qvel[:] = qvel0
    mujoco.mj_forward(model, data)
    qpos_traj[0] = data.qpos
    qvel_traj[0] = data.qvel
    for k in range(N):
        data.ctrl[:] = us[k]
        for _ in range(n_sub):
            mujoco.mj_step(model, data)
        qpos_traj[k + 1] = data.qpos
        qvel_traj[k + 1] = data.qvel
    return qpos_traj, qvel_traj


def linearize_outer_step(model, qpos_k, qvel_k, u_k):
    """외부틱(0.01s=0.0005s x 20) 전체의 A,B가 필요하다. 처음엔
    model.opt.timestep을 0.01s로 바꿔서 한 번에 선형화했는데, 뻣뻣한
    액추에이터(kp=150) 때문에 단일 0.01s 스텝 선형화 자체가 심하게
    비정규(non-normal)해서 - 고유값은 ~1.0인데도 과도응답이 10스텝
    만에 수백만 배로 폭증(실제로 확인) - 역방향 패스에 쓸 수가 없었다.
    제대로 하려면 0.0005s짜리 20개를 "체인"해야 한다:
      A_outer = A_19 @ A_18 @ ... @ A_0
      B_outer = A_19@...@A_1@B_0 + ... + A_19@B_18 + B_19
    (제어 u_k가 20개 서브스텝 내내 동일하게 유지된다는 전제, 실제로도
    그렇게 적용한다 - rollout()과 정확히 같은 조건).

    centered FD(mjd_transitionFD 4번째 인자) vs one-sided: 2026-12-23
    early-stop 도입 이전에는 "one-sided가 호출당 ~2배 빠르지만 수렴에
    ~2배 iteration이 더 필요해서 순이득 없음"이었다(14b82e4). early-stop이
    생긴 지금 재검증(2026-12-24, full 4s 기준)하니 avg_iter_used가 거의
    그대로(1.60->1.57/6, 조기종료가 어차피 비슷한 지점에서 끊어버림)인
    반면 호출당 시간만 줄어 11.8s->9.5s(1.24배), 품질도 동일(STABLE,
    end_tilt 0.0031->0.0026) - one-sided로 전환."""
    nv, nu = model.nv, model.nu
    n_sub = round(DT_OUTER / model.opt.timestep)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_k
    data.qvel[:] = qvel_k
    data.ctrl[:] = u_k
    mujoco.mj_forward(model, data)

    A_outer = np.eye(2 * nv)
    B_outer = np.zeros((2 * nv, nu))
    for _ in range(n_sub):
        A_i = np.zeros((2 * nv, 2 * nv))
        B_i = np.zeros((2 * nv, nu))
        mujoco.mjd_transitionFD(model, data, 1e-6, False, A_i, B_i, None, None)
        B_outer = A_i @ B_outer + B_i
        A_outer = A_i @ A_outer
        mujoco.mj_step(model, data)
    return A_outer, B_outer


def cost_derivs_state(model, qpos_k, qvel_k, qpos_target, w_tilt, w_foot, w_vel,
                       foot_R_id, foot_target_h, eps=1e-4, qpos_track=None, w_track=0.0,
                       w_foot_fwd=0.0, foot_fwd_target=None,
                       w_hip_fwd=0.0, hip_fwd_target=None, hip_R_qidx=None,
                       w_lock=0.0, lock_specs=None,
                       w_com=0.0, foot_L_id=None, com_half_x=None, com_half_y=None):
    """상태(qpos,qvel)에 대한 비용의 국소(탄젠트) 1차/2차 도함수를
    mjd_transitionFD와 같은 방식(탄젠트 섭동 + 유한차분)으로 직접 구한다.
    비용 = 0.5*w_tilt*(기울기 관련 항) + 0.5*w_foot*(발높이 오차)^2
         + 0.5*w_foot_fwd*(발 전방이동 오차)^2
         + 0.5*w_vel*||qvel||^2 + 0.5*w_track*(원래 웜스타트 자세로부터의 편차)^2
    속도항은 이미 선형(탄젠트) 공간이라 해석적으로, 자세/발높이/추종/전방이동 항은
    비선형이라 유한차분으로 계산한다.

    qpos_track(w_track>0일 때): 원래 웜스타트 궤적의 이 시점 자세 - "리프트
    윈도우가 아직 시작 안 됐다고 체중이동 자체를 없었던 일로 되돌리는"
    퇴행(2026-11-30에 실제로 확인: theta1이 -1.06도에서 -0.0007도로
    되돌아가버림)을 막는 지속적인 당김(pull)이다.

    w_foot_fwd/foot_fwd_target(2026-12-02): 세로(z) 발높이 비용과 똑같은
    구조(목표에 도달하면 포화)의 가로(x) 전방이동 비용 - "다리를 앞으로
    내밀면 비용이 줄어든다"는 유인이 전혀 없으면 MPC가 그냥 안 움직이고
    만다는 걸 확인(w_track=5.0만으로는 유인이 너무 약함)했기 때문에 추가.

    월드 좌표 x로 걸었던 1차 버전은 "다리를 진짜로 뻗는" 대신 "골반
    전체를 뒤로 빼서" 상대적으로 발을 앞에 있는 것처럼 만드는 허점이
    있었다(실제로 확인: pelvis_x가 -11cm 밀림, hip_R은 겨우 2도).
    그래서 foot_fwd_target/foot_x 둘 다 **골반(qpos[0]) 기준 상대
    x좌표**로 바꿨다 - 골반이 뒤로 빠지는 걸로는 더 이상 비용이 줄지
    않는다.

    w_hip_fwd/hip_fwd_target/hip_R_qidx(2026-12-02): 골반 기준 상대
    버전도 여전히 "틈"이 있었다(hip_abduct_R/L+ankle_roll_R+waist_pitch
    조합으로 똑같은 x오차를 더 싸게 줄여버림, hip_R은 겨우 2도만
    움직임) - 그래서 Cartesian 목표 자체를 버리고, `hip_R` 관절각도
    자체에 직접 거는 비용으로 바꾼다. 다른 관절로는 절대 이 비용을
    줄일 수 없다(관절각도는 다른 관절과 섞이지 않는 독립 좌표).

    w_lock/lock_specs(2026-12-02): hip_R 직접비용은 hip_R 자체는
    정말로 목표(14.3도)까지 움직였지만, "순효과"(발이 골반보다 앞에
    있기)는 ankle_pitch_R(-12.7도)이 허벅지가 나간 만큼 발목에서
    되돌리고 waist_pitch(-6.4도, 상체가 뒤로 꺾임)가 무게중심을
    상쇄하는 새로운 보상 경로로 빠져나갔다(실제 확인). hip_R 비용
    자체는 막을 수 없으니, 대신 보상에 쓰인 그 관절들을 작은 범위
    밖으로 못 나가게 박스 제약처럼 걸어 보상 경로 자체를 봉쇄한다:
    0.5*w_lock*max(0, |관절값| - limit)^2 - limit 안에서는 비용 0,
    벗어나면 급격히 커짐.

    w_com/foot_L_id/com_half_x/com_half_y(2026-12-04): 지금까지(push-step
    실험, lift_cp_gated* 실험) 비용함수에 CoM/ZMP/캡처포인트 항이 전혀
    없다는 게 근본 원인으로 진단됐다 - 발 높이/틸트/추종 비용만 있어서,
    실제 이륙 시점에 CoM이 지지발 풋프린트 바깥(22cm/10cm)으로 이미
    나가 있어도 비용함수는 전혀 알아채지 못했다. foot_term과 똑같은
    구조(목표/허용범위 안에서는 0, 벗어나면 제곱으로 커짐)로 CoM의
    x/y를 지지발(foot_L) 기준 허용범위 안에 묶는다. 속도(캡처포인트의
    모멘텀 항)는 안 넣는다 - iLQR은 전체 궤적을 한꺼번에 최적화하는
    구조라(이 리프트 윈도우 전체에 대해 매번 백워드패스를 다시 풀어
    "미래의 위반"을 지금 교정한다), 위치 비용만으로도 반응형 피드백
    (lift_cp_gated.py)과 달리 사전에(anticipatory) 피할 가능성이 있다
    - 이게 맞는지는 실측으로 확인할 것."""
    nv = model.nv
    # 2026-12-23: cost_of_qpos는 data.xpos/subtree_com(순수 기구학)만
    # 읽는다 - 속도/가속도/접촉/구동 전부 필요 없는데 매번 mj_forward
    # (충돌감지+구속조건+구동까지 포함한 전체 동역학)를 돌리고 있었다.
    # mj_kinematics+mj_comPos(순수 위치 기구학)만으로 충분하고, MjData도
    # 호출마다 새로 할당하지 않고 이 함수 안에서 하나만 재사용한다
    # (qpos 말고는 아무것도 안 건드리니 재사용해도 결과는 동일).
    _data = mujoco.MjData(model)

    def cost_of_qpos(qpos):
        data = _data
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        qx, qy = qpos[4], qpos[5]
        tilt_term = 0.5 * w_tilt * (qx * qx + qy * qy)
        foot_h = data.xpos[foot_R_id][2]
        foot_term = 0.5 * w_foot * (max(0.0, foot_target_h - foot_h)) ** 2
        fwd_term = 0.0
        if w_foot_fwd > 0.0 and foot_fwd_target is not None:
            foot_x_rel = data.xpos[foot_R_id][0] - qpos[0]  # 골반(qpos[0]) 기준 상대
            fwd_term = 0.5 * w_foot_fwd * (max(0.0, foot_fwd_target - foot_x_rel)) ** 2
        hip_term = 0.0
        if w_hip_fwd > 0.0 and hip_fwd_target is not None:
            hip_val = qpos[hip_R_qidx]
            hip_term = 0.5 * w_hip_fwd * (max(0.0, hip_fwd_target - hip_val)) ** 2
        track_term = 0.0
        if w_track > 0.0:
            dqt = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dqt, 1.0, qpos_track, qpos)
            track_term = 0.5 * w_track * float(dqt @ dqt)
        lock_term = 0.0
        if w_lock > 0.0 and lock_specs:
            for qidx, limit in lock_specs:
                over = max(0.0, abs(qpos[qidx]) - limit)
                lock_term += 0.5 * w_lock * over * over
        com_term = 0.0
        if w_com > 0.0 and foot_L_id is not None:
            com_xy = data.subtree_com[0][:2]
            foot_L_xy = data.xpos[foot_L_id][:2]
            rel = com_xy - foot_L_xy
            over_x = max(0.0, abs(rel[0]) - com_half_x)
            over_y = max(0.0, abs(rel[1]) - com_half_y)
            com_term = 0.5 * w_com * (over_x * over_x + over_y * over_y)
        return tilt_term + foot_term + fwd_term + hip_term + track_term + lock_term + com_term

    # qpos 부분(처음 nv 자유도에 해당하는 탄젠트)만 유한차분, qvel은 해석적
    c0 = cost_of_qpos(qpos_k)
    g_q = np.zeros(nv)
    H_q = np.zeros((nv, nv))
    dq = np.zeros(nv)
    qpos_p = qpos_k.copy()
    qpos_m = qpos_k.copy()
    vals_p = np.zeros(nv)
    vals_m = np.zeros(nv)
    for i in range(nv):
        dq[:] = 0.0
        dq[i] = eps
        mujoco.mj_integratePos(model, qpos_p, dq, 1.0)
        dq[i] = -eps
        mujoco.mj_integratePos(model, qpos_m, dq, 1.0)
        vals_p[i] = cost_of_qpos(qpos_p)
        vals_m[i] = cost_of_qpos(qpos_m)
        g_q[i] = (vals_p[i] - vals_m[i]) / (2 * eps)
        qpos_p[:] = qpos_k
        qpos_m[:] = qpos_k
    # 헤시안은 대각만(교차항 무시 - 실용적 단순화, 비용이 대부분 분리됨).
    # 2026-12-23: 위 그래디언트 루프에서 이미 계산해둔 vals_p/vals_m가
    # 바로 이 섭동점들의 비용값과 같다 - cost_of_qpos를 또 불러
    # 똑같은 값을 다시 구하던 중복(함수 전체 시간의 ~70%를 차지하던
    # 병목)을 없애고 재사용한다.
    for i in range(nv):
        H_q[i, i] = max(0.0, (vals_p[i] - 2 * c0 + vals_m[i]) / (eps * eps))

    l_x = np.zeros(2 * nv)
    l_xx = np.zeros((2 * nv, 2 * nv))
    l_x[:nv] = g_q
    l_xx[:nv, :nv] = H_q
    l_x[nv:] = w_vel * qvel_k
    l_xx[nv:, nv:] = w_vel * np.eye(nv)
    c_total = c0 + 0.5 * w_vel * (qvel_k @ qvel_k)
    return c_total, l_x, l_xx


def terminal_cost_derivs(model, qpos_N, qvel_N, qpos_eq0, w_term_pos, w_term_orient,
                          w_term_vel, eps=1e-4):
    """터미널 비용: qpos_eq0(원래 서있기 자세)로부터의 탄젠트 편차 전체를
    물어본다 - 방향(기울기)뿐 아니라 모든 관절각도 되돌아와야 "다시
    섰다"고 할 수 있다. cost_derivs_state와 같은 방식(탄젠트 섭동 +
    유한차분)으로 nv개 전부에 대해 계산한다."""
    nv = model.nv
    w = np.ones(nv) * w_term_pos
    w[3:6] = w_term_orient  # 자유관절 회전 성분(탄젠트 idx 3,4,5)은 더 무겁게

    def cost_of_qpos(qpos):
        dq = np.zeros(nv)
        mujoco.mj_differentiatePos(model, dq, 1.0, qpos_eq0, qpos)
        return 0.5 * np.sum(w * dq * dq)

    c0 = cost_of_qpos(qpos_N)
    g_q = np.zeros(nv)
    H_q = np.zeros(nv)
    dq = np.zeros(nv)
    qpos_p = qpos_N.copy()
    qpos_m = qpos_N.copy()
    for i in range(nv):
        dq[:] = 0.0
        dq[i] = eps
        mujoco.mj_integratePos(model, qpos_p, dq, 1.0)
        dq[i] = -eps
        mujoco.mj_integratePos(model, qpos_m, dq, 1.0)
        cp = cost_of_qpos(qpos_p)
        cm = cost_of_qpos(qpos_m)
        g_q[i] = (cp - cm) / (2 * eps)
        H_q[i] = max(0.0, (cp - 2 * c0 + cm) / (eps * eps))
        qpos_p[:] = qpos_N
        qpos_m[:] = qpos_N

    Vx = np.zeros(2 * nv)
    Vxx = np.zeros((2 * nv, 2 * nv))
    Vx[:nv] = g_q
    Vxx[:nv, :nv] = np.diag(H_q)
    Vx[nv:] = w_term_vel * qvel_N
    Vxx[nv:, nv:] = w_term_vel * np.eye(nv)
    c_total = c0 + 0.5 * w_term_vel * (qvel_N @ qvel_N)
    return c_total, Vx, Vxx


def foot_target_at(k, lift_window, base_h, target_h, ramp_frac=0.6):
    """리프트 윈도우 내내 똑같은 목표높이를 걸면(계단함수), "최대한 빨리
    도달해서 벌점을 줄이자"는 유인이 생겨 급하게 들게 된다(실제로
    2026-12-01에 w_foot을 올렸을 때 확인). 사람처럼 서서히 들게 하려면
    목표 자체를 윈도우 안에서 ramp_frac 지점까지 서서히 올리고(smoothstep),
    그 뒤로는 유지한다 - 급하게 들 유인 자체를 없앤다."""
    w0, w1 = lift_window
    if k < w0:
        return base_h
    span = max(1, w1 - w0)
    s = (k - w0) / span
    ramp_s = min(1.0, s / max(1e-6, ramp_frac))
    return base_h + (target_h - base_h) * smoothstep(ramp_s)


def run_ilqr(N=250, n_iter=15, w_tilt=400.0, w_foot=3000.0, w_vel=2.0, w_ctrl=0.05,
             w_term_pos=50.0, w_term_orient=20000.0, w_term_vel=200.0, foot_target_h=None,
             lift_window=None, eq_path="best_one_leg_qpos_current_gn.npy", verbose=True,
             us_init=None, model=None, qpos_eq0=None, qvel_eq0=None, w_track=5.0,
             qpos_track_traj_override=None, terminal_target_override=None, foot_ramp_frac=0.6,
             w_foot_fwd=0.0, foot_fwd_target=None, w_hip_fwd=0.0, hip_fwd_target=None,
             w_lock=0.0, lock_joint_names=None, lock_limit_deg=3.0,
             w_com=0.0, com_margin_frac=0.8, early_stop_rel_tol=0.0):
    if model is None:
        model = build_model()
    nv, nu = model.nv, model.nu
    if qpos_eq0 is None:
        qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
    foot_L_geom = model.body_geomadr[foot_L_id]
    com_half_x = model.geom_size[foot_L_geom][0] * com_margin_frac
    com_half_y = model.geom_size[foot_L_geom][1] * com_margin_frac
    hip_R_qidx = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_R")]
    lock_specs = None
    if lock_joint_names:
        lock_limit = math.radians(lock_limit_deg)
        lock_specs = [(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)], lock_limit)
                      for jn in lock_joint_names]
    ctrl_limits = np.array([math.radians(30.0)] * nu)
    for jname in ["hip_R", "hip_L", "knee_R", "knee_L"]:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        jrange = model.jnt_range[jid]
        ctrl_limits[aid] = max(abs(jrange[0]), abs(jrange[1]))

    if us_init is not None:
        us = us_init
    else:
        us = make_warm_start(model, qpos_eq0, qvel_eq0, N, eq_path=eq_path)
    qpos_traj, qvel_traj = rollout(model, qpos_eq0, qvel_eq0, us)

    # 리언(체중이동) 궤적 추종 기준점 - us_init으로 이미 최적화된 이전 구간이
    # 이어붙여지든 말든, "원래 웜스타트가 이 시점에 의도했던 자세"는 항상
    # 이걸로 고정해서 쓴다. 리프트 윈도우 전에도 지속적으로 걸어서, 체중이동
    # 자체를 "없었던 일"로 되돌리는 퇴행(2026-11-30에 실제로 겪음)을 막는다.
    # qpos_track_traj_override: MPC처럼 전역 타임라인의 일부 구간만 풀 때,
    # qpos_eq0에서부터 다시 계산하면 안 되고(시작 상태가 진짜 현재 상태라서
    # 다름) 바깥에서 "전역 기준 궤적의 해당 구간 슬라이스"를 그대로 받는다.
    if qpos_track_traj_override is not None:
        qpos_track_traj = qpos_track_traj_override
    else:
        us_track_ref = make_warm_start(model, qpos_eq0, qvel_eq0, N, eq_path=eq_path)
        qpos_track_traj, _ = rollout(model, qpos_eq0, qvel_eq0, us_track_ref)

    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    base_foot_h = data0.xpos[foot_R_id][2]
    base_foot_x = data0.xpos[foot_R_id][0] - qpos_eq0[0]  # 골반 기준 상대
    if foot_target_h is None:
        foot_target_h = base_foot_h + 0.10  # 10cm 들기 목표
    if lift_window is None:
        lift_window = (int(0.25 * N), int(0.55 * N))

    R_diag = np.ones(nu) * w_ctrl
    # terminal_target_override: MPC 짧은 창에서는 "창 끝 = 전체 과업 완료"가
    # 아니므로, 항상 qpos_eq0(서있기)로 당기면 안 된다 - 창 끝에서는 "전역
    # 기준 궤적이 그 시점에 있으려던 자세"로 당기는 게 맞다.
    term_target = qpos_eq0 if terminal_target_override is None else terminal_target_override

    def total_cost(qpos_traj, qvel_traj, us):
        c = 0.0
        for k in range(N):
            in_lift = lift_window[0] <= k < lift_window[1]
            target_k = foot_target_at(k, lift_window, base_foot_h, foot_target_h, foot_ramp_frac)
            target_fwd_k = (foot_target_at(k, lift_window, base_foot_x, foot_fwd_target, foot_ramp_frac)
                            if foot_fwd_target is not None else None)
            c_s, _, _ = cost_derivs_state(model, qpos_traj[k], qvel_traj[k], None,
                                           w_tilt, w_foot if in_lift else 0.0, w_vel, foot_R_id, target_k,
                                           qpos_track=qpos_track_traj[k], w_track=w_track,
                                           w_foot_fwd=w_foot_fwd if in_lift else 0.0,
                                           foot_fwd_target=target_fwd_k,
                                           w_hip_fwd=w_hip_fwd if in_lift else 0.0,
                                           hip_fwd_target=hip_fwd_target, hip_R_qidx=hip_R_qidx,
                                           w_lock=w_lock if in_lift else 0.0, lock_specs=lock_specs,
                                           w_com=w_com if in_lift else 0.0, foot_L_id=foot_L_id,
                                           com_half_x=com_half_x, com_half_y=com_half_y)
            c += c_s * DT_OUTER
            c += 0.5 * (us[k] @ (R_diag * us[k])) * DT_OUTER
        c_term, _, _ = terminal_cost_derivs(model, qpos_traj[N], qvel_traj[N], term_target,
                                             w_term_pos, w_term_orient, w_term_vel)
        c += c_term
        return c

    cost_hist = [total_cost(qpos_traj, qvel_traj, us)]
    if verbose:
        print(f"iter -1 (워밍스타트): cost={cost_hist[-1]:.4f}")

    n_sub = round(DT_OUTER / model.opt.timestep)
    mu = 1.0          # Levenberg-Marquardt식 적응형 정칙화(Tassa et al. 2012)
    MU_UP, MU_DOWN = 10.0, 10.0
    MU_MIN, MU_MAX = 1e-6, 1e8

    def _linearize_and_cost(k):
        # k별로 완전히 독립(각자 자기만의 MjData를 새로 만들어 씀)이라
        # 스레드풀로 병렬화 가능 - mujoco_* C 함수가 GIL을 놓아줘서
        # (2026-12-23 벤치마크로 확인: 40개 작업 기준 순차 대비 ~8.8배,
        # 결과는 bit-identical) 선형화(전체 재계획 시간의 ~90%)가 코어
        # 수만큼 거의 선형으로 빨라진다.
        A, B = linearize_outer_step(model, qpos_traj[k], qvel_traj[k], us[k])
        in_lift = lift_window[0] <= k < lift_window[1]
        target_k = foot_target_at(k, lift_window, base_foot_h, foot_target_h, foot_ramp_frac)
        target_fwd_k = (foot_target_at(k, lift_window, base_foot_x, foot_fwd_target, foot_ramp_frac)
                        if foot_fwd_target is not None else None)
        _, l_x, l_xx = cost_derivs_state(model, qpos_traj[k], qvel_traj[k], None,
                                          w_tilt, w_foot if in_lift else 0.0, w_vel,
                                          foot_R_id, target_k,
                                          qpos_track=qpos_track_traj[k], w_track=w_track,
                                          w_foot_fwd=w_foot_fwd if in_lift else 0.0,
                                          foot_fwd_target=target_fwd_k,
                                          w_hip_fwd=w_hip_fwd if in_lift else 0.0,
                                          hip_fwd_target=hip_fwd_target, hip_R_qidx=hip_R_qidx,
                                          w_lock=w_lock if in_lift else 0.0, lock_specs=lock_specs,
                                          w_com=w_com if in_lift else 0.0, foot_L_id=foot_L_id,
                                          com_half_x=com_half_x, com_half_y=com_half_y)
        return A, B, l_x, l_xx

    executor = _get_executor()
    for it in range(n_iter):
        # --- 매 바깥 반복에서 한 번만 선형화(궤적이 바뀌지 않는 동안은 재사용) ---
        results = list(executor.map(_linearize_and_cost, range(N)))
        A_list = [r[0] for r in results]
        B_list = [r[1] for r in results]
        lx_list = [r[2] for r in results]
        lxx_list = [r[3] for r in results]
        _, Vx_term, Vxx_term = terminal_cost_derivs(model, qpos_traj[N], qvel_traj[N], term_target,
                                                      w_term_pos, w_term_orient, w_term_vel)

        best_cost = cost_hist[-1]
        accepted = False
        backward_ok = False
        for bt_attempt in range(25):  # mu를 키워가며 backward pass가 유효해질 때까지
            Vx = Vx_term.copy()
            Vxx = Vxx_term.copy()
            K_list = [None] * N
            kff_list = [None] * N
            backward_ok = True
            for k in range(N - 1, -1, -1):
                A, B = A_list[k], B_list[k]
                # Qxx도 정칙화된 Vxx를 쓴다(표준 Tassa식은 Quu/Qux만 정칙화하지만,
                # 다리 액추에이터가 뻣뻣해서(A 노름이 매우 큼) Qxx가 순수 Vxx를
                # 쓰면 한 스텝 만에 음의 고유값으로 발산하는 걸 직접 확인함 -
                # 실용적으로 Qxx도 같이 정칙화해야 역방향 패스가 끝까지 간다.
                Vxx_reg = Vxx + mu * np.eye(2 * nv)
                Qx = lx_list[k] * DT_OUTER + A.T @ Vx
                Qu = R_diag * us[k] * DT_OUTER + B.T @ Vx
                Qxx = lxx_list[k] * DT_OUTER + A.T @ Vxx_reg @ A
                Quu = np.diag(R_diag) * DT_OUTER + B.T @ Vxx_reg @ B
                Qux = B.T @ Vxx_reg @ A
                try:
                    L = np.linalg.cholesky(Quu)  # Quu가 양의정부호인지 직접 확인
                except np.linalg.LinAlgError:
                    backward_ok = False
                    break
                Quu_inv = np.linalg.inv(Quu)
                K = Quu_inv @ Qux
                kff = Quu_inv @ Qu
                K_list[k] = K
                kff_list[k] = kff
                Vx = Qx - K.T @ Quu @ kff
                Vxx = Qxx - K.T @ Quu @ K
                Vxx = 0.5 * (Vxx + Vxx.T)
                if not np.all(np.isfinite(Vxx)):
                    backward_ok = False
                    break
            if backward_ok:
                break
            mu = min(mu * MU_UP, MU_MAX)
            if verbose:
                print(f"    backward pass 실패(Quu 비양의정부호) -> mu={mu:.3g}로 올려서 재시도")

        if not backward_ok:
            if verbose:
                print(f"iter {it}: backward pass를 끝까지 못 만듦(mu={mu:.3g}) - 중단")
            break

        for alpha in [1.0, 0.5, 0.25, 0.1, 0.05, 0.02]:
            new_us = np.zeros_like(us)
            data = mujoco.MjData(model)
            data.qpos[:] = qpos_eq0
            data.qvel[:] = qvel_eq0
            mujoco.mj_forward(model, data)
            new_qpos_traj = np.zeros_like(qpos_traj)
            new_qvel_traj = np.zeros_like(qvel_traj)
            new_qpos_traj[0] = data.qpos
            new_qvel_traj[0] = data.qvel
            ok = True
            for k in range(N):
                dq = np.zeros(nv)
                mujoco.mj_differentiatePos(model, dq, 1.0, qpos_traj[k], data.qpos)
                dv = data.qvel - qvel_traj[k]
                dx = np.concatenate([dq, dv])
                du = -alpha * kff_list[k] - K_list[k] @ dx
                # 피드백 게인(K)이 매우 큰(수백) 경직 시스템이라, dx가 선형
                # 근사 유효범위를 벗어나면 du가 순식간에 터진다 - 한 스텝에서
                # 허용하는 du 크기 자체를 직접 캡(실용적 안전장치, trust region)
                du_norm = np.linalg.norm(du)
                if du_norm > DU_CAP:
                    du = du * (DU_CAP / du_norm)
                u_new = np.clip(us[k] + du, -ctrl_limits, ctrl_limits)
                new_us[k] = u_new
                data.ctrl[:] = u_new
                for _ in range(n_sub):
                    mujoco.mj_step(model, data)
                if not np.all(np.isfinite(data.qpos)):
                    ok = False
                    break
                new_qpos_traj[k + 1] = data.qpos
                new_qvel_traj[k + 1] = data.qvel
            if not ok:
                continue
            c_new = total_cost(new_qpos_traj, new_qvel_traj, new_us)
            if verbose:
                print(f"    alpha={alpha}: c_new={c_new:.4f} (현재 최선 {best_cost:.4f}, mu={mu:.3g})")
            if c_new < best_cost:
                best_cost = c_new
                us = new_us
                qpos_traj = new_qpos_traj
                qvel_traj = new_qvel_traj
                accepted = True
                break
        cost_hist.append(best_cost)
        if accepted:
            mu = max(mu / MU_DOWN, MU_MIN)
        else:
            mu = min(mu * MU_UP, MU_MAX)
        if verbose:
            print(f"iter {it}: cost={best_cost:.4f} {'(수용)' if accepted else '(개선 실패)'} mu={mu:.3g}")
        if not accepted and mu >= MU_MAX:
            break
        if early_stop_rel_tol > 0.0:
            prev_cost = cost_hist[-2]
            rel_improve = (prev_cost - best_cost) / prev_cost if prev_cost > 1e-9 else 0.0
            if rel_improve < early_stop_rel_tol:
                # MPC 재계획에서 웜스타트가 이미 수렴에 가까운 구간(특히 디센트
                # 후반부)은 n_iter를 다 채워도 cost가 거의 안 줄어드는데, 그래도
                # 매번 n_iter번 전부 도는 건 순수 낭비 - 개선율이 임계값 밑이면
                # 더 돌아도 의미 없다고 보고 즉시 멈춘다(2026-12-23).
                if verbose:
                    print(f"iter {it}: 개선율 {rel_improve*100:.3f}% < 임계값({early_stop_rel_tol*100:.2f}%) -> 조기 종료")
                break

    return us, qpos_traj, qvel_traj, cost_hist, model, qpos_eq0, qvel_eq0


def run_staged(N_stages=(100, 200, 300, 400), n_iter_per_stage=12, kp_scale=1.0,
               contact_soften=1.0, **kwargs):
    """N=400을 한 번에 최적화하려니 dU_CAP이 보수적이라(한 스텝 5도)
    충분히 못 바뀌고 역방향 패스도 결국 실패했다 - 대신 짧은 구간부터
    수렴시키고, 그 결과를 이어붙여서 점점 늘려가는 continuation(연속법)
    방식으로 간다. kp_scale<1/contact_soften>1: 최적화 전용 완화 모델."""
    model = build_model(kp_scale=kp_scale, contact_soften=contact_soften)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    us = None
    qpos_traj = qvel_traj = cost_hist = None
    for N in N_stages:
        if us is None:
            us_init = None
        else:
            prev_N = us.shape[0]
            if N <= prev_N:
                us_init = us[:N]
            else:
                tail = make_warm_start(model, qpos_eq0, qvel_eq0, N, eq_path=kwargs.get(
                    "eq_path", "best_one_leg_qpos_current_gn.npy"))
                us_init = np.concatenate([us, tail[prev_N:]], axis=0)
        print(f"=== 구간 N={N} ({N*DT_OUTER:.2f}초) ===")
        us, qpos_traj, qvel_traj, cost_hist, model, qpos_eq0, qvel_eq0 = run_ilqr(
            N=N, n_iter=n_iter_per_stage, us_init=us_init, model=model,
            qpos_eq0=qpos_eq0, qvel_eq0=qvel_eq0, **kwargs)
        tilt_final = common.tilt_deg(qpos_traj[-1])
        print(f"  -> N={N} 끝: 최종 tilt={tilt_final:.2f}도, cost={cost_hist[-1]:.4f}")
    return us, qpos_traj, qvel_traj, cost_hist, model, qpos_eq0, qvel_eq0


def run_stiffness_continuation(us_init, N, kp_schedule=(0.3, 0.5, 0.7, 1.0),
                                n_iter_per_stage=10, contact_soften=1.0, **kwargs):
    """완화 모델(kp_scale=0.3)에서 찾은 좋은 궤적을 soft->stiff 모델로
    점진적으로 다시 최적화(연속법/homotopy) - 완화 모델에서만 좋았던
    궤적이 실제(뻣뻣한) 모델로 바로 안 옮겨지는 간극을 좁힌다."""
    us = us_init
    qpos_eq0 = qvel_eq0 = model = qpos_traj = qvel_traj = cost_hist = None
    for kp_scale in kp_schedule:
        print(f"=== kp_scale={kp_scale} ===")
        model = build_model(kp_scale=kp_scale, contact_soften=contact_soften)
        qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
        us, qpos_traj, qvel_traj, cost_hist, model, qpos_eq0, qvel_eq0 = run_ilqr(
            N=N, n_iter=n_iter_per_stage, us_init=us, model=model,
            qpos_eq0=qpos_eq0, qvel_eq0=qvel_eq0, **kwargs)
        tilt_final = common.tilt_deg(qpos_traj[-1])
        max_tilt = max(common.tilt_deg(qpos_traj[k]) for k in range(len(qpos_traj)))
        print(f"  -> kp_scale={kp_scale} 끝: 최종tilt={tilt_final:.2f} 최대tilt={max_tilt:.2f} cost={cost_hist[-1]:.4f}")
    return us, qpos_traj, qvel_traj, cost_hist, model, qpos_eq0, qvel_eq0


def run_mpc(N_total=200, H=40, replan_every=10, n_iter_per_replan=6,
            lift_window_global=(130, 260), foot_target_h=None,
            eq_path="best_one_leg_qpos_current_gn.npy", verbose=True,
            swing_abduct_scale=1.0, swing_hip_scale=1.0, swing_knee_scale=1.0,
            swing_arm_deg=0.0, arm_spread_deg=0.0,
            push_tick=None, push_force_vec=None, push_duration=0.1,
            restand_qpos_override=None, T_transition=8.0, T_descend=0.5,
            **ilqr_kwargs):
    """완화 모델로 최적화해서 실제(강성) 모델로 "옮기는" 간극 자체가 문제의
    근원이었다(연속법도 kp=0.3->0.35 첫 단계부터 깨짐) - MPC는 그 간극을
    우회한다: 처음부터 끝까지 실제 강성 모델 위에서, 매 replan_every틱마다
    "진짜 현재 상태"에서 짧은 호라이즌(H)만 다시 최적화하고 그 중
    replan_every개만 적용한다. 전체 4초 전체를 한 번에 맞게 열 필요가
    없고, 백워드패스 체인도 H개로 짧아서 조건이 훨씬 덜 나빠질 거라는
    기대다.

    push_tick/push_force_vec/push_duration (2026-12-03, step-strategy 실험
    시작): 가슴(chest) 바디에 push_chest_test.py와 같은 방식(xfrc_applied,
    위치가 있는 실제 힘)으로 짧은 외력을 가한다 - "왜" 발을 내딛어야
    하는지에 대한 실제 물리적 이유(외력에 밀려서)를 만든다. 지금까지의
    "전방 스탠스" 실험(외력 없이 그냥 다리를 앞으로 내밀어보라는 인위적
    과제)과 근본적으로 다른 설정 - 거기선 "성공"을 숫자 지표로 판단해야
    해서 그 지표 자체가 게임당했지만, 여기선 성공 기준이 "쓰러지나
    안쓰러지나"라는 물리적으로 명확한 결과라 지표 게이밍 문제가 없다.

    restand_qpos_override (없으면 기존과 동일하게 qpos_eq0로 되돌아감):
    리프트/디센트가 끝난 뒤 추종/터미널 목표로 삼을 자세를 원래 서있던
    자세가 아니라 다른(새 위치로 내딛은) 자세로 바꾼다 - 이게 바로
    "제자리에 다시 내려놓기"와 "다른 자리에 내딛기"의 핵심 차이. 완벽한
    평형점(qacc_free=0)을 새로 풀어야 하는 게 아니라, MPC 자체가 매
    replan마다 실제 상태에서 피드백으로 교정하기 때문에 근사치 타겟이면
    충분하다는 전제(이 프로젝트의 one-leg 평형점들도 |qacc_free|~1.8
    정도의 근사치로 충분했던 것과 같은 논리).

    T_transition/T_descend (2026-12-03, 발견: lift_window_global을 좁혀도
    make_warm_start 내부의 lean/swing 스케줄은 이 둘의 기본값(8.0s/0.5s,
    조용한 무외력 상황용)을 그대로 썼다 - 그래서 발 높이 비용의 스케줄
    (lift_window_global)과 전신 자세 추종 비용의 스케줄(T_transition)이
    서로 다른 타임스케일로 어긋나 있었다: 예를 들어 lift_window_global=
    (0,100)(1.0s)인데 T_transition=8.0이면 tick100 시점에 s=1.0/8.0=0.125
    라 스윙다리가 거의 안 움직인 "거의 서있는" 자세를 추종하면서 동시에
    발은 벌써 공중에 떠 있으라는 상충된 목표를 추종하던 것. push 상황의
    빠른 캐치스텝을 테스트하려면 이 둘을 같은 타임스케일로 맞춰야 한다."""
    model = build_model(kp_scale=1.0, contact_soften=1.0)  # 처음부터 실제(강성) 모델
    nv, nu = model.nv, model.nu
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    chest_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chest")
    restand_qpos = qpos_eq0 if restand_qpos_override is None else restand_qpos_override
    if foot_target_h is None:
        data0 = mujoco.MjData(model)
        data0.qpos[:] = qpos_eq0
        mujoco.mj_forward(model, data0)
        foot_target_h = data0.xpos[foot_R_id][2] + 0.10

    # 이어붙이기/추적 기준으로 쓸 전역 참조 궤적 - 한 번만 계산(실제 모델 위에서).
    us_ref = make_warm_start(model, qpos_eq0, qvel_eq0, N_total, eq_path=eq_path,
                              T_transition=T_transition, T_descend=T_descend,
                              swing_abduct_scale=swing_abduct_scale,
                              swing_hip_scale=swing_hip_scale,
                              swing_knee_scale=swing_knee_scale,
                              swing_arm_deg=swing_arm_deg,
                              arm_spread_deg=arm_spread_deg)
    qpos_ref_traj, qvel_ref_traj = rollout(model, qpos_eq0, qvel_eq0, us_ref)

    data_real = mujoco.MjData(model)
    data_real.qpos[:] = qpos_eq0
    data_real.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data_real)
    n_sub = round(DT_OUTER / model.opt.timestep)

    applied_us = np.zeros((N_total, nu))
    tilt_hist = [common.tilt_deg(data_real.qpos)]
    plan_us = us_ref[:H].copy()

    t = 0
    while t < N_total:
        H_cur = min(H, N_total - t)
        lw0 = max(0, min(H_cur, lift_window_global[0] - t))
        lw1 = max(0, min(H_cur, lift_window_global[1] - t))
        lift_window_local = (lw0, lw1) if lw1 > lw0 else (H_cur, H_cur)
        # 리프트 윈도우가 끝난(디센트 시작) 뒤로는 "참조 웜스타트가 그 시점에
        # 있으려던 자세"를 목표로 삼으면 안 된다 - 그 웜스타트 자체가
        # (오늘 계속 확인했듯) 결국 쓰러지는 궤적이라, 그걸 추종/터미널
        # 타겟으로 쓰면 MPC가 쓰러지는 방향으로 계속 끌려간다. 디센트
        # 시작 이후로는 그냥 "실제로 다시 서있는 자세(qpos_eq0)"를 목표로.
        restand_start = lift_window_global[1]
        qpos_track_slice = qpos_ref_traj[t:t + H_cur + 1].copy()
        local_restand = restand_start - t
        if local_restand < qpos_track_slice.shape[0]:
            qpos_track_slice[max(0, local_restand):] = restand_qpos
        term_target = restand_qpos if t + H_cur >= restand_start else qpos_ref_traj[t + H_cur]

        qpos_now = data_real.qpos.copy()
        qvel_now = data_real.qvel.copy()

        us_init = plan_us[:H_cur].copy()
        if us_init.shape[0] < H_cur:
            pad_val = us_ref[min(t + us_init.shape[0], N_total - 1)]
            pad = np.tile(pad_val, (H_cur - us_init.shape[0], 1))
            us_init = np.concatenate([us_init, pad], axis=0)

        us_plan, qpos_plan, qvel_plan, cost_hist_mpc, _, _, _ = run_ilqr(
            N=H_cur, n_iter=n_iter_per_replan, us_init=us_init, model=model,
            qpos_eq0=qpos_now, qvel_eq0=qvel_now,
            lift_window=lift_window_local, foot_target_h=foot_target_h,
            qpos_track_traj_override=qpos_track_slice,
            terminal_target_override=term_target,
            eq_path=eq_path, verbose=False, **ilqr_kwargs)

        n_apply = min(replan_every, H_cur)
        fell_at = None
        for i in range(n_apply):
            u = us_plan[i]
            applied_us[t + i] = u
            global_tick = t + i
            if (push_force_vec is not None and push_tick is not None
                    and push_tick <= global_tick < push_tick + push_duration / DT_OUTER):
                data_real.xfrc_applied[chest_id, 0:3] = push_force_vec
            else:
                data_real.xfrc_applied[chest_id, 0:3] = 0.0
            data_real.ctrl[:] = u
            for _ in range(n_sub):
                mujoco.mj_step(model, data_real)
            tilt_hist.append(common.tilt_deg(data_real.qpos))
            if tilt_hist[-1] > 60:
                fell_at = t + i
                break
        if fell_at is not None:
            if verbose:
                print(f"  t={fell_at} ({fell_at*DT_OUTER:.2f}s)에서 쓰러짐 (tilt={tilt_hist[-1]:.1f}도)")
            return applied_us[:fell_at + 1], tilt_hist, fell_at

        plan_us = us_plan[n_apply:]
        t += n_apply
        if verbose:
            print(f"t={t}/{N_total} ({t*DT_OUTER:.2f}s) tilt={tilt_hist[-1]:.2f}도 "
                  f"(replan cost {cost_hist_mpc[0]:.2f}->{cost_hist_mpc[-1]:.2f})")

    return applied_us, tilt_hist, None


def verify_on_real_model(us, qpos_eq0=None, qvel_eq0=None):
    """완화된(soft) 모델에서 찾은 u 시퀀스를, 최종적으로는 항상 원래
    (뻣뻣한, kp_scale=1.0) 실제 모델에서 그대로 돌려 검증한다."""
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    if qpos_eq0 is None:
        qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    qpos_traj, qvel_traj = rollout(model, qpos_eq0, qvel_eq0, us)
    tilts = [common.tilt_deg(qpos_traj[k]) for k in range(len(qpos_traj))]
    max_tilt = max(tilts)
    fell_at = next((k for k, t in enumerate(tilts) if t > 55), None)
    return qpos_traj, qvel_traj, tilts, max_tilt, fell_at


if __name__ == "__main__":
    us, qpos_traj, qvel_traj, cost_hist, model, qpos_eq0, qvel_eq0 = run_ilqr()
    tilt_final = common.tilt_deg(qpos_traj[-1])
    print(f"최종 tilt(마지막 스텝) = {tilt_final:.2f}도")
    print(f"비용 추이: {cost_hist}")
