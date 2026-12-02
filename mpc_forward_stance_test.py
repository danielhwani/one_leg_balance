"""test_mpc_forward_stance.py
------------------------------
사용자 질문(2026-12-02): "지금까지는 다리를 옆으로 살짝 벌리고
균형잡는 건 가능했지? 이번엔 다리를 앞으로 살짝 벌리고 균형을
잡아보자." - 지금까지의 리프트(발을 공중에 띄우는) 실험과는 다르다:
발을 들어올리는 목표는 없고(foot_target_h=base_z, 띄우는데 대한
비용 유인 없음), 스윙다리를 그냥 앞으로(hip_R, sagittal 굴곡) 살짝
내밀어서 좌우 벌림(hip_abduct_R)의 "체중이동만, 안 띄움" 버전
(`view_weight_shift_phase1.py`, 역사적으로 안정 검증됨)의 앞뒤축
아날로그를 시도한다. 무릎은 거의 안 굽혀서(knee_scale=0.3) 다리가
앞으로 뻗으며 발이 땅을 스치듯 미는 자세를 유도.

1차 시도(foot_target_h=base_z, w_foot_fwd 없음)에서는 전방으로
움직일 비용상 유인이 전혀 없어서 MPC가 거의 안 움직였다(hip_R
실제 달성 2.1도/목표 15도, 전방이동 0cm) - 세로(z) 발높이 비용과
똑같은 구조의 가로(x) 전방이동 비용(`w_foot_fwd`/`foot_fwd_target`,
`ilqr_step_return.py`에 신규 추가)을 걸어서 재시도.

2차 시도(월드 좌표 x 기준)는 사용자가 뷰어로 보고 "오른발을 내밀려다
주춤하고 왼발을 뒤로 빼고 있다"고 지적 - 데이터로 확인해보니 실제로
골반 전체가 뒤로 11cm 밀려서(hip_R은 2도만 움직임) 비용을 "싸게"
만족시킨 허점이었다.

3차 시도(골반 기준 상대 좌표)도 똑같은 종류의 허점이 또 나왔다 -
목표(8cm)는 달성했지만 hip_R은 여전히 1.46도만 움직였고, 대신
hip_abduct_R/L(-6도)+ankle_roll_R(+5.7도)+waist_pitch(+2.2도) 등
여러 관절이 복잡하게 조합돼서 같은 Cartesian 오차를 더 싸게
줄여버렸다. **Cartesian 목표 자체를 버리고, `hip_R` 관절각도에
직접 비용을 건다**(`w_hip_fwd`/`hip_fwd_target`, `ilqr_step_return.py`
신규 추가) - 관절각도는 다른 관절로 대체될 수 없는 독립 좌표라
이번엔 "틈"이 없다.

4차 시도(hip_R 직접 비용)는 hip_R 자체는 정말로 목표(14.3도)까지
움직였다(치팅 없음) - 하지만 사용자가 뷰어로 직접 보고 지적한 대로
"오른발을 내딛지도 못하고 허리가 뒤로 꺾이는" 결과가 나왔다. 데이터로
확인: ankle_pitch_R이 -12.7도까지 꺾여서 허벅지가 나간 만큼 발목에서
도로 당기고, waist_pitch가 -6.4도까지 뒤로 젖혀져서(마치 아라베스크처럼
다리가 앞으로 가는 만큼 상체를 뒤로 보내 무게중심을 상쇄) 순효과(발이
골반보다 앞에 있기)를 지워버렸다 - hip_R 비용 자체는 못 피해갔지만
그 "결과"를 상쇄하는 제3의 보상 경로(허리+발목)가 새로 생긴 것.

5차 시도(구조 확장, **최종 결론**): hip_R 비용은 그대로 두고, 이번에
보상 경로로 쓰인 두 관절(`ankle_pitch_R`, `waist_pitch`)에 박스형
잠금 비용을 추가로 건다(`w_lock`/`lock_joint_names`,
`ilqr_step_return.py` 신규 추가) - 리프트 윈도우 동안 이 두 관절이
±3도를 벗어나면 급격히 커지는 페널티. 뷰어로 사용자가 직접 확인한
대로 "허리가 뒤로 꺾이는" 그 경로를 비싸게 만들어서, hip_R 굴곡이
실제로 발의 전방이동으로 이어지는지 확인한다.

결과(w_lock=30000, ±3도): `ankle_pitch_R` -12.7°→-7.2°,
`waist_pitch` -6.4°→-4.7°로 보상이 절반 가까이 줄었고, 당시엔
"골반 기준 상대" 전방이동이 0.03cm→8.75cm로 늘어서 성공으로
보고했었다 - **그런데 이것도 또 다른 측정 함정이었다(사용자가
뷰어로 직접 보고 "오른발을 앞으로 내딛지 못하고 제자리에 놓는다"고
재차 지적, 2026-12-02 후속 확인).** 골반 자체가 균형 잡느라
뒤로 11.6cm까지 크게 출렁였는데, "골반 기준 상대" 지표는 그
골반의 후퇴를 발의 전진으로 잘못 해석한 것 - **스탠스발(`foot_L`,
고정된 기준점) 대비로 다시 재보면 스윙발은 한 번도 앞서 나간 적이
없다(항상 -3.5~-7.9cm, 즉 계속 뒤에 있음), 월드좌표로도 계속
뒤로(-3~4cm) 가 있었다.** 2차 시도에서 잡았던 "골반 후퇴" 함정이
이번엔 비용함수가 아니라 제 보고용 측정 지표 쪽에서 똑같이 샌 것.

6차 시도(가중치만 더 올려보기, w_lock=100000)는 (당시 기준으로는)
한계를 확인하려 한 것이었으나, 지금 보면 5차의 "성공"이 허상이었던
것과 같은 이유로 의미가 없다 - `ankle_pitch_R`(-7.05°)과
`waist_pitch`(-4.42°)는 거의 그대로였고 "골반 기준" 전방이동만
8.75→5.99cm로 줄었는데, 이 역시 골반의 출렁임 패턴이 달라진
결과일 뿐 실제 전방 스텝과는 무관하다.

**최종 결론(정정, 2026-12-02): 5차 구조 확장(hip_R 직접비용 +
ankle_pitch_R/waist_pitch 잠금)도 실패다.** `hip_R` 자체는 치팅
없이 목표까지 굴곡했지만(11.9°), 그 효과가 실제 "발을 앞에
내딛기"로 이어지지 않았다 - 다리를 앞으로 내밀면 균형을 위해
골반 전체가 반대로/따라서 크게 흔들려야 하고, 그 전신 반응이
스윙발의 상대적 전진 효과를 지워버린다. 관절 치환(2~4차)은
막았지만, **전신 균형 반응 자체가 네 번째 "상쇄 경로"였다** - 이건
개별 관절을 잠그는 식으로는 막을 수 없다(균형에 꼭 필요한
전신 반응이라서, 5차/6차 비교가 보여준 바로 그 "진짜 바닥"이기
때문). 접지 상태를 유지하며 다리만 내미는 것과 "스텝"(발을 들어
옮겨 디딘 뒤 체중을 넘기는 것) 사이에는 질적인 차이가 있고, 후자
없이는 소프트 비용 MPC로 전방 스탠스 자체가 어려워 보인다.

고관절 벌림 없음(abduct_scale=0), 무릎 최소(knee_scale=0.3),
hip_R 관절각도 목표 +15도(w_hip_fwd=30000, 세로 리프트의 w_foot과
같은 가중치), ankle_pitch_R/waist_pitch 잠금(w_lock=30000, ±3도).
(아래 출력의 "forward foot displacement (pelvis-relative)"는
위에서 설명한 대로 오해를 유발하는 지표임 - 믿지 말 것.)
"""
import math

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, rollout, run_mpc

abduct_scale = 0.0
hip_scale = 1.5
knee_scale = 0.3
hip_fwd_target_deg = 15.0

model = build_model(kp_scale=1.0, contact_soften=1.0)
qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
data0 = mujoco.MjData(model)
data0.qpos[:] = qpos_eq0
mujoco.mj_forward(model, data0)
base_z = data0.xpos[foot_R_id][2]
target_h = base_z  # 띄우는 데 대한 비용 유인 자체를 없앤다 - 앞으로 내밀기만 테스트
hip_fwd_target = math.radians(hip_fwd_target_deg)
lock_joint_names = ["ankle_pitch_R", "waist_pitch"]
lock_limit_deg = 3.0
print(f"abduct_scale={abduct_scale}, hip_scale={hip_scale}, knee_scale={knee_scale}, "
      f"foot_target_h=base_z(lift 유인 없음), hip_fwd_target={hip_fwd_target_deg}deg(직접 관절비용), "
      f"lock={lock_joint_names} limit=+-{lock_limit_deg}deg")

applied_us, tilt_hist, fell_at = run_mpc(
    N_total=500, H=30, replan_every=10, n_iter_per_replan=5,
    lift_window_global=(130, 260), foot_target_h=target_h, w_foot=30000.0,
    w_hip_fwd=30000.0, hip_fwd_target=hip_fwd_target,
    w_lock=30000.0, lock_joint_names=lock_joint_names, lock_limit_deg=lock_limit_deg,
    swing_abduct_scale=abduct_scale, swing_hip_scale=hip_scale, swing_knee_scale=knee_scale,
    verbose=True)

print("fell_at:", fell_at)
print("tilt tail:", [round(t, 2) for t in tilt_hist[-10:]])
print("max tilt:", max(tilt_hist))

qpos_traj, qvel_traj = rollout(model, qpos_eq0, qvel_eq0, applied_us)
d = mujoco.MjData(model)

def jq(name):
    return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]

foot_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")
q_hip_R = jq("hip_R")
q_ankle_pitch_R = jq("ankle_pitch_R")
q_waist_pitch = jq("waist_pitch")
foot_h_traj = []
foot_x_rel_traj = []  # 골반 기준 - 골반 자체가 출렁이면 오해를 유발하는 지표(2026-12-02 확인)
foot_x_stance_rel_traj = []  # 스탠스발(foot_L, 고정 기준점) 기준 - 진짜 전방이동 지표
pelvis_x_traj = []
hip_R_traj = []
ankle_pitch_R_traj = []
waist_pitch_traj = []
for k in range(qpos_traj.shape[0]):
    d.qpos[:] = qpos_traj[k]
    mujoco.mj_forward(model, d)
    foot_h_traj.append(d.xpos[foot_R_id][2])
    foot_x_rel_traj.append(d.xpos[foot_R_id][0] - qpos_traj[k][0])
    foot_x_stance_rel_traj.append(d.xpos[foot_R_id][0] - d.xpos[foot_L_id][0])
    pelvis_x_traj.append(qpos_traj[k][0])
    hip_R_traj.append(qpos_traj[k][q_hip_R])
    ankle_pitch_R_traj.append(qpos_traj[k][q_ankle_pitch_R])
    waist_pitch_traj.append(qpos_traj[k][q_waist_pitch])
max_clear = max(foot_h_traj) - base_z
k_peak = int(np.argmax(foot_h_traj))
max_fwd_rel = max(foot_x_rel_traj) - foot_x_rel_traj[0]
max_fwd_stance_rel = max(foot_x_stance_rel_traj) - foot_x_stance_rel_traj[0]
print(f"achieved max foot clearance(off ground) = {max_clear*100:.2f}cm at t={k_peak*0.01:.2f}s")
print(f"[오해유발 지표, 믿지 말 것] forward foot displacement (pelvis-relative) = {max_fwd_rel*100:.2f}cm")
print(f"[진짜 지표] forward foot displacement (stance-foot-relative) = {max_fwd_stance_rel*100:.2f}cm "
      f"(양수 = 스탠스발보다 앞, 음수 = 뒤 - 2026-12-02 확인: 5차도 끝까지 음수)")
print(f"pelvis_x range = [{min(pelvis_x_traj)*100:.2f}, {max(pelvis_x_traj)*100:.2f}]cm "
      f"(0 = 안 밀림, 2차 시도는 -11cm로 뒤로 밀렸었음)")
print(f"hip_R max deg = {math.degrees(max(hip_R_traj)):.2f}")
print(f"ankle_pitch_R range = [{math.degrees(min(ankle_pitch_R_traj)):.2f}, "
      f"{math.degrees(max(ankle_pitch_R_traj)):.2f}]deg (잠금 +-{lock_limit_deg}deg, 4차시도는 -12.7deg였음)")
print(f"waist_pitch range = [{math.degrees(min(waist_pitch_traj)):.2f}, "
      f"{math.degrees(max(waist_pitch_traj)):.2f}]deg (잠금 +-{lock_limit_deg}deg, 4차시도는 -6.4deg였음)")

np.save("mpc_fwdstance_us.npy", applied_us)
