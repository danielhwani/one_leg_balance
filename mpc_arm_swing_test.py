"""mpc_arm_swing_test.py
-------------------------
예전(마스터 브랜치, 2026-11-23 캡처포인트 분석) "스탠스 쪽 팔
(shoulder_abduct_L)을 흔들면 캡처포인트가 넓어진다"는 발견을 지금의
MPC 구조에서 다시 시도(2026-12-01, 사용자 제안: "무릎이 부담되면
팔을 들어볼까?"). swing_arm_deg(ilqr_step_return.py의 make_warm_start/
run_mpc)로 스탠스 팔을 스윙 타이밍에 맞춰 흔들게 했다.

결과: 쓰러지지 않았지만(안정적) 더 좋아지지도 않았다 - 리프트 구간
실제 달성 높이가 오히려 줄었다(30도일 때 2.98cm, 안 흔들 때
6.68cm), 최대 tilt는 거의 같음(7.06 vs 6.85도). 예전 세션에서도
"팔로 CP를 미리 맞춰놔도 리프트 자체는 안 고쳐진다"고 이미 확인했던
것과 같은 결론이 아키텍처가 달라져도 재확인된 셈 - 팔 흔들기는 이
문제의 해법이 아니다. 원래(흔들지 않는) 설정이 최종.

사용법: python mpc_arm_swing_test.py [팔 각도(도)]
"""
import sys

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, rollout, run_mpc

arm_deg = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0

model = build_model(kp_scale=1.0, contact_soften=1.0)
qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
data0 = mujoco.MjData(model)
data0.qpos[:] = qpos_eq0
mujoco.mj_forward(model, data0)
base_z = data0.xpos[foot_R_id][2]
target_h = base_z + 0.08
print(f"swing_arm_deg={arm_deg}")

applied_us, tilt_hist, fell_at = run_mpc(
    N_total=500, H=30, replan_every=10, n_iter_per_replan=5,
    lift_window_global=(130, 260), foot_target_h=target_h, w_foot=30000.0,
    swing_arm_deg=arm_deg, verbose=True)

print("fell_at:", fell_at)
print("tilt tail:", [round(t, 2) for t in tilt_hist[-10:]])
print("max tilt:", max(tilt_hist))

qpos_traj, qvel_traj = rollout(model, qpos_eq0, qvel_eq0, applied_us)
d = mujoco.MjData(model)
foot_h_traj = []
for k in range(qpos_traj.shape[0]):
    d.qpos[:] = qpos_traj[k]
    mujoco.mj_forward(model, d)
    foot_h_traj.append(d.xpos[foot_R_id][2])
max_clear = max(foot_h_traj[:300]) - base_z  # 디센트/복구 전 구간만(쓰러짐 오염 방지)
print(f"achieved max foot clearance (lift phase only) = {max_clear*100:.2f}cm (target 8.0cm)")

np.save(f"mpc_armswing_{int(arm_deg)}deg_us.npy", applied_us)
