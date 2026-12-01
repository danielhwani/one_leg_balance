"""mpc_arm_spread_test.py
--------------------------
사용자 제안(2026-12-01): "양 팔을 벌리면 좀 도움이 되려나?" - 이미
테스트한 "한쪽(스탠스) 팔만 스윙 타이밍에 흔들기"(CoM/캡처포인트를
한쪽으로 밀기, mpc_arm_swing_test.py)와는 다른 메커니즘을 시도한다:
양팔을 좌우 대칭으로 벌려서(타이트로프 워커처럼) CoM 이동이 아니라
롤 축 관성모멘트를 늘려, 외란에 대한 각가속도를 줄이는 효과를
기대한다. 체중이동 타이밍(lean_s)에 맞춰 벌리고 다시 선다.

기준(baseline, 팔 안 벌림): clearance 6.68cm, max tilt 6.85도, 최종
tilt 0.04도, 안 쓰러짐 (mpc_step_recovery_demo.py).

결과(30도 벌림): 쓰러지지 않고 max tilt는 소폭 낮아졌다(6.16도,
관성모멘트 증가 효과 자체는 있어 보임) - 하지만 발 클리어런스가
거의 반토막났다(3.21cm). 다리를 드는 데 쓸 "여력"(제어비용/trust
region 예산)을 팔을 벌리는 데 나눠 쓰게 되면서 생긴 걸로 보인다.
안정성 미세 개선 < 높이 손실 - 종합적으로 득보다 실이 크다. 이전
팔 흔들기 테스트와 같은 결론(팔은 이 전환 동작의 근본 레버가 아님)을
재확인. 최종 설정은 팔 안 벌림(arm_spread_deg=0) 그대로 유지.
"""
import math

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, rollout, run_mpc

arm_spread_deg = 30.0

model = build_model(kp_scale=1.0, contact_soften=1.0)
qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
data0 = mujoco.MjData(model)
data0.qpos[:] = qpos_eq0
mujoco.mj_forward(model, data0)
base_z = data0.xpos[foot_R_id][2]
target_h = base_z + 0.08
print(f"arm_spread_deg={arm_spread_deg} (양팔 대칭 벌림)")

applied_us, tilt_hist, fell_at = run_mpc(
    N_total=500, H=30, replan_every=10, n_iter_per_replan=5,
    lift_window_global=(130, 260), foot_target_h=target_h, w_foot=30000.0,
    arm_spread_deg=arm_spread_deg,
    verbose=True)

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
max_clear = max(foot_h_traj) - base_z
k_peak = int(np.argmax(foot_h_traj))
print(f"achieved max foot clearance = {max_clear*100:.2f}cm at tick {k_peak} (t={k_peak*0.01:.2f}s)")

np.save("mpc_armspread_us.npy", applied_us)
