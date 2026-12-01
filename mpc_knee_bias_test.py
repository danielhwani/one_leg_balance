"""mpc_knee_bias_test.py
-------------------------
사용자가 뷰어로 보고 "무릎을 거의 안 굽히고 고관절만 옆으로 벌린다,
무릎을 더 굽히면 더 들 수 있을 것 같다"고 지적해서, swing 다리
목표에서 고관절 벌림 비중을 줄이고(0.6x) 무릎 비중을 늘려(1.5x)
직접 테스트한 결과(2026-12-01, 부정적 결과로 끝남).

결과: 오히려 더 나빴다 - 실제 들어올린 최대 높이가 더 작고(3.65cm,
원래 설정 6.68cm보다 못함) **동시에 tilt는 더 커서**(비슷한 시점
10도대, 원래는 6~8도대) 결국 쓰러졌다(4.19s). 이 로봇 구조에서는
고관절 벌림(스탠스 다리 리언/골반 롤)이 발 높이를 얻는 훨씬 효율적인
메커니즘이고, 무릎 굽힘을 억지로 더 쓰게 하면 하중 걸린 다리가
그만큼 더 접히면서(이 프로젝트 훨씬 이전 세션에 확인한 "버클링"과
같은 패턴) 덜 효율적이면서 더 불안정해진다 - "무릎을 더 쓰면 더
든다"는 사람의 직관과는 반대였다. 결론: 원래 비율(swing_*_scale 모두
1.0, mpc_step_recovery_demo.py)이 최선이고, 이 비율 자체를 손으로
바꾸는 건 역효과.
"""
import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, rollout, run_mpc

abduct_scale = 0.6
knee_scale = 1.5
hip_scale = 1.0

model = build_model(kp_scale=1.0, contact_soften=1.0)
qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
data0 = mujoco.MjData(model)
data0.qpos[:] = qpos_eq0
mujoco.mj_forward(model, data0)
base_z = data0.xpos[foot_R_id][2]
target_h = base_z + 0.08
print(f"abduct_scale={abduct_scale}(-25deg->{-25*abduct_scale:.1f}deg), "
      f"knee_scale={knee_scale}(35deg->{35*knee_scale:.1f}deg), hip_scale={hip_scale}")

applied_us, tilt_hist, fell_at = run_mpc(
    N_total=500, H=30, replan_every=10, n_iter_per_replan=5,
    lift_window_global=(130, 260), foot_target_h=target_h, w_foot=30000.0,
    swing_abduct_scale=abduct_scale, swing_hip_scale=hip_scale, swing_knee_scale=knee_scale,
    verbose=True)

print("fell_at:", fell_at)
print("tilt tail:", [round(t, 2) for t in tilt_hist[-10:]])
print("max tilt:", max(tilt_hist))

qpos_traj, qvel_traj = rollout(model, qpos_eq0, qvel_eq0, applied_us)
d = mujoco.MjData(model)

def jq(name):
    return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]

q_abduct_R, q_knee_R = jq("hip_abduct_R"), jq("knee_R")
foot_h_traj = []
abduct_traj = []
knee_traj = []
for k in range(qpos_traj.shape[0]):
    d.qpos[:] = qpos_traj[k]
    mujoco.mj_forward(model, d)
    foot_h_traj.append(d.xpos[foot_R_id][2])
    abduct_traj.append(qpos_traj[k][q_abduct_R])
    knee_traj.append(qpos_traj[k][q_knee_R])
max_clear = max(foot_h_traj) - base_z
k_peak = int(np.argmax(foot_h_traj))
print(f"achieved max foot clearance = {max_clear*100:.2f}cm at tick {k_peak} (t={k_peak*0.01:.2f}s)")
import math
print(f"at peak: hip_abduct_R={math.degrees(abduct_traj[k_peak]):.1f}deg, knee_R={math.degrees(knee_traj[k_peak]):.1f}deg")

np.save("mpc_kneebias_us.npy", applied_us)
