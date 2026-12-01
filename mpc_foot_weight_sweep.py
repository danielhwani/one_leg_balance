"""mpc_foot_weight_sweep.py
----------------------------
foot_target_h(목표 높이)를 올리는 것 자체는 실제 들어올리는 높이에
거의 영향이 없었다(15/20cm를 줘도 실제 3~4cm) - 진짜 레버는 비용
가중치 w_foot(기본 3000)이다. w_foot을 target_cm 목표에 대해 스윕해서
"안 쓰러지면서 얼마나 깊게 들 수 있는가"를 찾는 용도.

사용법: python mpc_foot_weight_sweep.py [목표cm] [w_foot]

2026-12-01에 이걸로 찾은 핵심: target_cm=20으로 두고 w_foot을 올리면
15000/20000(안 쓰러짐, 3~4cm)에서 30000(쓰러짐, 19cm까지 폭주)으로
중간 없이 건너뛴다 - 그런데 target_cm을 현실적으로(8cm) 낮추면
w_foot=30000이 "목표 도달하면 비용 0"이 되는 천장 역할을 해서 깊은
외발지지 폭주 없이 6.68cm에서 안정적으로 멈춘다(최선의 설정,
mpc_step_recovery_demo.py에 반영됨).
"""
import sys

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, rollout, run_mpc

target_cm = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
w_foot = float(sys.argv[2]) if len(sys.argv) > 2 else 30000.0

model = build_model(kp_scale=1.0, contact_soften=1.0)
qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
data0 = mujoco.MjData(model)
data0.qpos[:] = qpos_eq0
mujoco.mj_forward(model, data0)
base_z = data0.xpos[foot_R_id][2]
target_h = base_z + target_cm / 100.0
print(f"target_h=+{target_cm}cm, w_foot={w_foot}")

applied_us, tilt_hist, fell_at = run_mpc(
    N_total=500, H=30, replan_every=10, n_iter_per_replan=5,
    lift_window_global=(130, 260), foot_target_h=target_h, w_foot=w_foot, verbose=True)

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
print(f"achieved max foot clearance = {max_clear*100:.2f}cm (target {target_cm}cm)")

tag = f"{int(target_cm)}cm_wfoot{int(w_foot)}"
np.save(f"mpc_hilift_{tag}_us.npy", applied_us)
