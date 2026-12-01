"""mpc_ramped_lift_test.py
---------------------------
"급하게 드는 게 문제니 천천히/길게 들면 더 안정적이지 않을까"를
직접 테스트 - 결과는 반대였다(부정적 결과, 2026-12-01): 리프트
윈도우를 1.3초->2.5초로 늘리고 목표높이를 윈도우 안에서 서서히
ramp_frac 지점까지 올리게 해도(foot_ramp_frac, ilqr_step_return.py
참고) 오히려 더 빨리/심하게 쓰러졌다(3.93초, 원래 즉시목표 버전은
4.83초). tilt가 목표에 다 도달하기 전부터 이미 올라가기 시작해서
한 번도 안 꺾이고 쓰러질 때까지 계속 상승 - 문제는 "얼마나 빨리
드는가"가 아니라 "얼마나 깊게/오래 외발지지를 유지하는가"였다.
(진짜 해법은 목표 높이 자체를 현실적으로 낮추는 것 -
mpc_foot_weight_sweep.py 참고.)

사용법: python mpc_ramped_lift_test.py [목표cm] [w_foot] [ramp_frac] [lift_end] [N_total]
"""
import sys

import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, rollout, run_mpc

target_cm = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
w_foot = float(sys.argv[2]) if len(sys.argv) > 2 else 30000.0
ramp_frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
lift_end = int(sys.argv[4]) if len(sys.argv) > 4 else 380
N_total = int(sys.argv[5]) if len(sys.argv) > 5 else 600

model = build_model(kp_scale=1.0, contact_soften=1.0)
qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
data0 = mujoco.MjData(model)
data0.qpos[:] = qpos_eq0
mujoco.mj_forward(model, data0)
base_z = data0.xpos[foot_R_id][2]
target_h = base_z + target_cm / 100.0
lift_window = (130, lift_end)
print(f"target_h=+{target_cm}cm, w_foot={w_foot}, ramp_frac={ramp_frac}, "
      f"lift_window={lift_window} ({lift_window[0]*0.01:.2f}~{lift_window[1]*0.01:.2f}s), N_total={N_total}")

applied_us, tilt_hist, fell_at = run_mpc(
    N_total=N_total, H=30, replan_every=10, n_iter_per_replan=5,
    lift_window_global=lift_window, foot_target_h=target_h, w_foot=w_foot,
    foot_ramp_frac=ramp_frac, verbose=True)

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

tag = f"{int(target_cm)}cm_wfoot{int(w_foot)}_slow"
np.save(f"mpc_hilift_{tag}_us.npy", applied_us)
