"""test_mpc_hip_flex.py
-----------------------
사용자 질문(2026-12-01/02): "무릎과 허벅지를 들어올려서(고관절 전방
굴곡) 한쪽 다리를 드는 방식은 어떨까?" - 지금까지 전부 `hip_abduct_R`
(옆으로 벌림)이 발 높이를 얻는 주 메커니즘이었는데(스탠스다리
리언/골반 롤과 결합), 이번엔 반대로 `hip_R`(전방 굴곡, 마칭하듯
무릎을 앞으로 드는 축)을 주로 쓰고 `hip_abduct_R`은 줄여서 테스트한다.

기준(baseline, abduct/hip/knee 전부 1.0): clearance 6.68cm, max tilt
6.85도, 최종 tilt 0.04도, 안 쓰러짐.

abduct_scale=0.4(-25->-10deg), hip_scale=2.5(10->25deg), knee_scale=1.0
(35deg 그대로 - 마칭 동작은 고관절 굴곡과 무릎 굴곡이 같이 가는 게
자연스러워서 무릎은 건드리지 않음).

**결과: 쓰러짐(t=4.30s, tilt 60.6도).** 리프트 윈도우가 끝나기도 전인
t=2.3s에 이미 tilt가 8.0도를 넘어섰고(기준은 같은 시점에 ~3~4도대),
한 번도 안 꺾이고 계속 악화되다가 쓰러졌다. 들어올린 높이 자체는
오히려 가장 컸다(18.89cm, 쓰러지는 과정에서 다리가 안 걸리고
휘청대며 더 올라간 것으로 보임 - 통제된 리프트가 아니다).

**결론: 이 로봇 구조에서는 고관절 전방굴곡(hip_R) 중심의 "마칭"
방식이 고관절 벌림(hip_abduct_R, 스탠스다리 리언과 결합) 중심의
기존 방식보다 명백히 나쁘다.** `mpc_knee_bias_test.py`(무릎 비중↑)와
같은 결론의 세 번째 독립 확인: 이 로봇에서 발 높이를 얻는 효율적인
메커니즘은 고관절 벌림/스탠스 리언이고, 다른 축(무릎, 전방굴곡)에
비중을 주면 더 빨리/더 심하게 불안정해진다. 원래 비율(abduct/hip/knee
모두 1.0)이 최종.
"""
import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, rollout, run_mpc

abduct_scale = 0.4
hip_scale = 2.5
knee_scale = 1.0

model = build_model(kp_scale=1.0, contact_soften=1.0)
qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
data0 = mujoco.MjData(model)
data0.qpos[:] = qpos_eq0
mujoco.mj_forward(model, data0)
base_z = data0.xpos[foot_R_id][2]
target_h = base_z + 0.08
print(f"abduct_scale={abduct_scale}(-25deg->{-25*abduct_scale:.1f}deg), "
      f"hip_scale={hip_scale}(10deg->{10*hip_scale:.1f}deg), knee_scale={knee_scale}(35deg->{35*knee_scale:.1f}deg)")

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
foot_h_traj = []
for k in range(qpos_traj.shape[0]):
    d.qpos[:] = qpos_traj[k]
    mujoco.mj_forward(model, d)
    foot_h_traj.append(d.xpos[foot_R_id][2])
max_clear = max(foot_h_traj) - base_z
k_peak = int(np.argmax(foot_h_traj))
print(f"achieved max foot clearance = {max_clear*100:.2f}cm at tick {k_peak} (t={k_peak*0.01:.2f}s)")

np.save("mpc_hipflex_us.npy", applied_us)
