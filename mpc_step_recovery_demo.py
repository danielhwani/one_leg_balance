"""mpc_step_recovery_demo.py
-----------------------------
오늘(2026-11-30) iLQR 하나로 통째로(N=400) 풀어서 쓰는 방식은 전부
막혔다: 뻣뻣한(kp=150) 다리 액추에이터 때문에 역방향 패스가 발산하고,
완화된(kp_scale<1) 모델에서 찾은 좋은 궤적을 다시 뻣뻣한 모델로
연속법(continuation)으로 옮기는 것도 kp=0.3->0.35 첫 단계부터 깨졌다
(완화<->실제 모델 사이의 민감도 간극이 연속법으로 메울 수 없을 만큼
가파름).

MPC(수용 호라이즌 재계획)로 그 간극 자체를 우회했다: 처음부터 끝까지
실제(뻣뻣한) 모델 위에서, 매 replan_every틱(0.1초)마다 "진짜 현재
상태"에서 짧은 호라이즌(H=0.3초)만 다시 최적화하고 그 중 일부만
적용한다. 효과가 있었던 두 번째 핵심 수정: 리프트 윈도우가 끝난
뒤(디센트 단계)에는 목표를 "원래 웜스타트가 그 시점에 있으려던
자세"(그 자체가 결국 쓰러지는 궤적)가 아니라 "실제로 다시 서있는
자세(qpos_eq0)"로 바꿔야 한다 - 안 그러면 MPC가 쓰러지는 방향으로
계속 끌려간다 (run_mpc의 restand_start 로직).

결과: 전체 사이클(서있기->한발 들기->내리기->다시 서기, 5초)을
쓰러지지 않고 완주. 최대 tilt 10.3도(리프트~디센트 전환부), 종료
시점 tilt 0.02도 - 완전히 다시 똑바로 섰다. 오늘 시도한 모든
접근(고정 K TV-LQR, 완화모델 iLQR+연속법) 중 처음으로 성공한 경우.

**2026-12-01 갱신 - 들어올리는 높이를 키움, 더 안정적으로.** 사용자가
뷰어로 보고 "들어올리는 높이가 부족하다"고 지적 - 기본 `foot_target_h`
(+10cm)는 실제로 몇 cm밖에 못 들었다("쓰러지지 않기" 비용이 "높이"
비용보다 훨씬 무거워서 최소한만 드는 쪽으로 수렴). `foot_target_h`만
올려선 거의 효과가 없었고(15/20cm를 줘도 실제 3~4cm), 비용 가중치
`w_foot`(기본 3000)을 올려야 실제로 더 든다는 걸 확인 - 다만 목표를
과하게(20cm) 잡은 채로 w_foot을 세게(30000) 주면 "진짜 깊은 외발
지지" 모드로 넘어가면서 오히려 쓰러짐(사람은 팔 없이도 살짝 드는 게
쉬운데, 20cm는 애초에 과한 목표였다는 사용자의 지적이 맞았다). 목표
자체를 현실적으로 낮추고(+8cm) w_foot을 세게(30000) 주면 비용이
8cm에서 이미 0이 돼서 더 깊이 들 유인이 없어짐 - **실제 달성
6.68cm, 최대 tilt 6.85도(원래 10cm 설정의 10.3도보다도 낮음), 종료
tilt 0.04도로 완전 복귀.** 지금까지 나온 모든 성공 사례 중 가장 많이
들면서 동시에 가장 안정적인 설정. `foot_target_h`/`w_foot`를
직접 튜닝해 찾은 이 조합(target_h=+8cm, w_foot=30000)을 기본값으로
갱신.
"""
import numpy as np
import mujoco

import common
from ilqr_step_return import build_model, run_mpc

if __name__ == "__main__":
    model = build_model(kp_scale=1.0, contact_soften=1.0)
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    foot_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    data0 = mujoco.MjData(model)
    data0.qpos[:] = qpos_eq0
    mujoco.mj_forward(model, data0)
    foot_target_h = data0.xpos[foot_R_id][2] + 0.08  # 8cm 들기 - 20cm는 과했음(아래 docstring 참고)

    applied_us, tilt_hist, fell_at = run_mpc(
        N_total=500, H=30, replan_every=10, n_iter_per_replan=5,
        lift_window_global=(130, 260), foot_target_h=foot_target_h, w_foot=30000.0,
        verbose=True)
    print("fell_at:", fell_at)
    print("tilt tail(마지막 10틱):", [round(t, 2) for t in tilt_hist[-10:]])
    print("max tilt:", max(tilt_hist))
    np.save("mpc_full_us.npy", applied_us)
