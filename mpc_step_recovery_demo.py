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
"""
import numpy as np

from ilqr_step_return import run_mpc

if __name__ == "__main__":
    applied_us, tilt_hist, fell_at = run_mpc(
        N_total=500, H=30, replan_every=10, n_iter_per_replan=5,
        lift_window_global=(130, 260), verbose=True)
    print("fell_at:", fell_at)
    print("tilt tail(마지막 10틱):", [round(t, 2) for t in tilt_hist[-10:]])
    print("max tilt:", max(tilt_hist))
    np.save("mpc_full_us.npy", applied_us)
