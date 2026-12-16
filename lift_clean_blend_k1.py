"""lift_clean_blend_k1.py
--------------------------
2026-12-16 핵심 발견: qpos_eq1(한발 자세)에서 qvel=0으로 시작해
제대로 재선형화한 K1(+ctrl0_1_full, 마스킹 없음)만으로 30~60초+
완벽하게 버틴다(80N push도 흡수, 초기 속도 섭동 0.5~0.7m/s까지
허용). "한발 평형점이 없다"는 2026-12-09 결론은 열린루프(ctrl=0)
얘기였을 뿐, 닫힌루프(K1)로는 안정화 가능하다.

그런데 2026-12-09의 "K0->K1 블렌드"(lift_cp_gated_widen_k1.py)는
실패했었다 - 이유를 다시 보면: (1) ctrl0_1을 ff-handled 액추에이터에서
마스킹해서 0으로 비웠고, (2) 그 자리에 기존 ff_weight/ff_arm/ff_knee/
ff_hip를 "따로" 더 더했고(이중 기전), (3) 블렌드 가중치 w를
PHASE1_END 이후 고정시간 램프로 CP게이팅과 분리했지만 여전히 기존
전이 스케줄(s1/s2) 위에 얹은 것이었다. 즉 "평형점이 없어서"가 아니라
"이중 기전이 서로 충돌해서"였을 가능성이 있다.

이 스크립트는 그 confound를 전부 제거한 가장 깨끗한 버전이다:
ff_* 기전을 아예 쓰지 않고, (qpos_eq0, ctrl0=0, K0) -> (qpos_eq1,
ctrl0_1_full, K1)을 순수 시간기반 램프 w(t)=min(1,t/T_blend) 하나로만
블렌드한다. CP게이팅도, 별도 ff도 없다.
"""
import math

import numpy as np
import mujoco

import common
from pelvis_width_test import widen_pelvis
from foot_offset_test import set_feet
from kp_kv_test import LEG_ACTUATORS, scale_kp_kv
from lift_cp_gated import foot_fz
from lift_cp_gated_widen_k1 import build_conservative_one_leg_qpos, build_ctrl0_full, linearize_at, blend_qpos


def run(model, K0, K1, ctrl0_1_full, qpos_eq0, qvel_eq0, qpos_eq1, qvel_eq1,
        ctrl_limits, n_sub, foot_red_id, foot_blue_id, T_blend, duration_s=60.0, verbose=False):
    nv = model.nv
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_eq0
    data.qvel[:] = qvel_eq0
    mujoco.mj_forward(model, data)

    fell_t = None
    sustained_liftoff_t = None
    liftoff_streak_start = None
    for tick in range(int(duration_s / 0.01)):
        t = data.time
        w = min(1.0, t / T_blend)
        qpos_ref = blend_qpos(qpos_eq0, qpos_eq1, w)
        qvel_ref = (1 - w) * qvel_eq0 + w * qvel_eq1
        K_blend = (1 - w) * K0 + w * K1
        ctrl0_blend = w * ctrl0_1_full

        for _ in range(n_sub):
            dq = np.zeros(nv)
            mujoco.mj_differentiatePos(model, dq, 1.0, qpos_ref, data.qpos)
            dv = data.qvel - qvel_ref
            x = np.concatenate([dq, dv])
            u = ctrl0_blend - K_blend @ x
            u = np.clip(u, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

        tilt = common.tilt_deg(data.qpos)
        fz_red = foot_fz(model, data, foot_red_id)
        if verbose and tick % 50 == 0:
            fz_blue = foot_fz(model, data, foot_blue_id)
            print(f"  t={data.time:5.2f} w={w:.2f} tilt={tilt:6.2f} fz_R={fz_red:7.1f} fz_L={fz_blue:7.1f}")
        if fz_red < 0.5:
            if liftoff_streak_start is None:
                liftoff_streak_start = t
            elif sustained_liftoff_t is None and t - liftoff_streak_start > 1.0:
                sustained_liftoff_t = liftoff_streak_start
        else:
            liftoff_streak_start = None
        if tilt > 55 and fell_t is None:
            fell_t = data.time
            if verbose:
                print(f"  >>> 쓰러짐! t={fell_t:.3f}")
            break
    return fell_t, sustained_liftoff_t, common.tilt_deg(data.qpos)


def main():
    model = common.load_model()
    widen_pelvis(model, 0.40)
    set_feet(model, 0.28, 0.16, 0.0)
    scale_kp_kv(model, LEG_ACTUATORS, 3.0)
    model.opt.timestep = 0.0005
    n_sub = round(0.01 / model.opt.timestep)
    nu = model.nu
    qpos_eq0, qvel_eq0 = common.find_equilibrium(model)
    A0, B0 = common.linearize(model, qpos_eq0, qvel_eq0)
    Q, R = common.build_cost_two_leg(model)
    R = R * 2.0
    K0 = common.solve_dare(A0, B0, Q, R)

    print("한발 평형점 계산 중...")
    qpos_eq1 = build_conservative_one_leg_qpos(model, qpos_eq0)
    qvel_eq1 = np.zeros_like(qvel_eq0)
    ctrl0_1_full = build_ctrl0_full(model, qpos_eq1)
    A1, B1 = linearize_at(model, qpos_eq1, qvel_eq1, ctrl0_1_full)
    K1 = common.solve_dare(A1, B1, Q, R)

    ctrl_limits = np.array([math.radians(30.0)] * nu)
    foot_red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_R")
    foot_blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_L")

    print("=== 순수 시간기반 블렌드(ff/CP게이팅 없음), T_blend 스윕 ===")
    for T_blend in [3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0]:
        fell, sustained, tilt_f = run(
            model, K0, K1, ctrl0_1_full, qpos_eq0, qvel_eq0, qpos_eq1, qvel_eq1,
            ctrl_limits, n_sub, foot_red_id, foot_blue_id, T_blend, duration_s=90.0, verbose=False)
        tag = "  <<< 안 쓰러짐!" if fell is None else ""
        print(f"  T_blend={T_blend:5.1f}s: fell={fell} sustained={sustained} tilt_f={tilt_f:.2f}{tag}")


if __name__ == "__main__":
    main()
