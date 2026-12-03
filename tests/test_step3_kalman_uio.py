"""Step 3: Kalman filter as an unknown-input observer (hw2b/step3_kalman_uio.py, kalman.py, design.py)."""
import dataclasses as dc

import numpy as np
import pytest

from conftest import rms
from hw2b.analysis import steady_state
from hw2b.design import rudder_noise_sd
from hw2b.kalman import KalmanFilter, observability_rank, steady_state_gain
from hw2b.model import kf_model
from hw2b.step2_autopilot import simulate_autopilot
from hw2b.step3_kalman_uio import simulate_with_observer, uio_filter


def test_augmented_model_is_observable(p):
    A, _, C, _, _ = kf_model(p)
    assert observability_rank(A, C) == 4


def test_kf_equations_match_slides_113_114(p):
    A, B, C, Q, R = kf_model(p)
    rng = np.random.default_rng(0)
    M = rng.standard_normal((4, 4))
    P = M @ M.T + np.eye(4) * 1e-3
    x = rng.standard_normal(4)
    kf = KalmanFilter(A, B, C, Q, R, x0=x, P0=P)
    y, u = 0.3, -0.2
    xf, Pf, eps, S = kf.data_update(y)
    L = P @ C.T @ np.linalg.inv(C @ P @ C.T + R)
    assert xf == pytest.approx(x + (L @ (y - C @ x)).ravel(), abs=1e-12)
    assert Pf == pytest.approx(P - P @ C.T @ np.linalg.inv(C @ P @ C.T + R) @ C @ P, abs=1e-12)
    assert S[0, 0] == pytest.approx((C @ P @ C.T + R)[0, 0])
    kf.time_update(xf, Pf, u)
    assert kf.x == pytest.approx(A @ xf + B[:, 0] * u, abs=1e-12)
    assert kf.P == pytest.approx(A @ Pf @ A.T + Q, abs=1e-12)


def test_time_varying_P_converges_to_riccati(p):
    kf = uio_filter(p)
    for _ in range(2000):                       # P does not depend on the data
        xf, Pf, _, _ = kf.data_update(0.0)
        kf.time_update(xf, Pf, 0.0)
    A, _, C, Q, R = kf_model(p)
    _, P_inf, _ = steady_state_gain(A, C, Q, R)
    assert kf.P == pytest.approx(P_inf, rel=1e-6, abs=1e-14)


def test_observer_does_not_change_the_p_loop(p):
    a = simulate_autopilot(p, p.omega_w, T_end=200, seed=9)
    b = simulate_with_observer(p, p.omega_w, T_end=200, seed=9)
    for k in ("alpha", "delta", "y", "d"):
        assert np.array_equal(a[k], b[k])


def test_exact_estimate_at_known_frequency(p):
    """Internal-model principle: with the right generator, the noise-free estimate converges to d exactly."""
    v = simulate_with_observer(p, p.omega_w, T_end=600, noise=False)
    m = v["t"] > 400
    assert np.max(np.abs(v["d_hat"][m] - v["d"][m])) < 1e-6
    H = (lambda s: s["d_hat"]["phasor"] / s["d_phasor"])(steady_state(p, p.omega_w, np.zeros(4), noise=False))
    assert H == pytest.approx(1.0, abs=1e-9)


def test_consistency_with_matched_noise(p):
    """Truth driven by the filter's own Q, R: innovations white, NIS = 1, error = filter's sigma (slides 118-119)."""
    v = simulate_with_observer(p, p.omega_w, T_end=6000, seed=11, process_noise=True)
    m = v["t"] > 1000
    eps = v["innov"][m]
    assert np.mean(eps ** 2 / v["S"][m]) == pytest.approx(1.0, abs=0.07)
    rho = np.array([np.sum(eps[k:] * eps[:len(eps) - k]) for k in range(1, 21)]) / np.sum(eps ** 2)
    assert np.sum(np.abs(rho) > 1.96 / np.sqrt(len(eps))) <= 3          # ~1 of 20 expected
    assert rms((v["d"] - v["d_hat"])[m]) == pytest.approx(np.mean(v["sd_d"][m]), rel=0.15)


def test_estimation_error_sim_vs_analysis(p):
    v = simulate_with_observer(p, p.omega_w, T_end=6000, seed=3)
    m = v["t"] > 1000
    ss = steady_state(p, p.omega_w, np.zeros(4))
    assert rms((v["d_hat"] - v["d"])[m]) == pytest.approx(np.sqrt(ss["d_err"]["ms"]), rel=0.10)


def test_design_q_d_hits_rudder_cap(p):
    assert np.degrees(rudder_noise_sd(p, p.q_d)) == pytest.approx(p.rudder_noise_cap_deg, abs=0.01)


def test_larger_q_d_is_faster_but_noisier(p):
    """The trade-off q_d controls: bigger q_d -> faster filter poles, more d_hat noise."""
    slow = []
    sd = []
    for qd in (1e-7, p.q_d, 1e-4):
        pq = dc.replace(p, q_d=qd)
        A, _, C, Q, R = kf_model(pq)
        L, _, _ = steady_state_gain(A, C, Q, R)
        slow.append(np.max(np.abs(np.linalg.eigvals(A - A @ L @ C))))
        sd.append(np.sqrt(steady_state(pq, p.omega_w, np.zeros(4))["d_hat"]["var"]))
    assert slow[0] > slow[1] > slow[2]
    assert sd[0] < sd[1] < sd[2]


def test_default_q_d_is_the_design_value():
    """Params() must carry the designed q_d, so the step modules give report numbers out of the box.
    If this fails after changing a parameter, update the q_d default in model.py to design_qd(Params())."""
    from hw2b.design import design_qd
    from hw2b.model import Params
    p0 = Params()
    assert p0.q_d == pytest.approx(design_qd(p0), rel=1e-9)
