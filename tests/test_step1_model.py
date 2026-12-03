"""Step 1: parameter choice and the exact discretisation (hw2b/model.py)."""
from typing import cast

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm
from scipy.signal import cont2discrete

from hw2b.model import augmented_ct, c2d_zoh, dop_tf, kf_model, ship_ct, van_loan
from hw2b.step2_autopilot import simulate_autopilot


def test_parameters(p):
    assert p.k1 == pytest.approx(0.2)
    assert p.k2 == pytest.approx(0.005)
    assert p.k3 == pytest.approx(10 * p.k2)
    assert p.omega_w == pytest.approx(2 * np.pi / 30)


def test_closed_loop_is_double_time_constant(p):
    """K k2 / (s^2 + k1 s + K k2) must equal 1 / (1 + tau s)^2 for every s."""
    assert np.roots([1, p.k1, p.K * p.k2]) == pytest.approx([-1 / p.tau, -1 / p.tau], abs=1e-7)
    for s in (0.01j, 0.1 + 0.3j, 2.0, -0.05 + 1j):
        assert p.K * p.k2 / (s ** 2 + p.k1 * s + p.K * p.k2) == pytest.approx(1 / (1 + p.tau * s) ** 2)


def test_zoh_matches_scipy(p):
    A, B, E = ship_ct(p)
    Bu = np.hstack([B, E])
    Phi, Gam = c2d_zoh(A, Bu, p.Ts)
    ref = cast(tuple, cont2discrete((A, Bu, np.eye(2), np.zeros((2, 2))), p.Ts, method="zoh"))
    assert Phi == pytest.approx(ref[0], abs=1e-14)
    assert Gam == pytest.approx(ref[1], abs=1e-14)


def test_van_loan_matches_slide_109_integral(p):
    """Q = int_0^Ts e^{A v} G Qc G^T e^{A^T v} dv (slide 109, synchronous sampling eps = 0)."""
    Ac, _, G, Qc = augmented_ct(p, p.omega_w)
    GQG = G @ Qc @ G.T
    Phi, Q = van_loan(Ac, GQG, p.Ts)
    Q_int, _ = quad_vec(lambda v: expm(Ac * v) @ GQG @ expm(Ac * v).T, 0.0, p.Ts, epsabs=1e-16, epsrel=1e-12)
    assert Phi == pytest.approx(expm(Ac * p.Ts), abs=1e-13)
    assert Q == pytest.approx(Q_int, rel=1e-8, abs=1e-20)
    assert np.all(np.linalg.eigvalsh(Q) >= -1e-18)            # a covariance


def test_kf_model_measurement(p):
    _, _, C, _, R = kf_model(p)
    assert C.tolist() == [[1.0, 0.0, 0.0, 0.0]]                # heading only; D = 0, S = 0
    assert R[0, 0] == pytest.approx(p.sigma_e ** 2)


def test_d_operator_tf(p):
    """a(d) = (1 - d)(1 - e^{-k1 Ts} d): an integrator and the yaw-damping pole."""
    A, B, _ = ship_ct(p)
    Phi, Gam = c2d_zoh(A, B, p.Ts)
    b, a = dop_tf(Phi, Gam, np.array([[1.0, 0.0]]))
    e = np.exp(-p.k1 * p.Ts)
    assert a.ravel() == pytest.approx([1, -(1 + e), e], abs=1e-12)
    # check the TF against a direct simulation of the state-space model (random rudder)
    rng = np.random.default_rng(0)
    u = rng.standard_normal(50)
    x, y_ss = np.zeros(2), []
    for uk in u:
        y_ss.append(x[0])
        x = Phi @ x + Gam[:, 0] * uk
    y_tf = np.zeros(50)            # a(d) y = b(d) u, d = delay operator
    for k in range(50):
        y_tf[k] = sum(b[i] * u[k - i] for i in range(len(b)) if k - i >= 0) \
            - sum(a.ravel()[i] * y_tf[k - i] for i in range(1, 3) if k - i >= 0)
    assert y_tf == pytest.approx(np.array(y_ss), abs=1e-12)


def test_sampled_step_response_matches_target(p):
    v = simulate_autopilot(p, p.omega_w, T_end=200, noise=False, d_amp=0.0, r=1.0)
    t = v["t"]
    target = 1 - (1 + t / p.tau) * np.exp(-t / p.tau)
    assert np.max(np.abs(v["alpha"] - target)) < 0.01         # Ts = 0.5 s << tau = 10 s
    assert v["alpha"][-1] == pytest.approx(1.0, abs=1e-6)       # integrating ship: no steady-state error
