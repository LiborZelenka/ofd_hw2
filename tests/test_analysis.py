"""Independent check of hw2b/analysis.py: the closed-loop matrices are derived by hand there, so here the
same loop is written out step by step (truth + steady-state KF + control law) and compared with
  * the phasor (sinusoid amplitude/phase), via a long noise-free run, and
  * the Lyapunov variance, via the impulse response from e:  var = sigma_e^2 * sum_k h_k^2.
"""
import numpy as np
import pytest

from conftest import sine_fit
from hw2b.analysis import closed_loop_matrices, steady_state
from hw2b.kalman import steady_state_gain
from hw2b.model import kf_model, truth_model
from hw2b.step4_feedforward import ff_vector

CASES = [  # (omega_true / omega_w, omega_model / omega_w or None, F, ff_true)
    (1.0, None, ff_vector(0.0), False),
    (1.0, None, ff_vector(9.99), False),
    (1.0, None, ff_vector(10.0, 2.5), False),
    (1.4, None, ff_vector(9.99), False),
    (1.0, 0.7, ff_vector(9.99), False),
    (0.7, None, ff_vector(10.0), True),
]


def brute_force(p, om_t, om_m, F, ff_true, n, d_amp, e_seq):
    Phi, Gam = truth_model(p, om_t)
    A, B, C, Q, R = kf_model(p, om_m)
    L = steady_state_gain(A, C, Q, R)[0][:, 0]
    z = np.array([0.0, 0.0, 0.0, d_amp * om_t])
    x_pred = np.zeros(4)
    out = {k: np.zeros(n) for k in ("alpha", "delta", "d_hat")}
    for k in range(n):
        y = z[0] + e_seq[k]
        x_hat = x_pred + L * (y - x_pred[0])
        delta = -p.K * y - (F[2:] @ z[2:] if ff_true else F @ x_hat)
        out["alpha"][k], out["delta"][k], out["d_hat"][k] = z[0], delta, x_hat[2]
        x_pred = A @ x_hat + B[:, 0] * delta
        z = Phi @ z + Gam[:, 0] * delta
    return out


@pytest.mark.parametrize("rt, rm, F, ff_true", CASES)
def test_phasor_matches_brute_force(p, rt, rm, F, ff_true):
    om_t = rt * p.omega_w
    om_m = None if rm is None else rm * p.omega_w
    n = 8000
    v = brute_force(p, om_t, om_m, F, ff_true, n, 1.0, np.zeros(n))
    t = np.arange(n) * p.Ts
    ss = steady_state(p, om_t, F, noise=False, ff_true=ff_true, omega_model=om_m)
    m = t > 3000
    for name in ("alpha", "delta", "d_hat"):
        amp, phase, resid = sine_fit(t[m], v[name][m], om_t)
        assert amp == pytest.approx(ss[name]["amp"], rel=1e-6, abs=1e-12)
        assert resid < 1e-8 * max(amp, 1e-3)


@pytest.mark.parametrize("rt, rm, F, ff_true", CASES)
def test_lyapunov_matches_impulse_response(p, rt, rm, F, ff_true):
    om_t = rt * p.omega_w
    om_m = None if rm is None else rm * p.omega_w
    n = 8000
    e = np.zeros(n)
    e[0] = 1.0
    h = brute_force(p, om_t, om_m, F, ff_true, n, 0.0, e)
    ss = steady_state(p, om_t, F, ff_true=ff_true, omega_model=om_m)
    for name in ("alpha", "delta", "d_hat"):
        assert p.sigma_e ** 2 * np.sum(h[name] ** 2) == pytest.approx(ss[name]["var"], rel=1e-8)


def test_separation_poles_do_not_depend_on_feedforward(p):
    """Closed-loop poles = sampled P-loop poles + KF error poles (A - A L C), whatever F is:
    the feedforward acts on the estimate of a state the controller cannot influence."""
    Phi, Gam = truth_model(p, p.omega_w)
    A, B, C, Q, R = kf_model(p)
    L = steady_state_gain(A, C, Q, R)[0]
    expected = np.sort_complex(np.concatenate([
        np.linalg.eigvals(Phi[:2, :2] - p.K * Gam[:2] @ np.array([[1.0, 0.0]])),
        np.linalg.eigvals(A - A @ L @ C)]))
    for F in (ff_vector(0.0), ff_vector(9.99), ff_vector(10.0, 2.5), ff_vector(-50.0, 30.0)):
        Acl = closed_loop_matrices(p, p.omega_w, F)[0]
        assert np.sort_complex(np.linalg.eigvals(Acl)) == pytest.approx(expected, abs=1e-9)


def test_unstable_loop_is_rejected(p):
    """With L = 0 the 'filter' runs open loop: the generator poles on the unit circle are not damped."""
    with pytest.raises(ValueError, match="unstable"):
        steady_state(p, p.omega_w, ff_vector(9.99), L=np.zeros((4, 1)))
