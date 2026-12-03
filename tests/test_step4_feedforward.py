"""Step 4: feedforward from d_hat and the optimal gain (hw2b/step4_feedforward.py)."""
import numpy as np
import pytest

from conftest import rms
from hw2b.analysis import steady_state
from hw2b.step3_kalman_uio import simulate_with_observer
from hw2b.step4_feedforward import ff_vector, optimal_ff, simulate_feedforward


@pytest.fixture(scope="module")
def opt(p):
    return optimal_ff(p)


def J(p, k, **kw):
    return steady_state(p, p.omega_w, ff_vector(k), **kw)["alpha"]["ms"]


def test_control_law(p, opt):
    F = opt[0]
    v = simulate_feedforward(p, p.omega_w, F, T_end=100, seed=1)
    assert v["delta"] == pytest.approx(-p.K * v["y"] - F[2] * v["d_hat"], abs=1e-12)


def test_no_ff_equals_step3(p):
    a = simulate_with_observer(p, p.omega_w, T_end=200, seed=5)
    b = simulate_feedforward(p, p.omega_w, None, T_end=200, seed=5)
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_optimal_gain_is_the_minimum(p, opt):
    F, Jopt = opt
    k = F[2]
    assert Jopt == pytest.approx(J(p, k))
    assert J(p, k - 0.05) > Jopt and J(p, k + 0.05) > Jopt
    # J is exactly quadratic in the gain -> the local minimum is the global one
    ks = np.linspace(0, 16, 9)
    c = np.polyfit(ks, [J(p, x) for x in ks], 2)
    assert np.max(np.abs(np.polyval(c, ks) - [J(p, x) for x in ks])) < 1e-12 * max(J(p, x) for x in ks) + 1e-15
    assert -c[1] / (2 * c[0]) == pytest.approx(k, abs=1e-6)


def test_optimal_gain_near_ideal_cancellation(p, opt):
    """k2 delta_ff + k3 d = 0  ->  K_ff = k3/k2 = 10; ZOH delay makes the optimum slightly lower."""
    k = opt[0][2]
    assert k == pytest.approx(p.k3 / p.k2, abs=0.05)
    assert k < p.k3 / p.k2


def test_ff_strongly_reduces_heading_error(p, opt):
    no_ff = np.sqrt(J(p, 0.0))
    assert np.sqrt(opt[1]) < 0.1 * no_ff


def test_two_gain_law_is_better(p, opt):
    Fv, Jv = optimal_ff(p, kind="vector")
    assert Jv < opt[1]
    assert Fv[3] == pytest.approx(p.k3 / p.k2 * p.Ts / 2, rel=0.1)     # compensates the half-sample ZOH lag


def test_ideal_ff_on_true_d_only_leaves_zoh_residual(p):
    ideal = steady_state(p, p.omega_w, ff_vector(10.0), noise=False, ff_true=True)["alpha"]["amp"]
    no_ff = steady_state(p, p.omega_w, np.zeros(4), noise=False)["alpha"]["amp"]
    assert ideal < 0.06 * no_ff


def test_simulation_matches_analysis(p, opt):
    F = opt[0]
    for seed in (4, 7):
        v = simulate_feedforward(p, p.omega_w, F, T_end=3000, seed=seed)
        m = v["t"] > 600
        assert rms(v["alpha"][m]) == pytest.approx(np.sqrt(opt[1]), rel=0.10)


def test_rudder_limit_and_filter_sees_applied_rudder(p, opt):
    lim = np.radians(35.0)
    v = simulate_feedforward(p, p.omega_w, opt[0], T_end=900, seed=6, delta_limit=lim)
    m = v["t"] > 600
    assert np.max(np.abs(v["delta"])) <= lim + 1e-15
    assert np.mean(np.abs(v["delta"][m]) >= lim - 1e-12) > 0.3       # heavily saturated at |d| = 1 ...
    assert rms((v["d"] - v["d_hat"])[m]) < 0.02                       # ... yet the estimate stays good
