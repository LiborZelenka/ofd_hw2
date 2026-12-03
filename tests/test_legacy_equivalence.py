"""The split step modules must reproduce the original all-in-one hw2b/old/closed_loop.py bit for bit."""
import numpy as np
import pytest

from hw2b import analysis
from hw2b.old import closed_loop as old
from hw2b.step2_autopilot import simulate_autopilot
from hw2b.step3_kalman_uio import simulate_with_observer
from hw2b.step4_feedforward import ff_vector, optimal_ff, simulate_feedforward

F = ff_vector(9.99)


@pytest.mark.parametrize("new, kw, F_", [
    (simulate_autopilot, dict(T_end=80, noise=False, d_amp=0.0, r=1.0), None),
    (simulate_autopilot, dict(T_end=300, seed=1), None),
    (simulate_with_observer, dict(T_end=300, seed=3), None),
    (simulate_with_observer, dict(T_end=300, seed=7, process_noise=True), None),
    (simulate_feedforward, dict(T_end=300, seed=4), F),
    (simulate_feedforward, dict(T_end=300, seed=6, delta_limit=0.61), F),
    (simulate_feedforward, dict(T_end=300, seed=5, omega_model=0.1), F),
])
def test_simulations_identical(p, new, kw, F_):
    ref = old.simulate(p, p.omega_w, F_, **kw)
    got = new(p, p.omega_w, F_, **kw) if new is simulate_feedforward else new(p, p.omega_w, **kw)
    for k in got:
        assert np.array_equal(got[k], ref[k]), k


@pytest.mark.parametrize("kw", [dict(), dict(noise=False), dict(ff_true=True), dict(omega_model=0.15),
                                dict(d_amp=0.05)])
def test_steady_state_identical(p, kw):
    for om in (p.omega_w, 1.4 * p.omega_w):
        a, b = old.steady_state(p, om, F, **kw), analysis.steady_state(p, om, F, **kw)
        for o in ("alpha", "delta", "d_hat", "d_err"):
            assert a[o]["phasor"] == b[o]["phasor"] and a[o]["var"] == b[o]["var"]


@pytest.mark.parametrize("kind", ["scalar", "vector"])
def test_optimal_ff_identical(p, kind):
    (Fa, Ja), (Fb, Jb) = old.optimal_ff(p, kind=kind), optimal_ff(p, kind=kind)
    assert np.array_equal(Fa, Fb) and Ja == Jb
