"""Step 2: ship + sampled P autopilot under d = sin(omega_w t) (hw2b/step2_autopilot.py)."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from conftest import sine_fit
from hw2b.analysis import steady_state
from hw2b.step2_autopilot import ShipWithWaves, simulate_autopilot


def test_wave_is_exact_sine(p):
    v = simulate_autopilot(p, p.omega_w, T_end=300, noise=False)
    assert v["d"] == pytest.approx(np.sin(p.omega_w * v["t"]), abs=1e-10)


def test_truth_matches_continuous_ode(p):
    """Discrete truth vs. integrating alpha'' = -k1 alpha' + k2 delta + k3 sin(wt) with ZOH rudder.
    Confirms the wave acts continuously (it is NOT zero-order held) and the rudder is."""
    rng = np.random.default_rng(1)
    deltas = rng.uniform(-0.5, 0.5, 40)
    ship, om = ShipWithWaves(p, p.omega_w), p.omega_w
    x, z_disc = np.zeros(2), [ship.z[:2].copy()]
    for k, dk in enumerate(deltas):
        ship.step(dk)
        z_disc.append(ship.z[:2].copy())
        sol = solve_ivp(lambda t, s: [s[1], -p.k1 * s[1] + p.k2 * dk + p.k3 * np.sin(om * t)],
                        (k * p.Ts, (k + 1) * p.Ts), x, rtol=1e-12, atol=1e-14)
        x = sol.y[:, -1]
        assert x == pytest.approx(z_disc[-1], abs=1e-9)


def test_controller_is_sampled_p(p):
    v = simulate_autopilot(p, p.omega_w, T_end=100, seed=2, r=0.2)
    assert v["delta"] == pytest.approx(p.K * (0.2 - v["y"]), abs=1e-15)
    assert np.std(v["y"] - v["alpha"]) == pytest.approx(p.sigma_e, rel=0.15)


def test_constant_reference_superposition(p):
    """Linear loop: response(r, d) = response(r, 0) + response(0, d); a constant r is tracked exactly."""
    both = simulate_autopilot(p, p.omega_w, T_end=300, noise=False, r=0.3)
    wave = simulate_autopilot(p, p.omega_w, T_end=300, noise=False, r=0.0)
    ref = simulate_autopilot(p, p.omega_w, T_end=300, noise=False, r=0.3, d_amp=0.0)
    assert both["alpha"] == pytest.approx(wave["alpha"] + ref["alpha"], abs=1e-12)
    assert ref["alpha"][-1] == pytest.approx(0.3, abs=1e-6)


def test_simulation_matches_exact_steady_state(p):
    v = simulate_autopilot(p, p.omega_w, T_end=600, noise=False)
    m = v["t"] > 300
    amp, _, resid = sine_fit(v["t"][m], v["alpha"][m], p.omega_w)
    ss = steady_state(p, p.omega_w, np.zeros(4), noise=False)
    assert amp == pytest.approx(ss["alpha"]["amp"], rel=1e-6)
    assert resid < 1e-6


def test_close_to_continuous_frequency_response(p):
    """The sampled loop is close to the continuous one, |k3 / (s^2 + k1 s + K k2)| at s = j omega_w."""
    s = 1j * p.omega_w
    G = abs(p.k3 / (s ** 2 + p.k1 * s + p.K * p.k2))
    assert steady_state(p, p.omega_w, np.zeros(4))["alpha"]["amp"] == pytest.approx(G, rel=0.02)


def test_autopilot_amplifies_the_wave(p):
    """omega_w is above the loop bandwidth 1/tau: |S(j omega)| > 1 at 0.7, 1, 1.4 omega_w (report Task 2)."""
    for r in (0.7, 1.0, 1.4):
        s = 1j * r * p.omega_w
        assert abs(s * (s + p.k1) / (s ** 2 + p.k1 * s + p.K * p.k2)) > 1.0
