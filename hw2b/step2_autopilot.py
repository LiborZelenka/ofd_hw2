"""ASSIGNMENT STEP 2 - ship + sampled P autopilot under the wave d = sin(omega t). No observer yet.

(Step 1 - parameters k1, k2, k3 and the exact discretisation - lives in model.py. The step-1 step
response is simulated with simulate_autopilot() below, with r = 1 and no wave.)

What happens at every sample k (period Ts):

    y(k)     = alpha(k) + e(k)            heading measurement, e ~ N(0, sigma_e^2)
    delta(k) = K (r(k) - y(k))            P autopilot; the rudder is held over the sample (ZOH)
    z(k+1)   = Phi z(k) + Gamma delta(k)  exact discretisation of ship + wave generator

The "truth" state is z = [alpha, alpha_dot, d, d_dot]. The wave d is produced by the harmonic
oscillator d'' = -omega^2 d, started at d(0) = 0, d_dot(0) = d_amp*omega, so d(t) = d_amp sin(omega t)
exactly at the sampling instants.

The pieces defined here (ShipWithWaves, measure, as_reference) are reused by steps 3 and 4.
"""
from collections import defaultdict

import numpy as np

from .model import Params, truth_model


class ShipWithWaves:
    """The real world: ship + wave generator, z = [alpha, alpha_dot, d, d_dot]."""

    def __init__(self, p: Params, omega: float, d_amp: float = 1.0):
        self.Phi, self.Gam = truth_model(p, omega)          # exact ZOH discretisation (model.py)
        self.z = np.array([0.0, 0.0, 0.0, d_amp * omega])    # d(t) = d_amp sin(omega t)

    @property
    def alpha(self) -> float:
        return self.z[0]

    def step(self, delta: float, w=None):
        """Advance one sample with rudder delta held constant. w = optional process noise (step 3)."""
        self.z = self.Phi @ self.z + self.Gam[:, 0] * delta
        if w is not None:
            self.z = self.z + w


def measure(ship: ShipWithWaves, p: Params, rng, noise: bool) -> float:
    """Heading sensor: y = alpha + e."""
    e = p.sigma_e * rng.standard_normal() if noise else 0.0
    return ship.alpha + e


def as_reference(r):
    """Reference course r: a constant or a function r(t)."""
    return r if callable(r) else (lambda _t: r)


def p_autopilot(p: Params, r: float, y: float) -> float:
    """The given proportional controller delta = K (r - y)."""
    return p.K * (r - y)


def to_arrays(log: dict, t) -> dict:
    out = {name: np.array(values) for name, values in log.items()}
    out["t"] = t
    return out


def simulate_autopilot(p: Params, omega: float, T_end: float = 600.0, seed: int = 0,
                       noise: bool = True, d_amp: float = 1.0, r=0.0) -> dict:
    """Ship + P autopilot. Returns time series t, alpha, alpha_dot, d, d_dot, y, delta."""
    ship = ShipWithWaves(p, omega, d_amp)
    rng = np.random.default_rng(seed)
    r_of_t = as_reference(r)
    t = np.arange(int(round(T_end / p.Ts)) + 1) * p.Ts

    log = defaultdict(list)
    for tk in t:
        y = measure(ship, p, rng, noise)
        delta = p_autopilot(p, r_of_t(tk), y)

        alpha, alpha_dot, d, d_dot = ship.z
        for name, val in (("alpha", alpha), ("alpha_dot", alpha_dot), ("d", d), ("d_dot", d_dot),
                          ("y", y), ("delta", delta)):
            log[name].append(val)

        ship.step(delta)
    return to_arrays(log, t)
