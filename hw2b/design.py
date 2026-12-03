"""Design rule for the Kalman-filter tuning q_d (PSD of the noise driving the disturbance generator).

The true disturbance is a deterministic sinusoid, so q_d is a tuning knob, not a known covariance:
  * larger q_d  -> faster/more robust disturbance tracking (task 5), but noisier d_hat;
  * the feedforward gain K_ff ~ k3/k2 = 10 amplifies the d_hat noise tenfold into the rudder.
Rule: the rudder-noise std with feedforward must not exceed a cap (Params.rudder_noise_cap_deg);
since the worst-case rms heading over {0.7, 1, 1.4} omega_w decreases monotonically with q_d,
the optimum under the cap is the largest admissible q_d, i.e. the q_d that hits the cap.
"""
import dataclasses as dc
from typing import cast

import numpy as np
from scipy.optimize import brentq

from .analysis import steady_state
from .step4_feedforward import ff_vector, optimal_ff
from .model import Params

TEST_RATIOS = (0.7, 1.0, 1.4)


def root(f, a: float, b: float) -> float:
    """Root of f in [a, b] (Brent), to 1e-5 in log10 q_d."""
    return cast(float, brentq(f, a, b, xtol=1e-5))


def rudder_noise_sd(p: Params, q_d: float) -> float:
    """Steady-state std [rad] of the rudder noise at omega_w with the optimal scalar FF gain."""
    pq = dc.replace(p, q_d=q_d)
    F, _ = optimal_ff(pq)
    return float(np.sqrt(steady_state(pq, pq.omega_w, F)["delta"]["var"]))


def worst_rms(p: Params, q_d: float, F=None) -> float:
    pq = dc.replace(p, q_d=q_d)
    F = optimal_ff(pq)[0] if F is None else F
    return max(float(np.sqrt(steady_state(pq, r * pq.omega_w, F)["alpha"]["ms"])) for r in TEST_RATIOS)


def design_qd(p: Params, cap_deg: float | None = None) -> float:
    """Largest q_d whose FF rudder-noise std equals the cap."""
    cap = np.radians(p.rudder_noise_cap_deg if cap_deg is None else cap_deg)
    lq = root(lambda x: rudder_noise_sd(p, 10 ** x) - cap, -10.0, 0.0)
    return float(10 ** lq)


def ff_harm_threshold(p: Params, ratio: float, K_ff: float | None = None) -> float:
    """q_d above which FF (gain K_ff, default k3/k2) no longer increases rms alpha when the true wave
    frequency is ratio*omega_w and the KF generator stays at omega_w (task 5, reading a)."""
    K = p.k3_over_k2 if K_ff is None else K_ff

    def harm(x):
        pq = dc.replace(p, q_d=10 ** x)
        om = ratio * pq.omega_w
        return (np.sqrt(steady_state(pq, om, ff_vector(K))["alpha"]["ms"])
                - np.sqrt(steady_state(pq, om, np.zeros(4))["alpha"]["ms"]))

    grid = np.linspace(-9.0, -1.0, 33)
    vals = np.array([harm(x) for x in grid])
    last_bad = np.where(vals > 0)[0]
    if len(last_bad) == 0:
        return 0.0
    i = last_bad.max()
    if i == len(grid) - 1:
        return np.inf
    return float(10 ** root(harm, grid[i], grid[i + 1]))
