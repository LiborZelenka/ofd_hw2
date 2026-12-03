"""ASSIGNMENT STEP 4 - feedforward from the estimated disturbance, and the optimal feedforward gain.

The step-3 loop gets one extra term in the control law:

    delta(k) = K (r - y(k)) - F x_hat(k|k),     F = [0, 0, K_ff, 0]   (task: scalar gain on d_hat)

Ideal cancellation k2 delta_ff + k3 d = 0 suggests K_ff = k3/k2 = 10. The OPTIMAL gain minimises the
steady-state mean square of the heading, E[alpha^2] (sinusoid + noise), computed exactly by
analysis.steady_state(). The general F = [0, 0, k_d, k_ddot] is the "two-gain" remark in the report.

Options used in the report:
  * delta_limit [rad]: rudder saturation (+-35 deg demo). The filter's time update is given the
    APPLIED (clipped) rudder, so its model of the ship stays correct.
  * omega (true wave) and omega_model (filter generator) may differ -> step 5.
"""
from collections import defaultdict

import numpy as np
from typing import cast

from scipy.optimize import OptimizeResult, minimize, minimize_scalar

from .analysis import steady_state
from .model import Params
from .step2_autopilot import ShipWithWaves, as_reference, measure, p_autopilot, to_arrays
from .step3_kalman_uio import log_estimates, uio_filter


def ff_vector(k_d: float = 0.0, k_ddot: float = 0.0) -> np.ndarray:
    """F = [0, 0, k_d, k_ddot]: feedforward gains on d_hat and d_dot_hat."""
    return np.array([0.0, 0.0, k_d, k_ddot])


def simulate_feedforward(p: Params, omega: float, F=None, T_end: float = 600.0, seed: int = 0,
                         noise: bool = True, d_amp: float = 1.0, r=0.0,
                         delta_limit: float | None = None, omega_model: float | None = None) -> dict:
    """Full loop: ship + P autopilot + UIO + feedforward. F=None means no feedforward.

    Returns the same signals as step3.simulate_with_observer()."""
    F = np.zeros(4) if F is None else np.asarray(F, float)
    ship = ShipWithWaves(p, omega, d_amp)
    kf = uio_filter(p, omega_model, d_amp)
    rng = np.random.default_rng(seed)
    r_of_t = as_reference(r)
    t = np.arange(int(round(T_end / p.Ts)) + 1) * p.Ts

    log = defaultdict(list)
    for tk in t:
        y = measure(ship, p, rng, noise)
        x_hat, P_hat, innov, S = kf.data_update(y)
        delta = p_autopilot(p, r_of_t(tk), y) - F @ x_hat           # P feedback + feedforward
        if delta_limit is not None:
            delta = float(np.clip(delta, -delta_limit, delta_limit))

        alpha, alpha_dot, d, d_dot = ship.z
        for name, val in (("alpha", alpha), ("alpha_dot", alpha_dot), ("d", d), ("d_dot", d_dot),
                          ("y", y), ("delta", delta)):
            log[name].append(val)
        log_estimates(log, x_hat, P_hat, innov, S)

        kf.time_update(x_hat, P_hat, delta)
        ship.step(delta)
    return to_arrays(log, t)


def optimal_ff(p: Params, omega_true: float | None = None, kind: str = "scalar",
               noise: bool = True, d_amp: float = 1.0, omega_model: float | None = None):
    """Feedforward gain minimising J(F) = E[alpha^2] in steady state. Returns (F, J).

    kind="scalar": F = [0, 0, K_ff, 0]  (main answer);  kind="vector": F = [0, 0, k_d, k_ddot].
    J is exactly quadratic in F (separation: the estimation error does not depend on the control,
    because the filter knows delta), so the numerical minimum is the global one."""
    om = p.omega_w if omega_true is None else omega_true

    def J(F):
        return steady_state(p, om, F, d_amp, noise, omega_model=omega_model)["alpha"]["ms"]

    if kind == "scalar":
        res = cast(OptimizeResult, minimize_scalar(lambda k: J(ff_vector(k)), bounds=(-5.0, 30.0),
                                                   method="bounded", options=dict(xatol=1e-8)))
        return ff_vector(res.x), res.fun
    res = minimize(lambda f: J(ff_vector(*f)), x0=[p.k3_over_k2, 0.0], method="Nelder-Mead",
                   options=dict(xatol=1e-9, fatol=1e-16, maxiter=4000))
    return ff_vector(*res.x), res.fun
