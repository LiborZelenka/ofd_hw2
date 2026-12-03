"""ASSIGNMENT STEP 3 - Kalman filter as an unknown-input observer (UIO) of the wave d.

Idea (slide 120 "coloured process noise", slide 151 "UIO"): the unknown input d is modelled by a
disturbance generator d'' = -omega_w^2 d + w_d and appended to the state, so the Kalman filter
estimates x = [alpha, alpha_dot, d, d_dot] from the heading measurement alone. The model matrices
A, B, C, Q, R come from model.kf_model() (exact ZOH + Van Loan); q_d is the tuning knob (design.py).

The filter only WATCHES the loop here: the rudder is still the plain P autopilot of step 2,
delta = K (r - y). Per sample k:

    y(k)        measurement (step 2)
    data update      x_hat(k|k)   = x_hat(k|k-1) + L(k) (y(k) - C x_hat(k|k-1))
    delta(k)    = K (r - y(k))                      (no feedforward yet -> step 4)
    time update      x_hat(k+1|k) = A x_hat(k|k) + B delta(k)
    ship        z(k+1) = Phi z(k) + Gamma delta(k)  (step 2)

The filter knows delta, so its estimation error does not depend on the controller.
"""
from collections import defaultdict

import numpy as np

from .kalman import KalmanFilter
from .model import Params, kf_model
from .step2_autopilot import ShipWithWaves, as_reference, measure, p_autopilot, to_arrays


def uio_filter(p: Params, omega_model: float | None = None, d_amp: float = 1.0) -> KalmanFilter:
    """Kalman filter whose disturbance generator runs at omega_model (default: nominal omega_w).

    Initial state x_hat(0|-1) = 0. Initial covariance P0: the heading is known to the sensor accuracy,
    the yaw rate roughly (std 0.01 rad/s), and the wave to about its amplitude d_amp (d and d_dot)."""
    A, B, C, Q, R = kf_model(p, omega_model)
    om = p.omega_w if omega_model is None else omega_model
    a = max(d_amp, 1e-3)
    P0 = np.diag([p.sigma_e ** 2, 1e-4, a ** 2, (a * om) ** 2])
    return KalmanFilter(A, B, C, Q, R, x0=np.zeros(4), P0=P0)


def process_noise_sampler(p: Params, omega: float):
    """Draw w ~ N(0, Q), Q = the filter's own discrete process-noise covariance at omega.

    Used for the consistency check: when the truth is driven by exactly the noise the filter assumes,
    the innovations must be white and NIS = E[eps^2 / S] = 1."""
    Q = kf_model(p, omega)[3]
    ev, V = np.linalg.eigh(Q)
    Q_sqrt = V @ np.diag(np.sqrt(np.clip(ev, 0.0, None)))     # Q = Q_sqrt Q_sqrt^T
    return lambda rng: Q_sqrt @ rng.standard_normal(4)


def log_estimates(log, x_hat, P_hat, innov, S):
    for name, val in (("d_hat", x_hat[2]), ("d_dot_hat", x_hat[3]), ("alpha_hat", x_hat[0]),
                      ("sd_d", np.sqrt(P_hat[2, 2])),       # filter's own std of the d estimate
                      ("innov", innov[0]), ("S", S[0, 0])):   # innovation and its predicted variance
        log[name].append(val)


def simulate_with_observer(p: Params, omega: float, T_end: float = 600.0, seed: int = 0,
                           noise: bool = True, d_amp: float = 1.0, r=0.0,
                           process_noise: bool = False, omega_model: float | None = None) -> dict:
    """Step-2 loop with the UIO running alongside. process_noise=True: consistency check (see above).

    Returns the step-2 signals plus d_hat, d_dot_hat, alpha_hat, sd_d, innov, S."""
    ship = ShipWithWaves(p, omega, d_amp)
    kf = uio_filter(p, omega_model, d_amp)
    draw_w = process_noise_sampler(p, omega) if process_noise else None
    rng = np.random.default_rng(seed)
    r_of_t = as_reference(r)
    t = np.arange(int(round(T_end / p.Ts)) + 1) * p.Ts

    log = defaultdict(list)
    for tk in t:
        y = measure(ship, p, rng, noise)
        x_hat, P_hat, innov, S = kf.data_update(y)            # x_hat(k|k), P(k|k)
        delta = p_autopilot(p, r_of_t(tk), y)

        alpha, alpha_dot, d, d_dot = ship.z
        for name, val in (("alpha", alpha), ("alpha_dot", alpha_dot), ("d", d), ("d_dot", d_dot),
                          ("y", y), ("delta", delta)):
            log[name].append(val)
        log_estimates(log, x_hat, P_hat, innov, S)

        kf.time_update(x_hat, P_hat, delta)                   # x_hat(k+1|k)
        ship.step(delta, draw_w(rng) if draw_w else None)
    return to_arrays(log, t)
