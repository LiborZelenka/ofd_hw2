"""Ship model, disturbance generator and their exact discretisation.

Continuous-time ship (task statement):
    alpha'' = -k1 alpha' + k2 delta + k3 d
State x = [alpha, alpha_dot]. Disturbance generator (harmonic oscillator):
    d'' = -omega^2 d (+ w),   w_d = [d, d_dot]
Augmented state z = [alpha, alpha_dot, d, d_dot]  (slide 120: coloured process
noise -> augment the state with the noise-shaping filter).
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class Params:
    tau: float = 10.0          # desired double time constant [s]
    K: float = 2.0             # proportional autopilot gain [-]
    Tw: float = 30.0           # nominal wave period [s]
    Ts: float = 0.5            # sampling period [s]
    sigma_e: float = 0.01      # heading measurement noise std [rad] (~0.57 deg)
    q_ship: float = 1e-8       # PSD of white noise on yaw acceleration (model error)
    q_d: float = 1.5891537526050802e-06   # PSD driving the disturbance generator = design.design_qd(Params())
    #                                        (5 deg rudder-noise rule); tests/test_step3 checks they agree
    k3_over_k2: float = 10.0   # disturbance gain ratio (task: k3 = 10 k2)
    rudder_noise_cap_deg: float = 5.0   # design rule for q_d: std of rudder noise with FF <= cap
    rudder_limit_deg: float = 35.0      # physical rudder limit (saturation demo only)

    @property
    def k1(self) -> float:
        return 2.0 / self.tau

    @property
    def k2(self) -> float:
        return 1.0 / (self.K * self.tau ** 2)

    @property
    def k3(self) -> float:
        return self.k3_over_k2 * self.k2

    @property
    def omega_w(self) -> float:
        return 2.0 * np.pi / self.Tw


def ship_ct(p: Params):
    A = np.array([[0.0, 1.0], [0.0, -p.k1]])
    B = np.array([[0.0], [p.k2]])
    E = np.array([[0.0], [p.k3]])
    return A, B, E


def augmented_ct(p: Params, omega: float):
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, -p.k1, p.k3, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, -omega ** 2, 0.0]])
    B = np.array([[0.0], [p.k2], [0.0], [0.0]])
    G = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    Qc = np.diag([p.q_ship, p.q_d])
    return A, B, G, Qc


def c2d_zoh(A, B, Ts):
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    E = expm(M * Ts)
    return E[:n, :n], E[:n, n:]


def van_loan(A, GQGt, Ts):
    n = A.shape[0]
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = -A
    M[:n, n:] = GQGt
    M[n:, n:] = A.T
    E = expm(M * Ts)
    Phi = E[n:, n:].T
    Qd = Phi @ E[:n, n:]
    return Phi, 0.5 * (Qd + Qd.T)


def kf_model(p: Params, omega_model: float | None = None):
    om = p.omega_w if omega_model is None else omega_model
    Ac, Bc, G, Qc = augmented_ct(p, om)
    A, B = c2d_zoh(Ac, Bc, p.Ts)
    _, Q = van_loan(Ac, G @ Qc @ G.T, p.Ts)
    C = np.array([[1.0, 0.0, 0.0, 0.0]])
    R = np.array([[p.sigma_e ** 2]])
    return A, B, C, Q, R


def truth_model(p: Params, omega_true: float):
    Ac, Bc, _, _ = augmented_ct(p, omega_true)
    return c2d_zoh(Ac, Bc, p.Ts)


def dop_tf(A, B, C):
    from scipy.signal import ss2tf
    num, den = map(np.asarray, ss2tf(A, B, C, np.zeros((C.shape[0], B.shape[1]))))
    return num[0] / den[0], den / den[0]
