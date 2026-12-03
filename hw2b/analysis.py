"""Exact steady-state analysis of the sampled closed loop, a shared tool for steps 2-5.

Simulations need long runs and contain random noise. Because the closed loop is LINEAR, its steady
state can instead be computed exactly. run_all.py checks both against each other.

The loop has two independent inputs:
  * the wave w(k) = [d(k), d_dot(k)]: a deterministic sinusoid -> phasor (frequency response)
  * the sensor noise e(k): white, variance sigma_e^2          -> discrete Lyapunov eq. (slide 108)
so every signal in steady state is a sinusoid plus zero-mean noise, and its mean square is
    E[signal^2] = amp^2 / 2 + var.

Closed-loop state (6): s = [ship, x_pred],  ship = [alpha, alpha_dot],  x_pred = x_hat(k|k-1) (4).
The wave states d, d_dot are NOT in s: the loop cannot affect the wave, so w enters as an input.
The filter's generator may run at omega_model != omega_true (step 5).

Derivation (r = 0 by linearity; c = [1, 0] picks alpha from the ship state):
  measurement      y       = c ship + e
  KF data update   x_hat   = x_pred + L (y - C x_pred) = L c ship + (I - L C) x_pred + L e
  control law      delta   = -K y - F x_hat               (F = [0, 0, f_d, f_ddot], step 4)
                           = D_ship ship + D_pred x_pred + D_e e
  ship             ship+   = Phi_ss ship + Phi_sw w + Gam_s delta
  KF time update   x_pred+ = A x_hat + B delta
Collecting terms gives  s(k+1) = Acl s(k) + Bw w(k) + Be e(k).
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from .kalman import steady_state_gain
from .model import Params, kf_model, truth_model


def closed_loop_matrices(p: Params, omega_true: float, F, L=None, ff_true: bool = False,
                         omega_model: float | None = None):
    """Return Acl, Bw, Be and, per output, (Cs, Dw, De) with  output = Cs s + Dw w + De e.

    L: Kalman gain (default: steady-state gain of the filter at omega_model).
    ff_true=True: ideal benchmark, the feedforward acts on the TRUE d instead of d_hat."""
    Phi, Gam = truth_model(p, omega_true)
    Phi_ss, Phi_sw, Gam_s = Phi[:2, :2], Phi[:2, 2:], Gam[:2]    # ship block, wave -> ship, rudder -> ship
    A, B, C, Q, R = kf_model(p, omega_model)
    if L is None:
        L, _, _ = steady_state_gain(A, C, Q, R)
    c = np.array([[1.0, 0.0]])
    F = np.asarray(F, float).reshape(1, 4)
    I4 = np.eye(4)

    # feedforward either on the estimate (normal) or on the true wave (ideal benchmark)
    F_true = F[:, 2:] if ff_true else np.zeros((1, 2))    # acts on w = [d, d_dot]
    F_est = np.zeros((1, 4)) if ff_true else F            # acts on x_hat

    # delta = D_ship ship + D_pred x_pred + D_e e - F_true w
    D_ship = -p.K * c - F_est @ L @ c
    D_pred = -F_est @ (I4 - L @ C)
    D_e = (-p.K - F_est @ L).item()

    Acl = np.block([[Phi_ss + Gam_s @ D_ship, Gam_s @ D_pred],
                    [A @ L @ c + B @ D_ship, A @ (I4 - L @ C) + B @ D_pred]])
    Bw = np.vstack([Phi_sw - Gam_s @ F_true, -B @ F_true])
    Be = np.vstack([Gam_s * D_e, A @ L + B * D_e])

    # d_hat(k|k) = row 3 of x_hat = L c ship + (I - L C) x_pred + L e
    d_hat_row = np.hstack([(L @ c)[2:3], (I4 - L @ C)[2:3]])
    no_w = np.zeros((1, 2))
    outputs = {
        "alpha": (np.hstack([c, np.zeros((1, 4))]), no_w, 0.0),
        "delta": (np.hstack([D_ship, D_pred]), -F_true, D_e),
        "d_hat": (d_hat_row, no_w, L[2, 0]),
        "d_err": (d_hat_row, np.array([[-1.0, 0.0]]), L[2, 0]),     # d_hat - d
    }
    return Acl, Bw, Be, outputs


def steady_state(p: Params, omega_true: float, F, d_amp: float = 1.0, noise: bool = True, L=None,
                 ff_true: bool = False, omega_model: float | None = None) -> dict:
    """Steady state of alpha, delta, d_hat, d_err.

    Returns {output: dict(amp, phase, phasor, var, ms)}, ms = amp^2/2 + var = rms^2,
    plus "d_phasor" (phasor of the true d, to form d_hat/d ratios)."""
    Acl, Bw, Be, outputs = closed_loop_matrices(p, omega_true, F, L, ff_true, omega_model)
    rho = np.max(np.abs(np.linalg.eigvals(Acl)))
    if rho >= 1.0:
        raise ValueError(f"closed loop unstable, spectral radius {rho:.4f}")

    # 1) sinusoid: d = d_amp sin(wt) = Re(-j d_amp e^{jwt}),  d_dot = Re(d_amp w e^{jwt})
    W = d_amp * np.array([-1j, omega_true])
    z = np.exp(1j * omega_true * p.Ts)
    S_phasor = np.linalg.solve(z * np.eye(6) - Acl, Bw @ W)          # s(k) = Re(S_phasor z^k)

    # 2) noise: state covariance  Sigma = Acl Sigma Acl^T + Be Be^T sigma_e^2
    Sigma = (solve_discrete_lyapunov(Acl, Be @ Be.T * p.sigma_e ** 2) if noise
             else np.zeros((6, 6)))

    res = {}
    for name, (Cs, Dw, De) in outputs.items():
        phasor = (Cs @ S_phasor + Dw @ W).item()
        var = (Cs @ Sigma @ Cs.T).item() + (De ** 2) * p.sigma_e ** 2 * noise   # e(k) is independent of s(k)
        amp = abs(phasor)
        res[name] = dict(amp=amp, phase=np.angle(phasor), phasor=phasor, var=var, ms=amp ** 2 / 2 + var)
    res["d_phasor"] = W[0]
    return res
