"""Closed loop: ship + sampled P autopilot + Kalman-filter UIO + disturbance feedforward.

Control law at sample k (after the data update with y(k)):
    delta(k) = K (r - y(k)) - F x_hat(k|k),   F = [0, 0, f_d, f_ddot]
The scalar feedforward of the task is F = [0, 0, K_ff, 0].

The KF disturbance generator runs at omega_model (default: the nominal omega_w), the true
disturbance at omega_true; both can differ (robustness analysis, task 5).

Two independent evaluation paths are provided and cross-checked:
  * simulate()            - time-domain simulation, time-varying KF, exact truth
  * steady_state()        - exact steady-state analysis with the steady-state KF:
                            phasor (deterministic sinusoid) + Lyapunov (noise, slide 108)
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize, minimize_scalar

from ..kalman import KalmanFilter, steady_state_gain
from ..model import Params, kf_model, truth_model


def ff_vector(k_d: float = 0.0, k_ddot: float = 0.0) -> np.ndarray:
    return np.array([0.0, 0.0, k_d, k_ddot])


# ------------------------------------------------------------------ simulation
def simulate(p: Params, omega_true: float, F=None, T_end: float = 600.0, seed: int = 0,
             noise: bool = True, d_amp: float = 1.0, r=0.0, ff_on_true_d: bool = False,
             P0=None, omega_model: float | None = None, process_noise: bool = False,
             delta_limit: float | None = None):
    """Simulate the sampled closed loop. r may be a scalar or a callable r(t).

    process_noise=True drives the truth with w ~ N(0, Q) where Q is the KF's own discrete
    process-noise covariance (evaluated at omega_true): the truth then matches the KF model
    exactly, which is the consistency check of the filter implementation.
    delta_limit [rad] clips the applied rudder; the KF is given the applied (clipped) rudder.
    """
    Phi, Gam = truth_model(p, omega_true)
    A, B, C, Q, R = kf_model(p, omega_model)
    F = np.zeros(4) if F is None else np.asarray(F, float)
    om_m = p.omega_w if omega_model is None else omega_model
    if P0 is None:
        P0 = np.diag([p.sigma_e ** 2, 1e-4, max(d_amp, 1e-3) ** 2, (max(d_amp, 1e-3) * om_m) ** 2])
    if process_noise:
        Qt = kf_model(p, omega_true)[3]
        ev, V = np.linalg.eigh(Qt)
        Qsqrt = V @ np.diag(np.sqrt(np.clip(ev, 0.0, None)))
    kf = KalmanFilter(A, B, C, Q, R, x0=np.zeros(4), P0=P0)
    rng = np.random.default_rng(seed)
    rfun = r if callable(r) else (lambda t, _r=r: _r)

    N = int(round(T_end / p.Ts)) + 1
    t = np.arange(N) * p.Ts
    z = np.array([0.0, 0.0, 0.0, d_amp * omega_true])   # d(t) = d_amp sin(omega t)
    out = {k: np.zeros(N) for k in ("alpha", "alpha_dot", "d", "d_dot", "y", "delta",
                                    "d_hat", "d_dot_hat", "alpha_hat", "sd_d",
                                    "innov", "S")}
    for k in range(N):
        e = p.sigma_e * rng.standard_normal() if noise else 0.0
        y = z[0] + e
        xf, Pf, eps, S = kf.data_update(y)
        ff_state = z if ff_on_true_d else xf
        delta = p.K * (rfun(t[k]) - y) - F @ ff_state
        if delta_limit is not None:
            delta = float(np.clip(delta, -delta_limit, delta_limit))
        for name, val in (("alpha", z[0]), ("alpha_dot", z[1]), ("d", z[2]), ("d_dot", z[3]),
                          ("y", y), ("delta", delta), ("d_hat", xf[2]),
                          ("d_dot_hat", xf[3]), ("alpha_hat", xf[0]),
                          ("sd_d", np.sqrt(Pf[2, 2])), ("innov", eps[0]), ("S", S[0, 0])):
            out[name][k] = val
        kf.time_update(xf, Pf, delta)
        z = Phi @ z + Gam[:, 0] * delta
        if process_noise:
            z = z + Qsqrt @ rng.standard_normal(4)
    out["t"] = t
    return out


# ------------------------------------------------------------------ analysis
def closed_loop_matrices(p: Params, omega_true: float, F, L=None, ff_true: bool = False,
                         omega_model: float | None = None):
    """State s = [alpha, alpha_dot, x_hat(k|k-1)] (6), inputs w = [d, d_dot] and e.

    ff_true=True applies the feedforward to the TRUE disturbance (ideal benchmark).
    """
    Phi, Gam = truth_model(p, omega_true)
    Phipp, Phipw, Gp = Phi[:2, :2], Phi[:2, 2:], Gam[:2]
    A, B, C, Q, R = kf_model(p, omega_model)
    if L is None:
        L, _, _ = steady_state_gain(A, C, Q, R)
    c = np.array([[1.0, 0.0]])
    F = np.asarray(F, float).reshape(1, 4)
    I4 = np.eye(4)
    Fw = F[:, 2:] if ff_true else np.zeros((1, 2))   # delta = ... - Fw w (ideal FF)
    Fx = np.zeros((1, 4)) if ff_true else F
    Dp = -p.K * c - Fx @ L @ c           # delta = Dp p + Dx x_hat + De e - Fw w
    Dx = -Fx @ (I4 - L @ C)
    De = (-p.K - Fx @ L).item()
    Acl = np.block([[Phipp + Gp @ Dp, Gp @ Dx],
                    [A @ L @ c + B @ Dp, A @ (I4 - L @ C) + B @ Dx]])
    Bw = np.vstack([Phipw - Gp @ Fw, -B @ Fw])
    Be = np.vstack([Gp * De, A @ L + B * De])
    z2 = np.zeros((1, 2))
    # output: (Cs, Dw, De)
    outs = {
        "alpha": (np.hstack([c, np.zeros((1, 4))]), z2, 0.0),
        "delta": (np.hstack([Dp, Dx]), -Fw, De),
        "d_hat": (np.hstack([(L @ c)[2:3], (I4 - L @ C)[2:3]]), z2, L[2, 0]),
        "d_err": (np.hstack([(L @ c)[2:3], (I4 - L @ C)[2:3]]), np.array([[-1.0, 0.0]]), L[2, 0]),
    }
    return Acl, Bw, Be, outs


def steady_state(p: Params, omega_true: float, F, d_amp: float = 1.0, noise: bool = True, L=None,
                 ff_true: bool = False, omega_model: float | None = None):
    """Exact steady state: sinusoid amplitude/phase (phasor) + noise variance (Lyapunov).

    Returns {output: dict(amp, phase, phasor, var, ms)} where ms = amp^2/2 + var is the
    mean-square value (rms^2) of the output in steady state.
    """
    Acl, Bw, Be, outs = closed_loop_matrices(p, omega_true, F, L, ff_true, omega_model)
    rho = np.max(np.abs(np.linalg.eigvals(Acl)))
    if rho >= 1.0:
        raise ValueError(f"closed loop unstable, spectral radius {rho:.4f}")
    W = d_amp * np.array([-1j, omega_true])            # w_k = Re(W e^{j omega k Ts})
    X = np.linalg.solve(np.exp(1j * omega_true * p.Ts) * np.eye(6) - Acl, Bw @ W)
    Sig = (solve_discrete_lyapunov(Acl, Be @ Be.T * p.sigma_e ** 2) if noise
           else np.zeros((6, 6)))
    res = {}
    for name, (Cs, Dw, De) in outs.items():
        ph = (Cs @ X + Dw @ W).item()
        var = (Cs @ Sig @ Cs.T).item() + (De ** 2) * p.sigma_e ** 2 * noise
        amp = abs(ph)
        res[name] = dict(amp=amp, phase=np.angle(ph), phasor=ph, var=var, ms=amp ** 2 / 2 + var)
    res["d_phasor"] = W[0]
    return res


def optimal_ff(p: Params, omega_true: float | None = None, kind: str = "scalar",
               noise: bool = True, d_amp: float = 1.0, omega_model: float | None = None):
    """Feedforward gain minimising the steady-state mean square of the heading.

    J(F) = E[alpha^2] is exactly quadratic in F (separation: the estimation error does not
    depend on the control), so the numerical minimum is the global one.
    """
    om = p.omega_w if omega_true is None else omega_true
    if kind == "scalar":
        J = lambda k: steady_state(p, om, ff_vector(k), d_amp, noise, omega_model=omega_model)["alpha"]["ms"]
        r = minimize_scalar(J, bounds=(-5.0, 30.0), method="bounded",
                            options=dict(xatol=1e-8))
        return ff_vector(r.x), r.fun
    J = lambda f: steady_state(p, om, ff_vector(*f), d_amp, noise, omega_model=omega_model)["alpha"]["ms"]
    r = minimize(J, x0=[p.k3_over_k2, 0.0], method="Nelder-Mead",
                 options=dict(xatol=1e-9, fatol=1e-16, maxiter=4000))
    return ff_vector(*r.x), r.fun
