import numpy as np
from scipy.linalg import solve_discrete_are


class KalmanFilter:
    def __init__(self, A, B, C, Q, R, x0, P0):
        self.A, self.B, self.C, self.Q, self.R = A, B, C, Q, R
        self.x = np.asarray(x0, float).reshape(-1)   # x(t|t-1)
        self.P = np.asarray(P0, float)               # P(t|t-1)

    def data_update(self, y):
        C, P = self.C, self.P
        S = C @ P @ C.T + self.R
        L = P @ C.T @ np.linalg.inv(S)
        eps = np.atleast_1d(y) - C @ self.x
        xf = self.x + L @ eps
        I_LC = np.eye(len(xf)) - L @ C
        Pf = I_LC @ P @ I_LC.T + L @ self.R @ L.T   # Joseph form (= P - L S L^T)
        return xf, Pf, eps, S

    def time_update(self, xf, Pf, u):
        self.x = self.A @ xf + (self.B @ np.atleast_1d(u)).reshape(-1)
        self.P = self.A @ Pf @ self.A.T + self.Q


def steady_state_gain(A, C, Q, R):
    P = solve_discrete_are(A.T, C.T, Q, R)
    S = C @ P @ C.T + R
    L = P @ C.T @ np.linalg.inv(S)
    Pf = P - L @ S @ L.T
    return L, P, Pf


def observability_rank(A, C):
    n = A.shape[0]
    O = np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(n)])
    return np.linalg.matrix_rank(O)
