"""Shared fixtures. Run the suite with:  uv run --with pytest pytest -q"""
import dataclasses as dc

import numpy as np
import pytest

from hw2b.design import design_qd
from hw2b.model import Params


@pytest.fixture(scope="session")
def p() -> Params:
    """Parameters at the design point used in the report (q_d from the 5 deg rudder-noise rule)."""
    p0 = Params()
    return dc.replace(p0, q_d=design_qd(p0))


def sine_fit(t, x, omega):
    """Least-squares fit x ~ a sin(wt) + b cos(wt) + c. Returns (amplitude, phase, residual rms)."""
    M = np.column_stack([np.sin(omega * t), np.cos(omega * t), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(M, x, rcond=None)
    amp = np.hypot(coef[0], coef[1])
    return amp, np.arctan2(coef[1], coef[0]), np.sqrt(np.mean((x - M @ coef) ** 2))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))
