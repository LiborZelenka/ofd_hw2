"""ASSIGNMENT STEP 5 - robustness of the UIO feedforward to a wrong wave frequency.

No new machinery: step 5 re-runs the step-4 loop (simulate_feedforward, analysis.steady_state) with
the true wave frequency and the filter's generator frequency set apart. Two readings of the task:

  (a) the TRUE wave changes to ratio*omega_w, the filter's generator stays at omega_w
  (b) the filter's GENERATOR is set to ratio*omega_w, the true wave stays at omega_w

with ratio in {0.7, 1.4}. Under mismatch d_hat gets a gain AND a phase error, so the feedforward
partly reinforces the wave instead of cancelling it; re-tuning K_ff only rescales d_hat and cannot
remove the phase error. (The q_d needed for FF to stay beneficial: design.ff_harm_threshold.)
"""
import numpy as np

from .analysis import steady_state
from .model import Params

RATIOS = (0.7, 1.4)


def mismatch_frequencies(p: Params, ratio: float, reading: str):
    """(omega_true, omega_model) for reading "a" or "b". omega_model=None means the nominal omega_w."""
    if reading == "a":
        return ratio * p.omega_w, None
    if reading == "b":
        return p.omega_w, ratio * p.omega_w
    raise ValueError(f"reading must be 'a' or 'b', got {reading!r}")


def estimator_response(p: Params, ratio: float, reading: str, F) -> complex:
    """Steady-state d_hat / d as a complex number: abs() = gain error, angle() = phase error."""
    om_t, om_m = mismatch_frequencies(p, ratio, reading)
    s = steady_state(p, om_t, F, omega_model=om_m)
    return s["d_hat"]["phasor"] / s["d_phasor"]
