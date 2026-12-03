"""Step 5: robustness to a wrong wave frequency (hw2b/step5_robustness.py)."""
import numpy as np
import pytest

from conftest import rms
from hw2b.analysis import steady_state
from hw2b.step4_feedforward import optimal_ff, simulate_feedforward
from hw2b.step5_robustness import RATIOS, estimator_response, mismatch_frequencies


@pytest.fixture(scope="module")
def F(p):
    return optimal_ff(p)[0]


def rms_ss(p, ratio, reading, F):
    om_t, om_m = mismatch_frequencies(p, ratio, reading)
    return np.sqrt(steady_state(p, om_t, F, omega_model=om_m)["alpha"]["ms"])


def test_mismatch_frequencies(p):
    w = p.omega_w
    assert mismatch_frequencies(p, 0.7, "a") == (pytest.approx(0.7 * w), None)
    assert mismatch_frequencies(p, 1.4, "b") == (w, pytest.approx(1.4 * w))
    with pytest.raises(ValueError):
        mismatch_frequencies(p, 0.7, "c")


def test_no_mismatch_means_exact_estimate(p, F):
    for reading in "ab":
        assert estimator_response(p, 1.0, reading, F) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("reading", ["a", "b"])
@pytest.mark.parametrize("ratio", RATIOS)
def test_mismatch_gives_gain_and_phase_error(p, F, ratio, reading):
    H = estimator_response(p, ratio, reading, F)
    assert abs(np.degrees(np.angle(H))) > 20
    assert abs(abs(H) - 1) > 0.1


@pytest.mark.parametrize("reading", ["a", "b"])
@pytest.mark.parametrize("ratio", RATIOS)
def test_simulation_matches_analysis_under_mismatch(p, F, ratio, reading):
    om_t, om_m = mismatch_frequencies(p, ratio, reading)
    v = simulate_feedforward(p, om_t, F, T_end=3000, seed=21, omega_model=om_m)
    m = v["t"] > 600
    assert rms(v["alpha"][m]) == pytest.approx(rms_ss(p, ratio, reading, F), rel=0.05)


def test_report_claims_at_design_point(p, F):
    """(a) FF still helps at 0.7 w_w but hurts at 1.4 w_w; (b) FF helps a little in both cases."""
    assert rms_ss(p, 0.7, "a", F) < rms_ss(p, 0.7, "a", np.zeros(4))
    assert rms_ss(p, 1.4, "a", F) > rms_ss(p, 1.4, "a", np.zeros(4))
    for r in RATIOS:
        assert rms_ss(p, r, "b", F) < rms_ss(p, r, "b", np.zeros(4))


@pytest.mark.parametrize("reading", ["a", "b"])
@pytest.mark.parametrize("ratio", RATIOS)
def test_retuning_the_gain_cannot_fix_the_phase_error(p, ratio, reading):
    om_t, om_m = mismatch_frequencies(p, ratio, reading)
    _, J = optimal_ff(p, om_t, omega_model=om_m)
    assert np.sqrt(J) > 5 * np.sqrt(optimal_ff(p)[1])
