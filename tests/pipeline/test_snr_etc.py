"""Tests for the S/N-based exposure estimator (Chris's LLAMAS SN Ia curve)."""
import math

import pytest

from core import snr_etc


def test_binning_shortens_by_n_bin():
    # n_bin=10 -> exactly 10x shorter (Chris: bin ~10 px, gain sqrt(10) in SNR).
    # Table-agnostic: assert the ratio, not an absolute time.
    t_raw, _ = snr_etc.snr_exposure_minutes(23.5, target_snr=5, n_bin=1)
    t_bin, _ = snr_etc.snr_exposure_minutes(23.5, target_snr=5, n_bin=10)
    assert t_raw / t_bin == pytest.approx(10.0, rel=1e-6)


def test_target_snr_scales_as_square():
    # SNR ~ sqrt(t): doubling the SNR target quadruples the time.
    t5, _ = snr_etc.snr_exposure_minutes(20.0, target_snr=5, n_bin=1)
    t10, _ = snr_etc.snr_exposure_minutes(20.0, target_snr=10, n_bin=1)
    assert t10 == pytest.approx(4.0 * t5, rel=1e-6)


def test_extrapolated_flag_beyond_fit_range():
    _, ex_faint = snr_etc.snr_exposure_minutes(23.0)   # r > 21
    _, ex_ok = snr_etc.snr_exposure_minutes(20.0)      # r < 21
    assert ex_faint is True
    assert ex_ok is False


def test_log_linear_interpolation_between_knots():
    # Log-linear interp: the mag-midpoint between two consecutive knots must be
    # the GEOMETRIC mean of their times. Read the knots straight from the table
    # so the test is independent of the digitized values.
    r_lo, r_hi = snr_etc._R[9], snr_etc._R[10]
    t_lo, _ = snr_etc.snr_exposure_minutes(r_lo, n_bin=1)
    t_hi, _ = snr_etc.snr_exposure_minutes(r_hi, n_bin=1)
    t_mid, _ = snr_etc.snr_exposure_minutes((r_lo + r_hi) / 2, n_bin=1)
    assert t_lo < t_mid < t_hi
    assert t_mid == pytest.approx(math.sqrt(t_lo * t_hi), rel=1e-6)


def test_faint_z08_is_feasible_with_binning():
    # z~0.8 is r~23.4; with 10x binning at the default binned S/N=10 it should
    # still be a feasible single-night net exposure (tens of minutes, not hours).
    t, extrap = snr_etc.snr_exposure_minutes(23.4)   # defaults: SNR=10, n_bin=10
    assert 20.0 < t < 45.0
    assert extrap is True


def test_max_exposure_cap_and_nan():
    t, _ = snr_etc.snr_exposure_minutes(24.8, target_snr=20, n_bin=1)
    assert t == snr_etc.MAX_EXPOSURE_MIN            # capped
    assert math.isnan(snr_etc.snr_exposure_minutes(float("nan"))[0])


def test_split_exposure_for_cosmic_rays():
    # 8-min net at 300 s -> 2 sub-exposures (>=2 good for CR rejection).
    assert snr_etc.split_exposure(8.0, 300) == (2, 300)
    # 18-min net at 300 s -> 4 sub-exposures.
    assert snr_etc.split_exposure(18.0, 300) == (4, 300)
    # 8-min net at 600 s -> 1 sub-exposure (rounds up).
    assert snr_etc.split_exposure(8.0, 600) == (1, 600)
    # non-positive -> zero sub-exposures.
    assert snr_etc.split_exposure(0.0) == (0, snr_etc.DEFAULT_SUB_EXPOSURE_SEC)


def test_shorten_exposure_rule():
    """The site's "Shorten to" (the run sheet dropped it on Dec 15): frames
    dropped, frame time kept, down to the fewest giving 2x the calculator and
    >=3 min; "no" when nothing can be dropped or it saves under 2 min."""
    assert snr_etc.shorten_exposure("warm-up", 17.6, 3, 200) == ("1 x 200 s", 8.9)
    # one frame can never be cut
    assert snr_etc.shorten_exposure("warm-up", 17.6, 1, 600) == ("no", 0.0)
    assert snr_etc.shorten_exposure("science", 22.6, 3, 250) == ("no", 0.0)
    assert snr_etc.shorten_exposure("wdfs", 18.0, 3, 200) == ("--", 0.0)
    assert snr_etc.shorten_exposure("science", float("nan"), 3, 200) == ("no", 0.0)
    # never below the 3-min floor, whatever the calculator says
    got, _ = snr_etc.shorten_exposure("science", 16.0, 3, 600)
    n, per = got.split(" x ")
    assert int(n) * int(per.rstrip(" s")) >= 60 * snr_etc.SHORTEN_MIN_MINUTES
    # the frame time never changes, only the count
    assert int(per.rstrip(" s")) == 600
    got, _ = snr_etc.shorten_exposure("science", 18.0, 4, 30)
    assert got == "no" or int(got.split(" x ")[0]) * 30 >= 180


def test_shorten_reserve_uses_the_planners_readout():
    """One SLOW readout figure: the planner charges it per extra frame and
    the reserve credits it per dropped frame (2 x (200 + 67) s = 8.9 min)."""
    from orchestrator.config import LLAMAS_CONFIG, LLAMASConfig
    assert LLAMASConfig().readout_seconds == snr_etc.SLOW_READOUT_SEC == 67.0
    assert LLAMAS_CONFIG.readout_seconds == snr_etc.SLOW_READOUT_SEC
    _, saved = snr_etc.shorten_exposure("warm-up", 17.6, 3, 200)
    assert saved == round(2 * (200 + LLAMAS_CONFIG.readout_seconds) / 60.0, 1)


def test_snr_per_resolution_element():
    """S/N per resolution element (Chris, Dec 15). The staging ETC inverts
    itself, grows as sqrt(t), and sits near Chris's S/N 30 table at r 19-20
    (530 s and 26 min); the calibration stars read his table directly."""
    for r in (18.5, 19.0, 20.0, 21.0):
        assert abs(snr_etc.element_snr(r, snr_etc.element_minutes(r)) - 30) < 1e-6
    assert abs(snr_etc.element_snr(20.0, 4 * snr_etc.element_minutes(20.0))
               - 60) < 1e-6
    assert abs(snr_etc.element_minutes(19.0) - 530 / 60) / (530 / 60) < 0.15
    assert abs(snr_etc.element_minutes(20.0) - 26.0) / 26.0 < 0.15
    assert abs(snr_etc.star_element_snr(19.0, 530) - 30) < 1e-6
    assert abs(snr_etc.star_element_snr(18.0, 4 * 195) - 60) < 1e-6
    # between table rows: log-interpolated, so 17.5 needs sqrt(75 x 195) s
    assert abs(snr_etc.star_element_snr(17.5, math.sqrt(75 * 195)) - 30) < 1e-6
    for bad in (float("nan"), None):
        assert math.isnan(snr_etc.element_snr(bad, 10))
        assert math.isnan(snr_etc.star_element_snr(bad, 10))
    assert math.isnan(snr_etc.element_snr(19.0, 0))
