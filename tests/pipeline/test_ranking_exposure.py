"""The ranking's exposure estimate is the orchestrator's LLAMAS ETC."""

import math

import numpy as np

from core.magellan_planning import (estimate_exposure_time,
                                    llamas_exposure_minutes,
                                    moon_phase_from_illumination)
from orchestrator.normalize import estimate_llamas_exposure


def test_matches_the_scheduler_estimate():
    mags = np.array([18.5, 20.0, 21.5, 22.4])
    dts = np.array([0.0, 5.0, -3.0, 10.0])
    got = llamas_exposure_minutes(mags, delta_t=dts, moon_illumination=0.4)
    want = [estimate_llamas_exposure(float('nan'), m, 'grey', delta_t=d)[0]
            for m, d in zip(mags, dts)]
    assert np.allclose(got, want)


def test_faint_rubin_targets_are_not_at_the_ldss3c_cap():
    # r = 22.4 (a z = 0.4 SN Ia at peak) is ~10 min on the ETC; the LDSS3C
    # model put it at its 180-min ceiling.
    etc = llamas_exposure_minutes(22.4, moon_illumination=0.0)
    assert etc < 30
    assert float(estimate_exposure_time(22.4)) == 180.0


def test_scalar_in_scalar_out_and_nan_mag_falls_back():
    assert isinstance(llamas_exposure_minutes(20.0), float)
    assert math.isfinite(llamas_exposure_minutes(float('nan')))


def test_moon_phase_thresholds():
    assert moon_phase_from_illumination(0.1) == 'dark'
    assert moon_phase_from_illumination(0.4) == 'grey'
    assert moon_phase_from_illumination(0.9) == 'bright'
    assert moon_phase_from_illumination(float('nan')) == 'grey'
