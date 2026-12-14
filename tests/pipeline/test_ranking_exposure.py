"""The ranking's exposure estimate is the orchestrator's LLAMAS ETC."""

import math

import numpy as np
import pandas as pd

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


def test_warmup_picks_bright_confirmed_ia_up_at_evening():
    """Warm-ups: TNS SN Ia, at the exposure floor, near peak, not satisfied,
    up at evening twilight; lowest airmass first."""
    import astropy.units as u
    from astropy.coordinates import AltAz, SkyCoord
    from core.magellan_planning import (LAS_CAMPANAS, _get_twilight_times,
                                        select_warmup_targets)
    date = '2026-12-15'
    evening, _ = _get_twilight_times(date)
    lst = (evening + 20 * u.min).sidereal_time(
        'apparent', longitude=LAS_CAMPANAS.lon).deg
    up, off = lst, (lst + 180.0) % 360.0
    rows = [
        # name, tns, exp, dt, ra, satisfied
        ('best', 'SN Ia', 10.0, 2.0, up, False),
        ('ok', 'SN Ia-91T', 10.0, -5.0, (up + 25) % 360, False),
        ('typeII', 'SN II', 10.0, 0.0, up, False),
        ('faint', 'SN Ia', 18.0, 0.0, up, False),
        ('old', 'SN Ia', 10.0, 35.0, up, False),
        ('done', 'SN Ia', 10.0, 0.0, up, True),
        ('down', 'SN Ia', 10.0, 0.0, off, False),
        ('untyped', '', 10.0, 0.0, up, False),
    ]
    df = pd.DataFrame([{'object_id': n, 'tns_type': t, 'exposure_minutes': e,
                        'delta_t': d, 'ra': r, 'dec': -29.0,
                        'ledger_satisfied': s} for n, t, e, d, r, s in rows])
    picks = select_warmup_targets(df, date, n=3)
    assert list(df.loc[picks, 'object_id']) == ['best', 'ok']
    assert select_warmup_targets(df, date, n=0) == []
