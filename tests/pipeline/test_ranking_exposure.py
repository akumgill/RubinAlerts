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



def test_tabletop_pick_rows_ztf_floor_and_warmups():
    """--min-ztf stages the best ZTF-only objects (P1) in place of the lowest
    Rubin rows; warm-up rows are never counted as science picks."""
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "tabletop_night", os.path.join(os.path.dirname(__file__), "..", "..",
                                       "scripts", "tabletop_night.py"))
    tt = importlib.util.module_from_spec(spec); spec.loader.exec_module(tt)
    df = pd.DataFrame({
        "score_rate": [9, 8, 7, 6, 5, 4, 3],
        "surveys": ["Rubin", "Rubin", "Rubin", "ZTF", "Rubin", "ZTF", "ZTF"],
        "keywords": ["", "", "", "", "", "", "mandatory; warmup"]})
    picked, hedged = tt.pick_rows(df, top=4, min_ztf=0)
    assert list(picked.index) == [0, 1, 2, 3] and hedged == set()
    picked, hedged = tt.pick_rows(df, top=4, min_ztf=2)
    assert hedged == {3, 5}                     # best two ZTF, warm-up excluded
    assert sorted(picked.index) == [0, 1, 3, 5]  # Rubin rank 3 made room
    assert len(picked) == 4


def test_tabletop_exclude_vetted_out_targets():
    """--exclude drops named rows (any id column, TNS space optional) so the
    next-ranked rows fill the --top count."""
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "tabletop_night", os.path.join(os.path.dirname(__file__), "..", "..",
                                       "scripts", "tabletop_night.py"))
    tt = importlib.util.module_from_spec(spec); spec.loader.exec_module(tt)
    df = pd.DataFrame({
        "tns_name": ["AT 2026aaa", None, "SN 2026bbb", None],
        "ztf_oid": [None, None, "ZTF26xyz", None],
        "diaObjectId": [None, "171141216560218128", None, "171198427698823285"],
        "score_rate": [4, 3, 2, 1], "surveys": ["Rubin"] * 4, "keywords": [""] * 4})
    kept, hit = tt.drop_excluded(df, ["171141216560218128", "AT2026aaa", "nope"])
    assert list(kept.index) == [2, 3]
    assert hit == {"171141216560218128", "AT2026AAA"}
    kept, _ = tt.drop_excluded(df, ["ZTF26xyz"])
    assert list(kept.index) == [0, 1, 3]
    picked, _ = tt.pick_rows(tt.drop_excluded(df, ["AT 2026aaa"])[0], top=2)
    assert list(picked.index) == [1, 2]


def test_tabletop_stages_the_warm_up_nearest_peak():
    """--max-warmups N keeps the N warm-ups nearest peak on the target night
    (default one); None keeps them all; science rows are never warm-ups."""
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "tabletop_night", os.path.join(os.path.dirname(__file__), "..", "..",
                                       "scripts", "tabletop_night.py"))
    tt = importlib.util.module_from_spec(spec); spec.loader.exec_module(tt)
    df = pd.DataFrame({
        "tns_name": ["SN 2026ajdq", "SN 2026alag", "SN 2026ajya", "AT 2026sci"],
        "delta_t": [18.0, -5.0, 16.0, 0.0],
        "keywords": ["mandatory; warmup"] * 3 + [""]})
    assert tt.DEFAULT_MAX_WARMUPS == 1
    assert list(tt.pick_warmups(df, 1).tns_name) == ["SN 2026alag"]
    assert list(tt.pick_warmups(df, 2).tns_name) == ["SN 2026alag", "SN 2026ajya"]
    assert len(tt.pick_warmups(df, None)) == 3
    assert len(tt.pick_warmups(df, 0)) == 0
    # two days later: alag |-5+2| = 3, ajya 18, ajdq 20
    assert list(tt.pick_warmups(df, 3, shift_days=2).tns_name) == [
        "SN 2026alag", "SN 2026ajya", "SN 2026ajdq"]


def test_bridge_marks_p0_warmups():
    from types import SimpleNamespace as NS
    from api.scheduler_bridge import _keywords_for
    assert _keywords_for(NS(notes="warm-up (bright TNS SN Ia); x"), True) == "mandatory; warmup"
    assert _keywords_for(NS(notes="standard"), True) == "mandatory"
    assert _keywords_for(NS(notes="warm-up"), False) == ""
