"""The ranking's exposure estimate is the orchestrator's LLAMAS ETC."""

import math

import numpy as np
import pandas as pd
import pytest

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


def test_tabletop_snr_per_element_scales_with_magnitude_and_drops_the_faint():
    """Chris, Dec 15: S/N per resolution element, >30 on the bright ones, and
    nothing useful at r 22.4 in 750 s. Time grows ~x2.5/mag above the floor,
    matches his ETC run (S/N 5/pixel at r 22.4 in 20 min), and SNe that need
    more than the cap are left out rather than under-exposed."""
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "tabletop_night", os.path.join(os.path.dirname(__file__), "..", "..",
                                       "scripts", "tabletop_night.py"))
    tt = importlib.util.module_from_spec(spec); spec.loader.exec_module(tt)
    s5px = 5 * math.sqrt(tt.PIXELS_PER_RES_ELEMENT)      # 5 per pixel
    assert abs(tt.llamas_exposure_minutes(22.4, s5px) - 20.0) < 0.5
    t = {m: tt.llamas_exposure_minutes(m, 30) for m in (18.8, 20.3, 21.1, 22.4)}
    assert t[18.8] == 10.0                                # the floor
    assert 25 < t[20.3] < 40 and t[21.1] > 2 * t[20.3] and t[22.4] > 200
    # the old typing default is untouched
    assert tt.llamas_exposure_minutes(22.4) == tt.llamas_exposure_minutes(22.4, None)

    from orchestrator.config import LLAMAS_CONFIG
    df = pd.DataFrame({"peak_mag": [19.0, 20.0, 22.4], "delta_t": [0.0] * 3})
    kept = tt.reachable(df, 0, LLAMAS_CONFIG, 30, 45)
    assert list(kept.index) == [0, 1]


def test_run_sheet_puts_a_twilight_visit_before_the_night(tmp_path):
    """A pre-dark visit (the extinction star in twilight, Chris: "start with
    bright calibrators much earlier") heads the run sheet, before the
    planner's first visit, and a re-plan leaves it out."""
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "run_sheet", os.path.join(os.path.dirname(__file__), "..", "..",
                                  "scripts", "run_sheet.py"))
    rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
    pre = tmp_path / "pre_dark.yaml"
    pre.write_text('- {utc: "00:35-00:46", target: "BB060432-365105@am1.7-1.89",'
                   ' ra: 91.1, dec: -36.9, mag: 17.4, band: g, n_exp: 3,'
                   ' exp_sec: 30, airmass: 1.78}\n')
    plan = {"tz_offset": "UTC-3", "timeline": [
        {"utc": "01:12-01:22", "target": "BB060432-365105@am1.45-1.56",
         "ra": 91.1, "dec": -36.9, "mag": 17.4, "band": "g", "n_exp": 3,
         "exp_sec": 30, "airmass": 1.51, "tier": "P1"}], "overflow": []}
    visits, _ = rs.build_rows(rs.add_pre_dark(plan, str(pre)))
    assert [v["start"] for v in visits] == ["00:35", "01:12"]
    assert visits[0]["chile"] == "21:35" and "1.7-1.89" in visits[0]["what"]
    assert rs.add_pre_dark(dict(plan, replanned_from="03:00"), str(pre)) \
        ["timeline"] == plan["timeline"]
    # the extinction star's acquisition line shows its own band (SDSS g)
    assert visits[0]["acq"].startswith("g 17:")
    # the planner's span warning learns about the twilight leg
    warned = dict(plan, warnings=[
        "BB060432-365105: 5 legs scheduled but the airmass span is only 0.46 "
        "(1.05-1.51) - too short a lever arm to fit extinction.", "other"])
    w = rs.add_pre_dark(warned, str(pre))["warnings"]
    assert w[0].endswith("widens it to 1.05-1.78.") and w[1] == "other"


def test_tabletop_faint_snr_and_reserved_p1s(tmp_path):
    """Dec 15 (Akum, Chris): S/N 30 for r < 20 and ~10 fainter, and the P1s
    (best 2 of each phase class) placed before the greedy pass. Which SNe are
    staged is still decided at S/N 30 for all; snr_faint only sets the
    exposure of the fainter ones picked."""
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "tabletop_night", os.path.join(os.path.dirname(__file__), "..", "..",
                                       "scripts", "tabletop_night.py"))
    tt = importlib.util.module_from_spec(spec); spec.loader.exec_module(tt)
    assert tt.snr_for(19.9, 30, 10) == 30
    assert tt.snr_for(20.0, 30, 10) == 10
    assert tt.snr_for(21.0, 30, None) == 30          # off by default
    assert tt.snr_for(float("nan"), 30, 10) == 30    # unknown mag: the bright rule

    from orchestrator.config import LLAMAS_CONFIG
    nd = tmp_path / "ut20261215"
    nd.mkdir()
    # up in the Dec 15 sky; three early (one becomes P2), two mid
    rows = [(-1, 19.0), (-1.5, 19.3), (-2, 19.6), (5, 19.2), (6, 19.8)]
    pd.DataFrame([{"tns_name": f"AT 2026t{i:02d}", "ra": 50 + 5 * i,
                   "dec": -30.0, "peak_mag": m, "delta_t": float(dt),
                   "score_rate": 10 - i, "surveys": "Rubin", "keywords": ""}
                  for i, (dt, m) in enumerate(rows)]).to_csv(
        nd / "candidates.csv", index=False)

    def stage(**kw):
        items = tt.build_items(str(nd), "2026-12-15", 5, LLAMAS_CONFIG,
                               warmups=False, phase_mix=2, snr_element=30,
                               max_exposure=45, **kw)
        return {i["name"]: i for i in items}

    plain = stage()
    both = stage(snr_faint=10, reserve_p1=True)
    assert set(plain) == set(both)                   # same SNe staged
    tiers = {n: i["priority"] for n, i in both.items()}
    assert sorted(tiers.values()) == ["P1"] * 4 + ["P2"]
    assert tiers["AT 2026t02"] == "P2"
    for n, i in both.items():
        assert i["reserved"] == (i["priority"] == "P1")
        assert not plain[n]["reserved"]
    faint = [n for n, i in both.items() if i["mag"] >= tt.FAINT_MAG]
    assert faint                                     # t04 fades past r 20
    for n in faint:
        assert "for S/N 10 per" in both[n]["notes"]
        assert both[n]["exposure_minutes"] < plain[n]["exposure_minutes"]
    for n in set(both) - set(faint):
        assert both[n]["exposure_minutes"] == plain[n]["exposure_minutes"]

    # Dec 15, later: akll 3 x 500 s by hand. The queue holds only a total for
    # ours and the planner splits it in 3, so 25 min is staged, and a split
    # the planner would not make back (7 x 200 s) is refused.
    assert tt.parse_frames(["AT 2026t01=3x500", "AT 2026t03 = 3 x 200"],
                           LLAMAS_CONFIG) == {"AT 2026t01": (3, 500),
                                              "AT 2026t03": (3, 200)}
    for bad in ("AT 2026t01=7x200", "AT 2026t01=3x290", "AT 2026t01",
                "AT 2026t01=4x1200"):
        with pytest.raises(ValueError):
            tt.parse_frames([bad], LLAMAS_CONFIG)
    set_ = stage(snr_faint=10, reserve_p1=True,
                 frames={"AT 2026t01": (3, 500), "AT 2026zz": (3, 500)})
    assert set_["AT 2026t01"]["exposure_minutes"] == 25.0
    assert "3 x 500 s set by hand" in set_["AT 2026t01"]["notes"]
    assert LLAMAS_CONFIG.split_visit(25.0 * 60) == (3, 500)
    for n in set(both) - {"AT 2026t01"}:
        assert set_[n]["exposure_minutes"] == both[n]["exposure_minutes"]
