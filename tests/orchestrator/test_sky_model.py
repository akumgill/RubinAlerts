"""Exposure time through the night (orchestrator/sky.py), the zenith cone,
the [UT hh:mm-hh:mm] notes tag, and reserved visits placed where they cost
least (Chris Stubbs, 2026-12-15)."""
import math

import pytest

import astropy.units as u
import numpy as np
from astropy.coordinates import AltAz, SkyCoord, get_body
from astropy.time import Time

from orchestrator import sky
from orchestrator.config import LLAMASConfig
from orchestrator.models import Target
from orchestrator.planner import (_ut_window, _zenith_clear,
                                  calculate_twilight, compute_observability,
                                  create_schedule)

DATE = "2026-12-15"   # moon 38% lit, sets 04:02 UT


def test_factor_is_one_in_dark_sky_at_the_zenith():
    for mag in (15.0, 20.4, 23.0, float("nan")):
        assert math.isclose(float(sky.exposure_factor(mag, 1.0, 1.0)), 1.0)


def test_bright_source_feels_extinction_faint_source_feels_the_sky():
    # a bright star under a sky twice as bright: almost no change
    bright = float(sky.exposure_factor(11.0, 1.0, 2.0))
    assert 1.0 < bright < 1.01
    # a faint one: nearly twice the time
    faint = float(sky.exposure_factor(24.0, 1.0, 2.0))
    assert 1.8 < faint < 2.0
    # airmass alone hurts both, the bright one through extinction only
    b15 = float(sky.exposure_factor(10.0, 1.5, 1.0))
    assert math.isclose(b15, 10 ** (0.4 * sky.K_SOURCE * 0.5), rel_tol=0.01)


def test_moonlight_follows_krisciunas_schaefer():
    # 38% moon (phase angle ~104 deg), 90 deg away, moon at Z=60, target Z=30:
    # tens of nL, comparable to the dark sky (79 nL)
    pa = sky.phase_angle_deg(0.38)
    b = float(sky.moon_sky_nl(pa, 90.0, 60.0, 30.0))
    assert 30.0 < b < 70.0
    # below the horizon: none
    assert float(sky.moon_sky_nl(pa, 90.0, 95.0, 30.0)) == 0.0
    # closer to the moon: brighter
    assert float(sky.moon_sky_nl(pa, 20.0, 60.0, 30.0)) > b


def test_faint_target_costs_less_after_moonset():
    ev, mo = calculate_twilight(DATE)
    times = ev + np.arange(0, int((mo - ev).to_value(u.min)), 5) * u.min
    cfg = LLAMASConfig()
    frame = AltAz(obstime=times, location=cfg.location)
    moon = get_body("moon", times, cfg.location).transform_to(frame)
    c = SkyCoord(58.766 * u.deg, -49.2119 * u.deg)          # 2025amlc
    f = sky.exposure_factor_grid(c, times, cfg.location, 22.8, moon,
                                 sky.phase_angle_deg(0.38), frame=frame)
    set_ = Time("2026-12-16T04:02")
    before = f[(times < set_) & (times > set_ - 20 * u.min)].mean()
    after = f[(times > set_ + 2 * u.min) & (times < set_ + 20 * u.min)].mean()
    assert after < 0.95 * before


def test_zenith_cone_refuses_a_slot_across_transit():
    cfg = LLAMASConfig()
    ev, mo = calculate_twilight(DATE)
    # dec = latitude: passes through the zenith at transit (RA = LST)
    c = SkyCoord(91.13 * u.deg, cfg.latitude * u.deg)
    transit = Time("2026-12-16T05:08")                     # LST ~ 06:04
    assert not _zenith_clear(c, transit - 5 * u.min, transit + 5 * u.min, cfg)
    assert _zenith_clear(c, transit - 120 * u.min, transit - 90 * u.min, cfg)
    # 16 deg south of the zenith: always clear
    far = SkyCoord(91.13 * u.deg, (cfg.latitude - 16) * u.deg)
    assert _zenith_clear(far, transit - 5 * u.min, transit + 5 * u.min, cfg)
    # cone off
    assert _zenith_clear(c, transit - 5 * u.min, transit + 5 * u.min,
                         LLAMASConfig(zenith_avoid_deg=0.0))


def test_ut_tag_bounds_the_window():
    ev, mo = calculate_twilight(DATE)
    t = Target(name="BB060432-365105@am1.4-1.56", ra_deg=91.1335,
               dec_deg=-36.8516, exposure_minutes=1.5,
               notes="extinction star, high airmass [UT 01:12-01:35]",
               airmass_min=1.4, airmass_max=1.56)
    a, b = _ut_window(t, ev, mo)
    assert a.iso[:16] == "2026-12-16 01:12" and b.iso[:16] == "2026-12-16 01:35"
    obs = compute_observability([t], ev, mo, LLAMASConfig())
    assert obs and obs[0].window_start >= a - 1 * u.min
    assert obs[0].window_end <= b + 1 * u.min
    # a stretch the star is never inside its band in: dropped, with a reason
    t2 = Target(name="X@am1.4-1.56", ra_deg=91.1335, dec_deg=-36.8516,
                exposure_minutes=1.5, notes="[UT 04:00-04:30]",
                airmass_min=1.4, airmass_max=1.56)
    dropped = []
    assert compute_observability([t2], ev, mo, LLAMASConfig(),
                                 dropped=dropped) == []
    assert "during UT 04:00-04:30" in dropped[0][1]


def test_reserved_faint_target_moves_toward_moonset():
    """A reserved faint target goes where its exposure costs least, which
    with a 38% moon low in the west means later than its transit-centred
    slot, so more of it falls after moonset (04:02 UT)."""
    ev, mo = calculate_twilight(DATE)
    cfg = LLAMASConfig()
    t = Target(name="FAINT", ra_deg=58.766, dec_deg=-49.2119, mag=22.8,
               exposure_minutes=80.0, mandatory=True, keywords=["mandatory"],
               moon_constraint="any")
    obs = compute_observability([t], ev, mo, cfg)
    plan = create_schedule(obs, ev, mo, moon_phase="grey", config=cfg)
    e = next(x for x in plan.scheduled if x.target.name == "FAINT")
    # with the model off it sits on its transit (moon up)
    plan0 = create_schedule(compute_observability([t], ev, mo, cfg), ev, mo,
                            moon_phase="grey",
                            config=LLAMASConfig(exposure_sky_model=False))
    e0 = next(x for x in plan0.scheduled if x.target.name == "FAINT")
    assert e.start > e0.start + 10 * u.min


def test_no_facility_standards_by_default():
    ev, mo = calculate_twilight(DATE)
    t = Target(name="S", ra_deg=40.0, dec_deg=-45.0, exposure_minutes=30.0,
               moon_constraint="any")
    plan = create_schedule(compute_observability([t], ev, mo), ev, mo,
                           moon_phase="grey")
    assert not plan.standards_start and not plan.standards_end
    assert not plan.standards_mid


def test_moon_penalty_follows_the_llamas_etc():
    """Half moon, 90 deg away at 45 deg altitude, airmass 1.2: the LLAMAS
    ETC (Chris Stubbs, 2026-12-15) asks WDFS0238-36 (g 18.09) for x1.21 its
    new-moon time and WDFS0103-00 (g 19.08) for x1.27, and levels off near
    x1.3 for fainter sources."""
    zt = math.degrees(math.acos(1 / 1.2))
    pa = sky.phase_angle_deg(0.5)
    dark = float(sky.dark_sky_nl(zt))
    moon = sky.MOON_WEIGHT * float(sky.moon_sky_nl(pa, 90.0, 45.0, zt))

    def ratio(mag):
        return float(sky.exposure_factor(mag, 1.2, (dark + moon) / 79.0)
                     / sky.exposure_factor(mag, 1.2, dark / 79.0))
    assert abs(ratio(18.09) - 1.21) < 0.06
    assert abs(ratio(19.08) - 1.27) < 0.06
    assert 1.25 < ratio(22.5) < 1.45


def test_moon_steers_a_faint_request_without_stretching_it():
    """Someone else's request keeps the exposure they asked for; the moon
    counts against a faint one in the greedy score instead (Akum, Dec 15).
    Two P2 requests side by side, 47 deg from a 38% moon at the start of
    the night: the faint one sits a hair higher, so on airmass alone it goes
    first. With the moon it waits and the bright one takes the moonlit
    slot. Neither exposure changes, and the end-of-night stretch does not
    pad the last one (a request runs as given or not at all)."""
    ev, mo = calculate_twilight(DATE)

    def req(name, ra, mag):
        return Target(name=name, ra_deg=ra, dec_deg=-45.0, mag=mag,
                      priority=2, exposure_minutes=20.0,
                      keywords=["asked_exposure"], moon_constraint="any")

    def first(cfg):
        ts = [req("FAINT", 10.05, 23.0), req("BRIGHT", 10.0, 15.0)]
        plan = create_schedule(compute_observability(ts, ev, mo, cfg), ev, mo,
                               moon_phase="grey", config=cfg)
        order = sorted(plan.scheduled, key=lambda e: e.start.mjd)
        return order, {e.target.name: e for e in order}

    order, _ = first(LLAMASConfig(reorder_for_airmass=False,
                                  moon_scaled_exposures=False))
    assert order[0].target.name == "FAINT"          # airmass alone
    order, by = first(LLAMASConfig(reorder_for_airmass=False))
    assert order[0].target.name == "BRIGHT"         # the moon decides
    for e in by.values():      # exactly as asked: no moon, no padding
        assert e.moon_factor == 1.0
        assert e.n_exp * e.exp_sec == 20 * 60
        assert float(e.padding_minutes) == 0.0


def test_reserved_request_is_never_cut_to_fit_its_window():
    """A reserved request whose window is shorter than its visit is left
    out, not shortened (Plan B, Dec 15: 2026anie came out 3 x 890 s for the
    3 x 900 s asked). Our own reserved target is still capped to its window,
    as before."""
    ev, mo = calculate_twilight(DATE)
    cfg = LLAMASConfig()

    def held(name, kw):
        return Target(name=name, ra_deg=58.766, dec_deg=-49.2119, mag=19.0,
                      exposure_minutes=45.0, mandatory=True,
                      keywords=["mandatory"] + kw, moon_constraint="any",
                      notes="held a slot [UT 05:00-05:40]")

    for kw, expect in ((["asked_exposure"], False), ([], True)):
        t = held("HELD", kw)
        plan = create_schedule(compute_observability([t], ev, mo, cfg), ev,
                               mo, moon_phase="grey", config=cfg)
        got = [e for e in plan.scheduled if e.target.name == "HELD"]
        assert bool(got) is expect
        if not expect:
            assert any(x.name == "HELD" for x in plan.unschedulable_mandatory)
