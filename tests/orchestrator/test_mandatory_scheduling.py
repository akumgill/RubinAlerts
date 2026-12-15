"""Tests for non-negotiable (PI-override) mandatory-target scheduling.

A mandatory target is RESERVED before the greedy fill: it is guaranteed a slot
when physically observable, bypasses the moon-phase filter, but cannot beat the
physics (a target that never reaches the airmass limit cannot be scheduled).

In-memory: Targets built directly with windows set the way test_planner.py does;
airmass is monkeypatched constant so ephemeris swings don't interfere. No
network.
"""

import numpy as np
import logging

import astropy.units as u

from orchestrator.models import Target
from orchestrator.planner import calculate_twilight, create_schedule


DATE = '2026-10-15'


def _windowed_target(name, ra_deg, dec_deg, evening, morning,
                     exp_min=20.0, priority=1, moon='any', mandatory=False):
    """Build a Target with a full-night observable window populated."""
    t = Target(name=name, ra_deg=ra_deg, dec_deg=dec_deg, priority=priority,
               exposure_minutes=exp_min, moon_constraint=moon,
               mandatory=mandatory)
    t.transit_time = evening + (morning - evening) / 2
    t.window_start = evening
    t.window_end = morning
    t.window_hours = (morning - evening).to(u.hour).value
    return t


def test_low_score_mandatory_target_is_reserved(monkeypatch):
    """A mandatory target with a LOW composite score is still scheduled when
    observable, even though a higher-scoring non-mandatory target competes for
    overlapping time."""
    import orchestrator.planner as planner_mod
    monkeypatch.setattr(planner_mod, '_get_airmass',
                        lambda coord, time, location: 1.1)

    evening, morning = calculate_twilight(DATE)

    # Mandatory target with a deliberately tiny score.
    must = _windowed_target('MUST', 20.0, -29.0, evening, morning,
                            exp_min=30.0, priority=4, mandatory=True)
    # A high-scoring competitor occupying the same window.
    rich = _windowed_target('RICH', 24.0, -29.0, evening, morning,
                            exp_min=30.0, priority=1)

    scores = {'MUST': 1.0, 'RICH': 10000.0}

    plan = create_schedule(
        [rich, must], evening, morning,
        moon_phase='dark', prioritizer_scores=scores,
    )

    names = [e.target.name for e in plan.scheduled]
    assert 'MUST' in names  # reserved despite the low score
    assert plan.unschedulable_mandatory == []


def test_unobservable_mandatory_target_recorded(monkeypatch, caplog):
    """A mandatory target that never reaches the airmass limit (no observable
    window) is NOT scheduled, lands in unschedulable_mandatory, and warns."""
    import orchestrator.planner as planner_mod
    monkeypatch.setattr(planner_mod, '_get_airmass',
                        lambda coord, time, location: 1.1)

    evening, morning = calculate_twilight(DATE)

    # No window populated -> simulates a target that never reaches max airmass.
    never = Target(name='NEVER', ra_deg=10.0, dec_deg=80.0, priority=1,
                   exposure_minutes=30.0, mandatory=True)
    assert never.window_start is None

    filler = _windowed_target('FILLER', 20.0, -29.0, evening, morning,
                              exp_min=30.0, priority=2)

    with caplog.at_level(logging.WARNING):
        plan = create_schedule(
            [never, filler], evening, morning, moon_phase='dark')

    names = [e.target.name for e in plan.scheduled]
    assert 'NEVER' not in names
    assert any(t.name == 'NEVER' for t in plan.unschedulable_mandatory)
    assert any('NEVER' in r.message for r in caplog.records)


def test_mandatory_bypasses_moon_filter(monkeypatch):
    """A mandatory dark-only target on a BRIGHT night bypasses the moon filter
    and schedules (when observable)."""
    import orchestrator.planner as planner_mod
    monkeypatch.setattr(planner_mod, '_get_airmass',
                        lambda coord, time, location: 1.1)

    evening, morning = calculate_twilight(DATE)

    # dark-only constraint that would normally be filtered out on a bright night
    dark_must = _windowed_target('DARKMUST', 20.0, -29.0, evening, morning,
                                 exp_min=30.0, priority=3, moon='dark',
                                 mandatory=True)
    # A non-mandatory dark-only target, by contrast, should be filtered out.
    dark_skip = _windowed_target('DARKSKIP', 24.0, -29.0, evening, morning,
                                 exp_min=30.0, priority=1, moon='dark')

    plan = create_schedule(
        [dark_must, dark_skip], evening, morning, moon_phase='bright')

    names = [e.target.name for e in plan.scheduled]
    assert 'DARKMUST' in names           # override bypassed the moon filter
    assert 'DARKSKIP' not in names       # ordinary dark-only target excluded
    assert plan.unschedulable_mandatory == []


def test_mandatory_takes_the_free_slot_before_a_conflict(monkeypatch):
    """A short-window mandatory leg whose preferred slot collides with an
    earlier reservation must take the free slot BEFORE the conflict when
    sliding past it would leave its window. (Dec 15 dry run: the planner's
    own mid-night standard sat mid-window and WDFS0956-38's whole
    high-airmass leg was dropped.) The blocker has the narrower window, so
    least-slack ordering reserves it first."""
    import orchestrator.planner as planner_mod
    monkeypatch.setattr(planner_mod, '_get_airmass',
                        lambda coord, time, location: 1.1)
    evening, morning = calculate_twilight(DATE)
    t0 = evening + 3 * u.hour

    blocker = _windowed_target('BLOCKER', 20.0, -29.0, evening, morning,
                               exp_min=20.0, mandatory=True)
    blocker.transit_time = t0
    blocker.window_start = t0 - 20 * u.minute
    blocker.window_end = t0 + 20 * u.minute
    blocker.window_hours = 40 / 60.0
    short = _windowed_target('SHORT', 24.0, -29.0, evening, morning,
                             exp_min=20.0, mandatory=True)
    short.window_start = t0 - 45 * u.minute
    short.window_end = t0 + 30 * u.minute
    short.window_hours = 1.25
    short.transit_time = short.window_end          # best point at the edge

    plan = create_schedule([blocker, short], evening, morning,
                           moon_phase='dark')
    assert plan.unschedulable_mandatory == []
    e = next(e for e in plan.scheduled if e.target.name == 'SHORT')
    b = next(e for e in plan.scheduled if e.target.name == 'BLOCKER')
    assert e.end <= b.start + 1 * u.s              # placed before the blocker
    assert e.start >= short.window_start - 1 * u.s


def test_mandatory_fits_exactly_at_its_window_end(monkeypatch):
    """A block whose preferred slot is clamped to the window end is free:
    Time arithmetic used to put (end - dur) + dur picoseconds past the end,
    so the slot was refused and the block fell back to the window START,
    an hour from its best airmass."""
    import orchestrator.planner as planner_mod
    monkeypatch.setattr(planner_mod, '_get_airmass',
                        lambda coord, time, location: 1.1)
    evening, morning = calculate_twilight(DATE)
    t0 = evening + 3 * u.hour
    short = _windowed_target('SHORT', 24.0, -29.0, evening, morning,
                             exp_min=20.0, mandatory=True)
    short.window_start = t0 - 45 * u.minute
    short.window_end = t0 + 30 * u.minute
    short.window_hours = 1.25
    short.transit_time = short.window_end
    plan = create_schedule([short], evening, morning, moon_phase='dark')
    (e,) = [e for e in plan.scheduled if e.target.name == 'SHORT']
    assert e.end <= short.window_end + 1 * u.s
    assert e.start > short.window_start + 20 * u.minute   # not pushed to the start


def test_warmup_is_reserved_first_at_the_window_start(monkeypatch):
    """A 'warmup' mandatory target goes at the start of its window, before
    other mandatory targets' transit placement and the greedy fill."""
    import orchestrator.planner as planner_mod
    monkeypatch.setattr(planner_mod, '_get_airmass',
                        lambda coord, time, location: 1.1)
    # the reserved pass checks every minute on a grid: same fake airmass
    monkeypatch.setattr(planner_mod, '_get_airmass_grid',
                        lambda coord, times, location: np.full(len(times), 1.1))
    evening, morning = calculate_twilight(DATE)
    warm = _windowed_target('WARM', 20.0, -29.0, evening, morning,
                            exp_min=10.0, priority=4, mandatory=True)
    warm.keywords = ['warmup']
    must = _windowed_target('MUST', 24.0, -29.0, evening, morning,
                            exp_min=20.0, mandatory=True)
    must.transit_time = evening + 10 * u.minute   # would take the start
    rich = _windowed_target('RICH', 28.0, -29.0, evening, morning,
                            exp_min=30.0, priority=1)
    plan = create_schedule([rich, must, warm], evening, morning,
                           moon_phase='dark',
                           prioritizer_scores={'WARM': 1.0, 'MUST': 1.0,
                                               'RICH': 1e4})
    w = next(e for e in plan.scheduled if e.target.name == 'WARM')
    assert abs((w.start - evening).to(u.minute).value) < 1.0
    assert all(e.start >= w.start for e in plan.scheduled
               if e.target.name in ('MUST', 'RICH'))


def test_least_slack_mandatory_is_reserved_first(monkeypatch):
    """A standard's airmass leg that fits in ONE slot must get it even when a
    flexible mandatory target transits there. (Dec 15 staging: AT2026akwg,
    reserved in transit order, took WDFS0956-38's only airmass 1.0-1.2 slot.)"""
    import orchestrator.planner as planner_mod
    monkeypatch.setattr(planner_mod, '_get_airmass',
                        lambda coord, time, location: 1.1)
    evening, morning = calculate_twilight(DATE)
    leg = _windowed_target('LEG', 24.0, -29.0, evening, morning,
                           exp_min=10.0, mandatory=True)
    leg.window_start = morning - 20 * u.minute     # room for one slot only
    leg.window_end = morning
    leg.window_hours = 20 / 60
    leg.transit_time = morning - 10 * u.minute
    flex = _windowed_target('FLEX', 20.0, -29.0, evening, morning,
                            exp_min=10.0, mandatory=True)
    flex.transit_time = morning - 10 * u.minute    # transits in that slot,
    flex.window_end = morning                      # but could go anywhere
    plan = create_schedule([flex, leg], evening, morning, moon_phase='dark')
    assert plan.unschedulable_mandatory == []
    names = {e.target.name for e in plan.scheduled}
    assert {'LEG', 'FLEX'} <= names
