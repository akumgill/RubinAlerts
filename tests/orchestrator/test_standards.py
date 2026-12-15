"""Tests for mid-night standard star insertion (chunk F: R10).

The design spec calls for 2-3 interleaved standards/night; select_standards now
inserts periodic mid-night standards on a fixed cadence
(config.standard_interleave_hours) in addition to start/end. Fully in-memory: a
temp standards.txt fixture in the real catalog format is parsed; no network/DB.
"""

import astropy.units as u
from astropy.time import Time

from orchestrator.config import LLAMASConfig
from orchestrator.planner import select_standards, create_schedule
from orchestrator.models import Target


# A dense ring of standards at dec ~ -29 (near the LCO zenith) spread across
# all RAs, so at least one is always low-airmass regardless of the hour.
def _write_standards(tmp_path):
    header = (
        "Star Name       RA   (2000)   Dec      V mag. Spec  Note\n"
        "               h  m  s       d  '  ''          type\n"
        "----------------------------------------------------------\n"
    )
    lines = [header]
    for i in range(24):
        # One standard per hour of RA, V=10.5 (ideal), dec near site latitude.
        name = f"STD{i:02d}"
        lines.append(
            f" {name}       {i:02d} 00 00.0  -29 00 00.0  10.50  G\n"
        )
    path = tmp_path / 'standards.txt'
    path.write_text(''.join(lines))
    return str(path)


def _night(hours):
    """Return (evening, morning) Times spanning ``hours`` of true night.

    Centred on local midnight at LCO (~04:00 UT) so the zenith-ring standards
    sit at low airmass through the whole window.
    """
    midnight = Time('2026-10-15 04:00:00', scale='utc')
    half = (hours / 2.0) * u.hour
    return midnight - half, midnight + half


def test_long_night_inserts_mid_standards(tmp_path):
    """An 8h night yields start + end + at least one mid standard (>= 3)."""
    path = _write_standards(tmp_path)
    config = LLAMASConfig(standard_interleave_hours=3.5)
    evening, morning = _night(8.0)

    start, end, mids = select_standards(path, evening, morning, config)

    assert start is not None
    assert end is not None
    assert len(mids) >= 1
    total = (1 if start else 0) + (1 if end else 0) + len(mids)
    assert total >= 3

    # Each mid standard's target time falls strictly inside the night.
    for s in mids:
        assert 'time' in s
        assert evening.mjd < s['time'].mjd < morning.mjd

    # Bounded: do not insert dozens (spec target is 2-3 total).
    assert len(mids) <= 3


def test_short_night_no_mid_standards(tmp_path):
    """A 2h night (below the cadence) gets only start + end, no mids."""
    path = _write_standards(tmp_path)
    config = LLAMASConfig(standard_interleave_hours=3.5)
    evening, morning = _night(2.0)

    start, end, mids = select_standards(path, evening, morning, config)

    assert start is not None
    assert end is not None
    assert mids == []


def test_mid_standards_lie_between_science_observations(tmp_path):
    """Through create_schedule, mid standards fall in time between the first
    and last scheduled science observations on a long night."""
    path = _write_standards(tmp_path)
    config = LLAMASConfig(standard_interleave_hours=3.5,
                          facility_standards=True)
    evening, morning = _night(8.0)

    # Many science targets spread across the RAs that transit during this
    # window, so the greedy schedule stays busy across the whole night and the
    # last science obs lands after the mid-night standards' target times.
    targets = []
    ras = [285, 300, 315, 330, 345, 0, 15, 30, 45, 60, 75, 90, 105, 120]
    for i, ra in enumerate(ras):
        t = Target(name=f"SCI{i:02d}", ra_deg=float(ra), dec_deg=-29.0,
                   priority=1, exposure_minutes=40.0, moon_constraint='any')
        t.transit_time = evening + (morning - evening) / 2
        t.window_start = evening
        t.window_end = morning
        t.window_hours = (morning - evening).to(u.hour).value
        targets.append(t)

    plan = create_schedule(targets, evening, morning, moon_phase='dark',
                           standards_path=path, config=config)

    assert plan.scheduled, "expected scheduled science targets"
    assert plan.standards_mid, "expected mid-night standards on an 8h night"

    first_sci = min(e.start.mjd for e in plan.scheduled)
    last_sci = max(e.end.mjd for e in plan.scheduled)
    for s in plan.standards_mid:
        assert first_sci < s['time'].mjd < last_sci


def test_airmass_spread_beats_minimising_airmass(tmp_path):
    """Standards measure the ATMOSPHERE, so the set needs a lever arm.

    Minimising airmass at every anchor — the old behaviour — gave 1.04/1.04/1.18
    on the real 2026-11-14 night: a span of 0.14, which no extinction fit can
    use. Spread mode must do materially better on the same night and catalogue.
    """
    from orchestrator.planner import (calculate_twilight, select_standards,
                                      DEFAULT_STANDARDS_PATH)
    from orchestrator.config import LLAMASConfig

    def span(spread):
        cfg = LLAMASConfig(std_airmass_spread=spread)
        ev, mo = calculate_twilight('2026-11-14', config=cfg)
        s0, s1, mid = select_standards(str(DEFAULT_STANDARDS_PATH), ev, mo, cfg)
        ams = [d['airmass'] for d in [s0] + (mid or []) + [s1] if d]
        assert len(ams) >= 2, "a night should still get its standards"
        return max(ams) - min(ams)

    narrow, wide = span(False), span(True)
    assert wide > narrow
    assert wide > 0.5, f"lever arm still too short to fit extinction: {wide:.2f}"


def test_high_airmass_anchor_may_exceed_the_normal_ceiling():
    """The usual std_max_airmass exists to keep flux-calibration visits near
    the zenith. It must not also forbid the high-airmass leg of the ladder,
    which is the whole point of the measurement."""
    from orchestrator.config import LLAMASConfig
    cfg = LLAMASConfig()
    assert cfg.std_airmass_spread is True
    assert cfg.std_spread_max_airmass > cfg.std_max_airmass
    assert cfg.std_max_airmass < cfg.std_high_airmass <= cfg.std_spread_max_airmass


def test_empty_night_still_returns_a_plan(tmp_path, monkeypatch):
    """A night with nothing queued must return its geometry, not raise.

    This is the regression that an emulated test missed: the ladder-integrity
    block was inserted into _empty_night instead of preview_plan, so every
    unqueued night 500'd and the real check never ran at all.
    """
    from api.scheduler_bridge import _empty_night
    from orchestrator.config import LLAMASConfig
    out = _empty_night("2026-12-15", "dark", "LLAMAS", LLAMASConfig())
    assert out["date"] == "2026-12-15"
    assert out["n_scheduled"] == 0 and out["timeline"] == []
    assert out["warnings"] == []          # key present so callers can rely on it
    assert out["dark_hours"] and out["dark_hours"] > 0


def test_enqueue_standards_reserves_every_leg_at_an_ordinary_tier():
    """A ladder whose legs compete with science loses legs and yields nothing
    (verified on the 2026-11-14 night), so every leg holds a reserved slot by
    default. The reservation is its own setting: the tier is P1, since P0 is
    kept for interrupts."""
    import importlib.util, os, sys
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    spec = importlib.util.spec_from_file_location(
        "enqueue_standards", os.path.join(repo, "scripts", "enqueue_standards.py"))
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    std = [{"name": "WDFS0238-36", "ra": 39.6, "dec": -36.0, "mag": 18.2}]
    items = m.build_pseudo_targets(std, [(1.0, 1.2), (1.5, 1.74)],
                                   exposure_minutes=10)
    assert [i["priority"] for i in items] == ["P1", "P1"]
    assert all(i["reserved"] is True for i in items)
    src = open(os.path.join(repo, "scripts", "enqueue_standards.py")).read()
    assert '"--priority", default="P1"' in src
    assert "reserved=not args.no_reserve" in src


def test_dashboard_window_of_an_airmass_leg_is_its_bin():
    """A WDFS leg is observable only inside its airmass bin, which may run past
    the site limit, and a bin crossed twice shows the run holding the slot."""
    from api.scheduler_bridge import _obs_window
    labels = [f"0{h}:{m}0" for h in range(1, 8) for m in range(6)]  # 01:00..07:50
    # rises then sets: 1.9 -> 1.0 at the middle -> 1.9
    n = len(labels)
    am = [round(1.0 + 0.9 * abs(i - n // 2) / (n // 2), 2) for i in range(n)]
    sci = _obs_window(am, labels, 1.6)
    assert sci["window_flag"] != "leg"
    low = _obs_window(am, labels, 1.6, leg_bin=(1.0, 1.2))
    assert low["window_flag"] == "leg"
    assert all(1.0 <= a <= 1.2 for a, lab in zip(am, labels)
               if low["obs_start"] <= lab <= low["obs_end"])
    # 1.5-1.74 is crossed rising and setting; beyond the 1.6 site limit too
    rising = _obs_window(am, labels, 1.6, leg_bin=(1.5, 1.74))
    setting = _obs_window(am, labels, 1.6, leg_bin=(1.5, 1.74), prefer="07:00")
    assert rising["obs_end"] < "04:00" < setting["obs_start"]
    assert max(a for a, lab in zip(am, labels)
               if rising["obs_start"] <= lab <= rising["obs_end"]) > 1.6
    # the planner checks a leg at mid-visit: a 20-min visit may start 10 min
    # (one grid step) before the star enters the bin
    early = _obs_window(am, labels, 1.6, leg_bin=(1.0, 1.2), half_visit_min=10)
    assert labels.index(early["obs_start"]) == labels.index(low["obs_start"]) - 1
    assert "start" in early["window_note"] and "1.0-1.2" in early["window_note"]
    never = _obs_window(am, labels, 1.6, leg_bin=(2.0, 2.5))
    assert never["window_flag"] == "none" and never["obs_start"] is None
