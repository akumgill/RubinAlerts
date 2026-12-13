"""Moon avoidance in the planner (added 2026-12-13).

The Dec 15/16 dry run through the queue put AT 2026akli first, 11 deg from a
39%-lit moon: nothing reaching the queue carried the selection pipeline's moon
penalty, and the scheduler never checked. The moon sets at 04:02 UT that night.
"""
from dataclasses import replace

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from orchestrator.config import LLAMASConfig
from orchestrator.planner import _find_window, _moon_ok

AKLI = SkyCoord(349.5186871 * u.deg, -12.0003246 * u.deg)
EVENING = Time("2026-12-16 00:37")
MORNING = Time("2026-12-16 08:38")
CFG = LLAMASConfig()


def test_slot_near_the_moon_is_refused_and_allowed_after_moonset():
    assert not _moon_ok(AKLI, Time("2026-12-16 01:20"), CFG)   # 11 deg away
    assert _moon_ok(AKLI, Time("2026-12-16 04:30"), CFG)       # moon down


def test_window_starts_at_moonset_and_rule_can_be_disabled():
    off = replace(CFG, moon_min_sep_deg=0.0)
    _, _, ws_off, _ = _find_window(AKLI, EVENING, MORNING, CFG.location,
                                   max_airmass=CFG.max_airmass, config=off)
    _, _, ws_on, _ = _find_window(AKLI, EVENING, MORNING, CFG.location,
                                  max_airmass=CFG.max_airmass, config=CFG)
    assert ws_off < Time("2026-12-16 01:00")
    # nothing until the moon has set (04:02 UT), if anything at all
    assert ws_on is None or ws_on >= Time("2026-12-16 04:00")


def test_far_from_the_moon_is_untouched():
    far = SkyCoord(150.0 * u.deg, 2.0 * u.deg)     # COSMOS, ~170 deg away
    assert _moon_ok(far, Time("2026-12-16 01:20"), CFG)
