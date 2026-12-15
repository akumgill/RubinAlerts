"""Scheduling engine for LLAMAS observing plans.

Computes twilight, observability windows, and creates greedy schedules
optimized for priority and airmass.
"""

import logging
import math
import re
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
from astropy.coordinates import SkyCoord, AltAz, get_sun, get_body
from astropy.time import Time
import astropy.units as u

from .config import LLAMAS_CONFIG, LLAMASConfig
from .models import Target, ScheduledEntry, ObsPlan
from .target_ledger import phase_bucket

logger = logging.getLogger(__name__)

# Default path to spectrophotometric standards catalog
DEFAULT_STANDARDS_PATH = (
    Path(__file__).parent.parent / 'ref' / 'LDSS_ObsPlan_Generator' / 'standards.txt'
)

# Per-degree penalty applied to the slew (angular separation) from the
# previously-scheduled target. The 1-minute IFU overhead (config.overhead_min)
# assumes negligible slew, so this term compensates by gently discouraging picks
# that cross the sky. It is deliberately *modest* (0.5 pt/deg) so it tie-breaks
# between near-equal candidates and keeps DDF clusters together, rather than
# dominating the science/airmass terms (airmass alone is weighted ×10). This is
# NOT a full path optimizer — just a greedy nudge toward the current pointing.
SLEW_PENALTY = 0.5

# Value-density nudge: a greedy scheduler that ranks purely by score packs
# fewer total-merit minutes than one that (gently) prefers shorter exposures —
# classic knapsack. The bonus is bounded (<= 15 points, less than one
# priority tier) so it reorders near-ties but cannot leapfrog science
# priority: score += BONUS * min(REF/exposure, 3).
EXPOSURE_DENSITY_BONUS = 5.0
EXPOSURE_DENSITY_REF_MIN = 45.0

# Urgency: a target whose observable window is about to close is not merely a
# worse pick if deferred — it is LOST. Every other nudge here answers "which
# target is best now"; this one answers "which target will still be there
# later", which no amount of tuning a goodness-now bonus can express.
#
# Motivated by the 2026-09-08 backtest against Yize Dong's real Sep 6 plan. He
# opened the night with 2026ejy (P2), which had a 56-min window and needed 37
# min of it: 19 minutes of slack against 224 for everything else. Our scheduler
# took the lowest-airmass P1 instead and lost 2026ejy entirely.
#
# Applied as a MULTIPLIER on the value term, not a flat bonus, so it scales
# with what is actually at stake: a P2 about to set outranks a comfortable P1,
# while a P5 about to set (value 0) still preempts nothing. A flat bonus large
# enough to save the P2 would also have let the P5 jump the queue.
URGENCY_AT_RISK_MULTIPLIER = 2.0

# Within-night fairness nudge (PI policy, 2026-07-13): a multi-program split
# should stay "at least close" to the allocation shares without being a hard
# wall — the most interesting target can still win, and reconcile trues up
# afterwards. The under-served program (relative to its share of tonight's
# allocations) gets a bounded boost proportional to its deficit; the cap is
# below one priority tier so fairness reorders near-ties, never science.
NIGHT_BALANCE_BONUS = 25.0


# ---------------------------------------------------------------------------
# Twilight
# ---------------------------------------------------------------------------

def calculate_twilight(date_str: str,
                       config: LLAMASConfig = None) -> Tuple[Time, Time]:
    """Compute astronomical twilight times for a given UT date.

    Finds when the Sun crosses the configured sun altitude threshold
    (default -18 deg for astronomical twilight).

    Parameters
    ----------
    date_str : str
        Observing date in YYYY-MM-DD format.
    config : LLAMASConfig, optional
        Configuration; defaults to LLAMAS_CONFIG.

    Returns
    -------
    (evening_twilight, morning_twilight) : tuple of Time
    """
    if config is None:
        config = LLAMAS_CONFIG

    # Search from local noon (UT ~16:00 for Chile) over 24 hours
    noon = Time(f'{date_str} 16:00:00', scale='utc')
    times = noon + np.linspace(0, 24, 1441) * u.hour
    sun_alt = get_sun(times).transform_to(
        AltAz(obstime=times, location=config.location)
    ).alt.deg

    threshold = config.twilight_sun_alt
    evening_idx = None
    morning_idx = None

    for i in range(len(sun_alt) - 1):
        if sun_alt[i] > threshold and sun_alt[i + 1] <= threshold:
            evening_idx = i
        if sun_alt[i] <= threshold and sun_alt[i + 1] > threshold and evening_idx is not None:
            morning_idx = i
            break

    if evening_idx is None or morning_idx is None:
        raise ValueError(f"Could not compute twilight for {date_str}")

    evening = times[evening_idx]
    morning = times[morning_idx]
    logger.info("Twilight: evening %s, morning %s (%.1f hrs)",
                evening.iso[11:16], morning.iso[11:16],
                (morning - evening).to(u.hour).value)
    return evening, morning


# ---------------------------------------------------------------------------
# Airmass utilities
# ---------------------------------------------------------------------------

# Night-length specs accepted from the observing calendar. Magellan nights are
# routinely SPLIT between programs — 3 of the next 4 MAGNETS LLAMAS nights are
# halves — so a plan built over full twilight would schedule into time the
# program does not own and over-promise by ~2x.
NIGHT_LENGTHS = ("full", "first-half", "second-half")


def night_window(evening: Time, morning: Time,
                 length: str = "full") -> Tuple[Time, Time]:
    """Narrow a twilight-to-twilight span to the part this program owns.

    ``length`` is one of ``full`` / ``first-half`` / ``second-half`` (also
    accepts ``first_half``, ``firsthalf``, ``1st-half``, and the bare legacy
    ``half``). The split point is the midpoint between astronomical twilights,
    which is the convention LCO half-nights use.

    A bare ``half`` is AMBIGUOUS. It is read as the first half — the observed
    convention in the plans we have — and warned about, so a calendar entry
    that never got disambiguated is visible rather than silently assumed.

    Unknown values fall back to the full night with a warning: a scheduling
    window is not the place to raise on a typo in a reference file.
    """
    key = str(length or "full").strip().lower().replace("_", "-")
    key = {"firsthalf": "first-half", "1st-half": "first-half",
           "secondhalf": "second-half", "2nd-half": "second-half"}.get(key, key)
    if key == "full":
        return evening, morning
    midpoint = evening + (morning - evening) / 2
    if key == "half":
        logger.warning("night length 'half' is ambiguous — reading it as "
                       "first-half; set first-half/second-half explicitly")
        return evening, midpoint
    if key == "first-half":
        return evening, midpoint
    if key == "second-half":
        return midpoint, morning
    logger.warning("unknown night length %r — scheduling the full night",
                   length)
    return evening, morning


def _get_airmass(coord: SkyCoord, time: Time, location) -> float:
    """Compute airmass for a single coordinate at a single time."""
    alt = coord.transform_to(AltAz(obstime=time, location=location)).alt.deg
    if alt > 0:
        return 1.0 / np.sin(np.radians(alt))
    return float('inf')


def _get_airmass_grid(coord: SkyCoord, times, location) -> np.ndarray:
    """Compute airmass over a time grid (vectorized)."""
    alt = coord.transform_to(AltAz(obstime=times, location=location)).alt.deg
    with np.errstate(divide='ignore', invalid='ignore'):
        am = 1.0 / np.sin(np.radians(alt))
        am[alt <= 0] = np.inf
    return am


def _moon_illum(time: Time) -> float:
    """Illuminated fraction of the moon at ``time`` (from sun-moon elongation)."""
    elong = get_sun(time).separation(get_body("moon", time)).radian
    return float((1.0 - np.cos(elong)) / 2.0)


_MOON_TRACK_CACHE: dict = {}


def _moon_track(times, location):
    """Topocentric moon (AltAz) over a time grid, cached per night grid.

    Every target's window search uses the same 500-point grid, so the moon is
    computed once per night rather than once per target."""
    key = (round(float(times[0].jd), 7), round(float(times[-1].jd), 7),
           len(times), str(location))
    hit = _MOON_TRACK_CACHE.get(key)
    if hit is None:
        frame = AltAz(obstime=times, location=location)
        moon = get_body("moon", times, location).transform_to(frame)
        illum = _moon_illum(times[len(times) // 2])
        if len(_MOON_TRACK_CACHE) > 8:
            _MOON_TRACK_CACHE.clear()
        hit = _MOON_TRACK_CACHE[key] = (frame, moon, illum)
    return hit


def _moon_ok_grid(coord: SkyCoord, times, location, config) -> np.ndarray:
    """Boolean mask over ``times``: False where the moon rule refuses the target.

    Refused = moon above the horizon AND at least config.moon_avoid_min_illum
    lit AND closer than config.moon_min_sep_deg (topocentric: the moon's
    parallax is ~1 deg, and mixing geocentric and ICRS frames gives nonsense).
    """
    min_sep = getattr(config, "moon_min_sep_deg", 0.0) if config else 0.0
    if not min_sep or min_sep <= 0:
        return np.ones(len(times), dtype=bool)
    frame, moon, illum = _moon_track(times, location)
    if illum < getattr(config, "moon_avoid_min_illum", 0.0):
        return np.ones(len(times), dtype=bool)
    sep = coord.transform_to(frame).separation(moon).deg
    return ~((moon.alt.deg > 0) & (sep < min_sep))


def _moon_ok(coord: SkyCoord, time: Time, config) -> bool:
    """Slot-time moon check (scalar form of _moon_ok_grid)."""
    min_sep = getattr(config, "moon_min_sep_deg", 0.0)
    if not min_sep or min_sep <= 0:
        return True
    frame = AltAz(obstime=time, location=config.location)
    moon = get_body("moon", time, config.location).transform_to(frame)
    if moon.alt.deg <= 0:
        return True
    if _moon_illum(time) < getattr(config, "moon_avoid_min_illum", 0.0):
        return True
    return coord.transform_to(frame).separation(moon).deg >= min_sep


def _airmass_bounds(t, config) -> tuple:
    """Effective (lo, hi) airmass bounds for scheduling ``t`` (stamped #5).

    No per-target range -> (1.0, config.max_airmass), the historical behavior.
    An explicit range is a HARD constraint that OVERRIDES the global limit
    (standards bins may sit entirely above config.max_airmass); a min-only
    range leaves the top unbounded (horizon physics still applies)."""
    lo = getattr(t, 'airmass_min', float('nan'))
    hi = getattr(t, 'airmass_max', float('nan'))
    has_lo = isinstance(lo, (int, float)) and math.isfinite(lo)
    has_hi = isinstance(hi, (int, float)) and math.isfinite(hi)
    if not has_lo and not has_hi:
        return 1.0, config.max_airmass
    return ((float(lo) if has_lo else 1.0),
            (float(hi) if has_hi else float('inf')))


def _am_ok(t, am: float, config) -> bool:
    """Slot-time airmass check against the target's effective bounds. This is
    what enforces a min-airmass band through its mid-window violation (the
    [start, end] envelope from _find_window is not gap-free)."""
    lo, hi = _airmass_bounds(t, config)
    return lo <= am <= hi


def _zenith_cone_deg(config) -> float:
    cone = getattr(config, 'zenith_avoid_deg', 0.0) if config else 0.0
    return float(cone) if cone and cone > 0 else 0.0


def _zenith_x(config) -> float:
    """Airmass at the edge of the zenith cone (1.0 when the cone is off)."""
    cone = _zenith_cone_deg(config)
    return 1.0 / math.cos(math.radians(cone)) if cone else 1.0


def _zenith_clear(coord: SkyCoord, start: Time, end: Time, config) -> bool:
    """True if a visit over [start, end] stays outside the zenith cone
    (config.zenith_avoid_deg). The zenith distance is smallest at transit,
    so: a slot that contains the meridian crossing is refused whenever
    |dec - lat| < cone, and any other slot is checked at its two ends.
    Hour angles come from GMST and the J2000 position: precession moves the
    star ~0.4 deg, small against a 10 deg cone."""
    cone = _zenith_cone_deg(config)
    if not cone:
        return True
    lat = config.location.lat.deg
    dec = coord.dec.deg
    if abs(dec - lat) >= cone:
        return True
    lon = config.location.lon.deg

    def _ha(t):
        gmst = (280.46061837 + 360.98564736629 * (t.jd - 2451545.0)) % 360.0
        return (gmst + lon - coord.ra.deg + 180.0) % 360.0 - 180.0

    h0, h1 = _ha(start), _ha(end)
    if h0 <= 0.0 <= h1:
        return False
    sp, cp = math.sin(math.radians(lat)), math.cos(math.radians(lat))
    sd, cd = math.sin(math.radians(dec)), math.cos(math.radians(dec))
    for h in (h0, h1):
        cz = sp * sd + cp * cd * math.cos(math.radians(h))
        if math.degrees(math.acos(max(-1.0, min(1.0, cz)))) < cone:
            return False
    return True


# A target's notes can pin it to a stretch of the night: "[UT 01:12-01:40]"
# (an extinction-star visit at high airmass, early). The planner keeps the
# visit inside that stretch, as it keeps it inside its airmass band.
_UT_TAG = re.compile(r'\[\s*UT\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*\]',
                     re.IGNORECASE)


def _ut_window(t, evening: Time, morning: Time) -> Optional[tuple]:
    """(start, end) Times of the [UT hh:mm-hh:mm] tag in ``t.notes`` on this
    night, or None. Each time is taken on the date that puts it within 12 h
    of the middle of the night, so a stretch can cross 00:00 UT."""
    m = _UT_TAG.search(str(getattr(t, 'notes', '') or ''))
    if not m:
        return None
    h0, m0, h1, m1 = (int(x) for x in m.groups())
    mid = evening + (morning - evening) / 2
    day = Time(mid.iso[:10], scale='utc')

    def _at(h, mi):
        x = day + (h * 60 + mi) * u.min
        if (x - mid).to_value(u.hour) > 12:
            x = x - 1 * u.day
        elif (mid - x).to_value(u.hour) > 12:
            x = x + 1 * u.day
        return x

    a, b = _at(h0, m0), _at(h1, m1)
    return (a, b) if b > a else None


def _own_band(t) -> bool:
    """True for a target with its own airmass band (a standard's leg, an
    extinction-star visit): it is there for its airmass."""
    return any(isinstance(v, (int, float)) and math.isfinite(v)
               for v in (getattr(t, 'airmass_min', float('nan')),
                         getattr(t, 'airmass_max', float('nan'))))


def _moon_ratio(t, times, config) -> np.ndarray:
    """sky.moon_ratio_grid for ``t`` on ``times`` (the moon track cached)."""
    from .sky import moon_ratio_grid, phase_angle_deg
    frame, moon, illum = _moon_track(times, config.location)
    mag = getattr(t, 'mag', float('nan'))
    try:
        mag = float(mag)
    except (TypeError, ValueError):
        mag = float('nan')
    return moon_ratio_grid(
        t.coord, times, config.location, mag, moon, phase_angle_deg(illum),
        seeing_area_exponent=float(getattr(config, 'airmass_time_exponent',
                                           1.2)),
        frame=frame)


def _exposure_factor_grid(t, times, config) -> np.ndarray:
    """Time a visit to ``t`` needs at each of ``times``, relative to dark sky
    at the zenith (orchestrator/sky.py: airmass, moonlight, seeing)."""
    from .sky import exposure_factor_grid, phase_angle_deg
    frame, moon, illum = _moon_track(times, config.location)
    mag = getattr(t, 'mag', float('nan'))
    try:
        mag = float(mag)
    except (TypeError, ValueError):
        mag = float('nan')
    return exposure_factor_grid(
        t.coord, times, config.location, mag, moon, phase_angle_deg(illum),
        seeing_area_exponent=float(getattr(config, 'airmass_time_exponent',
                                           1.2)),
        frame=frame)


def _find_window(coord: SkyCoord, evening: Time, morning: Time,
                 location, max_airmass: float,
                 min_airmass: float = 1.0, config=None,
                 ut_window: Optional[tuple] = None) -> tuple:
    """Find the observable window for a target.

    ``min_airmass``/``max_airmass`` bound the target's ALLOWED airmass band
    (per-target ranges from stamped #5; the default band is [1, global max]).
    Note the returned [start, end] span is the ENVELOPE of allowed times —
    for a min-airmass band it can contain a mid-night violation (the target
    culminating too high), which the scheduler re-checks per slot.

    Returns
    -------
    (transit_time, min_airmass, window_start, window_end) — transit/min are
    the best allowed point — or (None, None, None, None) if the target never
    enters the allowed band.
    """
    duration_min = (morning - evening).to(u.minute).value
    times = evening + np.linspace(0, duration_min, 500) * u.minute
    am = _get_airmass_grid(coord, times, location)

    obs_mask = (am <= max_airmass) & (am >= min_airmass)
    if config is not None:
        # moon avoidance (config.moon_min_sep_deg); the slot loop re-checks
        # with _moon_ok, so an envelope with a moon gap in it stays safe
        obs_mask &= _moon_ok_grid(coord, times, location, config)
        # the zenith cone: the window envelope is unchanged (the cone sits
        # mid-window), but the best point becomes the cone's edge
        obs_mask &= am >= _zenith_x(config)
    if ut_window is not None:
        tm = times.mjd
        obs_mask &= (tm >= ut_window[0].mjd) & (tm <= ut_window[1].mjd)
    if not np.any(obs_mask):
        return None, None, None, None

    idx = np.where(obs_mask)[0]
    best = idx[np.argmin(am[idx])]      # best ALLOWED point, not global min
    transit_time = times[best]
    min_am = float(am[best])
    window_start = times[idx[0]]
    window_end = times[idx[-1]]

    return transit_time, min_am, window_start, window_end


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------

def _is_honored_mustsee(t: Target, primary_program: Optional[str]) -> bool:
    """True if ``t`` is a must-see (mandatory) target whose guarantee holds
    tonight under the night-primary policy.

    A mandatory target is HONORED when there is no designated primary
    (``primary_program is None`` — backward-compatible: all must-see honored) or
    when its program matches tonight's primary. Non-primary must-see targets are
    NOT honored: they are demoted to normal targets (the gating itself lives in
    ``create_schedule``; this helper just identifies the honored ones so the
    short-window drop can exempt them)."""
    if not getattr(t, 'mandatory', False):
        return False
    return primary_program is None or t.program == primary_program


def compute_observability(targets: List[Target], evening: Time,
                          morning: Time,
                          config: LLAMASConfig = None,
                          primary_program: Optional[str] = None,
                          dropped: Optional[list] = None) -> List[Target]:
    """Populate observability windows and filter unobservable targets.

    Parameters
    ----------
    targets : list of Target
        Input targets with ra_deg, dec_deg, exposure_minutes populated.
    evening, morning : Time
        Twilight boundaries.
    config : LLAMASConfig, optional
    primary_program : str, optional
        Tonight's designated primary program (from the nights CSV). HONORED
        must-see targets (mandatory AND allowed by the primary rule) are exempt
        from the short-window drop below so their guarantee actually holds — see
        ``_is_honored_mustsee``. None (the default) honors all must-see targets.
    dropped : list, optional
        Out-parameter. When given, every filtered-out target is appended as
        ``(target, reason)`` so callers can report WHY a submitted target is
        absent from the plan instead of letting it vanish on a debug log. This
        matters most for airmass-binned standards, where a bin the star never
        reaches tonight is a routine and expected outcome that the observer
        still needs told about.

    Returns
    -------
    list of Target
        Observable targets with window fields populated.
    """
    if config is None:
        config = LLAMAS_CONFIG

    observable = []
    for t in targets:
        am_lo, am_hi = _airmass_bounds(t, config)
        utw = _ut_window(t, evening, morning)
        transit, min_am, ws, we = _find_window(
            t.coord, evening, morning, config.location,
            max_airmass=am_hi, min_airmass=am_lo, config=config,
            ut_window=utw,
        )
        if transit is None and utw is not None:
            logger.debug("Not observable in its UT window: %s", t.name)
            if dropped is not None:
                dropped.append((t, f"never inside airmass {am_lo:.1f}-"
                                   f"{am_hi:.1f} during UT "
                                   f"{utw[0].iso[11:16]}-{utw[1].iso[11:16]}"))
            continue
        if transit is None:
            # No window at all (never reaches the airmass limit). Even an
            # HONORED must-see target cannot be scheduled here — it will land in
            # unschedulable_mandatory + warn in create_schedule. Drop it so it
            # is not carried forward as observable.
            logger.debug("Not observable: %s", t.name)
            if dropped is not None:
                # airmass alone, or the moon? Say which — "too close to the
                # moon" is worth knowing late in the night after moonset.
                am_only = _find_window(t.coord, evening, morning,
                                       config.location, max_airmass=am_hi,
                                       min_airmass=am_lo)[0]
                if am_only is not None:
                    dropped.append((t, f"within {config.moon_min_sep_deg:.0f} "
                                       f"deg of the moon whenever inside "
                                       f"airmass {am_lo:.1f}-{am_hi:.1f}"))
                else:
                    dropped.append((t, f"never inside airmass "
                                       f"{am_lo:.1f}-{am_hi:.1f} tonight"))
            continue

        t.transit_time = transit
        t.min_airmass = min_am
        t.window_start = ws
        t.window_end = we
        t.window_hours = (we - ws).to(u.hour).value

        # Check window is long enough for exposure + overhead. EXEMPT honored
        # must-see targets: a guaranteed target with a short-but-nonzero window
        # must still reach the reservation pass (its guarantee outranks the
        # normal minimum-window cutoff), so we keep it even when the window is
        # shorter than a full exposure+overhead block.
        needed = t.exposure_minutes + config.visit_overhead_minutes
        if not math.isfinite(needed):
            needed = config.fallback_exposure_minutes + config.visit_overhead_minutes
        window_min = t.window_hours * 60.0
        if window_min < needed:
            if _is_honored_mustsee(t, primary_program):
                logger.info("Window too short for must-see %s (%.0f < %.0f "
                            "min) — kept (guaranteed)", t.name, window_min,
                            needed)
            else:
                logger.debug("Window too short for %s (%.0f < %.0f min)",
                             t.name, window_min, needed)
                if dropped is not None:
                    dropped.append((t, f"only {window_min:.0f} min inside "
                                       f"airmass {am_lo:.1f}-{am_hi:.1f} "
                                       f"tonight; needs {needed:.0f} min"))
                continue

        observable.append(t)

    logger.info("Observable: %d / %d targets", len(observable), len(targets))
    return observable


# ---------------------------------------------------------------------------
# Standard star selection
# ---------------------------------------------------------------------------

def _parse_standards(filename: str) -> list:
    """Parse the spectrophotometric standards catalog.

    Expects the same fixed-width format as Alex's standards.txt.
    """
    # Regex to handle multi-word names (e.g., "NGC 7293") in fixed-width format.
    # Pattern: name (2+ spaces) RA_h RA_m RA_s (space) Dec_d Dec_m Dec_s (space) Vmag (space) type
    std_re = re.compile(
        r'\s*(.+?)\s{2,}'           # name (greedy until 2+ spaces)
        r'(\d\d)\s+(\d\d)\s+([\d.]+)\s+'  # RA: h m s
        r'([+-]?\d\d)\s+(\d\d)\s+([\d.]+)\s+'  # Dec: d m s
        r'([\d.]+)'                 # V magnitude
        r'(?:\s+(.*))?'             # optional spectral type
    )

    standards = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('Star') or line.startswith('-') or line.startswith('h '):
                continue

            m = std_re.match(line)
            if not m:
                continue

            try:
                name = m.group(1).strip()
                ra_str = f"{m.group(2)}:{m.group(3)}:{m.group(4)}"
                dec_str = f"{m.group(5)}:{m.group(6)}:{m.group(7)}"
                vmag = float(m.group(8))
                spec_type = (m.group(9) or '').strip()

                coord = SkyCoord(ra=ra_str, dec=dec_str, unit=(u.hourangle, u.deg))
                standards.append({
                    'name': name, 'ra': ra_str, 'dec': dec_str,
                    'coord': coord, 'vmag': vmag, 'spec_type': spec_type,
                })
            except (ValueError, IndexError):
                continue

    return standards


def _best_standard_at(suitable: list, obs_time: Time, config: LLAMASConfig,
                      exclude: set = None, target_airmass: float = None,
                      prefer: str = None, max_airmass: float = None
                      ) -> Tuple[Optional[dict], Optional[float]]:
    """Pick the highest-scoring suitable standard observable at ``obs_time``.

    By default scoring favours LOW airmass and proximity to the ideal V
    magnitude — right for a flux-calibration visit.

    Pass ``target_airmass`` to aim at a particular airmass instead, which is
    what an extinction measurement needs: the fit wants a lever arm, not three
    visits all at the zenith. ``prefer`` names a star already chosen earlier in
    the night and bonuses it, because the cleanest extinction constraint comes
    from the SAME star at two airmasses (its intrinsic spectrum cancels).
    ``max_airmass`` overrides the usual ceiling, which is otherwise low enough
    to forbid the high-airmass end of the ladder outright.

    Returns (std, airmass) or (None, None) if none is observable.
    """
    exclude = exclude or set()
    best = None
    best_score = -np.inf
    best_am = None
    cap = max_airmass if max_airmass is not None else config.std_max_airmass
    for std in suitable:
        if std['name'] in exclude:
            continue
        am = _get_airmass(std['coord'], obs_time, config.location)
        if am > cap or am < 1.0:
            continue
        mag_penalty = abs(std['vmag'] - config.std_ideal_vmag)
        if target_airmass is None:
            score = -am * 10 - mag_penalty * 2
        else:
            score = -abs(am - target_airmass) * 10 - mag_penalty * 2
        if prefer and std['name'] == prefer:
            score += getattr(config, 'std_same_star_bonus', 0.0)
        if score > best_score:
            best_score = score
            best = std
            best_am = am
    return best, best_am


def _std_dict(std: dict, am: float, time: Optional[Time] = None) -> dict:
    """Build the output dict for a chosen standard."""
    d = {
        'name': std['name'], 'ra': std['ra'], 'dec': std['dec'],
        'vmag': std['vmag'], 'airmass': am,
        'spec_type': std.get('spec_type', ''),
    }
    if time is not None:
        d['time'] = time
    return d


def select_standards(standards_path: str, evening: Time, morning: Time,
                     config: LLAMASConfig = None
                     ) -> Tuple[Optional[dict], Optional[dict], List[dict]]:
    """Select standard stars for start, end, and (long nights) mid-night.

    In addition to the start/end pair, periodic mid-night standards are
    inserted when the night is longer than ``config.standard_interleave_hours``
    (R10) — the design spec calls for 2-3 interleaved standards/night for
    spectrophotometric calibration. The number of mid standards is bounded by
    the night length divided by the cadence, so it stays at the spec's 2-3
    total rather than dozens.

    Parameters
    ----------
    standards_path : str
        Path to standards.txt catalog.
    evening, morning : Time
        Twilight boundaries.
    config : LLAMASConfig, optional

    Returns
    -------
    (start_std, end_std, mid_stds) : tuple
        start_std/end_std are dict or None; mid_stds is a (possibly empty)
        list of dicts. Each dict has: name, ra, dec, vmag, airmass, spec_type
        (mid dicts also carry 'time').
    """
    if config is None:
        config = LLAMAS_CONFIG

    if not Path(standards_path).exists():
        logger.warning("Standards file not found: %s", standards_path)
        return None, None, []

    all_stds = _parse_standards(standards_path)
    suitable = [s for s in all_stds
                if config.std_min_vmag <= s['vmag'] <= config.std_max_vmag]

    # Start standard: ~15 min before evening twilight
    best_start, best_start_am = _best_standard_at(
        suitable, evening - 15 * u.minute, config)

    # End standard: ~15 min after morning twilight (avoid reusing start)
    exclude_end = {best_start['name']} if best_start else set()
    best_end, best_end_am = _best_standard_at(
        suitable, morning + 15 * u.minute, config, exclude=exclude_end)

    start_dict = None
    if best_start:
        start_dict = _std_dict(best_start, best_start_am)
        logger.info("Start standard: %s (V=%.2f, AM=%.2f)",
                     best_start['name'], best_start['vmag'], best_start_am)
    else:
        logger.warning("No suitable start standard found")

    # The end-of-night anchor is the other obvious place for the high-airmass
    # leg: a star near the horizon at dawn is exactly what the fit needs, and
    # re-using the start standard makes the comparison intrinsic-spectrum-free.
    if getattr(config, 'std_airmass_spread', False) and start_dict:
        alt_end, alt_end_am = _best_standard_at(
            suitable, morning, config,
            target_airmass=config.std_high_airmass,
            prefer=start_dict.get('name'),
            max_airmass=config.std_spread_max_airmass)
        if alt_end is not None and (
                best_end_am is None or alt_end_am > best_end_am):
            best_end, best_end_am = alt_end, alt_end_am

    end_dict = None
    if best_end:
        end_dict = _std_dict(best_end, best_end_am)
        logger.info("End standard: %s (V=%.2f, AM=%.2f)",
                     best_end['name'], best_end['vmag'], best_end_am)
    else:
        logger.warning("No suitable end standard found")

    # Mid-night standards on a fixed cadence (R10). Skip entirely if the night
    # is no longer than one cadence interval — the start/end pair suffices.
    mid_dicts = []
    night_hours = (morning - evening).to(u.hour).value
    cadence = config.standard_interleave_hours
    if cadence > 0 and night_hours > cadence:
        # Number of mid points = interior cadence boundaries. e.g. an 8h night
        # at a 3.5h cadence -> boundaries at 3.5h, 7.0h -> 2 mids.
        n_mid = max(1, int(math.floor(night_hours / cadence)) - 1)
        for k in range(1, n_mid + 1):
            obs_time = evening + (k * cadence) * u.hour
            if obs_time >= morning:
                break
            # With spread on, the LAST mid anchor chases high airmass and
            # prefers the star already taken at low airmass — that pair is the
            # extinction measurement. Earlier anchors stay low-airmass flux
            # calibrations.
            spread = getattr(config, 'std_airmass_spread', False)
            if spread and k == n_mid:
                best_mid, best_mid_am = _best_standard_at(
                    suitable, obs_time, config,
                    target_airmass=config.std_high_airmass,
                    prefer=(start_dict or {}).get('name'),
                    max_airmass=config.std_spread_max_airmass)
            else:
                best_mid, best_mid_am = _best_standard_at(
                    suitable, obs_time, config)
            if best_mid is None:
                logger.debug("No suitable mid standard at %s", obs_time.iso[11:16])
                continue
            mid_dicts.append(_std_dict(best_mid, best_mid_am, time=obs_time))
            logger.info("Mid standard: %s (V=%.2f, AM=%.2f) @ %s",
                        best_mid['name'], best_mid['vmag'], best_mid_am,
                        obs_time.iso[11:16])

    return start_dict, end_dict, mid_dicts


# ---------------------------------------------------------------------------
# Main scheduling
# ---------------------------------------------------------------------------

def reorder_for_airmass(entries: list, fixed_names: set, blocks: list,
                        evening: Time, morning: Time,
                        config: LLAMASConfig) -> Optional[dict]:
    """Reorder the greedy fill's visits to lose less exposure to airmass.

    The greedy loop fills each slot with the best target NOW, so a target
    that is best at twilight and setting can wait behind targets that will
    be just as good an hour later (Dec 15: AT2026akfw, AT2026allh and
    171264332324667429 planned at airmass 1.41-1.52, all at ~1.1 at
    twilight). This keeps the same visits with the same lengths, and leaves
    every reserved block (warm-ups, WDFS legs, reserved targets, mid-night
    standards) where it is. Between those, it moves visits (within a gap or
    to another gap) while every visit stays inside its window, inside its
    airmass bounds at every minute, clear of the moon, no worse than the
    greedy plan's worst visit, never behind a lower-priority visit it was
    ahead of, and every gap still fits, and clear of the zenith cone. Cost:
    effective exposure lost against dark sky at the zenith,
    sum(exposure x (1 - mean(1 / F))), F the exposure factor of
    orchestrator/sky.py (airmass and moonlight; config.exposure_sky_model),
    or F = X**p, p = config.airmass_time_exponent, with the model off.
    Local search from the greedy order (best move first, swaps and moves),
    so it is deterministic and can only improve on the greedy order.

    Visit lengths must not depend on the order, so it does nothing when the
    slew term is on (config.slew_rate_deg_per_min > 0). Changes ``entries``
    in place. Returns {'lost_before', 'lost_after', 'moved'}, or None when
    it did not run.
    """
    if not getattr(config, 'reorder_for_airmass', False):
        return None
    if getattr(config, 'slew_rate_deg_per_min', 0.0) > 0:
        logger.info("airmass reorder skipped: visit lengths depend on slews")
        return None
    flex = sorted((e for e in entries if e.target.name not in fixed_names),
                  key=lambda e: e.start.mjd)
    if len(flex) < 2:
        return None
    p = float(getattr(config, 'airmass_time_exponent', 1.2))
    eps = 1e-6
    MOVE_GAIN = 0.05      # min: a move must be worth something

    def _m(t):
        return (t - evening).to_value(u.min)

    night = _m(morning)
    n = int(math.ceil(night)) + 2
    times = evening + np.arange(n) * u.min
    info = {}
    sky_model = bool(getattr(config, 'exposure_sky_model', False))
    for e in flex:
        t = e.target
        X = _get_airmass_grid(t.coord, times, config.location)
        lo, hi = _airmass_bounds(t, config)
        ok = ((X >= lo) & (X <= hi) & (X >= _zenith_x(config))
              & _moon_ok_grid(t.coord, times, config.location, config))
        with np.errstate(divide='ignore', invalid='ignore'):
            if sky_model:
                # S/N per minute against dark sky at the zenith: airmass AND
                # moonlight, so a faint target gains by waiting for moonset
                F = _exposure_factor_grid(t, times, config)
                gain = np.where(np.isfinite(F) & (F > 0), 1.0 / F, 0.0)
            else:
                gain = np.where(np.isfinite(X), X ** -p, 0.0)
        R = (_moon_ratio(t, times, config)
             if getattr(config, 'moon_scaled_exposures', False)
             and not _own_band(t) else None)
        info[id(e)] = {
            'R': R, 'mf': float(getattr(e, 'moon_factor', 1.0) or 1.0),
            'dur': (e.end - e.start).to_value(u.min),
            'exp': e.n_exp * e.exp_sec / 60.0,
            'ws': _m(t.window_start) if t.window_start is not None else 0.0,
            'we': _m(t.window_end) if t.window_end is not None else night,
            'ok': ok, 'gain': gain, 'X': X}

    def _lost(e, s):
        d = info[id(e)]
        i0, i1 = int(round(s)), int(round(s + d['dur']))
        return d['exp'] * (1.0 - float(d['gain'][i0:i1 + 1].mean()))

    def _mean_x(e, s):
        d = info[id(e)]
        i0, i1 = int(round(s)), int(round(s + d['dur']))
        return float(d['X'][i0:i1 + 1].mean())

    # No visit may end up worse than the greedy plan's worst visit: the
    # reorder trades airmass between targets, but never makes the night's
    # worst slot worse to do it.
    worst = max(_mean_x(e, _m(e.start)) for e in flex) + 0.005

    def _fits(e, s):
        d = info[id(e)]
        i0, i1 = int(round(s)), int(round(s + d['dur']))
        return (s >= d['ws'] - eps and s + d['dur'] <= d['we'] + 1e-3
                and s + d['dur'] <= night + 1e-3 and i1 < n
                and bool(d['ok'][i0:i1 + 1].all())
                and _mean_x(e, s) <= worst
                # its exposure was sized for the moon where the greedy put
                # it: never into more moonlight than that
                and (d['R'] is None
                     or float(d['R'][i0:i1 + 1].mean()) <= d['mf'] + 0.03))

    # Gaps: runs of greedy visits with no reserved block between them. A gap
    # runs from the end of the block before it (or twilight) to the start of
    # the block after it (or twilight), so idle minutes the greedy left
    # before a block are usable too.
    blk = sorted((_m(bs), _m(be)) for (bs, be) in blocks)
    gaps = [[flex[0]]]
    for prev, nxt in zip(flex, flex[1:]):
        a, b = _m(prev.end), _m(nxt.start)
        if any(bs >= a - 1e-3 and bs < b - 1e-3 for bs, _ in blk):
            gaps.append([nxt])
        else:
            gaps[-1].append(nxt)
    spans = []
    for g in gaps:
        a, b = _m(g[0].start), _m(g[-1].end)
        lo = max([0.0] + [be for _, be in blk if be <= a + 1e-3])
        hi = min([night] + [bs for bs, _ in blk if bs >= b - 1e-3])
        spans.append((lo, hi))

    def _pack(order, span, late=False):
        """[(entry, start)] in ``order``, packed from the gap's start (each
        visit as early as its window allows) or, ``late``, from its end
        (each as late as its window allows); None if anything does not
        fit."""
        out = []
        if not late:
            cur = span[0]
            for e in order:
                s = max(cur, info[id(e)]['ws'])
                if not _fits(e, s):
                    return None
                out.append((e, s))
                cur = s + info[id(e)]['dur']
            return out if cur <= span[1] + 1e-3 else None
        cur = span[1]
        for e in reversed(order):
            d = info[id(e)]
            s = min(cur, d['we']) - d['dur']
            if not _fits(e, s):
                return None
            out.append((e, s))
            cur = s
        return out[::-1] if cur >= span[0] - 1e-3 else None

    def _cost(order, span):
        """Lower of the early and the late packing: rising targets want the
        spare minutes of a gap first, setting ones last."""
        best = (float('inf'), None)
        for late in (False, True):
            packed = _pack(order, span, late)
            if packed is not None:
                c = sum(_lost(e, s) for e, s in packed)
                if c < best[0] - 1e-9:
                    best = (c, packed)
        return best

    # Priority keeps its meaning: a visit never ends up behind a LESS
    # important one it was ahead of (if the night is cut short, what matters
    # most is still done first). Equal tiers move freely, and a lower tier
    # the greedy put ahead of a higher one (the higher was not up yet) may
    # still trade places.
    def _tier(e):
        pr = getattr(e.target, 'priority', 3)
        return pr if isinstance(pr, (int, float)) and math.isfinite(pr) else 3
    rank = {id(e): k for k, e in enumerate(flex)}
    pairs = ([(id(a), id(b)) for a in flex for b in flex
              if _tier(a) < _tier(b) and rank[id(a)] < rank[id(b)]]
             if getattr(config, 'reorder_keeps_priority', True) else [])

    def _keeps_priority(st, touched):
        if not pairs:
            return True
        seq = [e for gi in range(len(st)) for e in touched.get(gi, st[gi])]
        pos = {id(e): k for k, e in enumerate(seq)}
        return all(pos[a] < pos[b] for a, b in pairs)

    before = sum(_lost(e, _m(e.start)) for e in flex)
    state = [list(g) for g in gaps]
    costs = []
    for g, span in zip(state, spans):
        c, _ = _cost(g, span)
        # the greedy order as placed is always the incumbent, even where the
        # stricter every-minute checks here would refuse its packing
        costs.append(c if math.isfinite(c)
                     else sum(_lost(e, _m(e.start)) for e in g))
    for _ in range(200):
        best = None   # (gain, new state of the touched gaps)
        slots = [(gi, k) for gi, g in enumerate(state) for k in range(len(g))]
        # swaps (within a gap and across gaps)
        for x in range(len(slots)):
            for y in range(x + 1, len(slots)):
                (ga, ka), (gb, kb) = slots[x], slots[y]
                new = {ga: list(state[ga])}
                new.setdefault(gb, list(state[gb]))
                new[ga][ka], new[gb][kb] = state[gb][kb], state[ga][ka]
                if not _keeps_priority(state, new):
                    continue
                c = {g: _cost(o, spans[g])[0] for g, o in new.items()}
                gain = sum(costs[g] for g in new) - sum(c.values())
                if gain > MOVE_GAIN and (best is None or gain > best[0]):
                    best = (gain, new, c)
        # moves (take one visit out, put it anywhere, any gap)
        for ga, ka in slots:
            for gb in range(len(state)):
                for kb in range(len(state[gb]) + (0 if ga == gb else 1)):
                    if ga == gb and kb == ka:
                        continue
                    new = {ga: list(state[ga])}
                    e = new[ga].pop(ka)
                    new.setdefault(gb, list(state[gb]))
                    new[gb].insert(kb, e)
                    if not _keeps_priority(state, new):
                        continue
                    c = {g: _cost(o, spans[g])[0] for g, o in new.items()}
                    gain = sum(costs[g] for g in new) - sum(c.values())
                    if gain > MOVE_GAIN and (best is None or gain > best[0]):
                        best = (gain, new, c)
        if best is None:
            break
        for g, o in best[1].items():
            state[g], costs[g] = o, best[2][g]

    if before - sum(costs) < float(getattr(config, 'reorder_min_gain_minutes',
                                           1.0)):
        # not worth changing the plan people have already seen
        return {'lost_before': round(before, 1),
                'lost_after': round(before, 1), 'moved': []}
    moved = []
    for g, span in zip(state, spans):
        _, packed = _cost(g, span)
        if packed is None:
            continue          # untouched gap the stricter checks refuse
        for e, s in packed:
            if abs(s - _m(e.start)) > 0.5:
                moved.append(e.target.name)
            dur = info[id(e)]['dur'] * u.min
            e.start = evening + s * u.min
            e.end = e.start + dur
            e.airmass = _get_airmass(e.target.coord, e.start + dur / 2,
                                     config.location)
    after = sum(_lost(e, _m(e.start)) for e in flex)
    if moved:
        logger.info("Airmass reorder: %d visit(s) moved; exposure lost to "
                    "airmass %.1f -> %.1f min", len(moved), before, after)
    return {'lost_before': round(before, 1), 'lost_after': round(after, 1),
            'moved': moved}


def create_schedule(targets: List[Target], evening: Time, morning: Time,
                    moon_phase: str = 'grey',
                    standards_path: str = None,
                    config: LLAMASConfig = None,
                    prioritizer_scores: dict = None,
                    accountant=None,
                    ledger=None,
                    primary_program: Optional[str] = None,
                    standards_override: Optional[tuple] = None) -> ObsPlan:
    """Create the complete observing plan for a night.

    Parameters
    ----------
    targets : list of Target
        Observable targets with windows and exposures populated.
    evening, morning : Time
        Twilight boundaries.
    moon_phase : str
        'dark', 'grey', or 'bright'.
    standards_path : str, optional
        Path to standards catalog. Defaults to ref/LDSS_ObsPlan_Generator/standards.txt.
    config : LLAMASConfig, optional
    prioritizer_scores : dict, optional
        {target.name: composite_score} from prioritizer.rank_targets().
        If provided, replaces the default priority-based scoring.
    accountant : TimeAccountant, optional
        If provided, charges scheduled time to each target's program.
    ledger : TargetLedger, optional
        If provided, charges the SAME science time (charged_minutes) to each
        target's per-target integration ledger (W11), so cumulative integration
        accrues across nights.
    primary_program : str, optional
        Tonight's designated PRIMARY program (from the nights CSV). Only the
        primary's must-see (mandatory) targets are guaranteed scheduling via the
        reservation pass; a mandatory target belonging to a NON-primary program
        is demoted to a normal target (still competes in the greedy fill). When
        None (no nights file supplied) ALL mandatory targets are honored —
        backward-compatible behavior.
    standards_override : (start, end, mids), optional
        Use these bright standards instead of selecting them. A mid-night
        re-plan passes the FULL night's picks minus those already past or
        taken: selecting afresh from "now" would move LTT1020 and invent a
        twilight start standard in the middle of the night.

    Returns
    -------
    ObsPlan
    """
    if config is None:
        config = LLAMAS_CONFIG
    if standards_path is None:
        standards_path = str(DEFAULT_STANDARDS_PATH)

    # Night-primary policy: a mandatory target is HONORED (guaranteed via the
    # reservation pass) only when there is no designated primary tonight
    # (backward-compatible) or its program matches the primary. Non-primary
    # must-see targets are DEMOTED — they go through the moon filter + greedy
    # fill like any normal target.
    def _honored(t):
        if not getattr(t, 'mandatory', False):
            return False
        return primary_program is None or t.program == primary_program

    # Warn once for each demoted (ignored) must-see target.
    for t in targets:
        if getattr(t, 'mandatory', False) and not _honored(t):
            logger.warning(
                "must-see ignored for %s: program %s is not tonight's primary "
                "(%s) — demoted to normal prioritization",
                t.name, t.program, primary_program)

    # 1. Filter targets by moon phase compatibility. HONORED must-see
    # (PI-override) targets BYPASS this filter — the override is non-negotiable
    # on policy — but NOT the physics (a target with no observable window
    # tonight still cannot be scheduled; that is handled in the reservation pass
    # below). Demoted (non-primary) must-see targets fall through to the normal
    # moon-filter path here.
    eligible = []
    for t in targets:
        if _honored(t):
            continue  # honored must-see targets are reserved separately (step 2)
        mc = t.moon_constraint.lower()
        if moon_phase == 'bright' and mc not in ('bright', 'any'):
            continue
        if moon_phase == 'grey' and mc == 'dark':
            continue
        # dark night: all targets eligible
        eligible.append(t)
    logger.info("Moon filter (%s): %d / %d eligible (non-mandatory)",
                moon_phase, len(eligible), len(targets))

    # Sort by transit time for deterministic scheduling
    eligible.sort(key=lambda t: t.transit_time.mjd if t.transit_time else 0)

    scheduled_entries = []
    scheduled_names = set()
    # Reserved (start, end) wall-clock blocks for mandatory targets; the greedy
    # loop must not place anything overlapping these.
    reserved_blocks = []
    unschedulable_mandatory = []

    # Standards are selected UP FRONT so mid-night standards get real reserved
    # blocks the greedy fill must work around — previously they were floating
    # anchors and science was scheduled over them. Start/end standards sit in
    # twilight (before evening / after morning) and consume no dark time.
    if not getattr(config, 'facility_standards', True):
        # MAGNETS calibrates on its own queued white dwarfs (config note)
        std_start, std_end, std_mid = None, None, []
    elif standards_override is not None:
        std_start, std_end, std_mid = standards_override
        std_mid = list(std_mid or [])
    else:
        std_start, std_end, std_mid = select_standards(
            standards_path, evening, morning, config)
    for smid in (std_mid or []):
        t_mid = smid.get('time')
        if t_mid is None:
            continue
        half = config.std_block_minutes / 2.0 * u.minute
        blk_start = max(evening, t_mid - half)
        blk_end = min(morning, t_mid + half)
        if blk_end > blk_start:
            reserved_blocks.append((blk_start, blk_end))
            smid['start'], smid['end'] = blk_start, blk_end

    def _make_entry(t, start, end):
        """Build a ScheduledEntry for ``t`` over [start, end] (used by the
        mandatory reservation pass). Mirrors the greedy loop's exposure split
        and charging fields so reserved blocks are billed identically."""
        dur = end - start
        total_exp_min = dur.to(u.minute).value - config.visit_overhead_minutes
        total_exp_sec = max(0, int(total_exp_min * 60))
        n_exp, exp_sec = config.split_visit(total_exp_sec)
        mid = start + dur / 2
        am = _get_airmass(t.coord, mid, config.location)
        charged_min = exp_sec * n_exp / 60.0 + config.visit_overhead_minutes
        wall_min = dur.to(u.minute).value
        return ScheduledEntry(
            target=t, start=start, end=end, airmass=am,
            exp_str=f"{n_exp}x{exp_sec}s", n_exp=n_exp, exp_sec=exp_sec,
            program=t.program, charged_minutes=charged_min,
            padding_minutes=max(0.0, wall_min - charged_min),
        )

    # 2. Mandatory reservation pass (PI override). Before the greedy fill, place
    # each mandatory target at its best (transit / lowest-airmass) slot within
    # its observable window, in transit-time order, so a non-negotiable target
    # is guaranteed time even if its composite score is low. A mandatory target
    # with NO observable window tonight (never reaches the airmass limit) cannot
    # be scheduled — it is recorded in unschedulable_mandatory and warned about
    # rather than silently dropped. Conflicting mandatory targets are placed in
    # transit order; one that can no longer fit is likewise recorded.
    # Only HONORED must-see targets are reserved here (gated by the night
    # primary). Demoted ones already joined ``eligible`` above and compete in
    # the greedy fill.
    mandatory_targets = [t for t in targets if _honored(t)]
    # Warm-up targets ('warmup' tag) go first and as early as they can: they
    # check the setup before the science list. The rest are reserved LEAST
    # SLACK first (window minutes minus the slot), transit time breaking ties:
    # a standard's airmass leg may fit in one slot only, and reserving in
    # transit order let a P0 science target take it (Dec 13: AT2026akwg took
    # 07:44-08:03, WDFS0956-38's only airmass 1.0-1.2 time).
    def _is_warmup(t):
        return 'warmup' in (getattr(t, 'keywords', None) or [])

    def _slack_min(t):
        if t.window_start is None or t.window_end is None:
            return float('inf')
        exp = t.exposure_minutes
        if not math.isfinite(exp):
            exp = config.fallback_exposure_minutes
        win = (t.window_end - t.window_start).to(u.minute).value
        return win - (exp + config.visit_overhead_minutes)

    # 1-minute grid for the reserved visits' per-minute checks
    n_grid = int(math.ceil((morning - evening).to_value(u.min))) + 2
    grid = evening + np.arange(n_grid) * u.min
    sky_model = bool(getattr(config, 'exposure_sky_model', False))
    moon_scaled = bool(getattr(config, 'moon_scaled_exposures', False))
    moon_cap = float(getattr(config, 'moon_exposure_max_factor', 2.0))
    _moon_ratio_cache = {}

    def _asked(t):
        return 'asked_exposure' in (getattr(t, 'keywords', None) or [])

    def _moon_cost(t, start, exp_min, grow=True):
        """What the moon costs ``t`` over a visit starting at ``start``: the
        visit's mean of (sky with moon / without), >= 1, capped. With
        ``grow`` the visit is the stretched one (a longer visit sees a
        different moon); without, it is ``exp_min`` as given."""
        if not moon_scaled or _own_band(t) or not math.isfinite(exp_min):
            return 1.0
        R = _moon_ratio_cache.get(t.name)
        if R is None:
            R = _moon_ratio_cache[t.name] = _moon_ratio(t, grid, config)
        i0 = max(0, int(round((start - evening).to_value(u.min))))
        f = 1.0
        for _ in range(2 if grow else 1):
            n = int(math.ceil(exp_min * f + config.visit_overhead_minutes))
            seg = R[i0:i0 + n + 1]
            f = float(np.mean(seg)) if len(seg) else 1.0
            f = min(max(f, 1.0), moon_cap)
        return f

    def _moon_scaled(t, start, exp_min):
        """(exposure, factor): ``t``'s dark-sky exposure scaled by what the
        moon costs over a visit starting at ``start`` (capped). A person's
        request keeps the exposure they asked for (2026anie's 3 x 900 s stays
        3 x 900 s); the moon scales only our own targets, and counts against
        a request in the greedy score instead (``_moon_airmass``)."""
        if _asked(t):
            return exp_min, 1.0
        f = _moon_cost(t, start, exp_min)
        return exp_min * f, f

    moon_x_exp = 1.0 / float(getattr(config, 'airmass_time_exponent', 1.2) or 1.2)

    def _moon_airmass(t, start, exp_min, am):
        """Airmass for the greedy score. For a request (exposure kept as
        asked) it is the airmass at which the visit would cost what the moon
        costs it, am * f**(1/1.2): a faint request under a bright moon scores
        as if low in the sky, a bright one barely moves. Same weight as
        airmass, so it orders targets within a tier and never jumps one.
        Our own targets pay the moon in exposure, so they keep plain am."""
        if not _asked(t):
            return am
        return am * _moon_cost(t, start, exp_min, grow=False) ** moon_x_exp

    def _cheapest_slot(t, dur, win_start, win_end, preferred, warmup):
        """Start (Time) of the free slot in [win_start, win_end] where ``t``
        costs least, or None. Free: inside the window, clear of every
        reserved block, and every minute inside the airmass band, clear of
        the moon and the zenith cone, and inside the target's UT tag."""
        X = _get_airmass_grid(t.coord, grid, config.location)
        lo, hi = _airmass_bounds(t, config)
        ok = ((X >= lo) & (X <= hi) & (X >= _zenith_x(config))
              & _moon_ok_grid(t.coord, grid, config.location, config))
        utw = _ut_window(t, evening, morning)
        if utw is not None:
            tm = grid.mjd
            ok &= (tm >= utw[0].mjd - 1e-7) & (tm <= utw[1].mjd + 1e-7)
        # A target with its own airmass band (a standard's leg, an
        # extinction-star visit) is there FOR its airmass: lowest in the
        # band, as before. Science goes where its exposure costs least.
        if sky_model and not _own_band(t):
            F = _exposure_factor_grid(t, grid, config)
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                F = X ** float(getattr(config, 'airmass_time_exponent', 1.2))

        def _m(x):
            return (x - evening).to_value(u.min)
        d = dur.to_value(u.min)
        a, b = _m(win_start), _m(win_end) - d
        if b < a - 1e-6:
            return None
        blocks = [(_m(bs), _m(be)) for (bs, be) in reserved_blocks]
        cands = set(np.arange(math.ceil(a), math.floor(b) + 1, 1.0).tolist())
        cands |= {a, b}
        for bs, be in blocks:
            cands |= {be, bs - d}
        pref = _m(preferred)
        best = None
        for c in sorted(cands):
            if c < a - 1e-6 or c > b + 1e-6:
                continue
            if any(c < be - 1e-3 and c + d > bs + 1e-3 for bs, be in blocks):
                continue
            i0, i1 = int(math.ceil(c - 1e-6)), int(math.floor(c + d + 1e-6))
            if i0 < 0 or i1 >= n_grid or i1 < i0:
                continue
            if not ok[i0:i1 + 1].all():
                continue
            cost = float(np.mean(F[i0:i1 + 1]))
            if not math.isfinite(cost):
                continue
            key = (c,) if warmup else (round(cost, 4), abs(c - pref))
            if best is None or key < best[0]:
                best = (key, c)
        return None if best is None else evening + best[1] * u.min

    # Warm-ups that open together go in the order their windows close: a
    # calibration visit pinned to the first minutes ([UT] tag) before a
    # science warm-up that could go later.
    mandatory_targets.sort(
        key=lambda t: (0, t.window_start.mjd if t.window_start else float('inf'),
                       t.window_end.mjd if t.window_end else float('inf'))
        if _is_warmup(t) else
        (1, _slack_min(t),
         t.transit_time.mjd if t.transit_time else float('inf')))
    for t in mandatory_targets:
        # Physics gate: must have an observable window tonight.
        if t.window_start is None or t.window_end is None:
            logger.warning(
                "MANDATORY target %s is NOT observable tonight (never reaches "
                "the airmass limit) — cannot schedule", t.name)
            unschedulable_mandatory.append(t)
            continue

        exp_min = t.exposure_minutes
        if not math.isfinite(exp_min):
            exp_min = config.fallback_exposure_minutes
        dur = (exp_min + config.visit_overhead_minutes) * u.minute

        # Preferred placement: centered on transit (lowest airmass), clamped to
        # the observable window and the night.
        win_start = max(t.window_start, evening)
        win_end = min(t.window_end, morning)
        # Short-window guarantee: when the observable window is shorter than a
        # full exposure+overhead block, cap the reserved block to the available
        # window rather than dropping the target. An honored must-see with ANY
        # nonzero window is reserved for whatever time it has (the partial
        # integration accrues on the ledger across nights); only a target with
        # no window at all (handled above) stays unschedulable.
        avail = (win_end - win_start).to(u.minute)
        if avail > 0 * u.minute and dur > avail:
            if _asked(t):
                # A request runs as given or not at all (Akum, Dec 15): no
                # partial block (Plan B made 2026anie 3 x 890 s this way).
                logger.warning(
                    "MANDATORY request %s: window %.0f min, shorter than the "
                    "%.0f min asked — not scheduled", t.name,
                    avail.to_value(u.min), dur.to_value(u.min))
                unschedulable_mandatory.append(t)
                continue
            dur = avail
        transit = t.transit_time if t.transit_time is not None else win_start
        start = win_start if _is_warmup(t) else transit - dur / 2
        if start < win_start:
            start = win_start
        if start + dur > win_end:
            start = win_end - dur

        # Place it at the free slot nearest the preferred start. Candidates
        # are the preferred start, the window edges, and either side of every
        # reserved block. Until 2026-12-13 this only slid FORWARD past a
        # conflict, so a block reserved mid-window (the planner's own
        # mid-night standard) pushed a short-window leg off the end of its
        # window although the slot before the conflict was free — the Dec 15
        # dry run lost WDFS0956-38's whole high-airmass leg that way.
        # 1 s tolerance: Time arithmetic leaves (win_end - dur) + dur a few
        # picoseconds past win_end, which used to reject the window-edge slot.
        eps = 1 * u.s

        def _free(s0):
            return (s0 >= win_start - eps and s0 + dur <= win_end + eps
                    and not any(s0 < be - eps and s0 + dur > bs + eps
                                for (bs, be) in reserved_blocks)
                    and _zenith_clear(t.coord, s0, s0 + dur, config))
        preferred = start
        # Every minute of the window is a candidate, checked minute by minute
        # (airmass band, moon, zenith cone, UT tag), and the visit goes where
        # its exposure costs least: lowest airmass for a bright standard,
        # after moonset for a faint target (config.exposure_sky_model), the
        # preferred start breaking ties. Warm-ups take the earliest free slot.
        placed = False
        best_slot = _cheapest_slot(t, dur, win_start, win_end, preferred,
                                   _is_warmup(t))
        if best_slot is not None:
            start, placed = best_slot, True
        else:
            # the per-minute checks refused every slot (a window edge a
            # minute off the 500-point envelope): the old rule, nearest free
            # candidate to the preferred start
            cands = [preferred, win_start, win_end - dur]
            for (bs, be) in reserved_blocks:
                cands += [be, bs - dur]
            free = [c for c in cands if _free(c)]
            placed = bool(free)
            if placed:
                start = min(free, key=lambda c: abs((c - preferred).to(u.s).value))

        if not placed:
            logger.warning(
                "MANDATORY target %s cannot fit its observable window tonight "
                "(conflicts with another reserved block) — not scheduled",
                t.name)
            unschedulable_mandatory.append(t)
            continue

        end = start + dur
        entry = _make_entry(t, start, end)
        scheduled_entries.append(entry)
        scheduled_names.add(t.name)
        reserved_blocks.append((start, end))
        logger.info("Reserved MANDATORY target %s at %s-%s",
                    t.name, start.iso[11:16], end.iso[11:16])

    # Everything placed so far holds a fixed slot; the airmass reorder after
    # the greedy fill leaves it where it is.
    reserved_names = set(scheduled_names)

    # 3. Greedy scheduling loop (fills the remaining time with non-mandatory
    # targets, skipping any reserved mandatory blocks).
    current = evening
    # Coord of the most-recently placed science target; None before the first
    # pick (so the first target incurs no slew penalty).
    prev_coord = None
    # Night-balance bookkeeping: tonight's fair share per program from its
    # fraction of the total allocation in this moon phase.
    fair_share = {}
    sched_science_min = {}
    if accountant is not None and len(getattr(accountant, 'allocations', {})) > 1:
        alloc_tot = 0.0
        for pname, alloc in accountant.allocations.items():
            h = float(alloc.allocated_hours.get(moon_phase, 0.0) or 0.0)
            fair_share[pname] = h
            alloc_tot += h
        if alloc_tot > 0:
            fair_share = {p: h / alloc_tot for p, h in fair_share.items()}
        else:
            fair_share = {}

    def _next_reserved_after(t0):
        """Start time of the earliest reserved block beginning at/after ``t0``,
        or None. Used to skip the greedy cursor over mandatory reservations."""
        starts = [bs for (bs, be) in reserved_blocks if bs >= t0]
        return min(starts, key=lambda s: s.mjd) if starts else None

    def _overlaps_reserved(start, end):
        """True if [start, end] overlaps any reserved mandatory block."""
        for (bs, be) in reserved_blocks:
            if start < be and end > bs:
                return True
        return False

    while current < morning:
        # If the cursor sits inside a reserved mandatory block, jump to its end.
        bumped = True
        while bumped:
            bumped = False
            for (bs, be) in reserved_blocks:
                if bs <= current < be:
                    current = be
                    bumped = True
                    break
        if current >= morning:
            break

        best = None
        best_score = -np.inf
        best_ops_min = 0.0
        best_over = None
        best_over_score = -np.inf
        best_over_ops = 0.0

        for t in eligible:
            if t.name in scheduled_names:
                continue

            exp_min = t.exposure_minutes
            if not math.isfinite(exp_min):
                exp_min = config.fallback_exposure_minutes
            exp_min, _ = _moon_scaled(t, current, exp_min)

            # Per-target operations time: acquisition buffer + slew from the
            # previous pointing (wide-sky plans jump across the hemisphere;
            # the clustered-DDF negligible-slew assumption no longer holds).
            slew_min = 0.0
            sep_deg = 0.0
            if prev_coord is not None:
                sep_deg = prev_coord.separation(t.coord).deg
                # rate <= 0 disables the slew term (LLAMAS: measured flat
                # overhead, no slew dependence — see LLAMASConfig)
                if config.slew_rate_deg_per_min > 0:
                    slew_min = sep_deg / config.slew_rate_deg_per_min
            ops_min = config.acquisition_buffer_minutes + slew_min
            dur = (exp_min + config.visit_overhead_minutes + ops_min) * u.minute

            # Check target is observable now
            if t.window_start is None or t.window_end is None:
                continue
            if current < t.window_start or current + dur > t.window_end:
                continue
            if current + dur > morning:
                continue
            # Must not collide with a reserved mandatory block.
            if _overlaps_reserved(current, current + dur):
                continue

            # Check airmass at midpoint against the target's effective bounds
            # (per-target ranges are hard constraints; see _am_ok)
            mid = current + dur / 2
            am = _get_airmass(t.coord, mid, config.location)
            if not _am_ok(t, am, config):
                continue
            if not _moon_ok(t.coord, mid, config):
                continue
            if not _zenith_clear(t.coord, current, current + dur, config):
                continue

            # Slew score penalty (tie-breaker; the slew TIME is charged in
            # ops_min above).
            slew_pen = sep_deg * SLEW_PENALTY

            # Value density: gently prefer targets that deliver their science
            # in less time (bounded; cannot leapfrog a priority tier).
            density = EXPOSURE_DENSITY_BONUS * min(
                EXPOSURE_DENSITY_REF_MIN / max(exp_min, 1.0), 3.0)

            # Night-balance nudge — PROSPECTIVE and DURATION-AWARE
            # (2026-07-14 redesign after the slot-trace): evaluate the share
            # as it WOULD BE after this pick, so a long pick at a balanced
            # moment feels resistance proportional to the imbalance it is
            # about to create (the retrospective form was exactly zero at
            # that moment, whatever the bonus). Still a bounded soft nudge.
            balance = 0.0
            over_band = False
            if fair_share:
                charged_est = exp_min + config.visit_overhead_minutes
                tot_after = sum(sched_science_min.values()) + charged_est
                share_after = (sched_science_min.get(t.program, 0.0)
                               + charged_est) / tot_after
                deficit_after = fair_share.get(t.program, 0.0) - share_after
                size = min(charged_est / EXPOSURE_DENSITY_REF_MIN, 3.0)
                # imbalance-increasing picks feel size-scaled resistance;
                # underdog picks get the plain boost (not weakened by being
                # small — small picks barely move the split anyway)
                scale = size if deficit_after < 0 else 1.0
                balance = (NIGHT_BALANCE_BONUS
                           * max(-1.0, min(1.0, deficit_after)) * scale)
                # Tolerance band: mark candidates whose pick would push their
                # program beyond fair share + tolerance. They are skipped
                # this slot IF an under-served program has a feasible
                # candidate here (checked after the loop) — never otherwise.
                tol = getattr(config, 'fairness_tolerance', 0.0) or 0.0
                if tol > 0 and deficit_after < -tol:
                    over_band = True

            # Urgency: would deferring this pick LOSE the target tonight?
            # Slack = leeway left in its window if we schedule something else
            # first. Below the horizon (roughly one short exposure block) the
            # next pick eats the window, so weight the value at stake.
            slack_min = ((t.window_end - current).to_value('min')
                         - dur.to_value('min'))
            at_risk = slack_min < getattr(
                config, 'urgency_horizon_minutes', 30.0)
            risk_mult = URGENCY_AT_RISK_MULTIPLIER if at_risk else 1.0

            # Score: use prioritizer if available, else priority-based. The
            # urgency multiplier scales the VALUE term only — doubling the
            # airmass/slew penalties too would punish urgent targets for being
            # where urgent targets necessarily are (low in the west).
            if prioritizer_scores and t.name in prioritizer_scores:
                value = prioritizer_scores[t.name]
            else:
                value = (5 - t.priority) * 100
            if at_risk and value > 0:
                value *= risk_mult
            score = (value - _moon_airmass(t, current, exp_min, am) * 10
                     - slew_pen + density + balance)
            if over_band:
                # feasible but over the fairness band: only eligible if no
                # within-band candidate exists this slot
                if score > best_over_score:
                    best_over_score = score
                    best_over = t
                    best_over_ops = ops_min
            elif score > best_score:
                best_score = score
                best = t
                best_ops_min = ops_min

        if best is None and best_over is not None:
            # No within-band candidate is feasible at this slot: the band
            # yields rather than waste sky (feasibility-conditioned).
            best, best_score, best_ops_min = (best_over, best_over_score,
                                              best_over_ops)

        if best is not None:
            exp_min = best.exposure_minutes
            if not math.isfinite(exp_min):
                exp_min = config.fallback_exposure_minutes
            exp_min, best_moon_f = _moon_scaled(best, current, exp_min)
            dur = (exp_min + config.visit_overhead_minutes + best_ops_min) * u.minute

            # Gap fill: check if next target's window_start leaves a small gap
            next_ws = None
            for t in eligible:
                if t.name in scheduled_names or t.name == best.name:
                    continue
                if t.window_start is not None and t.window_start > current + dur:
                    if next_ws is None or t.window_start < next_ws:
                        next_ws = t.window_start

            proposed_end = current + dur
            # A request runs at the exposure it was given or not at all
            # (Akum, Dec 15): the gap is left idle rather than stretch it.
            if (next_ws is not None and next_ws > proposed_end
                    and not _asked(best)):
                gap_min = (next_ws - proposed_end).to(u.minute).value
                if 0 < gap_min <= config.gap_fill_max_minutes:
                    extended_end = next_ws
                    # Do not stretch across a reserved mandatory block.
                    next_res = _next_reserved_after(proposed_end)
                    if next_res is not None and next_res < extended_end:
                        extended_end = next_res
                    if (extended_end > proposed_end
                            and extended_end <= best.window_end
                            and extended_end <= morning
                            and not _overlaps_reserved(current, extended_end)):
                        mid_ext = current + (extended_end - current) / 2
                        am_ext = _get_airmass(best.coord, mid_ext, config.location)
                        if (_am_ok(best, am_ext, config)
                                and _moon_ok(best.coord, mid_ext, config)
                                and _zenith_clear(best.coord, current,
                                                  extended_end, config)):
                            dur = extended_end - current

            # Calculate exposure parameters
            # Split total into sub-exposures of at most max_single_exposure_sec
            # each (CR mitigation), per-frame rounded to exposure_round_sec.
            total_exp_min = (dur.to(u.minute).value
                             - config.visit_overhead_minutes - best_ops_min)
            total_exp_sec = int(total_exp_min * 60)
            n_exp, exp_sec = config.split_visit(total_exp_sec)

            mid = current + dur / 2
            am = _get_airmass(best.coord, mid, config.location)

            # Science time billed to the program: actual integration
            # (exp_sec x n_exp) + overhead. The wall-clock window (dur) may be
            # larger because of gap-fill stretch above — that slack is padding,
            # not science, so we record it separately and never bill it.
            charged_min = exp_sec * n_exp / 60.0 + config.visit_overhead_minutes
            wall_min = dur.to(u.minute).value
            padding_min = max(0.0, wall_min - charged_min)

            entry = ScheduledEntry(
                target=best,
                start=current,
                end=current + dur,
                airmass=am,
                exp_str=f"{n_exp}x{exp_sec}s",
                n_exp=n_exp,
                exp_sec=exp_sec,
                program=best.program,
                charged_minutes=charged_min,
                padding_minutes=max(0.0, padding_min - best_ops_min),
                ops_minutes=best_ops_min,
                moon_factor=best_moon_f,
            )
            scheduled_entries.append(entry)
            sched_science_min[best.program] = (
                sched_science_min.get(best.program, 0.0) + charged_min)
            scheduled_names.add(best.name)
            prev_coord = best.coord  # anchor slew penalty to this pointing
            current = current + dur
        else:
            # Jump to the next available window — either an eligible target's
            # window start or the end of a reserved mandatory block (so the
            # cursor advances past reservations rather than stalling).
            candidates = [t.window_start for t in eligible
                          if t.name not in scheduled_names
                          and t.window_start is not None
                          and t.window_start > current]
            candidates += [be for (bs, be) in reserved_blocks if be > current]
            if candidates:
                current = min(candidates, key=lambda s: s.mjd)
            else:
                break

    # 3. Post-process: extend the last observation to fill end-of-night gap
    if scheduled_entries:
        entry = scheduled_entries[-1]
        t = entry.target
        end_gap_min = (morning - entry.end).to(u.minute).value
        # never a request's exposure (see the gap fill above)
        if end_gap_min > config.gap_fill_max_minutes and not _asked(t):
            new_end = min(
                morning,
                entry.end + min(end_gap_min, 5.0) * u.minute,
            )
            if t.window_end is not None:
                new_end = min(new_end, t.window_end)
            # Do not stretch across a reserved mandatory block.
            next_res = _next_reserved_after(entry.end)
            if next_res is not None and next_res < new_end:
                new_end = next_res
            added = (new_end - entry.end).to(u.minute).value
            if added > 0 and not _overlaps_reserved(entry.start, new_end):
                new_mid = entry.start + (new_end - entry.start) / 2
                new_am = _get_airmass(t.coord, new_mid, config.location)
                if (_am_ok(t, new_am, config)
                        and _zenith_clear(t.coord, entry.start, new_end,
                                          config)):
                    entry.end = new_end
                    entry.airmass = new_am
                    total_exp_min = (entry.end - entry.start).to(u.minute).value - config.visit_overhead_minutes
                    entry.exp_sec = int(
                        round(total_exp_min * 60 / entry.n_exp
                              / config.exposure_round_sec)
                        * config.exposure_round_sec)
                    if entry.exp_sec < 10:
                        entry.exp_sec = 10
                    entry.exp_str = f"{entry.n_exp}x{entry.exp_sec}s"
                    # The end-of-night stretch is dead-time avoidance: keep
                    # charged_minutes at the science value and fold the added
                    # wall-clock time into padding so the program isn't billed
                    # for it.
                    wall_min = (entry.end - entry.start).to(u.minute).value
                    if math.isfinite(entry.charged_minutes):
                        entry.padding_minutes = max(
                            0.0, wall_min - entry.charged_minutes)

    # 3b. Same visits, better order: see reorder_for_airmass.
    reorder = reorder_for_airmass(scheduled_entries, reserved_names,
                                  reserved_blocks, evening, morning, config)

    # Sort by start time
    scheduled_entries.sort(key=lambda e: e.start.mjd)

    # 4. Collect unscheduled as backup
    backup = [t for t in eligible if t.name not in scheduled_names]

    # 5. Charge time to the program accountant and/or the per-target ledger.
    # Both bill the SAME science value (charged_minutes = exposure + overhead),
    # NOT the padded wall-clock window. Padding (gap-fill / end-of-night
    # stretch) is dead-time avoidance and must not be billed.
    if accountant is not None or ledger is not None:
        date_str = str(evening.iso[:10])
        for entry in scheduled_entries:
            if math.isfinite(entry.charged_minutes):
                charged_min = entry.charged_minutes
            else:
                charged_min = (entry.end - entry.start).to(u.minute).value

            if accountant is not None:
                accountant.charge(entry.program, charged_min / 60.0,
                                  moon_phase, date=date_str)

            if ledger is not None:
                t = entry.target
                req_full = getattr(t, 'required_minutes_full', float('nan'))
                required_seconds = (req_full * 60.0
                                    if math.isfinite(req_full) else float('nan'))
                # Charge tonight's phase bucket and record the program so
                # peak/rising integration is tracked separately (W12).
                bucket = phase_bucket(t.delta_t, config.phase_bucket_window_days)
                ledger.charge(t, science_seconds=charged_min * 60.0,
                              date=date_str, mag=t.mag, redshift=t.redshift,
                              required_seconds=required_seconds,
                              phase=bucket, program=t.program)

    # 5b. Shared-ops proration (PI policy, 2026-07-13): standards blocks and
    # per-target ops (slew + acquisition) are pooled and charged to programs
    # PROPORTIONALLY to their science share of the night — a program using
    # two-thirds of the night pays two-thirds of the shared overheads. Logged
    # as its own charge so the audit trail separates science from ops.
    if accountant is not None and scheduled_entries:
        science_by_prog = {}
        ops_pool_min = 0.0
        for entry in scheduled_entries:
            cm = (entry.charged_minutes
                  if math.isfinite(entry.charged_minutes) else 0.0)
            science_by_prog[entry.program] = (
                science_by_prog.get(entry.program, 0.0) + cm)
            ops_pool_min += getattr(entry, 'ops_minutes', 0.0) or 0.0
        n_stds = ((1 if std_start else 0) + (1 if std_end else 0)
                  + len(std_mid or []))
        ops_pool_min += n_stds * config.std_block_minutes
        total_science = sum(science_by_prog.values())
        if ops_pool_min > 0 and total_science > 0:
            date_str = str(evening.iso[:10])
            for prog, sci in science_by_prog.items():
                share = sci / total_science
                accountant.charge(prog, ops_pool_min * share / 60.0,
                                  moon_phase,
                                  date=f"{date_str} shared-ops")
            logger.info("Shared ops pool %.1f min (%d standards + slew/acq) "
                        "prorated by science share: %s",
                        ops_pool_min, n_stds,
                        {p: f"{sci / total_science:.0%}"
                         for p, sci in science_by_prog.items()})

    # 6. Standards were selected up front (step before the reservation pass)
    # so their mid-night blocks are reserved; they are billed only through
    # the shared-ops proration above, never to a single program directly.

    # 7. Build and return ObsPlan
    # Record which scoring path ran (R18) and gather per-target breakdowns
    # (R14) from any target carrying one (set by prioritizer.rank_targets).
    scoring_mode = ('prioritizer' if prioritizer_scores
                    else 'fallback/priority-only')
    score_breakdowns = {}
    for t in list(eligible) + list(backup):
        bd = getattr(t, 'score_breakdown', None)
        if bd:
            score_breakdowns[t.name] = bd

    plan = ObsPlan(
        date=str(evening.iso[:10]),
        evening_twilight=evening,
        morning_twilight=morning,
        moon_phase=moon_phase,
        scheduled=scheduled_entries,
        backup=backup,
        standards_start=std_start,
        standards_end=std_end,
        standards_mid=std_mid,
        scoring_mode=scoring_mode,
        score_breakdowns=score_breakdowns,
        unschedulable_mandatory=unschedulable_mandatory,
        airmass_reorder=reorder,
    )

    logger.info("Schedule: %d targets, %.0f min, %.0f%% efficiency",
                len(scheduled_entries), plan.scheduled_minutes,
                plan.efficiency * 100)
    return plan
