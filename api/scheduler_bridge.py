"""Bridge from the API queue to the LLAMAS orchestrator.

The plan preview does NOT re-implement scheduling: it materializes the current
queue into the manual-CSV schema the orchestrator already accepts, runs the
real nightly scheduler as a dry run, and reshapes the resulting ObsPlan into
the preview response (per-program requested hours, a program-tagged timeline,
and the overflow of submitted-but-unscheduled targets).
"""
from __future__ import annotations

import contextlib
import csv
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_REF_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref")
_NIGHTS_YAML = os.path.join(_REF_DIR, "observing_nights_2026B.yaml")
# Per-instrument allocation files (parallel budget universes).
_ALLOC_FILES = {
    "LLAMAS": os.path.join(_REF_DIR, "allocations_LLAMAS_2026B.yaml"),
    "LDSS3": os.path.join(_REF_DIR, "allocations_LDSS3_2026B.yaml"),
}

# requested_by on targets our own SN Ia ranking staged (scripts/tabletop_night.py
# STAGED_BY). Anything else in the queue was asked for by a person: the plan
# keeps their frame split and never offers to shorten it.
OUR_RANKING = "tabletop_night"
# The importer's mark on targets from the collaboration sheet
# (scripts/import_sheet.py TAG); the run sheet shows the rest of the note.
SHEET_TAG = "group sheet:"


def submitted_split(qt, n_exp, exp_sec):
    """The planner's shutter time in the submitter's number of frames.

    The planner splits at most 900 s a frame, which turned a requested
    3 x 1200 s into 4 x 900 s. When the queue target states a frame count,
    keep it: the planned total over that many frames, rounded to 10 s. That is
    the requested split itself unless the planner stretched the visit to fill
    a gap, as it does for every target. No stated split: the planner's."""
    n = getattr(qt, "n_exposures", None)
    if not (n and n_exp and exp_sec):
        return n_exp, exp_sec
    per = int(round(n_exp * exp_sec / int(n) / 10.0)) * 10
    return int(n), max(per, 10)


def request_fields(qt) -> dict:
    """Who asked for a target and what they said, for a target that names a
    requester other than our ranking or came from the group sheet. Empty
    otherwise (our ranking's targets, and older submissions that name nobody),
    so those rows are unchanged."""
    if qt is None:
        return {}
    who = (getattr(qt, "requested_by", "") or "").strip()
    note = str(getattr(qt, "notes", "") or "")
    from_sheet = note.startswith(SHEET_TAG)
    if not from_sheet and who in ("", OUR_RANKING):
        return {}
    if from_sheet:
        note = note[len(SHEET_TAG):].strip()
    return {"requested_by": getattr(qt, "requested_by", "") or "",
            "request_note": note,
            "band": getattr(qt, "band", None) or "r"}


def load_allocations_overview() -> dict:
    """Season time allocations per program per instrument: initial / used /
    remaining hours. Reads BOTH instrument allocation files (LLAMAS + LDSS3 are
    parallel budgets). ``used`` is the reconciled observed time; it is 0 until a
    post-night reconciliation records observations, so ``remaining == initial``
    in the fresh demo. Returns {instruments, programs: {prog: {inst: {...}}}}."""
    import yaml
    instruments = list(_ALLOC_FILES)
    programs: dict = {}
    for inst, path in _ALLOC_FILES.items():
        try:
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("could not load %s allocations: %s", inst, e)
            continue
        for row in data.get("programs", []) or []:
            prog = row.get("program")
            if not prog:
                continue
            hours = row.get("allocated_hours", {}) or {}
            initial = round(float(sum(hours.values())), 2)
            used = 0.0  # TODO: populate from post-night reconciliation ledger
            programs.setdefault(prog, {})[inst] = {
                "initial": initial, "used": round(used, 2),
                "remaining": round(initial - used, 2),
                "pi": row.get("pi", ""),
            }
    # ``tracked`` is False until a post-night reconciliation ledger populates
    # ``used``. The dashboard uses it to label the bars honestly ("not tracked
    # yet") instead of presenting a hardcoded 0 as a live figure.
    return {"instruments": instruments, "programs": programs, "tracked": False}


def load_nights() -> list:
    """The known MAGNETS observing calendar: one entry per night with its
    date, instrument, observer, program and length. Sorted by date. Returns an
    empty list if the calendar file is missing/unreadable (the dashboard then
    just shows the single requested night)."""
    try:
        import yaml
        with open(_NIGHTS_YAML) as f:
            data = yaml.safe_load(f) or {}
        nights = data.get("nights", []) or []
        return sorted(nights, key=lambda n: str(n.get("date", "")))
    except Exception as e:
        logger.warning("could not load observing calendar: %s", e)
        return []

# API priority tier -> (orchestrator integer priority, mandatory?). P0 is an
# interrupt (a target of opportunity): top ordinary priority PLUS the mandatory
# reservation the orchestrator implements. P1>P2>P3 are ordinary; any target
# can also ask for the reservation on its own with ``reserved`` (standards'
# airmass legs and warm-ups do, at P1). See _is_reserved.
_TIER_MAP = {"P0": (1, True), "P1": (1, False), "P2": (2, False),
             "P3": (3, False), "P4": (4, False), "P5": (5, False)}


def night_length_for(date: str, instrument: str = None) -> str:
    """The observing calendar's night length for ``date`` ('full' by default).

    Half nights are the norm rather than the exception on this run, and a plan
    built over full twilight would promise roughly twice the time the program
    owns. Matches on date (and instrument, when the calendar distinguishes).
    """
    for n in load_nights():
        if str(n.get("date", "")) != str(date):
            continue
        if instrument and n.get("instrument") and \
                str(n["instrument"]).upper() != instrument.upper():
            continue
        return str(n.get("length") or "full")
    return "full"


def _moon_phase_for(date: str) -> str:
    """Derive dark/grey/bright from the date's lunar illumination (astropy).
    The submitter never supplies this — it's a property of the night."""
    try:
        from astropy.time import Time
        from astropy.coordinates import get_body, get_sun
        import astropy.units as u
        t = Time(date) + 0.5 * u.day  # local midnight-ish
        elong = get_sun(t).separation(get_body("moon", t)).radian
        illum = (1 - math.cos(elong)) / 2
        return "dark" if illum < 0.25 else "grey" if illum < 0.65 else "bright"
    except Exception as e:
        logger.warning("moon derivation failed (%s); assuming grey", e)
        return "grey"


def _is_reserved(target) -> bool:
    """Does this queue row hold a fixed slot (the planner's mandatory pass)?
    A P0 always does; any other tier does when it was submitted reserved."""
    return (_TIER_MAP.get(target.priority, (3, False))[1]
            or bool(getattr(target, "reserved", False)))


def _keywords_for(target, mandatory: bool) -> str:
    """Planner keywords for a queue row. Reserved -> mandatory; a reserved
    row whose notes start "warm-up" also gets ``warmup``, which the planner
    places first, at the start of its window (scripts/tabletop_night stages
    warm-ups so). A row a person asked for gets ``asked_exposure``: the
    planner keeps their exposure and does not stretch it for the moon."""
    kw = []
    if mandatory:
        kw.append("mandatory")
        notes = str(getattr(target, "notes", "") or "").lstrip().lower()
        if notes.startswith("warm-up"):
            kw.append("warmup")
    if "@am" not in (getattr(target, "name", "") or "") and request_fields(target):
        kw.append("asked_exposure")
    return "; ".join(kw)


def _materialize_csv(targets, path: str) -> None:
    cols = ["name", "ra", "dec", "priority", "mag", "redshift",
            "exposure", "program", "keywords", "notes",
            "airmass_min", "airmass_max"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, t in enumerate(targets):
            pri = _TIER_MAP.get(t.priority, (3, False))[0]
            mandatory = _is_reserved(t)
            w.writerow({
                "name": t.name or f"{t.program}-{t.id}",
                "ra": f"{t.canonical_ra:.6f}",
                "dec": f"{t.canonical_dec:.6f}",
                "priority": pri,
                "mag": "" if not math.isfinite(t.mag) else f"{t.mag:.3f}",
                "redshift": "" if not math.isfinite(t.redshift) else f"{t.redshift:.4f}",
                "exposure": "" if not math.isfinite(t.exposure_minutes)
                            else f"{t.exposure_minutes:.1f}",
                "program": t.program,
                "keywords": _keywords_for(t, mandatory),
                "notes": t.notes or "",
                # per-target airmass range (stamped #5) -> hard planner constraint
                "airmass_min": "" if not math.isfinite(t.airmass_min)
                               else f"{t.airmass_min:.2f}",
                "airmass_max": "" if not math.isfinite(t.airmass_max)
                               else f"{t.airmass_max:.2f}",
            })


def _tier_of(target, id_to_tier) -> str:
    return id_to_tier.get((target.program, target.name), "P?")


def _night_local(evening, morning):
    """Convert the night's twilight Times to Las Campanas local clock time
    (America/Santiago, so DST is handled: UTC-4 in winter, -3 in summer).
    Returns (start_local, end_local, tz_offset_label) — labels like 'UTC-4'."""
    def conv(t):
        if t is None:
            return None, None
        try:
            from datetime import timezone
            from zoneinfo import ZoneInfo
            dt = t.datetime.replace(tzinfo=timezone.utc).astimezone(
                ZoneInfo("America/Santiago"))
            off = int(dt.utcoffset().total_seconds() // 3600)
            return dt.strftime("%H:%M"), f"UTC{off:+d}"
        except Exception:
            return None, None
    start_local, tz = conv(evening)
    end_local, _ = conv(morning)
    return start_local, end_local, tz


def _empty_night(date: str, moon: str, instrument: str, cfg) -> dict:
    """Plan dict for a night with nothing queued for this instrument: real
    twilight/dark-hours from the site geometry, everything else zeroed."""
    twi_start = twi_end = None
    local_start = local_end = tz_off = None
    dark_h = 0.0
    try:
        from orchestrator.planner import calculate_twilight
        evening, morning = calculate_twilight(date, config=cfg)
        if evening is not None:
            twi_start = evening.datetime.strftime("%H:%M")
        if morning is not None:
            twi_end = morning.datetime.strftime("%H:%M")
        if evening is not None and morning is not None:
            dark_h = round((morning - evening).to_value("hr"), 2)
        local_start, local_end, tz_off = _night_local(evening, morning)
    except Exception as e:
        logger.warning("could not compute twilight for %s: %s", date, e)
    return {
        "date": date, "moon": moon, "instrument": instrument,
        "twilight_start": twi_start, "twilight_end": twi_end,
        "twilight_start_local": local_start, "twilight_end_local": local_end,
        "tz_offset": tz_off,
        "dark_hours": dark_h,
        "requested_hours": {}, "scheduled_hours": {},
        "warnings": [],
        "scheduled_science_hours": 0.0, "n_scheduled": 0,
        "timeline": [], "overflow": [], "note": "nothing queued for this instrument yet",
    }


def night_time(date: str, hhmm: str):
    """'05:10' on the night of ``date`` -> astropy Time. The night spans UT
    midnight at LCO: 12:00-23:59 UT is ``date``, 00:00-11:59 the next day.
    'now' is the current clock."""
    from datetime import datetime, timedelta
    from astropy.time import Time
    if str(hhmm).strip().lower() == "now":
        return Time.now()
    h, m = (int(x) for x in str(hhmm).strip()[:5].split(":"))
    day = datetime.strptime(date, "%Y-%m-%d")
    if h < 12:
        day += timedelta(days=1)
    return Time(day.replace(hour=h, minute=m), scale="utc")


def _norm_name(n: str) -> str:
    n = "".join(str(n).split()).lower()
    for pre in ("sn", "at"):
        if n.startswith(pre) and n[len(pre):len(pre) + 2].isdigit():
            return n[len(pre):]
    return n


def match_done(tokens, names) -> tuple:
    """Observer-typed names -> exact queue names. Case, spaces and an SN/AT
    prefix are ignored ("AT2026akwc", "at 2026akwc", "2026akwc"). A standard
    with several airmass legs needs its leg ("WDFS0238-36@am1.0-1.2"): the
    bare star name is ambiguous and is returned unmatched rather than
    guessed. Returns (matched, unmatched)."""
    by_norm: dict = {}
    for n in names:
        by_norm.setdefault(_norm_name(n), []).append(n)
        if "@am" in n:
            by_norm.setdefault(_norm_name(n.split("@am")[0]), []).append(n)
    matched, unmatched = [], []
    for tok in tokens:
        tok = str(tok).strip()
        if not tok:
            continue
        hits = sorted(set(by_norm.get(_norm_name(tok), [])))
        if len(hits) == 1:
            matched.append(hits[0])
        else:
            unmatched.append(tok + (" (ambiguous: " + ", ".join(hits) + ")"
                                    if hits else ""))
    return matched, unmatched


def preview_plan(service, date: str, moon: str = None,
                 instrument: str = "LLAMAS", work_dir: str = None,
                 from_ut: str = None, done=None) -> dict:
    """Run the orchestrator over the live queue for one instrument; return the
    preview dict. LLAMAS and LDSS3 are parallel systems: only this instrument's
    targets (plus EITHER) are scheduled, with this instrument's overhead.

    ``work_dir`` is the scratch directory holding the run's target ledger and
    time-accounting state. It defaults to a fresh temp dir, so a preview is
    stateless. ``preview_block`` passes ONE directory for a run of nights so
    the ledger and the budget carry between them — that is what stops the same
    target being planned twice across consecutive nights.

    ``from_ut`` ('HH:MM' UT on the night, or 'now') and ``done`` (names
    already observed tonight) re-plan the rest of the night mid-run: the
    schedule starts at ``from_ut`` and leaves the done targets out.
    """
    from orchestrator.run_nightly import run_nightly
    from orchestrator.config import LLAMASConfig

    instrument = (instrument or "LLAMAS").upper()
    active = service.active(instrument=instrument)
    moon = moon or _moon_phase_for(date)
    # Slit acquisition dominates LDSS3 per-target overhead; IFU is ~1 min.
    # LDSS3's 10-min overhead is a slit-acquisition guess that already holds
    # its reads; the LLAMAS readout model (sub_exposures x slow reads) is
    # LLAMAS-specific, so it is switched off there.
    cfg = (LLAMASConfig(overhead_minutes=10.0, readout_seconds=0.0)
           if instrument == "LDSS3" else LLAMASConfig())

    if not active:
        # Nothing queued for this instrument yet, but the night still exists:
        # return its geometry (twilight, dark hours) with zeroed tallies so the
        # dashboard shows the night rather than "undefined".
        return _empty_night(date, moon, instrument, cfg)

    # requested hours per program (before scheduling), restricted to THIS
    # instrument so 'requested' reconciles with the per-instrument 'scheduled'.
    summary = service.queue_summary(instrument)
    requested = {p: v["requested_hours"] for p, v in summary.items()}

    # name/program -> tier, to tag timeline entries with the submitted tier
    id_to_tier = {}
    queued = {}
    for t in active:
        key_name = t.name or f"{t.program}-{t.id}"
        id_to_tier[(t.program, key_name)] = t.priority
        queued[(t.program, key_name)] = t

    def _asked(tgt):
        """The queue entry behind a planner target, when a person asked for
        it (None for our ranking's targets and for standards)."""
        if "@am" in (tgt.name or ""):
            return None
        qt = queued.get((tgt.program, tgt.name))
        return qt if request_fields(qt) else None

    start_after = night_time(date, from_ut) if from_ut else None
    universe = [t.name for t in active if t.name]
    if done:
        # the night's bright standards can be "done" too (LTT1020 mid-night)
        from orchestrator.planner import (calculate_twilight, night_window,
                                          select_standards,
                                          DEFAULT_STANDARDS_PATH)
        ev, mo = night_window(*calculate_twilight(date, config=cfg),
                              night_length_for(date, instrument))
        s0, s1, mids = select_standards(str(DEFAULT_STANDARDS_PATH), ev, mo, cfg)
        universe += [x["name"] for x in [s0, s1, *mids] if x]
    done_matched, done_unmatched = match_done(done or [], universe)

    with (contextlib.nullcontext(work_dir) if work_dir
          else tempfile.TemporaryDirectory()) as tmp:
        csv_path = str(Path(tmp) / "queue.csv")
        _materialize_csv(active, csv_path)
        plan = run_nightly(
            date=date, candidates_path=csv_path,
            allocations_path=service.allocations_path,
            moon_phase=moon, output_dir=tmp, from_rubinalerts=False,
            config=cfg, night_length=night_length_for(date, instrument),
            target_ledger_path=str(Path(tmp) / "block_ledger.json"),
            start_after=start_after, done_names=done_matched,
        )

    def _hhmm(t):
        return t.datetime.strftime("%H:%M") if t is not None else "--:--"

    def _window(tgt, visit_min):
        """Usable window at the target's airmass limit, and the latest UT a
        visit of ``visit_min`` can start and still finish inside it."""
        ws, we = getattr(tgt, "window_start", None), getattr(tgt, "window_end", None)
        if ws is None or we is None:
            return {}
        out = {"window": f"{_hhmm(ws)}-{_hhmm(we)}"}
        if visit_min and math.isfinite(visit_min):
            import astropy.units as u
            out["latest_start"] = _hhmm(we - visit_min * u.min)
        return out

    def _shorten_to(tgt, e):
        """The run sheet's "Shorten to" for this visit (LLAMAS only: the
        fewest frames, at the planned frame time, that still give twice the
        LLAMAS S/N calculator's time): "1 x 200 s", "no" (faint, never
        shortened) or None (a standard, or another instrument)."""
        if instrument != "LLAMAS" or "@am" in (tgt.name or ""):
            return None
        if _asked(tgt) is not None:
            # someone else's exposure is theirs to change, not ours
            return "no"
        try:
            from core.snr_etc import shorten_exposure
            kind = ("warm-up"
                    if "warmup" in (getattr(tgt, "keywords", None) or [])
                    else "science")
            # the plan's rounded magnitude, as the run sheet reads it
            mag = round(tgt.mag, 1) if math.isfinite(tgt.mag) else None
            return shorten_exposure(kind, mag, e.n_exp, e.exp_sec)[0]
        except Exception as exc:  # a display column must not sink the plan
            logger.warning("shorten_to unavailable for %s: %s", tgt.name, exc)
            return None

    timeline = []
    for e in plan.scheduled:
        tgt = e.target
        asked = _asked(tgt)
        n_exp, exp_sec = ((e.n_exp, e.exp_sec) if asked is None
                          else submitted_split(asked, e.n_exp, e.exp_sec))
        timeline.append({
            "utc": f"{_hhmm(e.start)}-{_hhmm(e.end)}",
            "target": tgt.name,
            "program": e.program or tgt.program,
            "tier": _tier_of(tgt, id_to_tier),
            # held a reserved slot (P0, or submitted reserved); a warm-up is a
            # reserved bright SN Ia placed at the start of the night
            "reserved": bool(getattr(tgt, "mandatory", False)),
            "warmup": "warmup" in (getattr(tgt, "keywords", None) or []),
            "ra": round(tgt.ra_deg, 4), "dec": round(tgt.dec_deg, 4),
            "mag": None if not math.isfinite(tgt.mag) else round(tgt.mag, 1),
            # the magnitude's band as submitted (Gaia G for the WDFS legs, g
            # for the Cooke extinction star), so the run sheet can say it
            "band": getattr(queued.get((tgt.program, tgt.name)), "band",
                            None) or None,
            # Shutter-open time. Every consumer (plan table, exports, the
            # request package) splits this into sub-exposures, so it must not
            # include the setup overhead: the charged figure did, and turned
            # a 10-min LLAMAS exposure into 3x340 s on the Dec 15 sheet.
            "exp_min": (round(n_exp * exp_sec / 60.0, 1)
                        if exp_sec else None),
            # Wall-clock the slot holds (exposure + setup + any gap-fill).
            "slot_min": None if (e.start is None or e.end is None)
                        else round((e.end - e.start).to_value("min"), 1),
            "airmass": None if not math.isfinite(e.airmass) else round(e.airmass, 2),
            "n_exp": n_exp, "exp_sec": exp_sec,
            # exposure scaled up for the moon at this slot (1.0: dark sky)
            "moon_factor": round(float(getattr(e, "moon_factor", 1.0) or 1.0), 2),
            "shorten_to": _shorten_to(tgt, e),
            **_window(tgt, e.charged_minutes),
            **request_fields(asked),
        })

    overflow = []
    for tgt in plan.backup:
        row = {
            "target": tgt.name, "program": tgt.program,
            "tier": _tier_of(tgt, id_to_tier),
            "reason": "below the line for tonight (time/priority)",
            "ra": round(tgt.ra_deg, 4), "dec": round(tgt.dec_deg, 4),
            "mag": None if not math.isfinite(tgt.mag) else round(tgt.mag, 1),
        }
        asked = _asked(tgt)
        if math.isfinite(tgt.exposure_minutes):
            n_exp, exp_sec = cfg.split_visit(int(round(tgt.exposure_minutes * 60)))
            if asked is not None:
                n_exp, exp_sec = submitted_split(asked, n_exp, exp_sec)
            row.update({"exp_min": round(tgt.exposure_minutes, 1),
                        "n_exp": n_exp, "exp_sec": exp_sec})
            row.update(_window(tgt, tgt.exposure_minutes
                               + cfg.visit_overhead_minutes))
        row.update(request_fields(asked))
        overflow.append(row)
    # Two ways a reserved target misses: no window at all, or a window that
    # the other reserved visits fill (the planner places them one by one).
    # Until 2026-12-15 both read "not observable", which sent you to the
    # target's airmass when the fix was to move another reserved visit.
    for tgt in getattr(plan, "unschedulable_mandatory", []):
        if tgt.window_start is None or tgt.window_end is None:
            reason = ("reserved but not observable tonight (never inside its "
                      "airmass range, or always too near the moon)")
        else:
            reason = (f"reserved, observable {_hhmm(tgt.window_start)}-"
                      f"{_hhmm(tgt.window_end)}, but no free slot that long: "
                      "the other reserved visits fill its window")
        overflow.append({
            "target": tgt.name, "program": tgt.program,
            "tier": _tier_of(tgt, id_to_tier),
            "reason": reason,
        })
    # Ruled out by tonight's sky before ranking (never inside the requested
    # airmass range, or too short a window). Without this the target would be
    # absent from BOTH the timeline and the overflow — submitted, then silently
    # gone. Routine for airmass-binned standards; still has to be visible.
    for tgt, reason in getattr(plan, "not_observable", []):
        overflow.append({
            "target": tgt.name, "program": tgt.program,
            "tier": _tier_of(tgt, id_to_tier),
            "reason": reason,
        })

    sci_hours = sum(e.charged_minutes for e in plan.scheduled
                    if math.isfinite(e.charged_minutes)) / 60.0

    def _iso(t):
        return t.datetime.strftime("%H:%M") if t is not None else None
    twi_start, twi_end = _iso(plan.evening_twilight), _iso(plan.morning_twilight)
    local_start, local_end, tz_off = _night_local(
        plan.evening_twilight, plan.morning_twilight)
    dark_h = None
    if plan.evening_twilight is not None and plan.morning_twilight is not None:
        dark_h = round((plan.morning_twilight - plan.evening_twilight).to_value("hr"), 2)

    # per-program scheduled hours (what actually made the plan)
    sched_by_prog: dict = {}
    for e in plan.scheduled:
        if math.isfinite(e.charged_minutes):
            sched_by_prog[e.program] = sched_by_prog.get(e.program, 0.0) + e.charged_minutes / 60.0
    sched_by_prog = {k: round(v, 2) for k, v in sched_by_prog.items()}

    # Ladder integrity. An airmass-binned standard is a MULTI-POINT
    # measurement: >=2 legs of one star give an extinction curve, one leg gives
    # only a flux-calibration visit. A partially-scheduled ladder is therefore
    # a silent null result, so say so rather than letting the plan look done.
    warnings = []
    scheduled_legs: dict = {}
    for e in timeline:
        nm = str(e.get("target") or "")
        if "@am" in nm:
            scheduled_legs.setdefault(nm.split("@am")[0], []).append(e)
    submitted_legs: dict = {}
    for t in active:
        nm = t.name or ""
        if "@am" in nm:
            submitted_legs.setdefault(nm.split("@am")[0], []).append(nm)
    # legs already taken tonight (mid-night re-plan) count toward the ladder
    done_legs: dict = {}
    for nm in done_matched:
        if "@am" in nm:
            done_legs.setdefault(nm.split("@am")[0], []).append(nm)
    for star, subs in submitted_legs.items():
        got = scheduled_legs.get(star, [])
        n_done = len(done_legs.get(star, []))
        if n_done:
            if len(subs) >= 2 and len(got) + n_done < 2:
                warnings.append(
                    f"{star}: {n_done} leg taken, none left in the plan: "
                    f"that is a flux-calibration visit, NOT an extinction "
                    f"curve.")
            continue
        if len(subs) >= 2 and len(got) == 1:
            warnings.append(
                f"{star}: only 1 of {len(subs)} airmass legs scheduled — that is "
                f"a flux-calibration visit, NOT an extinction curve. Enqueue the "
                f"ladder reserved (enqueue_standards.py does by default) so "
                f"every leg holds its slot.")
        elif len(subs) >= 2 and not got:
            warnings.append(f"{star}: no airmass leg scheduled at all.")
        elif len(got) >= 2:
            ams = sorted(e["airmass"] for e in got if e.get("airmass") is not None)
            if ams and (ams[-1] - ams[0]) < 0.5:
                warnings.append(
                    f"{star}: {len(got)} legs scheduled but the airmass span is "
                    f"only {ams[-1] - ams[0]:.2f} ({ams[0]:.2f}-{ams[-1]:.2f}) — "
                    f"too short a lever arm to fit extinction.")

    return {
        "date": date, "moon": moon, "instrument": instrument,
        "twilight_start": twi_start, "twilight_end": twi_end,
        "twilight_start_local": local_start, "twilight_end_local": local_end,
        "tz_offset": tz_off,
        "dark_hours": dark_h,
        "requested_hours": requested,
        "warnings": warnings,
        "scheduled_hours": sched_by_prog,
        "scheduled_science_hours": round(sci_hours, 2),
        "n_scheduled": len(plan.scheduled),
        "timeline": timeline,
        "overflow": overflow,
        "standards": _planner_standards(plan),
        "replanned_from": (start_after.datetime.strftime("%H:%M")
                           if start_after is not None else None),
        "done": done_matched,
        "done_unmatched": done_unmatched,
    }


def _planner_standards(plan) -> list:
    """The planner's own bright standards (start / mid-night / end). They hold
    time in the plan but are not timeline rows, so without this list the
    catalogues the observer loads would not contain them."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    out = []
    picks = ([("start", plan.standards_start)]
             + [("mid", m) for m in (plan.standards_mid or [])]
             + [("end", plan.standards_end)])
    for role, s in picks:
        if not s:
            continue
        try:
            c = SkyCoord(s["ra"], s["dec"], unit=(u.hourangle, u.deg))
        except Exception:
            continue
        t = s.get("time")
        am = s.get("airmass")
        out.append({"name": s["name"], "role": role,
                    "ra": round(c.ra.deg, 5), "dec": round(c.dec.deg, 5),
                    "vmag": s.get("vmag"),
                    "airmass": None if am is None or not math.isfinite(am)
                               else round(float(am), 2),
                    "utc": t.datetime.strftime("%H:%M") if t is not None else None})
    return out


# Las Campanas Observatory (Magellan) — the site both LLAMAS and LDSS3 sit on.
_LCO = None


def _lco_location():
    """Cached EarthLocation for LCO (astropy import is deferred)."""
    global _LCO
    if _LCO is None:
        from astropy.coordinates import EarthLocation
        import astropy.units as u
        _LCO = EarthLocation(lat=-29.00833 * u.deg, lon=-70.68167 * u.deg,
                             height=2380 * u.m)
    return _LCO


def airmass_grid(service, plan: dict, date: str, instrument: str,
                 airmass_limit: float = 1.6, step_min: int = 10):
    """Per-target airmass tracks over the night, on a fixed time grid.

    Ported from the Aug-7 capture: builds a ``step_min``-spaced grid between
    the plan's evening and morning twilight, transforms every active target
    (for this instrument) into AltAz at each grid point, and returns
    (grid_labels, targets) where each target carries its sec(z) track (None
    above airmass 3 or below the horizon), scheduled/overflow/queued status,
    exposure estimate and scheduled UTC slot.

    IERS auto-download is disabled and ``auto_max_age`` set to None so the
    computation works fully offline for near-future (2026) dates.
    """
    import numpy as np
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers
    import astropy.units as u

    from .service import estimate_exposure_minutes

    iers.conf.auto_download = False
    iers.conf.auto_max_age = None

    twi_start = plan.get("twilight_start")
    twi_end = plan.get("twilight_end")
    active = service.active(instrument=instrument)
    if not (twi_start and twi_end):
        # No usable night window; still return targets without tracks.
        sched = {e["target"] for e in plan.get("timeline", [])}
        over = {o["target"] for o in plan.get("overflow", [])}
        targets = [_target_row(t, [], plan, sched, over, estimate_exposure_minutes,
                               labels=[], airmass_limit=airmass_limit)
                   for t in active]
        return [], targets

    t0 = Time(f"{date}T{twi_start}:00")
    t1 = Time(f"{date}T{twi_end}:00")
    if t1 <= t0:
        t1 = t1 + 1 * u.day
    n = int(round((t1 - t0).to_value("min") / step_min)) + 1
    grid = t0 + np.arange(n) * step_min * u.min
    labels = [g.datetime.strftime("%H:%M") for g in grid]
    frame = AltAz(obstime=grid, location=_lco_location())

    sched = {e["target"] for e in plan.get("timeline", [])}
    over = {o["target"] for o in plan.get("overflow", [])}

    if not active:
        return labels, []

    # Vectorized airmass: transform ALL targets over the whole grid in ONE
    # AltAz call (coords shape (N,1) broadcast against the (M,) time grid ->
    # (N,M)) instead of a per-target transform. astropy's frame setup dominates,
    # so one call is far faster than N.
    ras = np.array([t.canonical_ra for t in active], dtype=float)
    decs = np.array([t.canonical_dec for t in active], dtype=float)
    aa = SkyCoord(ras[:, None] * u.deg,
                  decs[:, None] * u.deg).transform_to(frame)
    alt = np.atleast_2d(aa.alt.deg)
    secz = np.atleast_2d(aa.secz.value)

    targets = []
    for i, t in enumerate(active):
        am = [round(float(s), 2) if (a > 0 and 0 < s <= 3.0) else None
              for a, s in zip(alt[i], secz[i])]
        targets.append(_target_row(t, am, plan, sched, over,
                                   estimate_exposure_minutes,
                                   labels=labels, airmass_limit=airmass_limit))
    return labels, targets


def _night_min(hhmm: str) -> int:
    """Minutes after 12:00 UT, so times through the night increase."""
    h, m = (int(x) for x in hhmm.split(":"))
    return (h * 60 + m - 720) % 1440


def _span_minutes(a: str, b: str) -> float:
    try:
        return float(_night_min(b) - _night_min(a))
    except ValueError:
        return 0.0


def _obs_window(airmass, labels, limit, leg_bin=None, prefer=None,
                half_visit_min=0.0) -> dict:
    """Turn an airmass track into an observability window, so the plan can show
    the observer their *freedom* (when a target is up, when it's best, when it
    leaves) instead of a single pinned clock slot. This is the flexibility the
    MAGNETS group asked for: bound + rank, don't dictate the minute.

    Returns start/end/best labels, the minimum airmass, and a human note +
    category flag: 'early' (sets during the night → do it first), 'late' (rises
    late), 'flexible' (up most of the night), or 'none' (never above the limit).

    ``leg_bin`` = (lo, hi) for a standard's airmass leg: the window is when the
    leg can START so that mid-visit (``half_visit_min`` later) the star is
    inside that bin (flag 'leg'); the site limit does not apply. A star can
    cross a bin twice (rising and setting); the crossing holding ``prefer``
    (the scheduled start, "HH:MM"), else the first, is shown.
    """
    n = len(labels)
    if leg_bin is not None:
        return _leg_window(airmass, labels, leg_bin, prefer, half_visit_min)
    obs = [i for i, a in enumerate(airmass) if a is not None and a <= limit]
    if not obs:
        finite = [a for a in airmass if a is not None]
        return {"obs_start": None, "obs_end": None, "obs_best": None,
                "min_airmass": (round(min(finite), 2) if finite else None),
                "window_note": f"never reaches airmass {limit} tonight",
                "window_flag": "none"}
    first, last = obs[0], obs[-1]
    best = min(obs, key=lambda i: airmass[i])
    sets_during = last < n - 1
    rises_during = first > 0
    if sets_during and last < n / 2:
        note, flag = f"observe early — sets ~{labels[last]}", "early"
    elif sets_during:
        note, flag = f"sets ~{labels[last]}", "early"
    elif rises_during and first > n / 2:
        note, flag = f"rises ~{labels[first]}", "late"
    else:
        note, flag = "up most of the night", "flexible"
    return {"obs_start": labels[first], "obs_end": labels[last],
            "obs_best": labels[best], "min_airmass": round(airmass[best], 2),
            "window_note": note, "window_flag": flag}


def _leg_window(airmass, labels, leg_bin, prefer=None, half_visit_min=0.0) -> dict:
    """Start-time window of one airmass leg. See _obs_window."""
    lo, hi = leg_bin

    def fmt(x):
        if not math.isfinite(x):
            return "up"
        s = f"{x:.2f}".rstrip("0")
        return s + "0" if s.endswith(".") else s
    tag = f"{fmt(lo)}-{fmt(hi)}" if math.isfinite(hi) else f"{fmt(lo)}+"
    inside = [i for i, a in enumerate(airmass) if a is not None and lo <= a <= hi]
    if not inside:
        finite = [a for a in airmass if a is not None]
        return {"obs_start": None, "obs_end": None, "obs_best": None,
                "min_airmass": (round(min(finite), 2) if finite else None),
                "window_note": f"never in its airmass {tag} bin tonight",
                "window_flag": "none"}
    runs, cur = [], [inside[0]]
    for i in inside[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    step = (_span_minutes(labels[0], labels[1]) if len(labels) > 1 else 10.0) or 10.0
    k = int(round(half_visit_min / step))
    run = runs[0]
    if prefer and len(runs) > 1:
        p = min(range(len(labels)),
                key=lambda i: abs(_night_min(labels[i]) - _night_min(prefer))) + k
        run = min(runs, key=lambda r: 0 if r[0] <= p <= r[-1]
                  else min(abs(p - r[0]), abs(p - r[-1])))
    first, last = max(0, run[0] - k), max(0, run[-1] - k)
    best = min(run, key=lambda i: airmass[i])
    return {"obs_start": labels[first], "obs_end": labels[last],
            "obs_best": labels[max(0, best - k)], "min_airmass": round(airmass[best], 2),
            "window_note": f"airmass {tag} leg: start {labels[first]}-{labels[last]}",
            "window_flag": "leg"}


def _target_row(t, airmass, plan, sched, over, estimate_exposure_minutes,
                labels=None, airmass_limit=1.6) -> dict:
    """One dashboard target record (matches the frontend's expected shape)."""
    status = ("scheduled" if t.name in sched
              else "overflow" if t.name in over else "queued")
    sched_utc = next((e["utc"] for e in plan.get("timeline", [])
                      if e["target"] == t.name), None)
    # A standard's airmass leg is observable only inside its own bin, which
    # may run past the site limit (the planner allows legs up to the ADC limit).
    # The planner checks a leg at mid-visit, so its window is given as START
    # times: the in-bin span moved earlier by half the planned visit.
    lo, hi = t.airmass_min, t.airmass_max
    leg_bin = ((lo if math.isfinite(lo) else 1.0,
                hi if math.isfinite(hi) else float("inf"))
               if (math.isfinite(lo) or math.isfinite(hi)) else None)
    span = (sched_utc or "").split("-")
    half = (_span_minutes(span[0], span[1]) / 2) if len(span) == 2 else 0.0
    window = _obs_window(airmass, labels or [], airmass_limit, leg_bin=leg_bin,
                         prefer=span[0] or None, half_visit_min=half)
    return {
        "program": t.program,
        "name": t.name,
        # the person a sheet or collaborator target is for (none on our
        # ranking's own), shown under the program on the site
        "requested_by": request_fields(t).get("requested_by") or None,
        "tier": t.priority,
        "reserved": _is_reserved(t),
        "warmup": _is_reserved(t) and str(t.notes or "").lstrip().lower().startswith("warm-up"),
        "ra": round(t.canonical_ra, 4),
        "dec": round(t.canonical_dec, 4),
        "mag": None if not math.isfinite(t.mag) else round(t.mag, 1),
        "redshift": None if not math.isfinite(t.redshift) else round(t.redshift, 4),
        "resolved_from": t.resolved_from,
        "exp_est": round(estimate_exposure_minutes(t.mag, t.redshift)),
        "exposure_minutes": None if not math.isfinite(t.exposure_minutes)
                            else round(t.exposure_minutes, 1),
        "n_exposures": t.n_exposures,
        "exposure_seconds": None if not math.isfinite(t.exposure_seconds)
                            else round(t.exposure_seconds),
        "airmass_min": None if not math.isfinite(t.airmass_min)
                       else round(t.airmass_min, 2),
        "airmass_max": None if not math.isfinite(t.airmass_max)
                       else round(t.airmass_max, 2),
        "sched_utc": sched_utc,
        "status": status,
        "instrument": t.instrument,
        "airmass": airmass,
        **window,
    }


def _compute_dashboard(service, date, instrument, airmass_limit) -> dict:
    """The expensive, caller-independent dashboard payload: the live plan
    preview + per-target airmass tracks + queue/programs/nights/allocations.
    Separated out so dashboard_data can cache it (this is the part that's slow —
    the full scheduler run plus an AltAz transform per target over the grid)."""
    plan = service.plan_preview(date, None, instrument)
    queue = service.queue_summary()
    grid, targets = airmass_grid(service, plan, date, instrument, airmass_limit)

    # program metadata: seed descriptions where available, else a stub.
    try:
        from .seed import load_seed_data
        seed_meta = load_seed_data().get("programs", {})
    except Exception:
        seed_meta = {}
    programs = {}
    for prog in sorted(set(service._programs.values())):
        programs[prog] = seed_meta.get(
            prog, {"kind": "manual", "science": prog})

    # Full shared queue across BOTH instruments (the queue section splits on
    # instrument since LLAMAS/LDSS3 are parallel systems). `targets` above is
    # only the selected night's instrument (it carries airmass tracks); this is
    # the lightweight all-instrument list. Status is tonight's plan outcome for
    # the selected instrument; other-instrument rows are "queued".
    sched = {e["target"] for e in plan.get("timeline", [])}
    over = {o["target"] for o in plan.get("overflow", [])}
    queue_targets = [{
        "id": t.id, "name": t.name, "program": t.program,
        "requested_by": request_fields(t).get("requested_by") or None,
        "tier": t.priority, "reserved": _is_reserved(t), "instrument": t.instrument,
        "mag": None if not math.isfinite(t.mag) else round(t.mag, 1),
        "exposure_minutes": None if not math.isfinite(t.exposure_minutes)
                            else round(t.exposure_minutes, 1),
        "n_exposures": t.n_exposures,
        "exposure_seconds": None if not math.isfinite(t.exposure_seconds)
                            else round(t.exposure_seconds),
        "airmass_min": None if not math.isfinite(t.airmass_min)
                       else round(t.airmass_min, 2),
        "airmass_max": None if not math.isfinite(t.airmass_max)
                       else round(t.airmass_max, 2),
        "status": ("scheduled" if t.name in sched
                   else "overflow" if t.name in over else "queued"),
    } for t in service.active()]

    return {
        "plan": plan,
        "queue": queue,
        "targets": targets,
        "queue_targets": queue_targets,
        "grid": grid,
        "airmass_limit": airmass_limit,
        "programs": programs,
        "nights": load_nights(),
        "selected_night": {"date": date, "instrument": instrument},
        "allocations": load_allocations_overview(),
    }


def dashboard_data(service, date: str, instrument: str = "LLAMAS",
                   caller_program: Optional[str] = None,
                   airmass_limit: float = 1.6) -> dict:
    """The full aggregate the web dashboard renders in one request.

    CACHED per ``(date, instrument, airmass_limit)`` on the service instance and
    invalidated by the queue's revision counter, so the expensive plan+airmass
    computation runs only when the queue actually changes — not on every page
    load, refresh, or night switch. ``caller_program`` (which rows are "mine")
    is applied cheaply on top of the cached, caller-independent payload.
    """
    cache = getattr(service, "_dash_cache", None)
    if cache is None:
        cache = {}
        try:
            service._dash_cache = cache
        except Exception:
            cache = None                      # can't stash a cache; recompute
    rev = service.revision() if hasattr(service, "revision") else None
    key = (date, instrument, round(airmass_limit, 3))

    payload = None
    if cache is not None and rev is not None:
        hit = cache.get(key)
        if hit is not None and hit[0] == rev:
            payload = hit[1]
    if payload is None:
        payload = _compute_dashboard(service, date, instrument, airmass_limit)
        if cache is not None and rev is not None:
            cache[key] = (rev, payload)

    return {**payload, "caller_program": caller_program}


def night_blocks(instrument: str = None) -> list:
    """Group the observing calendar into BLOCKS of consecutive nights.

    A block is a run of calendar-adjacent nights (gap <= 1 day) on the same
    instrument. Sep 6 + Sep 7 is one block; Dec 15 and Jan 12 are two.

    Blocks matter because scheduling adjacent nights independently produces
    nearly the SAME plan twice — 24 h apart the sky barely moves, so the greedy
    pick is almost identical. A human planner spreads the pool across the run
    instead. Backtested against Yize Dong's Sep 6/7 plans (2026-09-08): our
    per-night scheduler picked his Sep-7 targets on BOTH nights.
    """
    from datetime import date as _date, timedelta
    rows = [n for n in load_nights()
            if not instrument or str(n.get("instrument", "")).upper()
            == instrument.upper()]
    blocks: list = []
    for n in rows:
        try:
            d = _date.fromisoformat(str(n.get("date")))
        except (TypeError, ValueError):
            continue
        if blocks:
            prev = blocks[-1][-1]
            same_inst = prev.get("instrument") == n.get("instrument")
            adjacent = (d - _date.fromisoformat(str(prev["date"]))).days <= 1
            if same_inst and adjacent:
                blocks[-1].append(n)
                continue
        blocks.append([n])
    return blocks


def block_for(date: str, instrument: str = None) -> list:
    """The block of consecutive nights containing ``date`` (that night alone if
    it stands on its own, and an empty list if it is not on the calendar)."""
    for b in night_blocks(instrument):
        if any(str(n.get("date")) == str(date) for n in b):
            return b
    return []


def preview_block(service, date: str, instrument: str = "LLAMAS",
                  moon: str = None) -> dict:
    """Plan every night of ``date``'s block in one pass, sharing state.

    Nights are scheduled in calendar order through ONE work directory, so the
    per-target ledger and the time accounting carry forward: a target planned
    on the first night is already satisfied when the second is scheduled, and
    the budget drains across the run. That is the whole point — it turns two
    near-identical greedy plans into a spread across the block.

    Greedy and order-dependent by construction: the first night gets first
    pick. Returns {block, instrument, nights: [<plan>, ...]} where each plan is
    the same shape ``preview_plan`` returns.
    """
    instrument = (instrument or "LLAMAS").upper()
    block = block_for(date, instrument) or [{"date": date,
                                             "instrument": instrument}]
    dates = [str(n.get("date")) for n in block]
    with tempfile.TemporaryDirectory() as shared:
        nights = [preview_plan(service, d, moon=moon, instrument=instrument,
                               work_dir=shared) for d in dates]
    return {"block": dates, "instrument": instrument, "nights": nights}
