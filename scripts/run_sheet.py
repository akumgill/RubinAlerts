#!/usr/bin/env python
"""The driver's run sheet for a self-observed LLAMAS night, and the mid-night
re-plan.

We drive LLAMAS ourselves (the support astronomer leaves at 01:00 CLST), so
the plan has to be something a tired person can act on at 2 am: every visit in
order, the name exactly as the GUI's Catalog tab shows it, what to set in the
Observe tab, how hard the acquisition is, and the LATEST start time after
which the target sets below its airmass limit before the visit can finish. A
fixed timeline goes stale with the first slow acquisition, so the same script
re-plans the rest of the night from a given UT, leaving out what is already
done.

Full night (before the night, or to print):

    python scripts/run_sheet.py --date 2026-12-15 \\
        --api https://magnets-collab.onrender.com --key "$STUBBS_KEY" \\
        --notes nights/dec15_stage/notes.yaml --out-dir <package folder>

Re-plan mid-night (UT, or 'now'; names as typed in the GUI are fine):

    python scripts/run_sheet.py --date 2026-12-15 --api ... --key ... \\
        --from 05:10 --done "SN2026ajdq,SN2026alag,SN2026ajya,WDFS0238-36,AT2026akwc"

    # or let the ObsLog CSV export say what was taken:
    ... --from now --obslog LLAMAS_obslog.csv

A bare standard name ("WDFS0238-36") is resolved to the leg it must be: from
the ObsLog airmass when given, otherwise the earliest leg of the full-night
plan not yet marked done. The resolution is printed.

Writes RunSheet_<YYYYMMDD>[_from<HHMM>].md and .pdf to --out-dir, and prints
the Markdown. With the PDF comes Airmass_<YYYYMMDD>[_from<HHMM>].png, the
airmass of each visit in its slot (scripts/airmass_chart.py), which is also
the PDF's last page.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

logger = logging.getLogger(__name__)

PROD_API = "https://magnets-collab.onrender.com"

def _is_wdfs(name: str) -> bool:
    """A Boyd et al. flux standard's leg (the rest of the airmass-binned
    calibration visits are extinction-star visits, e.g. BB060432-365105)."""
    base = str(name).split("@am")[0].upper()
    return base.startswith("WDFS") or base in _boyd_names()


_BOYD: set = set()


def _boyd_names() -> set:
    if not _BOYD:
        import csv
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "ref", "boyd2025_wdfs_standards.csv")
        if os.path.exists(path):
            with open(path) as f:
                rows = csv.reader(l for l in f if not l.startswith("#"))
                _BOYD.update(r[0].strip().upper() for r in rows if r)
    return _BOYD


RULES = [
    "Each visit: Catalog tab, pick the name, Send to TCS (Both to Observe "
    "and TCS), tell the TO. When TCS and ADC are green: Observe tab, Single, "
    "SLOW, the frames below, Start. Then ObsLog: Load, comment, Save to FITS. "
    "No FAST acquisition frames (the pointing is good enough): every frame "
    "is SLOW and is science; check the target in the first one.",
    "WDFS and extinction-star legs are mandatory and tied to their airmass. "
    "Take them at their time; if something has to go, drop a science target.",
    "Past a target's latest start, skip it: it sets below its airmass limit "
    "before the visit can finish. For a WDFS leg the latest start is only the "
    "edge of its airmass bin: a few minutes late moves the airmass by about "
    "0.02, so take it anyway.",
    "Running late: never cut frames (each visit is planned to its S/N, and a "
    "request runs as asked). Skip the lowest-tier science target still ahead "
    "instead, never a WDFS or extinction-star leg. More than about 10 min "
    "late, or a target lost: re-plan (command at the bottom).",
    "Never take science with the TCS light not green. CCD light red: stop "
    "and call support.",
]


from core.snr_etc import (SLOW_READOUT_SEC, TARGET_SNR_ELEMENT,  # noqa: E402
                          element_snr, star_element_snr)

# Standard frame times (Chris, Dec 15: "consolidate to 3-4 standard exposure
# times", since LCO wants a stack of darks for each; Akum took darks at
# exactly these on Dec 15, so no frame may use another time). The planner splits a
# visit into equal frames of any length, so our visits are snapped to these
# here; a request keeps what was asked. 200 s, not 150: it is the planner's
# 10-min floor frame (3 x 200 s), and every extra frame adds read noise.
FRAME_TIMES = (30, 200, 500, 1200)
# Read noise per frame against the sky, from Chris's llamas-etc (green
# channel, per fibre per resolution element): ESO dark sky through the
# measured throughput gives 0.146 e-/s; RON 2.46 e- over 3 pixels gives
# 18.2 e-^2 a frame, the sky of ~2 min. In the ETC's noise model the S/N of
# n frames of t seconds goes as n t / sqrt(sky n t + n read), whatever the
# source, so a split can be compared with the planner's own.
ETC_SKY_E_PER_S = 0.146
ETC_READ_VAR = 18.2
# a snapped visit keeps at least this fraction of the planner's split's S/N
FRAME_MIN_SNR_RATIO = 0.97


def _split_quality(n, t) -> float:
    total = float(n) * float(t)
    return total / math.sqrt(ETC_SKY_E_PER_S * total + n * ETC_READ_VAR)


def standard_frames(n_exp, exp_sec, times=FRAME_TIMES) -> tuple:
    """(n, t): frames of a standard time ``t`` in the least shutter-plus-
    readout time that keep FRAME_MIN_SNR_RATIO of the S/N of n_exp x exp_sec
    (read noise counted), never fewer frames than planned (up to the
    CR-rejection three)."""
    goal = FRAME_MIN_SNR_RATIO * _split_quality(n_exp, exp_sec)
    min_n = min(int(n_exp), 3)
    best = None
    for t in times:
        n = min_n
        while _split_quality(n, t) < goal and n < 40:
            n += 1
        cost = n * (t + SLOW_READOUT_SEC)
        if best is None or cost < best[0]:
            best = (cost, n, t)
    return best[1], best[2]


def _noon_min(hhmm) -> float:
    h, m = str(hhmm).strip()[:5].split(":")
    return (int(h) * 60 + int(m) - 720) % 1440


def _noon_hhmm(x: float) -> str:
    t = (int(round(x)) + 720) % 1440
    return f"{t // 60:02d}:{t % 60:02d}"


def _snap_entry(e) -> float:
    """Snap one timeline or overflow row of ours to the standard frame times
    in place; seconds of shutter-plus-readout added (negative: saved)."""
    if "requested_by" in e or e.get("standard_frames"):
        return 0.0
    n, t = e.get("n_exp"), e.get("exp_sec")
    if not (n and t):
        return 0.0
    n2, t2 = standard_frames(n, t)
    e.update(n_exp=n2, exp_sec=t2, exp_min=round(n2 * t2 / 60.0, 2),
             standard_frames=True)
    return n2 * (t2 + SLOW_READOUT_SEC) - n * (t + SLOW_READOUT_SEC)


def _set_frames(e, n, t) -> float:
    """Give one timeline row ``n`` frames of ``t`` s in place (a frame count
    set by hand, e.g. near the moon); seconds of shutter-plus-readout added."""
    n0, t0 = int(e["n_exp"]), float(e["exp_sec"])
    e.update(n_exp=int(n), exp_sec=t, exp_min=round(n * t / 60.0, 2),
             standard_frames=True, frames_set=f"{n0} x {t0:g} s")
    return n * (t + SLOW_READOUT_SEC) - n0 * (t0 + SLOW_READOUT_SEC)


def parse_frames(specs) -> dict:
    """{name: (n, t)} from 'NAME=NxT' strings, e.g. 'AT 2026akll=7x200'.
    T must be one of FRAME_TIMES (the darks)."""
    out = {}
    for spec in specs or []:
        name, _, frames = str(spec).rpartition("=")
        m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*", frames)
        if not (name.strip() and m):
            raise ValueError(f"--frames wants NAME=NxT, got {spec!r}")
        n, t = int(m.group(1)), float(m.group(2))
        if n < 1 or t not in FRAME_TIMES:
            raise ValueError(f"--frames {spec!r}: frames of "
                             f"{'/'.join(str(x) for x in FRAME_TIMES)} s only "
                             "(the darks)")
        out[name.strip()] = (n, t)
    return out


def _tops_up(e) -> bool:
    """An SN of ours brighter than r 20 (requests and calibrators never)."""
    mag = e.get("mag")
    return ("requested_by" not in e and "@am" not in str(e.get("target"))
            and not e.get("frames_set")
            and isinstance(mag, (int, float)) and mag < 20
            and (e.get("band") or "r") == "r"
            and bool(e.get("n_exp")) and bool(e.get("exp_sec")))


def _end_of(plan) -> float:
    try:
        return _noon_min(plan.get("twilight_end"))
    except (ValueError, AttributeError, TypeError):
        return float("inf")


def _retime(timeline, deltas):
    """[(new start, new end, latest start) per row], the rows that start late
    [(name, start, latest)], and the night's new end, in minutes after noon.
    A row starts at its planned time or when the one before ends; a science
    row's latest start moves earlier by the time it gained (a calibration
    leg's is the edge of its airmass bin: late beyond 5 min counts)."""
    out, late, prev_end = [], [], None
    for e, d in zip(timeline, deltas):
        try:
            s, _, en = (e.get("utc") or "").partition("-")
            s_m, e_m = _noon_min(s), _noon_min(en)
        except (ValueError, AttributeError):
            out.append((None, None, None))
            continue
        new_s = s_m if prev_end is None else max(s_m, prev_end)
        new_e = new_s + (e_m - s_m) % 1440 + d
        prev_end = new_e
        cal = "@am" in str(e.get("target"))
        latest = None
        if e.get("latest_start"):
            try:
                latest = _noon_min(e["latest_start"]) - (0 if cal else d)
            except (ValueError, AttributeError):
                latest = None
        if latest is not None and new_s > latest + (5 if cal else 0.5):
            late.append((e["target"], new_s, latest))
        out.append((new_s, new_e, latest))
    return out, late, (prev_end if prev_end is not None else float("-inf"))


def snap_frames(plan: dict, frames: dict = None) -> dict:
    """``plan`` with our visits and backups on FRAME_TIMES. The timeline is
    re-timed for the change: a visit starts at its planned time or when the
    one before ends, whichever is later; a science visit's latest start moves
    earlier by any time it gained. Warns when a visit then starts past its
    latest start or the night runs past dark. Adds ``frame_times`` (the
    exposure times the visits use, and those only a backup needs).

    ``frames`` ({name: (n, t)}, parse_frames) sets a visit of ours to n
    frames of t s, re-timed the same way (Dec 15: akll 7 x 200 s, its moon
    31 deg away); a request keeps what was asked. Last, each science visit
    gets its moon and airmass for the S/N column (add_sky_factors)."""
    import copy
    plan = copy.deepcopy(plan)
    warnings = list(plan.get("warnings") or [])
    timeline = plan.get("timeline") or []
    frames = dict(frames or {})
    deltas = []
    for e in timeline:
        want = frames.pop(e.get("target"), None)
        if want and "requested_by" in e:
            warnings.append(f"{e['target']}: a request runs as asked, so its "
                            "frames were not changed.")
            want = None
        d = _snap_entry(e)
        if want and e.get("n_exp") and e.get("exp_sec"):
            d += _set_frames(e, *want)  # from the frames the sheet would show
        deltas.append(d / 60.0)
    for name in frames:
        warnings.append(f"Frames set for {name}, which is not on the plan.")
    # Top up (Chris and Akum, Dec 15: S/N > 30 for r < 20, ~10 fainter): an
    # SN of ours brighter than r 20 below S/N 30 gets more frames of its own
    # time, but only when no later visit then starts late and no calibration
    # leg moves; a request never.
    base_times, base_late, base_end = _retime(timeline, deltas)
    for i, e in enumerate(timeline):
        if not _tops_up(e):
            continue
        n0, t = int(e["n_exp"]), float(e["exp_sec"])
        n = n0
        while (snr_value("science", e["mag"], n, t, e.get("moon_factor") or 1.0)
               < TARGET_SNR_ELEMENT and n < n0 + 6):
            n += 1
        if n == n0:
            continue
        trial = list(deltas)
        trial[i] += (n - n0) * (t + SLOW_READOUT_SEC) / 60.0
        t_times, late, end_m = _retime(timeline, trial)
        # an optional frame may not move a calibration leg at all
        cal_moved = any(
            "@am" in str(r.get("target")) and a[0] is not None
            and a[0] > b[0] + 0.5
            for r, a, b in zip(timeline, t_times, base_times))
        if (not cal_moved and {x[0] for x in late} <= {x[0] for x in base_late}
                and end_m <= max(base_end, _end_of(plan))):
            deltas = trial
            e.update(n_exp=n, exp_min=round(n * t / 60.0, 2))
            e["topped_up"] = n - n0
    times, late, prev_end = _retime(timeline, deltas)
    for e, d, (new_s, new_e, latest) in zip(timeline, deltas, times):
        if new_s is None:
            continue
        e["utc"] = f"{_noon_hhmm(new_s)}-{_noon_hhmm(new_e)}"
        if "slot_min" in e and e["slot_min"] is not None:
            e["slot_min"] = round(float(e["slot_min"]) + d, 1)
        if latest is not None:
            e["latest_start"] = _noon_hhmm(latest)
    for name, new_s, latest in late:
        warnings.append(
            f"{name}: starts {_noon_hhmm(new_s)}, after its latest start "
            f"{_noon_hhmm(latest)}, once frames are standard. Skip it or "
            "shorten the visit before it.")
    end = plan.get("twilight_end")
    if prev_end is not None and end:
        over = prev_end - _noon_min(end)
        if over > 0.5:
            warnings.append(f"With standard frames the night runs {over:.0f} "
                            f"min past {end} UT: drop the last science target.")
    # a request runs as asked or not at all (Akum, Dec 15): one whose frame
    # time has no darks is not a backup, and is flagged if scheduled
    for e in plan.get("timeline") or []:
        if ("requested_by" in e and e.get("exp_sec")
                and float(e["exp_sec"]) not in FRAME_TIMES):
            warnings.append(f"{e['target']}: {e['n_exp']} x {e['exp_sec']:g} s as "
                            "asked, but there are no darks at that time.")
    kept, dropped = [], []
    for o in plan.get("overflow") or []:
        if ("requested_by" in o and o.get("exp_sec")
                and float(o["exp_sec"]) not in FRAME_TIMES):
            dropped.append(f"{o['target']} ({o['n_exp']} x {o['exp_sec']:g} s)")
        else:
            kept.append(o)
    if dropped:
        plan["overflow"] = kept
        warnings.append("Not a backup tonight, no darks at the time asked: "
                        + ", ".join(dropped) + ".")
    for o in plan.get("overflow") or []:
        delta = _snap_entry(o) / 60.0
        if delta and o.get("latest_start"):
            try:
                o["latest_start"] = _noon_hhmm(_noon_min(o["latest_start"]) - delta)
            except (ValueError, AttributeError):
                pass
    used = {float(e["exp_sec"]) for e in plan.get("timeline") or []
            if e.get("exp_sec")}
    extra = {float(o["exp_sec"]) for o in plan.get("overflow") or []
             if o.get("exp_sec")} - used
    plan["frame_times"] = {"visits": sorted(used), "backups_only": sorted(extra)}
    if "warnings" in plan or warnings:
        plan["warnings"] = warnings
    return add_sky_factors(plan)


def snr_value(kind, mag, n_exp, exp_sec, moon_factor=1.0,
              airmass_factor=1.0) -> float:
    """Estimated S/N per spectral resolution element for a visit, as Chris's
    ETC counts it: an SN from the staging ETC at its planned time divided by
    the moon's stretch (the stretch only keeps the dark-sky S/N) and by the
    airmass's (below 1 lower than the ETC's airmass 1.2), a calibration star
    from Chris's S/N 30 table; both are for one exposure, so the read noise
    of the other frames is taken off (ETC sky and read noise per fibre).
    nan when unknown."""
    if not (n_exp and exp_sec):
        return float("nan")
    sec = float(n_exp) * float(exp_sec)
    snr = (star_element_snr(mag, sec) if kind == "wdfs"
           else element_snr(mag, sec / 60.0 / max(1.0, moon_factor or 1.0)
                            / (airmass_factor or 1.0)))
    return snr * math.sqrt((ETC_SKY_E_PER_S * sec + ETC_READ_VAR)
                           / (ETC_SKY_E_PER_S * sec + float(n_exp) * ETC_READ_VAR))


def snr_text(kind, mag, n_exp, exp_sec, moon_factor=1.0,
             airmass_factor=1.0) -> str:
    """snr_value as '~N', '--' when unknown."""
    snr = snr_value(kind, mag, n_exp, exp_sec, moon_factor, airmass_factor)
    return "--" if snr != snr else f"~{snr:.0f}"


SNR_NOTE = ("S/N: estimated per spectral resolution element by Chris's ETC "
            "for dark sky, airmass 1.2 and 0.8 arcsec seeing (read noise of "
            "every frame counted; the ETC leaves out the source's own photon "
            "noise). For a science visit it is then scaled to the visit's "
            "moon and airmass by the planner's sky model (extinction, and a "
            "sky brighter and seeing wider at higher airmass). Worse seeing "
            "lowers it further. Agreed Dec 15: >30 for r < 20, ~10 fainter; "
            "requests run as asked.")

# Chris's ETC run the S/N chart is scaled to (core/snr_etc.py): dark sky,
# airmass 1.2, 0.8 arcsec seeing.
ETC_REF_AIRMASS = 1.2


def _ut_time(date: str, hhmm: str):
    """astropy Time of HH:MM UT on the night of local ``date``: afternoon
    times fall on that date, morning ones on the next."""
    from astropy.time import Time, TimeDelta
    return (Time(f"{date} 12:00:00", scale="utc")
            + TimeDelta(_noon_min(hhmm) * 60.0, format="sec"))


def add_sky_factors(plan: dict) -> dict:
    """Each science visit of ``plan`` with a position, magnitude and UT gets
    the moon's and the airmass's stretch over its actual UT, from the
    planner's sky model (orchestrator/sky.py), for the S/N column:
    ``sky_moon`` is the time it needs with the moon over without, and
    ``sky_airmass`` the time it needs in dark sky at its airmass over dark
    sky at the ETC's airmass 1.2. Both are averaged over the visit as S/N^2
    adds, 1/<1/F>. ``moon_sep`` is the closest the moon gets while it is up.
    The planner leaves the moon out of a reserved visit's exposure, so this
    is the only place its cost shows. Frames and times are unchanged."""
    import numpy as np
    try:
        import astropy.units as u
        from astropy.coordinates import AltAz, SkyCoord, get_body
        from orchestrator import sky
        from orchestrator.config import LLAMASConfig
        from orchestrator.planner import _moon_illum
    except ImportError as exc:  # pragma: no cover - astropy is a dependency
        logger.warning("no sky model for the S/N column: %s", exc)
        return plan
    date = plan.get("date")
    if not date:
        return plan
    cfg = LLAMASConfig()
    loc, p = cfg.location, float(cfg.airmass_time_exponent)
    alt_ref = math.degrees(math.asin(1.0 / ETC_REF_AIRMASS))
    dark_ref = sky.dark_sky_nl(90.0 - alt_ref) / sky.DARK_ZENITH_NL
    phase = None
    for e in plan.get("timeline") or []:
        mag, ra, dec = e.get("mag"), e.get("ra"), e.get("dec")
        if ("@am" in str(e.get("target"))
                or not all(isinstance(v, (int, float)) and math.isfinite(v)
                           for v in (mag, ra, dec))):
            continue
        try:
            s, _, en = (e.get("utc") or "").partition("-")
            t0, dur = _ut_time(date, s), (_noon_min(en) - _noon_min(s)) % 1440
        except (ValueError, AttributeError):
            continue
        if dur <= 0:
            continue
        times = t0 + np.linspace(0.0, dur, max(int(dur) + 1, 2)) * u.min
        frame = AltAz(obstime=times, location=loc)
        moon = get_body("moon", times, loc).transform_to(frame)
        if phase is None:
            phase = sky.phase_angle_deg(_moon_illum(t0))
        c = SkyCoord(ra, dec, unit="deg")
        f = sky.exposure_factor_grid(c, times, loc, mag, moon, phase,
                                     seeing_area_exponent=p, frame=frame)
        if not np.all(np.isfinite(f)):
            continue                    # below the horizon at some point
        m = sky.moon_ratio_grid(c, times, loc, mag, moon, phase,
                                seeing_area_exponent=p, frame=frame)
        f_eff = 1.0 / np.mean(1.0 / f)
        m_eff = 1.0 / np.mean(1.0 / m)
        ref = float(sky.exposure_factor(mag, ETC_REF_AIRMASS, dark_ref, p))
        e["sky_moon"] = round(float(m_eff), 3)
        e["sky_airmass"] = round(float(f_eff / m_eff / ref), 3)
        up = moon.alt.deg > 0
        e["moon_sep"] = (round(float(c.transform_to(frame)[up]
                                     .separation(moon[up]).deg.min()), 1)
                         if up.any() else None)
    return plan


# --- plan access ------------------------------------------------------------

def fetch_plan(api: str, key: str, date: str, instrument: str = "LLAMAS",
               from_ut: str = None, done: list = None) -> dict:
    q = {"date": date, "instrument": instrument}
    if from_ut:
        q["from_ut"] = from_ut
    if done:
        q["done"] = ",".join(done)
    req = urllib.request.Request(
        f"{api.rstrip('/')}/v1/plan/preview?{urllib.parse.urlencode(q)}",
        headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def _ut_minutes(hhmm) -> float:
    """'04:42' -> minutes after 12:00 UT (a Chilean night sorts across UT
    midnight). Unknown -> +inf."""
    try:
        h, m = str(hhmm).strip()[:5].split(":")
        return (int(h) * 60 + int(m) - 720) % 1440
    except (ValueError, AttributeError):
        return float("inf")


def _bin(name: str):
    """'WDFS0238-36@am1.5-1.74' -> (1.5, 1.74); None for a non-leg."""
    m = re.search(r"@am([\d.]+)-([\d.]+)$", name or "")
    return (float(m.group(1)), float(m.group(2))) if m else None


def _bin_text(name: str) -> str:
    return str(name).split("@am", 1)[1] if "@am" in str(name) else ""


def _star(name: str) -> str:
    return "".join(str(name).split("@am")[0].split()).lower()


# --- what has been done -------------------------------------------------------

def obslog_done(path: str) -> list:
    """(object name, n science frames, median airmass) per object from the
    LLAMAS ObsLog CSV export. FAST frames (centering) and quick-look copies
    do not count."""
    import pandas as pd
    from orchestrator.night_history import llamas_obslog_records
    recs = llamas_obslog_records(pd.read_csv(path))
    by_obj: dict = {}
    for r in recs:
        if r["imagetyp"] != "science" or not r["object_name_raw"]:
            continue
        o = by_obj.setdefault(r["object_name_raw"], {"files": set(), "am": []})
        o["files"].add(r["filename"])
        if r.get("airmass") == r.get("airmass"):     # not NaN
            o["am"].append(r["airmass"])
    out = []
    for name, o in by_obj.items():
        am = sorted(o["am"])
        out.append((name, len(o["files"]), am[len(am) // 2] if am else None))
    return out


def resolve_done(tokens: list, full_plan: dict) -> tuple:
    """Turn typed names (and ObsLog objects) into the names the queue uses,
    resolving a bare standard name to one airmass leg.

    ``tokens`` is a list of (name, n_frames or None, airmass or None).
    Returns (names to send, notes to print)."""
    legs: dict = {}
    order = {}
    for i, e in enumerate(full_plan.get("timeline", [])):
        order[e["target"]] = i
    for e in list(full_plan.get("timeline", [])) + list(full_plan.get("overflow", [])):
        n = e["target"]
        if _bin(n):
            legs.setdefault(_star(n), []).append(n)
    planned_frames = {"".join(e["target"].split()).lower(): e.get("n_exp")
                      for e in full_plan.get("timeline", [])}
    names, notes, taken = [], [], set()
    for tok, n_frames, am in tokens:
        t = str(tok).strip()
        if not t:
            continue
        cands = [] if "@am" in t else [l for l in legs.get(_star(t), [])
                                       if l not in taken]
        if cands:
            if am is not None:
                inside = [l for l in cands if _bin(l)[0] <= am <= _bin(l)[1]]
                pick = (inside or sorted(
                    cands, key=lambda l: min(abs(am - _bin(l)[0]),
                                             abs(am - _bin(l)[1]))))[0]
                why = f"airmass {am:.2f}"
            else:
                pick = sorted(cands, key=lambda l: order.get(l, 1e9))[0]
                why = "earliest leg in the plan"
            notes.append(f"{t} -> {pick} ({why})")
            t = pick
        taken.add(t)
        names.append(t)
        want = planned_frames.get("".join(t.split()).lower())
        if n_frames is not None and want and n_frames < want:
            notes.append(f"{t}: {n_frames} of {want} frames, counted as done "
                         f"(add --redo {''.join(str(tok).split())} to re-take it)")
    return names, notes


# --- the sheet ----------------------------------------------------------------

def acquisition_note(kind: str, mag, band: str = "G") -> str:
    if kind == "bright":
        return "bright: check peak < 65k ADU in the first frame"
    if kind == "wdfs":
        return (f"{band} {mag:.0f}: shows in the first frame"
                if isinstance(mag, (int, float)) else "shows in the first frame")
    if mag is None:
        return "check against the finder"
    if mag <= 19.5:
        return "should show in the first frame"
    if mag <= 21.0:
        return "first frame: match the host to the finder"
    return "faint: first frame's white-light image vs the finder"


def _shift(hhmm: str, hours: int) -> str:
    try:
        h, m = (int(x) for x in hhmm.split(":"))
    except (ValueError, AttributeError):
        return "--:--"
    return f"{(h + hours) % 24:02d}:{m:02d}"


def add_pre_dark(plan: dict, path) -> dict:
    """``plan`` with the timeline rows in the YAML list at ``path`` put first:
    visits made in twilight, before the planner's night starts at 18 deg
    (Chris, Dec 15: "we could start with bright calibrators much earlier").
    Each row has the planner's timeline fields (utc, target, n_exp, exp_sec,
    airmass, ...). No path, or a re-plan: the plan unchanged."""
    if not path or plan.get("replanned_from"):
        return plan
    import yaml
    rows = yaml.safe_load(open(path)) or []
    for r in rows:
        r.setdefault("tier", "P1")
        r.setdefault("reserved", True)
        r.setdefault("moon_factor", 1.0)
        r["pre_dark"] = True
    plan = dict(plan)
    plan["timeline"] = list(rows) + list(plan.get("timeline") or [])
    # the planner's "airmass span is only ..." warning for a star knows only
    # its own legs: say how far the twilight visit widens it
    warnings = []
    for w in plan.get("warnings") or []:
        m = re.search(r"airmass span is only [\d.]+ \(([\d.]+)-([\d.]+)\)", w)
        legs = [r for r in rows if m and r.get("airmass")
                and w.startswith(str(r["target"]).split("@")[0] + ":")]
        if legs:
            am = [float(r["airmass"]) for r in legs]
            lo, hi = min([float(m.group(1))] + am), max([float(m.group(2))] + am)
            w += (f" The twilight visit (airmass {max(am):.2f}) widens it to "
                  f"{lo:.2f}-{hi:.2f}.")
        warnings.append(w)
    if "warnings" in plan:
        plan["warnings"] = warnings
    return plan


def build_rows(plan: dict, notes: dict = None) -> tuple:
    """(visits, backups) for the sheet, visits in observing order with the
    planner's bright standards placed at their times."""
    from orchestrator.obsfiles import catalog_name
    notes = notes or {}
    tz = int(re.sub(r"[^\d-]", "", plan.get("tz_offset") or "UTC-3") or -3)
    replan = bool(plan.get("replanned_from"))
    visits = []
    for e in plan.get("timeline", []):
        name = e["target"]
        start, _, end = (e.get("utc") or "").partition("-")
        b = _bin(name)
        # a warm-up is flagged by the plan; plans from before Dec 14 have no
        # flag and marked warm-ups with tier P0 (now kept for interrupts)
        is_wu = (e["warmup"] if "warmup" in e else str(e.get("tier")) == "P0")
        kind = "wdfs" if b else "warm-up" if is_wu else "science"
        n_exp, exp_sec = e.get("n_exp"), e.get("exp_sec")
        if not (n_exp and exp_sec):
            from orchestrator.obsfiles import split_subexposures
            n_exp, exp_sec = split_subexposures(e.get("exp_min"))
        mag = e.get("mag")
        # a target a person asked for: the row says whose it is
        asked = "requested_by" in e
        what = {"wdfs": (f"{'flux standard' if _is_wdfs(name) else 'extinction star'}"
                         f", airmass {_bin_text(name)}") if b else "",
                "warm-up": "warm-up (SN Ia)",
                "science": f"science {e.get('tier') or ''}".strip()}[kind]
        if asked and kind == "science":
            what += f", for {e['requested_by'] or 'a submitter'}"
        band = e.get("band") or ("G" if kind == "wdfs" else "r")
        visits.append({
            "start": start, "end": end, "chile": _shift(start, tz),
            "latest": e.get("latest_start") or "--",
            "gui": catalog_name(name), "name": name, "what": what,
            "mag": "--" if mag is None else f"{band} {mag:g}",
            "observe": f"{int(n_exp)} x {int(exp_sec)} s",
            "snr": snr_text(kind, mag, n_exp, exp_sec,
                            e.get("sky_moon") or e.get("moon_factor") or 1.0,
                            e.get("sky_airmass") or 1.0),
            "acq": acquisition_note(kind, mag, band),
            "note": "; ".join(x for x in (
                (f"was {e['frames_set']}" if e.get("frames_set")
                 else ""),
                (f"moon {e['moon_sep']:.0f} deg away"
                 if (e.get("sky_moon") or 1.0) >= 1.15 and e.get("moon_sep")
                 else ""),
                (f"{e['topped_up']} more frame{'s' if e['topped_up'] > 1 else ''}"
                 f" for S/N {TARGET_SNR_ELEMENT:g}" if e.get("topped_up") else ""),
                (f"exposure x{e['moon_factor']:.2f} for the moon"
                 if (e.get("moon_factor") or 1.0) > 1.02 else ""),
                notes.get(name) or e.get("request_note", "")) if x),
            "_key": _ut_minutes(start),
        })
    for s in plan.get("standards") or []:
        role = s.get("role")
        if role == "start" and replan:
            continue
        if role == "start":
            when, key = f"before {plan.get('twilight_start') or '--'}", -1.0
        elif role == "end":
            when, key = f"after {plan.get('twilight_end') or '--'}", float("inf")
        else:
            when, key = s.get("utc") or "--", _ut_minutes(s.get("utc"))
        visits.append({
            "start": when, "end": "", "chile": (_shift(s["utc"], tz)
                                                if role == "mid" and s.get("utc")
                                                else "twilight"),
            "latest": "--", "gui": catalog_name(s["name"]), "name": s["name"],
            "what": {"start": "bright std, pointing check",
                     "mid": "bright std", "end": "bright std"}[role],
            "mag": "--" if s.get("vmag") is None else f"V {s['vmag']:g}",
            "observe": "1 x 60 s", "snr": "--",
            "acq": acquisition_note("bright", None)
                   + ("; centre once here" if role == "start" else ""),
            "note": "", "_key": key,
        })
    visits.sort(key=lambda r: r["_key"])
    backups = []
    for o in plan.get("overflow", []):
        reason = str(o.get("reason", "")).lower()
        if "airmass" in reason or "not observable" in reason or _bin(o["target"]):
            continue
        tier = o.get("tier") or ""
        if "requested_by" in o:
            tier = f"{tier}, for {o['requested_by'] or 'a submitter'}"
        backups.append({
            "gui": catalog_name(o["target"]), "name": o["target"],
            "tier": tier,
            "mag": ("--" if o.get("mag") is None
                    else f"{o.get('band') or 'r'} {o['mag']:g}"),
            "observe": (f"{o['n_exp']} x {o['exp_sec']} s"
                        if o.get("n_exp") else "--"),
            "snr": snr_text("science", o.get("mag"), o.get("n_exp"),
                            o.get("exp_sec")),
            "window": o.get("window") or "--",
            "latest": o.get("latest_start") or "--",
            "note": notes.get(o["target"]) or o.get("request_note", ""),
        })
    return visits, backups


def _header(plan: dict, date: str, visits: list = ()) -> list:
    tz = plan.get("tz_offset") or "UTC-3"
    lines = []
    if plan.get("replanned_from"):
        lines.append(f"RE-PLAN from {plan['replanned_from']} UT. "
                     f"Done: {', '.join(plan.get('done') or []) or 'nothing'}.")
    span = ("Rest of the night" if plan.get("replanned_from")
            else "Twilight")
    lines.append(
        f"Night of {date}, LLAMAS. {span} {plan.get('twilight_start')}-"
        f"{plan.get('twilight_end')} UT ({plan.get('twilight_start_local')}-"
        f"{plan.get('twilight_end_local')} Chile, {tz}; Eastern = Chile - 2 h). "
        f"{plan.get('n_scheduled', 0)} visits, "
        f"{plan.get('scheduled_science_hours', 0)} h.")
    lines.append(SNR_NOTE)
    ft = plan.get("frame_times") or {}
    if ft.get("visits"):
        fmt = lambda xs: ", ".join(f"{x:g}" for x in xs)
        lines.append(f"Frame times tonight: {fmt(ft['visits'])} s; take a stack "
                     "of darks for each."
                     + (f" A backup would also need {fmt(ft['backups_only'])} s."
                        if ft.get("backups_only") else ""))
    for w in plan.get("warnings") or []:
        lines.append(f"WARNING: {w}")
    for u in plan.get("done_unmatched") or []:
        lines.append(f"NOT MATCHED (still in the plan): {u}")
    return lines


def replan_command(api: str, date: str) -> str:
    return (f'python scripts/run_sheet.py --date {date} --api {api} '
            f'--key "$STUBBS_KEY" --from now --done "<names taken so far>"')


def render_markdown(plan, visits, backups, date, api, extra_notes,
                    chart: str = None) -> str:
    L = [f"# Run sheet, {date}", ""]
    L += [f"{x}  " for x in _header(plan, date, visits)] + [""]
    for n in extra_notes:
        L.append(f"- {n}")
    if extra_notes:
        L.append("")
    L += ["| # | UT | Chile | Latest start | GUI name | What | Mag | Observe "
          "(Single, SLOW) | S/N | Acquisition | Note |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(visits, 1):
        ut = r["start"] + (f"-{r['end']}" if r["end"] else "")
        L.append(f"| {i} | {ut} | {r['chile']} | {r['latest']} | "
                 f"**{r['gui']}** | {r['what']} | {r['mag']} | {r['observe']} "
                 f"| {r['snr']} | {r['acq']} | {r['note']} |")
    if backups:
        L += ["", "**Backups** (in the planner's order; take one only if it is "
              "inside its window with time to finish):", "",
              "| GUI name | Tier | Mag | Observe | S/N | Window (UT) | Latest start | Note |",
              "|---|---|---|---|---|---|---|---|"]
        for b in backups:
            L.append(f"| {b['gui']} | {b['tier']} | {b['mag']} | {b['observe']} "
                     f"| {b['snr']} | {b['window']} | {b['latest']} | {b['note']} |")
    L += ["", "**Rules**", ""] + [f"{i}. {r}" for i, r in enumerate(RULES, 1)]
    L += ["", "**Re-plan**", "", "```", replan_command(api, date), "```", ""]
    if chart:
        L += ["**Airmass**", "", f"![Airmass of each visit]({chart})", ""]
    return "\n".join(L)


def render_tex(plan, visits, backups, date, api, extra_notes,
               chart: str = None) -> str:
    from orchestrator.obsfiles import _tex_escape as esc
    L = [r"\documentclass[10pt]{article}",
         r"\usepackage[landscape,margin=1.2cm]{geometry}",
         r"\usepackage{longtable,array,graphicx}",
         r"\usepackage[T1]{fontenc}",
         r"\pagestyle{empty}\setlength{\parindent}{0pt}",
         r"\renewcommand{\arraystretch}{1.25}",
         r"\begin{document}\footnotesize",
         r"{\large\bfseries Run sheet, " + esc(date) + r"}\\[2pt]"]
    for x in _header(plan, date, visits):
        L.append(esc(x).replace("WARNING:", r"\textbf{WARNING:}") + r"\\")
    for n in extra_notes:
        L.append(r"-- " + esc(n) + r"\\")
    L += [r"\begin{longtable}{r l l l >{\bfseries}l >{\raggedright\arraybackslash}p{3.3cm} l l l >{\raggedright\arraybackslash}p{3.9cm} >{\raggedright\arraybackslash}p{3.4cm}}",
          r"\# & UT & Chile & Latest & GUI name & What & Mag & Observe & S/N & "
          r"Acquisition & Note\\\hline\endhead"]
    for i, r in enumerate(visits, 1):
        ut = r["start"] + (f"--{r['end']}" if r["end"] else "")
        L.append(" & ".join([str(i), esc(ut), esc(r["chile"]), esc(r["latest"]),
                             esc(r["gui"]), esc(r["what"]), esc(r["mag"]),
                             esc(r["observe"]), esc(r["snr"]),
                             esc(r["acq"]), esc(r["note"])])
                 + r"\\")
    L.append(r"\end{longtable}")
    if backups:
        L += [r"\par\noindent\begin{minipage}{\linewidth}",
              r"\textbf{Backups} (planner's order; only inside the window with "
              r"time to finish)\\[2pt]",
              r"\begin{tabular}{>{\bfseries}l l l l l l l p{6.4cm}}",
              r"GUI name & Tier & Mag & Observe & S/N & Window (UT) & Latest & Note\\\hline"]
        for b in backups:
            L.append(" & ".join(esc(b[k]) for k in
                                ("gui", "tier", "mag", "observe", "snr", "window",
                                 "latest", "note")) + r"\\")
        L.append(r"\end{tabular}\end{minipage}\par\medskip")
    L.append(r"\textbf{Rules}\begin{enumerate}\setlength{\itemsep}{0pt}")
    L += [r"\item " + esc(r) for r in RULES]
    L += [r"\end{enumerate}",
          r"\textbf{Re-plan:} \texttt{"
          + esc(replan_command(api, date)).replace("--", "-{}-") + "}"]
    if chart:
        L += [r"\newpage\centering",
              r"\includegraphics[width=\linewidth,height=0.92\textheight,"
              r"keepaspectratio]{" + chart + "}"]
    L += [r"\end{document}"]
    return "\n".join(L) + "\n"


def airmass_chart(plan: dict, out_dir: str, stem: str) -> str | None:
    """Write <stem>.png (scripts/airmass_chart.py) into out_dir; return its
    file name, or None (no matplotlib, or the plot failed: the sheet goes
    out without it rather than not at all)."""
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location(
            "airmass_chart", os.path.join(_REPO, "scripts", "airmass_chart.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        path = mod.plot_night(plan, os.path.join(out_dir, stem + ".png"))
    except Exception as exc:          # noqa: BLE001 - the chart is optional
        logger.warning("no airmass chart: %s", exc)
        return None
    return os.path.basename(path) if path else None


def write_run_sheet(plan: dict, date: str, api, out_dir: str, notes: dict = None,
                    extra=(), pdf: bool = True, chart: str = None) -> tuple:
    """Write RunSheet_<YYYYMMDD>[_from<HHMM>].md into out_dir, and its PDF unless
    pdf is False or pdflatex is missing. Returns (exit code, the Markdown).
    make_request_package calls this with the plan it builds the request from,
    so the package's run sheet and request PDF always show the same night.
    chart: an airmass chart already drawn in out_dir from this plan (the
    request package's); without one, the sheet draws its own when pdf."""
    visits, backups = build_rows(plan, notes or {})
    # the re-plan line printed on the sheet is for the night: the shared site,
    # even when the sheet was made from a local copy
    api = (api if api and "localhost" not in api
           and "127.0.0.1" not in api else PROD_API)
    stem = "RunSheet_" + date.replace("-", "")
    if plan.get("replanned_from"):
        stem += "_from" + plan["replanned_from"].replace(":", "")
    out = os.path.expanduser(out_dir)
    os.makedirs(out, exist_ok=True)
    if not chart and pdf:
        chart = airmass_chart(plan, out, stem.replace("RunSheet_", "Airmass_"))
    md = render_markdown(plan, visits, backups, date, api, list(extra), chart)
    with open(os.path.join(out, stem + ".md"), "w") as f:
        f.write(md)
    if not pdf:
        return 0, md
    if not shutil.which("pdflatex"):
        logger.warning("pdflatex not on PATH: Markdown only")
        return 0, md
    tex = os.path.join(out, stem + ".tex")
    with open(tex, "w") as f:
        f.write(render_tex(plan, visits, backups, date, api, list(extra), chart))
    for _ in range(2):      # longtable settles column widths on the 2nd pass
        proc = subprocess.run(["pdflatex", "-interaction=nonstopmode",
                               "-halt-on-error", "-output-directory", out, tex],
                              capture_output=True, text=True)
    if proc.returncode != 0:
        logger.error("pdflatex failed:\n%s",
                     "\n".join(proc.stdout.strip().split("\n")[-20:]))
        return 1, md
    for ext in (".aux", ".log", ".out", ".tex"):
        try:
            os.remove(os.path.join(out, stem + ext))
        except OSError:
            pass
    logger.info("wrote %s", os.path.join(out, stem + ".pdf"))
    return 0, md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", required=True, help="night (local date) YYYY-MM-DD")
    ap.add_argument("--instrument", default="LLAMAS")
    ap.add_argument("--api")
    ap.add_argument("--key", default=os.environ.get("MAGNETS_API_KEY"),
                    help="bearer key (default: $MAGNETS_API_KEY, which keeps it off the command line)")
    ap.add_argument("--plan-json", help="saved preview (full night only)")
    ap.add_argument("--from", dest="from_ut",
                    help="re-plan from this UT (HH:MM) or 'now'")
    ap.add_argument("--done", default="",
                    help="comma-separated names already observed tonight")
    ap.add_argument("--obslog", help="LLAMAS ObsLog CSV export: its science "
                                     "frames count as done")
    ap.add_argument("--redo", default="",
                    help="comma-separated names to keep in the plan even if "
                         "the ObsLog shows frames (a partial visit to re-take)")
    ap.add_argument("--notes", help="YAML {queue name: note} printed per target")
    ap.add_argument("--frames", action="append", default=[],
                    metavar="NAME=NxT",
                    help="set a visit of ours to N frames of T s, e.g. "
                         "'AT 2026akll=7x200' (repeat for more); the sheet "
                         "is re-timed. The queue is not changed.")
    ap.add_argument("--pre-dark", help="YAML list of timeline rows observed "
                    "before astronomical twilight (the planner starts at "
                    "18 deg), e.g. a twilight extinction-star visit")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    notes = {}
    if args.notes:
        import yaml
        notes = {str(k): str(v) for k, v in (yaml.safe_load(open(args.notes)) or {}).items()}

    extra = []
    if args.plan_json:
        if args.from_ut or args.done or args.obslog:
            logger.error("a re-plan needs the live queue: give --api and --key")
            return 2
        plan = json.load(open(args.plan_json))
    elif args.api and args.key:
        tokens = [(d, None, None) for d in args.done.split(",") if d.strip()]
        if args.obslog:
            tokens += obslog_done(args.obslog)
        redo = {"".join(r.split()).lower() for r in args.redo.split(",") if r.strip()}
        tokens = [t for t in tokens if "".join(str(t[0]).split()).lower() not in redo]
        done = []
        if args.from_ut or tokens:
            full = fetch_plan(args.api, args.key, args.date, args.instrument)
            done, extra = resolve_done(tokens, full)
        plan = fetch_plan(args.api, args.key, args.date, args.instrument,
                          from_ut=args.from_ut, done=done)
        if args.from_ut and not plan.get("replanned_from"):
            # a server older than the re-plan ignores from_ut and returns the
            # full night, which would look like a valid re-plan
            logger.error("the server at %s does not re-plan (no "
                         "replanned_from in its answer): redeploy it", args.api)
            return 1
    else:
        logger.error("give --api and --key, or --plan-json")
        return 2

    try:
        frames = parse_frames(args.frames)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    plan = snap_frames(add_pre_dark(plan, args.pre_dark), frames)
    rc, md = write_run_sheet(plan, args.date, args.api, args.out_dir,
                             notes=notes, extra=extra, pdf=not args.no_pdf)
    print(md)
    return rc

if __name__ == "__main__":
    raise SystemExit(main())
