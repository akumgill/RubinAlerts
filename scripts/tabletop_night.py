#!/usr/bin/env python
"""Stage a tabletop observing night from a nightly selection run.

Chris's exercise (2026-11-11): *"pretend like we have an observing night
coming up, and go through your broker arbitration thing and see where we end
up, and just make sure that we end up with a decent plan."*

The point is to rehearse the WHOLE path on a FUTURE night, because forward
prediction is the part most likely to be wrong and the part a real run always
needs. Dec 15 is over a month out; by then none of today's candidates are the
same objects. So what the exercise validates is the process, not the list —
which is exactly why the magnitude has to be faded to the target night rather
than taken at the epoch the pipeline happened to run.

FADING. candidates.csv carries peak_mag and delta_t (signed days from peak at
the run's own night). For a night ``n`` days later the phase shifts by n, and
the object dims by the coarse optical rates the orchestrator and the selection
page both use (LLAMASConfig: 0.10 mag/d rising, 0.05 mag/d declining, capped at
3 mag). Using peak_mag directly makes every exposure optimistically short.

RESTAGING (--replace). The queue upserts by position, so restaging from a new
ranking adds and updates targets but never removes the ones that fell out of
the new top N. That was harmless while every deploy emptied the prod queue;
with the persistent disk (Dec 14) the stale targets stay queued. --replace
withdraws them: after posting, every queued target of the key's program that
an earlier run of this script staged (requested_by == STAGED_BY) and that this
run did not post is withdrawn. Targets added by hand or by other scripts are
never touched, and if any item is rejected nothing is withdrawn.

Usage:
  python scripts/tabletop_night.py --night-dir nights/wide/ut20261111 \
      --date 2026-11-14 --api http://localhost:8000 --key <bearer> \
      --standards WDFS0122-30 --top 25 --replace
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import urllib.request
from datetime import date as _date

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

logger = logging.getLogger(__name__)

# Marks the targets this script staged, so --replace can tell them from
# targets someone added by hand under the same program. requested_by is the
# field an observer reads as "who asked for this"; for these the answer is the
# ranking, which is what the value says.
STAGED_BY = "tabletop_night"
WDFS_CATALOGUE = os.path.join(_REPO, "ref", "boyd2025_wdfs_standards.csv")


def fade(peak_mag: float, delta_t: float, config) -> float:
    """peak_mag + the coarse fade at phase ``delta_t`` (shared policy)."""
    from orchestrator.normalize import predicted_mag_at_observation
    return predicted_mag_at_observation(peak_mag, delta_t, config)


from core.snr_etc import PIXELS_PER_RES_ELEMENT, ETC_SCALE  # noqa: E402


def llamas_exposure_minutes(r_mag: float, snr_element: float = None) -> float:
    """Net exposure (min) from the LLAMAS S/N curve, clamped to the floor/cap.

    With ``snr_element``, the time to reach that S/N per resolution element,
    scaled to Chris's ETC, with the 10-min floor and no cap (the caller drops
    what is too long). Without it, the old typing default (S/N 10 per 10-pixel
    bin, ~3 per pixel), as GET /v1/etc gives. A magnitude the curve cannot size
    falls back to the floor rather than to an invented number."""
    from core.snr_etc import (snr_exposure_minutes, MIN_EXPOSURE_MINUTES,
                              MAX_EXPOSURE_MIN)
    if not (isinstance(r_mag, (int, float)) and math.isfinite(r_mag)):
        return MIN_EXPOSURE_MINUTES
    if snr_element:
        from core.snr_etc import element_minutes
        t = element_minutes(float(r_mag), snr_element)
        return float(max(MIN_EXPOSURE_MINUTES, t)) if math.isfinite(t) else t
    t, _ = snr_exposure_minutes(float(r_mag))
    if not math.isfinite(t):
        return MIN_EXPOSURE_MINUTES
    return float(min(MAX_EXPOSURE_MIN, max(MIN_EXPOSURE_MINUTES, t)))


# Chris and Akum (Dec 15): S/N > 30 per resolution element for r < 20, about
# 10 for fainter SNe.
FAINT_MAG = 20.0


def snr_for(r_mag, snr_element, snr_faint=None, faint_mag=FAINT_MAG):
    """The S/N target for an SN at ``r_mag``: ``snr_faint`` at or fainter
    than ``faint_mag`` when given, else ``snr_element``."""
    if (snr_faint and isinstance(r_mag, (int, float)) and math.isfinite(r_mag)
            and r_mag >= faint_mag):
        return snr_faint
    return snr_element


def target_name(row) -> str:
    """TNS name, else the ZTF id, else the Rubin diaObjectId. (A Rubin object
    with no TNS name used to come out as 'nan' via the empty ztf_oid.)"""
    for col in ("tns_name", "ztf_oid", "diaObjectId"):
        v = row.get(col)
        if isinstance(v, str) and v.strip() and v.strip().lower() != "nan":
            return v.strip()
        if col == "diaObjectId" and v is not None and v == v:
            return str(int(v)) if isinstance(v, float) else str(v)
    return "unnamed"


def _is_rubin(row) -> bool:
    return "Rubin" in str(row.get("surveys") or "")


def _is_warmup(row) -> bool:
    return "warmup" in str(row.get("keywords") or "").replace("-", "").lower()


# One warm-up by default (Akum, 2026-12-14). The standards already check
# throughput, the S/N calculator at G ~ 18, extinction and the GUI sequence;
# what only a supernova on a galaxy adds (extraction against host light, the
# quicklook on a known answer, the two-image acquisition where the result can
# be seen) one visit covers. On Dec 15 a second warm-up fits no extra
# supernova and a third costs one.
DEFAULT_MAX_WARMUPS = 1


def pick_warmups(df, n, shift_days=0.0):
    """The ``n`` warm-up rows of ``df`` nearest peak on the target night
    (|delta_t + shift_days|): near peak the Ia features are clearest for the
    known-answer check. ``n=None`` keeps them all."""
    import pandas as pd
    wu = df[df.apply(_is_warmup, axis=1)]
    if n is None:
        return wu
    dt = pd.to_numeric(wu.get("delta_t"), errors="coerce") + shift_days
    return wu.loc[dt.abs().sort_values(na_position="last").index[:max(0, n)]]


def _name_key(v) -> str:
    return str(v).replace(" ", "").upper()


def drop_excluded(df, names):
    """Rows of ``df`` minus those named in ``names`` (TNS name with or without
    the space, ZTF id, Rubin diaObjectId or object_id): targets vetted out by
    eye. Returns (kept, matched names)."""
    want = {_name_key(n) for n in names if str(n).strip()}
    if not want:
        return df, set()

    def hit(row):
        for col in ("tns_name", "ztf_oid", "diaObjectId", "object_id"):
            v = row.get(col)
            if v is None or (isinstance(v, float) and v != v):
                continue
            if isinstance(v, float):
                v = str(int(v))
            if _name_key(v) in want:
                return _name_key(v)
        return None

    keys = df.apply(hit, axis=1)
    return df[keys.isna()], set(keys.dropna())


def usable_minutes(ra: float, dec: float, date: str, config) -> float:
    """Minutes between twilights that the planner itself would accept for
    this position: airmass <= config.max_airmass and clear of the moon. The
    pipeline's own visibility cut is looser (airmass 2.0, 0.5 h), so a target
    can reach candidates.csv and still be unusable by the planner."""
    import numpy as np
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from orchestrator.planner import (calculate_twilight, _get_airmass_grid,
                                      _moon_ok_grid)
    evening, morning = calculate_twilight(date, config)
    span = (morning - evening).to(u.minute).value
    times = evening + np.linspace(0, span, 300) * u.minute
    coord = SkyCoord(float(ra) * u.deg, float(dec) * u.deg)
    ok = _get_airmass_grid(coord, times, config.location) <= config.max_airmass
    ok &= _moon_ok_grid(coord, times, config.location, config)
    return float(ok.sum()) * span / (len(times) - 1)


def pick_rows(df, top: int, min_ztf: int = 0, usable=None):
    """The science rows to stage, in ranking order: the top ``top`` by
    score_rate, plus the best ``min_ztf`` ZTF-only objects by the same score
    (returned as the second value, to be staged reserved), which replace the
    lowest-ranked Rubin rows. ``usable(row)`` filters those ZTF picks to
    objects the planner can actually place tonight. Warm-ups are excluded here; they are staged
    separately, reserved.

    The ZTF floor is a hedge, not a value judgement: until the Rubin P(SN)
    classifiers are checked against spectra, a P(SN) of 0.65 from Rubin and
    0.37 from ZTF are not known to mean the same thing (Dec 13, 2026)."""
    import pandas as pd
    df = df[~df.apply(_is_warmup, axis=1)].sort_values("score_rate",
                                                        ascending=False)
    picked = df.head(top)
    if min_ztf <= 0:
        return picked, set()
    # The best min_ztf ZTF-only objects are staged P1 whether or not they made
    # the top on their own; those that did not replace the lowest Rubin rows.
    ztf = df[~df.apply(_is_rubin, axis=1)]
    if usable is not None:          # only ZTF objects the planner can place
        ztf = ztf[ztf.apply(usable, axis=1)]
    best_ztf = ztf.head(min_ztf)
    extra = best_ztf.drop(picked.index, errors="ignore")
    rubin_tail = list(picked[picked.apply(_is_rubin, axis=1)].index[::-1])
    picked = pd.concat([picked.drop(rubin_tail[:len(extra)]), extra])
    return picked.sort_values("score_rate", ascending=False), set(best_ztf.index)


# Phase classes for --phase-mix (days from peak on the observing night).
# Chris Stubbs and Akum, Dec 15: sample SNe Ia early, mid and late, not just
# the young ones the merit favours.
PHASE_CLASSES = (("early", 3.0), ("mid", 15.0), ("late", float("inf")))
P1_PER_CLASS = 2


def phase_class(dt: float):
    """'early' (up to +3 d), 'mid' (to +15 d), 'late' (after), or None."""
    if not (isinstance(dt, (int, float)) and math.isfinite(dt)):
        return None
    return next(name for name, top in PHASE_CLASSES if dt <= top)


def phase_balance(picked, df, n: int, dt_of, usable=None):
    """``picked`` (rows in rank order) with at least ``n`` rows of each phase
    class where ``df`` has them: the best-ranked missing rows of a short
    class come in, each replacing the lowest-ranked row of the class with the
    most rows. ``dt_of(row)`` is the phase on the night; ``usable(row)``
    filters newcomers to what the planner can place tonight."""
    import pandas as pd
    picked = picked.copy()
    for cls, _ in PHASE_CLASSES:
        have = picked[picked.apply(lambda r: phase_class(dt_of(r)) == cls,
                                   axis=1)]
        need = n - len(have)
        if need <= 0:
            continue
        pool = df.drop(picked.index, errors="ignore")
        pool = pool[pool.apply(lambda r: phase_class(dt_of(r)) == cls, axis=1)]
        if usable is not None and len(pool):
            pool = pool[pool.apply(usable, axis=1)]
        for idx, row in pool.head(need).iterrows():
            counts = picked.apply(lambda r: phase_class(dt_of(r)),
                                  axis=1).value_counts()
            donor = counts.idxmax()
            if counts[donor] <= n:
                break
            out = picked[picked.apply(lambda r: phase_class(dt_of(r)) == donor,
                                      axis=1)].index[-1]
            picked = pd.concat([picked.drop(out), df.loc[[idx]]])
    return picked.sort_values("score_rate", ascending=False)


def reachable(df, shift: float, config, snr_element: float,
              max_exposure: float, snr_faint: float = None,
              faint_mag: float = FAINT_MAG):
    """The rows of ``df`` (warm-ups included) that reach ``snr_element`` per
    resolution element within ``max_exposure`` minutes on the target night,
    at their magnitude faded by ``shift`` days. Chris, Dec 15: "We're not
    going to get much of use at 22.4 in 750 sec"; a target that cannot reach
    the S/N in the time we would give it is left out, not under-exposed."""
    def ok(r):
        peak, dt = r.get("peak_mag"), r.get("delta_t")
        if not (isinstance(peak, (int, float)) and math.isfinite(peak)):
            return False
        dt = float(dt) + shift if (isinstance(dt, (int, float))
                                   and math.isfinite(dt)) else float("nan")
        mag = fade(float(peak), dt, config)
        return (llamas_exposure_minutes(
            mag, snr_for(mag, snr_element, snr_faint, faint_mag))
            <= max_exposure)
    keep = df[df.apply(ok, axis=1)] if len(df) else df
    logger.info("S/N %g per resolution element%s within %g min: %d of %d "
                "candidates reachable", snr_element,
                (f" (S/N {snr_faint:g} at r >= {faint_mag:g})" if snr_faint
                 else ""), max_exposure, len(keep), len(df))
    return keep


def parse_frames(specs, config) -> dict:
    """{name: (n, t)} from 'NAME=NxT' strings, e.g. 'AT 2026akll=3x500'.
    The queue holds only a total for our targets and the planner splits it
    (config.split_visit), so n x t must split back into exactly n frames of
    t s, and t must be a frame time we have darks for."""
    import re
    darks = (30, 200, 500, 1200)    # run_sheet.FRAME_TIMES
    out = {}
    for spec in specs or []:
        name, _, frames = str(spec).rpartition("=")
        m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", frames)
        if not (name.strip() and m):
            raise ValueError(f"--frames wants NAME=NxT, got {spec!r}")
        n, t = int(m.group(1)), int(m.group(2))
        if t not in darks:
            raise ValueError(f"--frames {spec!r}: no darks at {t} s")
        got = config.split_visit(n * t)
        if tuple(got) != (n, t):
            raise ValueError(
                f"--frames {spec!r}: the planner splits {n * t / 60:g} min "
                f"as {got[0]} x {got[1]} s, so the queue cannot hold {n} x {t}")
        out[name.strip()] = (n, t)
    return out


def build_items(night_dir: str, target_date: str, top: int, config,
                min_ztf: int = 0, warmups: bool = True,
                exclude=(), max_warmups=DEFAULT_MAX_WARMUPS,
                phase_mix: int = 0, snr_element: float = None,
                max_exposure: float = None, snr_faint: float = None,
                faint_mag: float = FAINT_MAG, reserve_p1: bool = False,
                frames: dict = None) -> list:
    import pandas as pd
    df = pd.read_csv(os.path.join(night_dir, "candidates.csv"),
                     dtype={"diaObjectId": str, "object_id": str})
    df, dropped = drop_excluded(df, exclude)
    missing = {_name_key(n) for n in exclude if str(n).strip()} - dropped
    if dropped:
        logger.info("excluded %d vetted-out target(s): %s", len(dropped),
                    ", ".join(sorted(dropped)))
    if missing:
        logger.warning("--exclude names not in candidates.csv: %s",
                       ", ".join(sorted(missing)))
    run_night = os.path.basename(night_dir.rstrip("/")).replace("ut", "")
    run_d = _date(int(run_night[:4]), int(run_night[4:6]), int(run_night[6:8]))
    shift = (_date.fromisoformat(target_date) - run_d).days
    logger.info("fading %+d day(s) from the %s run to %s", shift,
                run_d.isoformat(), target_date)
    if snr_element and max_exposure:
        # which SNe make the list is decided at S/N snr_element for all: at
        # S/N 10, flat r 21-22 objects crowded out typed SNe (Dec 15 trial);
        # snr_faint only sets the exposure of the fainter ones picked
        df = reachable(df, shift, config, snr_element, max_exposure)

    # a ZTF floor pick must give the planner at least one slot (10-min
    # floor + setup) with 10 min of slack
    need = 10.0 + config.visit_overhead_minutes + 10.0
    picked, hedged = pick_rows(
        df, top, min_ztf,
        usable=lambda r: usable_minutes(r["ra"], r["dec"], target_date,
                                        config) >= need)
    def _dt_then(r):
        dt = r.get("delta_t")
        return (float(dt) + shift if isinstance(dt, (int, float))
                and math.isfinite(dt) else float("nan"))
    p1 = None
    if phase_mix > 0:
        df_sci = df[~df.apply(_is_warmup, axis=1)].sort_values(
            "score_rate", ascending=False)
        picked = phase_balance(
            picked, df_sci, phase_mix, _dt_then,
            usable=lambda r: usable_minutes(r["ra"], r["dec"], target_date,
                                            config) >= need)
        # P1: the best P1_PER_CLASS of each phase class, so the planner's
        # top tier samples early, mid and late
        p1, seen = set(), {}
        for idx, r in picked.iterrows():
            c = phase_class(_dt_then(r))
            if c and seen.get(c, 0) < P1_PER_CLASS:
                p1.add(idx)
                seen[c] = seen.get(c, 0) + 1
        logger.info("phase mix: %s", picked.apply(
            lambda r: phase_class(_dt_then(r)), axis=1).value_counts().to_dict())
    rows = [(r, "science", i) for i, (_, r) in enumerate(picked.iterrows())]
    if warmups:
        wu = pick_warmups(df, max_warmups, shift)
        rows = [(r, "warmup", -1) for _, r in wu.iterrows()] + rows
    items, skipped = [], 0
    for r, kind, i in rows:
        name = target_name(r)
        peak, dt = r.get("peak_mag"), r.get("delta_t")
        if not (isinstance(peak, (int, float)) and math.isfinite(peak)):
            skipped += 1
            continue
        dt_now = float(dt) if (isinstance(dt, (int, float))
                               and math.isfinite(dt)) else float("nan")
        dt_then = dt_now + shift if math.isfinite(dt_now) else float("nan")
        mag_now = fade(float(peak), dt_now, config)
        mag_then = fade(float(peak), dt_then, config)

        # Exposure from the LLAMAS S/N calculator the site's /v1/etc uses
        # (core.snr_etc: S/N 10 per 10-px bin, 10-min floor, 4-h cap), at the
        # magnitude FADED to the target night. Until 2026-12-13 this scaled
        # candidates.csv's exposure_minutes, which is the pipeline's LDSS3C
        # model (45 min at r = 20, x2.5/mag): on the Dec 15 dry run that asked
        # 16-80 min where the LLAMAS curve says the 10-min floor binds for
        # everything to r ~ 22.3, and the plan held 9 SNe instead of ~20.
        snr_t = snr_for(mag_then, snr_element, snr_faint, faint_mag)
        exp_then = llamas_exposure_minutes(mag_then, snr_t)
        note = (f"phase {dt_then:+.1f} d at {target_date}; "
                f"mag {mag_now:.2f}->{mag_then:.2f}; LLAMAS ETC "
                f"{exp_then:.0f} min"
                + (f" for S/N {snr_t:g} per resolution element"
                   if snr_t else "")
                if math.isfinite(dt_then) else "phase unknown")
        # frames set by hand (Dec 15: akll 3 x 500 s, 31 deg from the moon),
        # so the queue holds what the run sheet will show
        if str(name) in (frames or {}):
            n_set, t_set = frames[str(name)]
            exp_then = n_set * t_set / 60.0
            note += f"; {n_set} x {t_set} s set by hand"
        # A warm-up or a ZTF hedge holds a reserved slot at P1 (P0 is kept for
        # interrupts). Unreserved, the greedy pass let 3 of 4 ZTF floor picks
        # fall below the line (Dec 13): their late-RA windows were already
        # held by standards and P1 Rubin targets.
        reserved = False
        if kind == "warmup":
            # the "warm-up" prefix is what the site's planner bridge turns into
            # the warmup keyword (placed first, at the start of its window)
            priority, reserved = "P1", True
            note = "warm-up (bright TNS SN Ia); " + note
        elif r.name in hedged:
            priority, reserved = "P1", True
            note = "ZTF slot (hedge); " + note
        elif p1 is not None:
            priority = "P1" if r.name in p1 else "P2"
            # Akum, Dec 15: P1s before P2s. Unreserved, the greedy pass kept
            # P2s with short windows and left 3 of the 6 P1s as backups.
            reserved = reserve_p1 and priority == "P1"
            c = phase_class(dt_then)
            if c:
                note = f"{c} phase; " + note
        else:
            priority = "P1" if i < 6 else "P2"
        items.append({
            "name": str(name), "ra": float(r["ra"]), "dec": float(r["dec"]),
            "mag": round(float(mag_then), 2), "band": "r", "mag_kind": "point",
            "priority": priority, "reserved": reserved, "instrument": "LLAMAS",
            "exposure_minutes": round(exp_then, 1),
            "notes": note, "requested_by": STAGED_BY,
        })
    if skipped:
        logger.warning("%d candidate(s) had no peak_mag and were skipped", skipped)
    lost = set(frames or {}) - {it["name"] for it in items}
    if lost:
        logger.warning("frames set for %s, not staged", ", ".join(sorted(lost)))
    return items


def standard_items(names: str, bins: str, exposure_minutes: float) -> list:
    """The WDFS airmass-ladder legs, built as scripts/enqueue_standards.py
    builds them (reserved, P1, LLAMAS, Gaia G), tagged STAGED_BY so a later
    --replace can withdraw a ladder that is no longer wanted. A name may
    carry its own exposure in minutes, "WDFS0238-36:7" (Chris Stubbs's
    LLAMAS exposure times for the Boyd stars differ by star and moon)."""
    sys.path.insert(0, os.path.join(_REPO, "scripts"))
    from enqueue_standards import (build_pseudo_targets, load_standards,
                                   parse_bins, select_names)
    own = {}
    plain = []
    for raw in (names or "").split(","):
        name, _, minutes = raw.strip().partition(":")
        if not name:
            continue
        plain.append(name)
        if minutes.strip():
            own[name.upper()] = float(minutes)
    stds = [dict(s) for s in select_names(load_standards(WDFS_CATALOGUE),
                                          ",".join(plain))]
    for s in stds:
        if s["name"].upper() in own:
            s["exposure_minutes"] = own[s["name"].upper()]
    items = build_pseudo_targets(stds, parse_bins(bins),
                                 exposure_minutes=exposure_minutes)
    for it in items:
        it["requested_by"] = STAGED_BY
    return items


def extra_items(path: str) -> list:
    """Reserved calibration visits from a CSV: name, ra, dec (degrees or
    sexagesimal), mag, band, exposure_minutes, airmass_min, airmass_max,
    notes, and optionally priority (default P1) and reserved (default yes).
    For an extinction star visited several times: each visit is its own row
    with its own airmass band (the queue keeps one entry per position and
    band) and a "[UT hh:mm-hh:mm]" tag in its notes, which the planner
    keeps the visit inside. Named NAME@amLO-HI like the WDFS legs, so the
    site, the chart and the catalogue treat them as standards."""
    import csv
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    def _num(v):
        return float(v) if v not in (None, "") else None

    out = []
    with open(path) as f:
        for r in csv.DictReader(l for l in f if not l.lstrip().startswith("#")):
            ra, dec = r["ra"].strip(), r["dec"].strip()
            if ":" in ra:
                c = SkyCoord(ra, dec, unit=(u.hourangle, u.deg))
                ra_deg, dec_deg = c.ra.deg, c.dec.deg
            else:
                ra_deg, dec_deg = float(ra), float(dec)
            lo, hi = _num(r.get("airmass_min")), _num(r.get("airmass_max"))
            name = r["name"].strip()
            if lo is not None and hi is not None and "@am" not in name:
                name = f"{name}@am{lo:g}-{hi:g}"
            it = {"name": name, "ra": round(ra_deg, 7), "dec": round(dec_deg, 7),
                  "mag": _num(r.get("mag")), "band": (r.get("band") or "G").strip(),
                  "priority": (r.get("priority") or "P1").strip(),
                  "reserved": (r.get("reserved") or "yes").strip().lower()
                  not in ("no", "false", "0"),
                  "instrument": (r.get("instrument") or "LLAMAS").strip(),
                  "exposure_minutes": float(r["exposure_minutes"]),
                  "notes": (r.get("notes") or "").strip(),
                  "requested_by": STAGED_BY}
            if lo is not None:
                it["airmass_min"] = lo
            if hi is not None:
                it["airmass_max"] = hi
            out.append(it)
    return out


def _request(method: str, api: str, key: str, path: str, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        api.rstrip("/") + path, data=data,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"}, method=method)
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def post(api: str, key: str, path: str, body) -> list:
    return _request("POST", api, key, path, body)


def stale_targets(listed: list, keep_ids, instruments=("LLAMAS",)) -> list:
    """Targets from GET /v1/targets that --replace withdraws: queued, staged
    by this script, for an instrument this run stages, and not posted by this
    run. Withdrawn or observed targets, and anything added by hand, stay."""
    keep = set(keep_ids)
    return [t for t in listed
            if t.get("status") == "queued"
            and t.get("requested_by") == STAGED_BY
            and t.get("instrument") in instruments
            and t.get("id") not in keep]


def stage(api: str, key: str, items: list, std_items: list,
          replace: bool = False) -> dict:
    """POST the science and standard items; with ``replace``, then withdraw
    the stale targets (see stale_targets). Returns counts and the withdrawn
    names."""
    out = {"enqueued": 0, "standards": 0, "rejected": 0, "withdrawn": []}
    kept = []
    for label, batch in (("science", items), ("standards", std_items)):
        if not batch:
            continue
        res = post(api, key, "/v1/targets", batch)
        ok = [x for x in res if x.get("status") == "ok"]
        for x in res:
            if x.get("status") != "ok":
                logger.warning("rejected: %s", x.get("error"))
        out["enqueued" if label == "science" else "standards"] = len(ok)
        out["rejected"] += len(res) - len(ok)
        kept += [x["id"] for x in ok]
        logger.info("%s: %d/%d enqueued", label, len(ok), len(batch))
    if not replace:
        return out
    if out["rejected"]:
        logger.warning("--replace: nothing withdrawn, because %d item(s) were "
                       "rejected; fix them and run again", out["rejected"])
        return out
    listed = _request("GET", api, key, "/v1/targets")
    instruments = {it.get("instrument", "LLAMAS") for it in items + std_items}
    for t in stale_targets(listed, kept, tuple(instruments)):
        _request("DELETE", api, key, f"/v1/targets/{t['id']}")
        out["withdrawn"].append(t.get("name") or str(t["id"]))
    logger.info("--replace: withdrew %d target(s) no longer in the ranking%s",
                len(out["withdrawn"]),
                (": " + ", ".join(out["withdrawn"])) if out["withdrawn"] else "")
    others = [t for t in listed if t.get("status") == "queued"
              and t.get("requested_by") != STAGED_BY]
    if others:
        logger.info("--replace: left %d queued target(s) this script did not "
                    "stage: %s", len(others),
                    ", ".join(str(t.get("name") or t["id"]) for t in others))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--night-dir", required=True, help="nights/wide/utYYYYMMDD")
    ap.add_argument("--date", required=True, help="the tabletop night, YYYY-MM-DD")
    ap.add_argument("--api", required=True)
    ap.add_argument("--key", default=os.environ.get("MAGNETS_API_KEY"),
                    help="bearer key (default: $MAGNETS_API_KEY, which keeps it off the command line)")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--standards", default="",
                    help="comma-separated Boyd standards to ladder (optional)")
    ap.add_argument("--bins", default="1.0-1.2,1.5-1.74")
    ap.add_argument("--std-exposure-minutes", type=float, default=10.0)
    ap.add_argument("--phase-mix", type=int, default=0,
                    help="stage at least N SNe of each phase class (early "
                         "to +3 d, mid to +15 d, late after) and give P1 to "
                         "the best 2 of each (0: off)")
    ap.add_argument("--snr-element", type=float, default=None,
                    help="exposure to reach this S/N per spectral resolution "
                         "element (scaled to Chris's ETC); default: the old "
                         "typing target, S/N 10 per 10-pixel bin")
    ap.add_argument("--max-exposure", type=float, default=None,
                    help="with --snr-element: leave out SNe that need more "
                         "than this many minutes (dark sky)")
    ap.add_argument("--snr-faint", type=float, default=None,
                    help="with --snr-element: the S/N per resolution element "
                         "for SNe at or fainter than --faint-mag (Dec 15: 10)")
    ap.add_argument("--faint-mag", type=float, default=FAINT_MAG)
    ap.add_argument("--reserve-p1", action="store_true",
                    help="with --phase-mix: stage the P1 SNe reserved, so "
                         "they are placed before the greedy pass fills the "
                         "rest with P2s")
    ap.add_argument("--extra", default="",
                    help="CSV of extra reserved calibration visits (e.g. an "
                         "extinction star); see extra_items")
    ap.add_argument("--min-ztf", type=int, default=0,
                    help="reserve a slot for this many ZTF-only objects (a hedge)")
    ap.add_argument("--no-warmups", action="store_true",
                    help="leave out the warm-up rows of candidates.csv")
    ap.add_argument("--max-warmups", type=int, default=DEFAULT_MAX_WARMUPS,
                    help="stage at most this many warm-ups, nearest peak first "
                         f"(default {DEFAULT_MAX_WARMUPS})")
    ap.add_argument("--exclude", default="",
                    help="comma-separated names to leave out (vetted out by "
                         "eye); the next-ranked rows fill the --top count")
    ap.add_argument("--frames", action="append", default=[],
                    metavar="NAME=NxT",
                    help="stage one of ours as N frames of T s, e.g. "
                         "'AT 2026akll=3x500' (repeat for more); N x T must "
                         "be a split the planner makes (3 frames to 45 min)")
    ap.add_argument("--replace", action="store_true",
                    help="after staging, withdraw the targets an earlier run "
                         "of this script staged that this run did not (your "
                         "program's only; targets added by hand stay)")
    args = ap.parse_args(argv)
    if not args.key:
        ap.error("give --key or set MAGNETS_API_KEY")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from orchestrator.config import LLAMAS_CONFIG
    try:
        frames = parse_frames(args.frames, LLAMAS_CONFIG)
    except ValueError as exc:
        ap.error(str(exc))
    items = build_items(args.night_dir, args.date, args.top, LLAMAS_CONFIG,
                        min_ztf=args.min_ztf, warmups=not args.no_warmups,
                        exclude=[n for n in args.exclude.split(",") if n.strip()],
                        max_warmups=args.max_warmups,
                        phase_mix=args.phase_mix,
                        snr_element=args.snr_element,
                        max_exposure=args.max_exposure,
                        snr_faint=args.snr_faint, faint_mag=args.faint_mag,
                        reserve_p1=args.reserve_p1, frames=frames)
    # Built before anything is posted, so a bad standard name stops the run
    # with the queue untouched.
    std_items = (standard_items(args.standards, args.bins,
                                args.std_exposure_minutes)
                 if args.standards else [])
    if args.extra:
        std_items += extra_items(args.extra)
    out = stage(args.api, args.key, items, std_items, replace=args.replace)
    print(json.dumps({"enqueued": out["enqueued"],
                      "standards": out["standards"],
                      "withdrawn": len(out["withdrawn"]), "date": args.date}))
    return 0 if out["enqueued"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
