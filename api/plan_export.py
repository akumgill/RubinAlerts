"""Export an observing plan into the forms an observer actually uses.

Works on the dashboard dict (``plan`` + ``targets``) that the API already
produces, so no re-run of the scheduler is needed:

- ``catalog_text``   — the instrument catalog the telescope GUI ingests
                       (the deliverable that avoids fat-finger entry). LDSS3
                       and LLAMAS take slightly different "click" formats.
- ``observing_csv``  — a plain observing sheet (seq, UTC, coords, mag, exposure,
                       airmass, note); opens anywhere.
- ``observing_text`` — the LDSS-style timeline sheet for a printable page.

The web layer wires these to a download endpoint + an Export button; nothing
here imports FastAPI or the orchestrator.
"""
from __future__ import annotations

import csv
import io


# ---------------------------------------------------------------------------
# coordinate formatting (no astropy dependency)
# ---------------------------------------------------------------------------
def _ra_hms(deg: float) -> str:
    # decompose from rounded total seconds so ss can never format as 60
    ts = round((deg % 360.0) / 15.0 * 3600.0, 2)
    if ts >= 86400.0:
        ts -= 86400.0
    hh = int(ts // 3600); ts -= hh * 3600
    mm = int(ts // 60); ss = ts - mm * 60
    return f"{hh:02d}:{mm:02d}:{ss:05.2f}"


def _dec_dms(deg: float) -> str:
    sign = "-" if deg < 0 else "+"
    ts = round(abs(deg) * 3600.0, 1)   # arcsec, decompose to avoid ss==60
    dd = int(ts // 3600); ts -= dd * 3600
    mm = int(ts // 60); ss = ts - mm * 60
    return f"{sign}{dd:02d}:{mm:02d}:{ss:04.1f}"


def _notes_by_name(dash: dict) -> dict:
    return {t["name"]: (t.get("notes") or "") for t in dash.get("targets", [])}


def _windows_by_name(dash: dict) -> dict:
    """name -> observability-window fields (obs_start/end/best, min_airmass,
    window_note) so exports can show when a target is up, not just a slot."""
    return {t["name"]: t for t in dash.get("targets", [])}


def _shorten_text(v) -> str:
    """The run sheet's "Shorten to" ("1 x 200 s") as '1x200s'; "no" stays;
    empty for standards and plans without the field."""
    if not v or v == "--":
        return ""
    return "no" if v == "no" else str(v).replace(" x ", "x").replace(" s", "s")


def _exp_spec(t: dict, total_min) -> str:
    """Sub-exposure breakdown 'N×Ys'. Uses the submitter's spec (n_exposures ×
    exposure_seconds) when given — so a group's requested cadence isn't lost —
    else a cosmic-ray split derived from the total exposure."""
    n, sec = t.get("n_exposures"), t.get("exposure_seconds")
    if n and sec:
        return f"{int(n)}x{int(sec)}s"
    try:
        if total_min:
            # the same split the scheduler charges for (CR triplet, 900 s cap)
            from orchestrator.config import LLAMAS_CONFIG
            ns, ss = LLAMAS_CONFIG.split_visit(float(total_min) * 60.0)
            if ns:
                return f"{ns}x{ss}s"
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------------------
# 1. instrument catalog — what the observing GUI loads
# ---------------------------------------------------------------------------
def catalog_text(dash: dict) -> str:
    """Magellan-style catalog for the scheduled science targets.

    Format per line: ``idx name  RA(hms)  Dec(dms)  2000.0 pmRA pmDec rot``.
    LDSS3 (slit) and LLAMAS (IFU) differ only in the rotator/PA convention;
    both observing GUIs accept this columnar 'click' catalog. Confirm the exact
    rotator field with the instrument scientist before a real night.
    """
    plan = dash.get("plan", {})
    inst = plan.get("instrument", "LLAMAS")
    if str(inst).upper() == "LLAMAS":
        return llamas_catalog_csv(dash)
    rot = "HRZ"  # horizon rotator; LDSS3 slit PA is set per-target at the console
    lines = [
        f"# MAGNETS {inst} catalog — {plan.get('date','')}  moon={plan.get('moon','')}",
        f"# {plan.get('n_scheduled',0)} science targets; standards inserted by the "
        f"orchestrator's full plan. Load into the {inst} observing GUI.",
        "# idx  name           RA(2000)      Dec(2000)     epoch pmRA pmDec rot",
    ]
    for i, e in enumerate(plan.get("timeline", []), 1):
        if e.get("ra") is None or e.get("dec") is None:
            continue
        name = str(e["target"]).replace(" ", "_")
        lines.append(
            f"{i:<4} {name:<16} {_ra_hms(e['ra'])}  {_dec_dms(e['dec'])}  "
            f"2000.0 0.0 0.0 {rot}"
        )
    return "\n".join(lines) + "\n"


def llamas_catalog_csv(dash: dict) -> str:
    """The LLAMAS GUI's own catalogue ("Operating LLAMAS" v1.1.0): scheduled
    targets plus the planner's bright standards, rotator EQU, Gaia proper
    motions for the standards. Copy it to /home/llamas-admin/images/catalogs
    on llamas1 and load it in the Catalog tab."""
    from orchestrator.obsfiles import llamas_gui_catalog
    plan = dash.get("plan", {})
    # observing order (plan_rows), so the GUI's Catalog tab opens in the run
    # sheet's order: start standard first, a mid-night one at its UT, end last
    rows = [{"name": r[-1].get("name") if r[0] == "std" else r[-1]["target"],
             "ra": r[-1].get("ra"), "dec": r[-1].get("dec")}
            for r in plan_rows(plan)]
    return llamas_gui_catalog([r for r in rows if r["name"]
                               and r["ra"] is not None and r["dec"] is not None])


# ---------------------------------------------------------------------------
# the planner's bright standards, in time order with the visits
# ---------------------------------------------------------------------------
STD_SPEC = "1x60s"   # as orchestrator/output.py writes them into the catalogues


def _night_min(hhmm) -> int:
    """Minutes after 12:00 UT, so a night's times sort in order across 00 UT."""
    try:
        h, m = (int(x) for x in str(hhmm).split(":")[:2])
    except (TypeError, ValueError):
        return 0
    return (h * 60 + m + 720) % 1440


def _std_when(s: dict) -> str:
    if s.get("role") == "start":
        return "evening twilight"
    if s.get("role") == "end":
        return "morning twilight"
    return s.get("utc") or "mid-night"


def plan_rows(plan: dict) -> list:
    """The night in order: ("std", standard) and ("visit", seq, timeline entry).

    The planner's bright flux standards hold telescope time but are not
    timeline rows: the start one goes first, a mid-night one before the first
    visit that starts after it, the end one last. With nothing scheduled the
    standards are left out too."""
    tl = plan.get("timeline", []) or []
    stds = (plan.get("standards", []) or []) if tl else []
    mids = sorted((s for s in stds if s.get("role") == "mid"),
                  key=lambda s: _night_min(s.get("utc")) if s.get("utc") else 1440)
    rows = [("std", s) for s in stds if s.get("role") == "start"]
    k = 0
    for i, e in enumerate(tl, 1):
        start = str(e.get("utc") or "").split("-")[0]
        while (start and k < len(mids) and mids[k].get("utc")
               and _night_min(mids[k]["utc"]) < _night_min(start)):
            rows.append(("std", mids[k]))
            k += 1
        rows.append(("visit", i, e))
    rows += [("std", s) for s in mids[k:]]
    rows += [("std", s) for s in stds if s.get("role") == "end"]
    return rows


# ---------------------------------------------------------------------------
# 2. observing sheet — CSV for the human
# ---------------------------------------------------------------------------
def observing_csv(dash: dict) -> str:
    plan = dash.get("plan", {})
    notes = _notes_by_name(dash)
    win = _windows_by_name(dash)
    buf = io.StringIO()
    w = csv.writer(buf)
    # nominal_utc is a suggested pace only; observable_start/end + best are the
    # real freedom the observer works within (reorder as conditions dictate).
    w.writerow(["seq", "nominal_utc", "target", "program", "tier",
                "observable_start", "observable_end", "best_utc", "min_airmass",
                "when", "ra_deg", "dec_deg", "mag", "exp_min", "exp_spec",
                "shorten_to", "note"])
    for row in plan_rows(plan):
        if row[0] == "std":
            s = row[1]
            w.writerow(["", _std_when(s), s.get("name", ""), "", "STD",
                        "", "", s.get("utc") or "", s.get("airmass") or "",
                        "bright flux standard (planner)", s.get("ra", ""),
                        s.get("dec", ""), s.get("vmag", ""), 1, STD_SPEC, "",
                        "V magnitude; calibration, not a queue target"])
            continue
        _, i, e = row
        t = win.get(e.get("target", ""), {})
        w.writerow([i, e.get("utc", ""), e.get("target", ""), e.get("program", ""),
                    e.get("tier", ""), t.get("obs_start", ""), t.get("obs_end", ""),
                    t.get("obs_best", ""), t.get("min_airmass", ""),
                    t.get("window_note", ""), e.get("ra", ""), e.get("dec", ""),
                    e.get("mag", ""), e.get("exp_min", ""),
                    _exp_spec(t, e.get("exp_min")),
                    _shorten_text(e.get("shorten_to")),
                    notes.get(e.get("target", ""), "")])
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 3. observing sheet — printable text (LDSS timeline style)
# ---------------------------------------------------------------------------
def observing_text(dash: dict) -> str:
    plan = dash.get("plan", {})
    notes = _notes_by_name(dash)
    win = _windows_by_name(dash)
    out = [
        f"MAGNETS observing plan — {plan.get('date','')}  "
        f"{plan.get('instrument','')}  moon={plan.get('moon','')}  "
        f"dark {plan.get('twilight_start','')}-{plan.get('twilight_end','')} UT"
        + (f" ({plan['twilight_start_local']}-{plan['twilight_end_local']} "
           f"Chile {plan.get('tz_offset','')})"
           if plan.get('twilight_start_local') else ""),
        f"{plan.get('n_scheduled',0)} targets"
        + (f" + {len(plan.get('standards') or [])} bright standards"
           if plan.get("timeline") and plan.get("standards") else "")
        + ", "
        f"{plan.get('scheduled_science_hours','?')} h science.  "
        "Priority order + observable window — reorder freely; do the 'sets' "
        "targets first. 'Nominal' UTC is a suggested pace only.",
        "",
        f"{'#':<3} {'Target':<14} {'Tier':<4} {'Observable(UT)':<15} {'Best(UT airm)':<15} "
        f"{'r':>5} {'Exp':>6}  When / note",
        "-" * 100,
    ]
    for row in plan_rows(plan):
        if row[0] == "std":
            s = row[1]
            best = (f"{s['utc']} airmass {s['airmass']}" if s.get("utc")
                    else (f"airmass {s['airmass']}" if s.get("airmass") else "—"))
            vmag = "" if s.get("vmag") is None else f"V{float(s['vmag']):.1f}"
            out.append(
                f"{'-':<3} {str(s.get('name','')):<14} {'STD':<4} {'—':<15} "
                f"{best:<14} {vmag:>5} {'1m':>6}  "
                f"{'nominal ~' if s.get('role') == 'mid' and s.get('utc') else ''}"
                f"{_std_when(s)}  "
                f"{STD_SPEC} · bright flux standard (planner)")
            continue
        _, i, e = row
        t = win.get(e.get("target", ""), {})
        obs = (f"{t.get('obs_start')}-{t.get('obs_end')}"
               if t.get("obs_start") and t.get("obs_end") else "—")
        best = (f"{t.get('obs_best')} airmass {t.get('min_airmass')}"
                if t.get("obs_best") else "—")
        exp = "" if e.get("exp_min") is None else f"{int(e['exp_min'])}m"
        note = t.get("window_note", "")
        spec = _exp_spec(t, e.get("exp_min"))     # N×Ys sub-exposure breakdown
        short = _shorten_text(e.get("shorten_to"))
        if short and short != "no":
            spec = f"{spec} (late: {short})" if spec else f"late: {short}"
        if spec:
            note = f"{spec} · {note}" if note else spec
        extra = notes.get(e.get("target", ""), "")
        if extra:
            note = f"{note} · {extra}" if note else extra
        out.append(
            f"{i:<3} {str(e.get('target','')):<14} {e.get('tier',''):<4} "
            f"{obs:<15} {best:<14} "
            f"{('' if e.get('mag') is None else e['mag']):>5} {exp:>6}  "
            f"nominal ~{e.get('utc','')}  {note}"
        )
    return "\n".join(out) + "\n"
