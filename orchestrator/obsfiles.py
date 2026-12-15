"""Observing-file serializers for operator batches (item G).

Three output layers for a 4-6 target batch ("go make me a file that does
that plan" — Chris). Two have REAL in-repo reference formats and are matched
column-for-column; the third is provisional:

  tcs_catalog   — Magellan TCS catalog, modeled on ref/march_obs_run/
                  catalog.cat (a genuine catalog from a real run):
                  TAB-separated, 16 fields: index, name, RA HH:MM:SS.SS,
                  Dec ±DD:MM:SS.SS, equinox 2000.0, proper motion (RA in s
                  of time/yr, Dec in "/yr), rotator offset and mode, then two
                  empty guide-star slots (00:00:00.0 +00:00:00 2000.0), and
                  the epoch LCO's format page adds as field 16. Rotator:
                  -62.5 HRZ for LDSS3 (that real file), 0.0 EQU for LLAMAS
                  ("Operating LLAMAS" v1.1.0). Standards carry Gaia proper
                  motions (ref/standard_proper_motions.csv).
  llamas_gui_catalog — the LLAMAS GUI's own catalogue CSV (manual v1.1.0),
                  the file the observer actually loads on llamas1.
  plan_sheet    — the observer plan-sheet convention of
                  ref/LDSS_ObsPlan_Generator/example_targets.txt:
                  TAB-separated: name, RA hms, Dec dms, ra deg, dec deg,
                  priority, date, instrument (the example's unused 'N/A'
                  column, repurposed as agreed), mag, '3x900s' exposure
                  triplet, note, link.
  llamas_macro  — a readable per-target block (pointing + exposure
                  sequence). LLAMAS has no macro language: the manual's
                  interface is the Catalog tab (llamas_gui_catalog) plus the
                  Observe tab, so this stays a human summary.

All serializers take plain row dicts:
  {name, ra, dec (deg), mag, priority ('P1'.. or int), n_exp, exp_sec,
   notes, instrument, link?}
Exposures are ALWAYS triplet-shaped upstream (3 x N s cosmic-ray median
protocol) but any (n_exp, exp_sec) is rendered faithfully.
"""
from __future__ import annotations

import logging
import math

logger = logging.getLogger(__name__)

TCS_ROTATOR_OFFSET = "-62.5"   # LDSS3, from ref/march_obs_run/catalog.cat
TCS_ROTATOR_MODE = "HRZ"
# LLAMAS: "Make sure rotator mode is EQU (preferred for LLAMAS)", angle 0
# ("Operating LLAMAS" v1.1.0, Catalogs). EQU keeps north fixed on the IFU
# and flips 180 deg as needed to stay inside the rotator limits.
TCS_ROTATOR = {"LLAMAS": ("0.0", "EQU")}
STANDARD_PM_PATH = __import__("os").path.join(
    __import__("os").path.dirname(__file__), "..", "ref",
    "standard_proper_motions.csv")
_TCS_GUIDE_SLOT = ("00:00:00.0", "+00:00:00", "2000.0")
TCS_EPOCH = "2000.0"   # 16th field, LCO catalogue format


def ra_hms(ra_deg: float) -> str:
    """RA degrees -> HH:MM:SS.SS (catalog.cat convention, 2dp seconds)."""
    h = (ra_deg % 360.0) / 15.0
    hh = int(h)
    m = (h - hh) * 60.0
    mm = int(m)
    ss = (m - mm) * 60.0
    if ss >= 59.995:                      # carry, avoid '60.00'
        ss = 0.0
        mm += 1
        if mm == 60:
            mm = 0
            hh = (hh + 1) % 24
    return f"{hh:02d}:{mm:02d}:{ss:05.2f}"


def dec_dms(dec_deg: float, places: int = 2) -> str:
    """Dec degrees -> ±DD:MM:SS.SS (catalog.cat convention, 2dp seconds).

    ``places`` sets the decimals on the seconds. The LLAMAS GUI catalogue
    uses 1: its parser took only SS.S for Dec (LLAMAS training recording),
    and LLAMAS's own headers write Dec as DD:MM:SS.S. 0.05" at most."""
    sign = "-" if dec_deg < 0 else "+"
    d = abs(dec_deg)
    dd = int(d)
    m = (d - dd) * 60.0
    mm = int(m)
    ss = (m - mm) * 60.0
    if ss >= 60.0 - 0.5 * 10.0 ** -places:   # carry, avoid '60.00'
        ss = 0.0
        mm += 1
        if mm == 60:
            mm = 0
            dd += 1
    width = 3 + places if places > 0 else 2
    return f"{sign}{dd:02d}:{mm:02d}:{ss:0{width}.{places}f}"


def exp_str(row: dict) -> str:
    """'3x600s' from (n_exp, exp_sec)."""
    return f"{int(row.get('n_exp') or 1)}x{int(round(row.get('exp_sec') or 0))}s"


def _pri_num(priority) -> str:
    """'P2' -> '2'; ints pass through (the plan sheet uses bare numbers)."""
    s = str(priority or "3")
    return s[1:] if s.upper().startswith("P") and s[1:].isdigit() else s


def catalog_name(name: str) -> str:
    """The name a target carries in the TCS catalogue.

    LCO's catalogue format forbids whitespace in object names, and TNS names
    arrive as "AT 2026akwg"; the space is dropped ("AT2026akwg" is also how
    TNS writes them in URLs). A standard's airmass-bin pseudo-target
    ("WDFS0238-36@am1.0-1.2") is the same star at every leg, so the
    catalogue carries the star's own name: that is what the observer finds in
    the GUI, and the leg lives in the timeline, not the pointing list.
    """
    n = str(name).split("@am")[0]
    return "".join(n.split())


def tcs_catalog(rows: list[dict], instrument: str | None = None,
                proper_motions: dict | None = None) -> str:
    """Magellan TCS catalogue: LCO's 16-field format.

    Fields 1-15 match ref/march_obs_run/catalog.cat (a catalogue from a real
    run) column for column. LCO's current format page lists a 16th, the epoch
    ("yyyy.y, or 0 if proper motion is zero"), which that older file omits;
    we write 2000.0, valid whatever the proper motion. Names go through
    catalog_name(), and a star that appears several times (one standard,
    several airmass legs) is listed once.

    ``instrument`` picks the rotator (LLAMAS: 0.0 EQU; anything else keeps
    the LDSS3 file's -62.5 HRZ). A name found in ``proper_motions`` (default:
    ref/standard_proper_motions.csv; pass {} for none) gets its Gaia
    position carried to 2000.0 and its proper motion, in the format page's
    units: RA in seconds of time per year, Dec in arcsec per year.
    """
    pms = default_proper_motions() if proper_motions is None else proper_motions
    rot = TCS_ROTATOR.get(str(instrument or "").upper(),
                          (TCS_ROTATOR_OFFSET, TCS_ROTATOR_MODE))
    lines, seen = [], set()
    for r in rows:
        name = catalog_name(r["name"])
        if name in seen:
            continue
        seen.add(name)
        ra, dec, pm_ra, pm_dec = _pm_position(name, r["ra"], r["dec"], pms)
        fields = (str(len(seen)), name, ra_hms(ra), dec_dms(dec),
                  "2000.0", _pm_str(pm_ra), _pm_str(pm_dec), *rot,
                  *_TCS_GUIDE_SLOT, *_TCS_GUIDE_SLOT, TCS_EPOCH)
        lines.append("\t".join(fields))
    return "\n".join(lines) + "\n"


def _pm_str(v: float) -> str:
    return "0.0" if v == 0 else f"{v:.6f}"


def _pm_position(name: str, ra: float, dec: float, pms: dict) -> tuple:
    """(ra, dec at 2000.0, PM RA in s of time/yr, PM Dec in "/yr) for a
    catalogue line: the Gaia values when ``name`` has them, else the row's
    own position with zero proper motion."""
    pm = pms.get(name)
    if pm:
        return _gui_pm_fields(*pm)
    return float(ra), float(dec), 0.0, 0.0


LLAMAS_GUI_HEADER = ('Object,RA,Dec,Epoch,PM RA ("/yr),PM Dec ("/yr),'
                     'Rot. angle,Rot. mode')
LLAMAS_GUI_ROTATOR_MODE = "EQU"   # the manual's preferred mode (EQU or OFF)


_PM_CACHE: dict = {}


def default_proper_motions() -> dict:
    """ref/standard_proper_motions.csv, loaded once ({} if missing)."""
    import os
    if "default" not in _PM_CACHE:
        path = os.path.normpath(STANDARD_PM_PATH)
        _PM_CACHE["default"] = (load_proper_motions(path)
                                if os.path.exists(path) else {})
    return _PM_CACHE["default"]


def load_proper_motions(path: str) -> dict:
    """{name: (ra_deg, dec_deg, epoch, pmra*_arcsec_yr, pmdec_arcsec_yr)}
    from ref/standard_proper_motions.csv (Gaia DR3; pmra includes cos dec)."""
    import csv
    out = {}
    with open(path) as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            out[r["name"]] = (float(r["ra_deg"]), float(r["dec_deg"]),
                              float(r["epoch"]), float(r["pmra_arcsec_yr"]),
                              float(r["pmdec_arcsec_yr"]))
    return out


def standard_position_at(name: str, year: float, pms: dict = None):
    """(ra_deg, dec_deg) of a standard on the night, from its Gaia position
    and proper motion; None if it is not in the proper-motion file. For the
    human-readable tables: the catalogues carry epoch 2000 plus the motion
    and let the TCS do this, but a person reading a table types what it
    says, and some list positions are 20" stale (LTT1020)."""
    import math
    pm = (default_proper_motions() if pms is None else pms).get(name)
    if pm is None:
        return None
    ra, dec, epoch, pmra, pmdec = pm
    dt = float(year) - epoch
    d = dec + pmdec * dt / 3600.0
    r = ra + pmra * dt / 3600.0 / math.cos(math.radians(dec))
    return r % 360.0, d


def _gui_pm_fields(ra, dec, epoch, pmra, pmdec, to_epoch=2000.0):
    """Position at ``to_epoch`` plus the GUI's proper-motion fields.

    The GUI's "PM RA" column is seconds of TIME per year with no cos(dec)
    factor, whatever its header says: the manual's example line for EG 21
    (0.007248) equals Gaia's pmra* = 39.7 mas/yr / cos(-68.6) / 15 exactly.
    "PM Dec" is arcsec/yr. Positions are carried back to 2000.0 so the
    Epoch column means the same thing whether the GUI reads it as the
    coordinate epoch or the equinox."""
    cosd = math.cos(math.radians(dec))
    dt = to_epoch - epoch
    ra0 = ra + pmra * dt / 3600.0 / cosd
    dec0 = dec + pmdec * dt / 3600.0
    return ra0, dec0, pmra / cosd / 15.0, pmdec


def llamas_gui_catalog(rows: list[dict],
                       proper_motions: dict | None = None,
                       backups: list[dict] = ()) -> str:
    """Catalogue for the LLAMAS GUI's Catalog tab ("Operating LLAMAS" v1.1.0):
    CSV ``Object,RA,Dec,Epoch,PM RA ("/yr),PM Dec ("/yr),Rot. angle,Rot. mode``,
    copied to /home/llamas-admin/images/catalogs on llamas1 (not uploaded to
    LCO). Rotator mode EQU, angle 0. Names as in the TCS catalogue; one line
    per star. A name found in ``proper_motions`` (default:
    ref/standard_proper_motions.csv; pass {} for none) gets its Gaia
    position (carried to 2000.0) and proper motion; everything else PM 0.
    Pass the planner's bright standards in ``rows`` too (the site plan's
    ``standards``): they hold time in the plan but are not timeline rows.

    ``backups`` (rows with name/ra/dec) go after the night's pointings, so a
    backup can be sent to the telescope without typing coordinates in the
    middle of the night. The file stays in observing order with the backups
    last: the old GUI sent the wrong target after a column sort, so the
    order in the file is the order to use. RA keeps 2 decimals on the
    seconds (0.01 s = 0.15"); Dec gets 1 (see dec_dms)."""
    pms = default_proper_motions() if proper_motions is None else proper_motions
    lines, seen = [LLAMAS_GUI_HEADER], set()
    for r in list(rows) + list(backups):
        name = catalog_name(r["name"])
        if name in seen:
            continue
        seen.add(name)
        ra, dec, pm_ra, pm_dec = _pm_position(name, r["ra"], r["dec"], pms)
        lines.append(",".join((name, ra_hms(ra), dec_dms(dec, places=1),
                               "2000", f"{pm_ra:.6f}", f"{pm_dec:.6f}", "0.0",
                               LLAMAS_GUI_ROTATOR_MODE)))
    return "\n".join(lines) + "\n"


def plan_sheet(rows: list[dict], date: str, instrument: str = "LLAMAS") -> str:
    """Observer plan sheet — the LDSS_ObsPlan_Generator column convention."""
    lines = []
    for r in rows:
        mag = r.get("mag")
        lines.append("\t".join((
            str(r["name"]),
            ra_hms(r["ra"]), dec_dms(r["dec"]),
            f"{r['ra']:.6f}", f"{r['dec']:.6f}",
            _pri_num(r.get("priority")),
            str(date),
            str(r.get("instrument") or instrument),
            "N/A" if mag is None else f"{mag:.1f}",
            exp_str(r),
            str(r.get("notes") or "").replace("\t", " ") or "—",
            str(r.get("link") or "N/A"),
        )))
    return "\n".join(lines) + "\n"


def llamas_macro(rows: list[dict]) -> str:
    """Readable per-target block: pointing and exposure sequence.

    LLAMAS has no macro language ("Operating LLAMAS" v1.1.0): targets go in
    through the GUI's Catalog tab (llamas_gui_catalog) and are exposed from
    the Observe tab. This is the human summary of the same sequence.
    """
    lines = ["# LLAMAS per-target summary. LLAMAS has no macro language: load",
             "# the catalogue CSV in the Catalog tab, Send to TCS, then Observe",
             "# (Single, SLOW readout) with the sequence below.",
             ""]
    for i, r in enumerate(rows, 1):
        n = int(r.get("n_exp") or 1)
        sec = int(round(r.get("exp_sec") or 0))
        lines += [
            f"# --- target {i}: {r['name']} ---",
            f"# pointing: {ra_hms(r['ra'])} {dec_dms(r['dec'])} (J2000)",
            f"# LLAMAS: Single, SLOW, {n} x {sec}s",
            "",
        ]
    return "\n".join(lines)


def night_plan(rows: list[dict]) -> str:
    """Observer night plan in the collaboration's own convention.

    Matches the table Yize Dong circulates for LLAMAS nights (2026-09-06/07):

        |    name |          ra |          dec |  mag | exposure | nexp | exptime |                   start |

    Deliberately NOT the ``plan_sheet`` format. That one follows the 12-column
    LDSS_ObsPlan_Generator convention and feeds a tool; this one is what a human
    observer reads at the telescope, so it carries an ABSOLUTE start time and
    drops everything they do not act on (decimal coords, priority, links).

    Each row needs name/ra/dec/mag/n_exp/exp_sec plus ``start`` — a UTC
    ``datetime`` (or an ISO string). Rows with no start sort last and show '—'.
    """
    hdr = ("name", "ra", "dec", "mag", "exposure", "nexp", "exptime", "start")
    body = []
    for r in rows:
        start = r.get("start")
        if hasattr(start, "strftime"):
            start = start.strftime("%Y-%m-%d %H:%M:%S")
        mag = r.get("mag")
        n_exp = int(r.get("n_exp") or 1)
        exp_sec = float(r.get("exp_sec") or 0)
        body.append((
            str(r.get("name") or ""),
            ra_hms(r["ra"]), dec_dms(r["dec"]),
            "—" if mag is None else f"{float(mag):g}",
            f"{n_exp}x{int(round(exp_sec))}",
            f"{n_exp}.0", f"{exp_sec:.1f}",
            str(start) if start else "—",
        ))
    w = [max(len(hdr[i]), *(len(b[i]) for b in body)) if body else len(hdr[i])
         for i in range(len(hdr))]
    line = lambda cells: "| " + " | ".join(
        c.rjust(w[i]) for i, c in enumerate(cells)) + " |"
    return "\n".join([line(hdr)] + [line(b) for b in body]) + "\n"


# --- Magellan CfA observing request package (LaTeX) -------------------------
# The observer (Yuri Beletsky) asks for the plan as the CfA LaTeX template,
# compiled to PDF. The package is a FOLDER, not a single file — the reference
# Yize circulated for 2026-10-03 is:
#
#     Dong_Magellan_1003_2026/
#         LDSS_20261003_Dong.pdf          <- the compiled template
#         ObsPlan/Dong_Magellan_1003_catalog
#         ObsPlan/Dong_Magellan_1003_timeline
#         Finders/                        <- one finder chart per target
#
# so the PDF's "Observing Catalog" and "Finder Charts" sections are POINTERS to
# sibling files rather than embedded content. We already generate the catalog
# (tcs_catalog) and the timeline (night_plan); this renders the document that
# wraps them.

# Longest acceptable single sub-exposure. The collaboration's own plans use
# 900 s and 1200 s and vary the COUNT, never the length: Yize's Sep 6/7 and
# Oct 3 packages run 2x900, 3x900, 3x1200, 4x1200, 5x1200. A 2140 s sub-
# exposure (which naive total/3 produces for a mag-22 target) would be
# unusable for cosmic rays and tracking.
MAX_SUB_EXPOSURE_SEC = 1200
MIN_SUB_EXPOSURES = 3          # the CR-rejection triplet is the floor


def split_subexposures(total_minutes, max_sub_sec: int = MAX_SUB_EXPOSURE_SEC,
                       min_n: int = None) -> tuple:
    """Total integration -> (n_exposures, seconds each), rounded to 10 s.

    Splits by COUNT, keeping each sub-exposure at or under ``max_sub_sec``,
    with at least ``min_n`` so cosmic rays can always be median-filtered.
    ``min_n`` defaults to LLAMASConfig.sub_exposures (the triplet), so the
    package, the site and the scheduler split a visit the same way.
    """
    if min_n is None:
        from orchestrator.config import LLAMAS_CONFIG
        min_n = int(LLAMAS_CONFIG.sub_exposures)
    try:
        total_sec = float(total_minutes) * 60.0
    except (TypeError, ValueError):
        return min_n, 0.0
    if not (total_sec > 0):
        return min_n, 0.0
    n = max(min_n, math.ceil(total_sec / float(max_sub_sec)))
    return n, max(10.0, round(total_sec / n / 10.0) * 10.0)


_ORDINALS = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th"}


def _tex_escape(s) -> str:
    """Escape the characters that bite in target names and notes.

    Underscores are the live hazard: the collaboration writes photometry
    entries as ``2026adpo_image``, which is a subscript in LaTeX and a compile
    error outside maths mode.
    """
    out = []
    for ch in str(s):
        if ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append("\\textasciitilde{}")
        elif ch == "^":
            out.append("\\textasciicircum{}")
        elif ch == "\\":
            out.append("\\textbackslash{}")
        else:
            out.append(ch)
    return "".join(out)


def _priority_phrase(priority) -> str:
    """'P2' / 2 -> '(2nd Priority)'; blank for an unknown or empty tier (a
    warm-up is passed with none)."""
    if priority is None or str(priority).strip() == "":
        return ""
    n = _pri_num(priority)
    try:
        return f"({_ORDINALS[int(n)]} Priority)"
    except (ValueError, KeyError):
        return ""


def _target_block(r: dict) -> list:
    """One target as the reference package writes it: a bullet carrying name,
    priority and anticipated magnitude, then the numbered observation(s)."""
    mag = r.get("mag")
    mag_s = "" if mag is None else f" mag $\\sim$ {float(mag):g}"
    if r.get("is_standard"):
        # Print the band the magnitude is actually in. The classic flux
        # standards are quoted in V, but the Boyd HST white dwarfs are Gaia
        # DR3 G, and labelling one as the other is a false statement in a
        # document the observer acts on.
        band = str(r.get("band") or "V")
        label = "Gaia G" if band == "G" else f"{band} mag"
        # Tonight's roles (Chris Stubbs, 2026-12-15): a Boyd HST white
        # dwarf (WDFS...) is the flux standard; any other airmass-binned star
        # is the extinction star; the rest are the classic bright standards.
        nm = str(r['name'])
        role = ("Flux Standard" if nm.upper().startswith("WDFS")
                else "Extinction Star" if "@am" in nm
                else "Spectroscopic Standard Star")
        head = (f"{role} {_tex_escape(nm)}"
                + (f" ({label} = {float(mag):g})" if mag is not None else ""))
    else:
        head = f"{_tex_escape(r['name'])} {_priority_phrase(r.get('priority'))}{mag_s}"
    lines = [f"\\item {head}", "\\begin{enumerate}"]
    for obs in (r.get("observations") or [f"Spectrum: {exp_str(r)}"]):
        lines.append(f"\\item {_tex_escape(obs)}")
    lines += ["\\end{enumerate}", ""]
    return lines


def request_package(nights: list, meta: dict) -> str:
    """Render the Magellan CfA observing request package as LaTeX.

    ``nights`` is one entry per observing night::

        {"date": "2026-11-02",            # ISO; shown as "November 02, 2026"
         "label": "...",                  # optional subsection heading override
         "airmass_chart": "Airmass_20261102.png",   # optional; next to the .tex
         "targets": [ {name, priority, mag, n_exp, exp_sec,
                       is_standard?, observations?: ["Spectrum: 3x900s", ...]} ]}

    A night with an ``airmass_chart`` gets the chart under its timeline
    (scripts/airmass_chart.py, the same file as the run sheet's last page).

    Content from ``meta`` is treated as AUTHORED LaTeX and passed through
    verbatim: it is prose the PI wrote, and it legitimately contains maths like
    ``$\\sim 20{,}000$``. Only GENERATED content — target names out of the
    queue, filenames, observation strings — is escaped, because that is where a
    stray underscore (``2026adpo_image``) comes from.

    ``meta`` carries the standing content the template asks for — see
    ``ref/request_package_stubbs.yaml`` for our program's copy. Everything in
    it is prose the PI owns, deliberately NOT generated: an observing request
    is a document a person signs their name to.

    Required meta keys: pi, instrument, contact_name, contact_email,
    contact_phone, science_program, catalog_file. Optional: instruments_text,
    strategy, strategy_subsections ({title: body}), finders_dir, backup_intro,
    backup (same target shape as a night), calibrations_day, calibrations_night,
    timeline_intro, data_transfer.

    Returns the .tex source. Compile with pdflatex (twice is unnecessary — the
    document has no cross-references or table of contents).
    """
    need = ("pi", "instrument", "contact_name", "contact_email",
            "contact_phone", "science_program", "catalog_file")
    missing = [k for k in need if not meta.get(k)]
    if missing:
        raise ValueError(f"request_package: meta is missing {missing}")
    if not nights:
        raise ValueError("request_package: no nights given")

    def _pretty(d):
        from datetime import date as _d
        try:
            return _d.fromisoformat(str(d)).strftime("%B %d, %Y")
        except (TypeError, ValueError):
            return str(d)

    dates = [_pretty(n.get("date")) for n in nights]
    title_dates = dates[0] if len(dates) == 1 else f"{dates[0]} -- {dates[-1]}"
    inst = _tex_escape(meta["instrument"])
    charts = any(n.get("airmass_chart") for n in nights)

    L = [
        "\\documentclass[a4paper]{article}",
        *(["\\usepackage{graphicx}"] if charts else []),
        "\\usepackage[colorlinks=true, allcolors=blue]{hyperref}",
        "\\usepackage[a4paper,top=2cm,bottom=2cm,left=2cm,right=2cm,"
        "marginparwidth=1.75cm]{geometry}",
        f"\\title{{{title_dates} {inst} {_tex_escape(meta['pi'])} "
        "Observing Request Package}",
        "\\date{}",
        "",
        "\\begin{document}",
        "\\maketitle",
        "",
        "\\section{Requested Instruments}",
        (meta.get("instruments_text")
         or f"{meta['instrument']} will be used for all targets."),
        "",
        "\\section{Contact Info}",
        "",
        f"{meta['contact_name']} \\\\",
        f"{meta['contact_email']} \\\\",
        f"{meta['contact_phone']}",
        "",
        "\\section{Description of Science Program}",
        meta["science_program"],
        "",
        "\\section{Observing Strategy and Expected Products}",
        meta.get("strategy", ""),
        "",
    ]
    for title, body in (meta.get("strategy_subsections") or {}).items():
        L += [f"\\subsection{{{title}}}", body, ""]

    L += [
        "\\section{Observing Catalog}",
        f"See file called \\texttt{{{_tex_escape(meta['catalog_file'])}}}."
        + (f" {_tex_escape(meta['catalog_note'])}" if meta.get("catalog_note")
           else ""),
        "",
        "\\section{Finder Charts}",
        f"See folder called \\texttt{{{_tex_escape(meta.get('finders_dir', 'Finders'))}}}.",
        "",
        "\\section{Backup Program}",
    ]
    backup = meta.get("backup") or []
    if meta.get("backup_intro"):
        L += [meta["backup_intro"], ""]
    if backup:
        L.append("\\begin{itemize}")
        for r in backup:
            L += _target_block(r)
        L.append("\\end{itemize}")
    else:
        L.append("No backup targets are queued for this run.")
    L += ["", "\\section{Calibration Plan}", ""]
    for sub, items in (("Daytime Calibrations", meta.get("calibrations_day")),
                       ("Nighttime Calibrations", meta.get("calibrations_night"))):
        if not items:
            continue
        L += [f"\\subsection{{{sub}}}", "\\begin{itemize}"]
        L += [f"\\item {i}" for i in items]
        L += ["\\end{itemize}", ""]

    L += ["\\section{Observing Timeline}",
          (meta.get(
              "timeline_intro",
              "Listed in desired observing order. Please modify as necessary "
              "due to weather.")),
          ""]
    for night, pretty in zip(nights, dates):
        L += [f"\\subsection{{{_tex_escape(night.get('label') or pretty)}}}",
              "\\begin{itemize}"]
        # Calibrations the observer must take BEFORE the first science target.
        # They belong in the timeline, not only in the calibration section: a
        # plan that lists them only as policy is a plan where they get skipped
        # when the night starts late.
        for pre in (night.get("pre_night") or []):
            L += [f"\\item \\textbf{{{_tex_escape(pre['what'])}}}",
                  "\\begin{enumerate}",
                  f"\\item {_tex_escape(pre.get('detail', ''))}",
                  "\\end{enumerate}", ""]
        for r in night.get("targets", []):
            L += _target_block(r)
        L += ["\\end{itemize}", ""]
        if night.get("airmass_chart"):
            # not a float: it stays under its own night's list
            L += ["\\begin{center}",
                  "\\includegraphics[width=\\linewidth,height=0.8\\textheight,"
                  "keepaspectratio]{" + night["airmass_chart"] + "}",
                  "\\end{center}",
                  "Airmass of each target through the night. The thick part "
                  "of a line is the target's planned slot, and the thin line "
                  "is the same target over the whole night. Grey lines are "
                  "the white dwarf flux standards, red ones targets requested "
                  "by other groups, and black dots the bright standards. The "
                  "dotted line is the airmass limit.", ""]

    L += ["\\section{Data Transfer}",
          (meta.get(
              "data_transfer",
              "Please upload the resulting data to Google Drive and send us a "
              "link. Live transfer is not required; uploading in the morning "
              "is fine.")),
          "",
          "\\end{document}",
          ""]
    return "\n".join(L)
