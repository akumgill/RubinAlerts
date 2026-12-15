#!/usr/bin/env python
"""Build the Magellan CfA observing request package for a night.

The observer asks for the plan as the CfA LaTeX template compiled to PDF, and
as a FOLDER with the catalogue, the timeline and the finder charts beside it.
This assembles that folder from a night's plan:

    <PI>_Magellan_<MMDD>_<YYYY>/
        <INSTRUMENT>_<YYYYMMDD>_<PI>.pdf     the compiled template
        <INSTRUMENT>_<YYYYMMDD>_<PI>.tex     its source, for hand edits
        ObsPlan/<PI>_Magellan_<MMDD>_catalog     Magellan TCS catalogue
        ObsPlan/<PI>_Magellan_<MMDD>_llamas.csv  LLAMAS GUI catalogue (LLAMAS
                                                 only; copy to llamas1)
        ObsPlan/<PI>_Magellan_<MMDD>_timeline    the observer's night table
        Finders/<name>.png                       one chart per catalogue target
        RunSheet_<YYYYMMDD>.md / .pdf            the driver's run sheet
                                                 (scripts/run_sheet.py), made
                                                 from the same plan

Finder charts come from orchestrator.finders (Legacy Survey DR10 cutout, DSS2
fallback, LLAMAS 34.5" box drawn on). Any target without one is listed in
Finders/README.txt so the gap is visible rather than silently missing.

Sources for the plan, in order of preference:
  --api           live queue (GET /v1/plan/preview, or /v1/plan/block)
  --plan-json     a saved preview response, for working offline

THE KEY for --api, if --key is not given: $MAGNETS_API_KEY, else $STUBBS_KEY,
else the Stubbs entry in ~/.magnets_credentials ($MAGNETS_CREDENTIALS names
another file), found the way scripts/restage_prod.py finds it. The log names
where it came from, never the key.

Usage:
  python scripts/make_request_package.py --date 2026-11-02 \
      --api https://magnets-collab.onrender.com \
      --meta ref/request_package_stubbs.yaml --out-dir ~/Desktop
  # render only, skip pdflatex:
  ... --no-compile
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

logger = logging.getLogger(__name__)


def _script(name: str):
    """Another script in scripts/ as a module (scripts/ is not a package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_REPO, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_key() -> tuple[str, str]:
    """(key, where it came from), as scripts/restage_prod.py finds it: the
    environment, then the credentials file. Raises its KeyNotFound, whose
    message names files and programs, never keys."""
    rp = _script("restage_prod")
    try:
        return rp.find_key()
    except rp.KeyNotFound as e:
        raise KeyError(str(e)) from None


def fetch_plan(api: str, key: str, date: str, instrument: str) -> dict:
    q = urllib.parse.urlencode({"date": date, "instrument": instrument})
    req = urllib.request.Request(f"{api.rstrip('/')}/v1/plan/preview?{q}",
                                 headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _is_standard(name: str) -> bool:
    """Standards are pseudo-targets named '<star>@am<lo>-<hi>', and the bright
    flux standards the collaboration actually uses are LTT/Feige/GD/G-numbers."""
    n = (name or "").upper()
    return ("@AM" in n or n.startswith("LTT") or n.startswith("FEIGE")
            or n.startswith("GD") or n.startswith("G191")
            or n.startswith("WDFS"))


def _ut_minutes(hhmm) -> float:
    """'04:42' -> minutes after 12:00 UT, so a Chilean night (about 23 UT to
    10 UT) sorts in observing order across midnight. Unknown -> +inf."""
    try:
        h, m = str(hhmm).strip()[:5].split(":")
        return (int(h) * 60 + int(m) - 720) % 1440
    except (ValueError, AttributeError):
        return float("inf")


def _frames(e) -> tuple:
    """(n_exp, exp_sec) for a timeline row: the plan's own split for a
    person's target (the 900 s re-split would turn 3 x 1200 s into 4 x 900 s)
    and for a visit snapped to the standard frame times; otherwise the split
    of its exposure."""
    from orchestrator.obsfiles import split_subexposures
    if (("requested_by" in e or e.get("standard_frames"))
            and e.get("n_exp") and e.get("exp_sec")):
        return int(e["n_exp"]), float(e["exp_sec"])
    return split_subexposures(e.get("exp_min"))


def plan_to_night(plan: dict, queue: dict = None) -> dict:
    """Preview response -> the night dict request_package expects."""
    from orchestrator.obsfiles import split_subexposures
    queue = queue or {}
    targets = []
    for e in plan.get("timeline", []):
        n_exp, exp_sec = _frames(e)
        name = e.get("target", "")
        band = (queue.get(name) or {}).get("band") or e.get("band")
        if band is None and "@am" in name:
            # an airmass-binned leg from enqueue_standards (Boyd: Gaia G) with
            # no band in the plan; the Cooke extinction star's is SDSS g, which
            # the plan carries, so it is not relabelled Gaia G here
            band = "G"
        targets.append({
            "name": name,
            # a warm-up is there for practice, not ranked science: no
            # "(1st Priority)" beside it (it printed none as a P0 too)
            "priority": "" if e.get("warmup") else e.get("tier", ""),
            "mag": e.get("mag"),
            "band": band,
            "n_exp": n_exp, "exp_sec": exp_sec,
            "is_standard": _is_standard(name),
            "_start": _ut_minutes((e.get("utc") or "").split("-")[0]),
        })
    # The planner's mid-night and end-of-night bright standards hold time in
    # the plan but are not timeline rows; without them here the observer has
    # them in the catalogue and no instruction to take them.
    for s in plan.get("standards") or []:
        if s.get("role") not in ("mid", "end"):
            continue
        when = (f"about {s['utc']} UT" if s.get("role") == "mid" and s.get("utc")
                else "end of the night, in morning twilight")
        targets.append({
            "name": s["name"], "mag": s.get("vmag"), "band": "V",
            "n_exp": 1, "exp_sec": 60, "is_standard": True,
            "observations": [f"Spectrum: 1x60s, {when}. Bright flux standard."],
            "_start": (_ut_minutes(s.get("utc")) if s.get("role") == "mid"
                       else float("inf")),
        })
    order = sorted(range(len(targets)),
                   key=lambda i: (targets[i]["_start"], i))
    targets = [targets[i] for i in order]
    for t in targets:
        t.pop("_start")
    # The early-night calibration stack. Chris's real-time tool needs darks, a
    # sky flat (fibre wavelength registration) and a continuum source for flux
    # normalisation. The LLAMAS manual (v1.1.0) takes sky flats in the last
    # 15 min BEFORE SUNSET with the ADC in, so they head the timeline rather
    # than sitting in the calibration section alone.
    start_std = next((s["name"] for s in plan.get("standards") or []
                      if s.get("role") == "start"), None)
    pre = [
        {"what": "Sky flats (last 15 min before sunset, ADC in)",
         "detail": "Required for per-fibre wavelength registration. FAST 1 s "
                   "test, then SLOW, two per channel: blue, green, red; "
                   "30,000-60,000 ADU."},
    ]
    # Only when the planner placed one (config.facility_standards; off since
    # Dec 15, when the Boyd flux standard replaced LCO's bright ones).
    if start_std:
        pre.append({"what": "Bright flux standard " + start_std
                    + " (continuum reference)",
                    "detail": "Spectrum: 1x60s. Also the night's pointing check."})
    return {"date": plan.get("date"), "targets": targets, "pre_night": pre}


def plan_to_backup(plan: dict, queue: dict = None) -> list:
    """Overflow -> the Backup Program section.

    Two exclusions, both because offering the observer a bad option is worse
    than offering none:
      * targets tonight's sky rules out (the overflow carries the reason), and
      * STANDARDS — calibration is not a science backup, and a standard's
        airmass-binned pseudo-target is meaningless outside its slot.
    Exposures are looked up from the queue rather than defaulted, so a backup
    quotes the integration its submitter actually asked for.
    """
    from orchestrator.obsfiles import split_subexposures
    queue = queue or {}
    out = []
    for o in plan.get("overflow", []):
        name = o.get("target", "")
        reason = str(o.get("reason", "")).lower()
        if "airmass" in reason or "not observable" in reason:
            continue
        if _is_standard(name):
            continue
        q = queue.get(name, {})
        n_exp, exp_sec = (q.get("n_exposures"), q.get("exposure_seconds"))
        if o.get("standard_frames"):
            n_exp, exp_sec = o["n_exp"], o["exp_sec"]
        if not (n_exp and exp_sec):
            n_exp, exp_sec = split_subexposures(q.get("exposure_minutes"))
        out.append({"name": name, "priority": o.get("tier", ""),
                    "mag": q.get("mag"), "n_exp": int(n_exp),
                    "exp_sec": float(exp_sec), "is_standard": False,
                    "ra": o.get("ra"), "dec": o.get("dec")})
    return out


def _write_finders(rows: list, finders_dir: str, skip: bool = False):
    """One PNG per catalogue target (orchestrator.finders), named as in the
    catalogue. Returns (made, missing) name lists."""
    from orchestrator.obsfiles import catalog_name
    seen, made, missing = set(), [], []
    for r in rows:
        name = catalog_name(r["name"])
        if name in seen:
            continue
        seen.add(name)
        if skip:
            missing.append(name)
            continue
        from orchestrator.finders import make_finder
        note = " ".join(x for x in (str(r.get("priority") or ""),
                                     f"{r['start']} UT" if r.get("start") else "")
                        if x)
        ok = make_finder(name, float(r["ra"]), float(r["dec"]),
                         os.path.join(finders_dir, f"{name}.png"),
                         mag=r.get("mag"), note=note,
                         # a standard's catalogue band (Gaia G for Boyd, g
                         # for the Cooke star), not a predicted r
                         band=((r.get("band") or "G") if _is_standard(r["name"])
                               else "r"))
        (made if ok else missing).append(name)
    logger.info("finder charts: %d made, %d missing", len(made), len(missing))
    return made, missing


def planner_standard_rows(plan: dict, date: str) -> list:
    """Catalogue rows for the planner's bright standards (start, mid-night,
    end). The site plan carries them as ``standards``; a plan saved before
    that field existed gets the same picks from select_standards."""
    stds = plan.get("standards")
    if stds is None:
        try:
            from orchestrator.planner import (calculate_twilight,
                                              select_standards,
                                              DEFAULT_STANDARDS_PATH)
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            evening, morning = calculate_twilight(date)
            start, end, mids = select_standards(str(DEFAULT_STANDARDS_PATH),
                                                evening, morning)
            stds = []
            for s in [start, *mids, end]:
                if s:
                    c = SkyCoord(s["ra"], s["dec"], unit=(u.hourangle, u.deg))
                    stds.append({"name": s["name"], "ra": c.ra.deg,
                                 "dec": c.dec.deg, "vmag": s.get("vmag"),
                                 "role": ("start" if s is start else
                                          "end" if s is end else "mid"),
                                 "utc": None})
        except Exception as e:
            logger.warning("could not recompute the planner standards (%s)", e)
            stds = []
    from orchestrator.obsfiles import standard_position_at
    y, m, d = (int(x) for x in date.split("-"))
    year = y + (m - 1) / 12.0 + (d - 1) / 365.25

    def pos(s):
        # the catalogues apply the motion themselves (epoch 2000 + PM); the
        # timeline table is read by a person, so it shows tonight's position
        return (standard_position_at(s["name"], year)
                or (float(s["ra"]), float(s["dec"])))
    return [{"name": s["name"], "ra": pos(s)[0], "dec": pos(s)[1],
             "mag": s.get("vmag"), "n_exp": 1, "exp_sec": 60,
             "role": s.get("role"), "utc": s.get("utc"),
             "start": {"start": "evening twilight",
                       "end": "morning twilight"}.get(s.get("role"),
                                                     s.get("utc") or ""),
             "notes": "planner standard"}
            for s in stds]


def timeline_with_standards(rows: list, std_rows: list) -> list:
    """The observer's table in observing order: start standard, the
    timeline with each mid-night standard at its UT, end standard last."""
    def key(i_r):
        i, r = i_r
        role = r.get("role")
        if role == "start":
            return (-1.0, i)
        if role == "end":
            return (float("inf"), i)
        return (_ut_minutes(r.get("utc") if role == "mid" else r.get("start")), i)
    return [r for _, r in sorted(enumerate(rows + std_rows), key=key)]


def fetch_queue(api: str, key: str) -> dict:
    """name -> submitted row, for the exposures and magnitudes the plan
    preview does not carry through to the overflow."""
    req = urllib.request.Request(f"{api.rstrip('/')}/v1/targets",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req) as r:
            return {t.get("name"): t for t in json.loads(r.read()) if t.get("name")}
    except Exception as e:
        logger.warning("could not read the queue for backup exposures (%s)", e)
        return {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", required=True, help="UT date YYYY-MM-DD")
    ap.add_argument("--instrument", default="LLAMAS")
    ap.add_argument("--meta", default="ref/request_package_stubbs.yaml")
    ap.add_argument("--api")
    ap.add_argument("--key", help="bearer key. Leave it out: the default is "
                    "$MAGNETS_API_KEY, else $STUBBS_KEY, else the Stubbs entry "
                    "in ~/.magnets_credentials, which keeps it off the command line")
    ap.add_argument("--plan-json", help="saved preview response (offline)")
    ap.add_argument("--notes", help="YAML {queue name: note} for the run "
                    "sheet's Note column, e.g. nights/dec15_cuts_stage/notes.yaml")
    ap.add_argument("--pre-dark", help="YAML list of twilight visits made "
                    "before the planner's night (see run_sheet.add_pre_dark)")
    ap.add_argument("--frames", action="append", default=[],
                    metavar="NAME=NxT",
                    help="set a visit of ours to N frames of T s, e.g. "
                         "'AT 2026akll=7x200' (repeat for more): see "
                         "run_sheet.snap_frames. The queue is not changed.")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--no-compile", action="store_true",
                    help="write the .tex files but do not run pdflatex")
    ap.add_argument("--no-finders", action="store_true",
                    help="skip finder charts (they need network: Legacy "
                         "Survey cutouts, DSS2 fallback)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    import yaml
    from orchestrator.obsfiles import request_package, tcs_catalog, night_plan

    meta = yaml.safe_load(open(args.meta))
    meta.setdefault("instrument", args.instrument)

    if args.api and not args.key:
        try:
            args.key, where = find_key()
            logger.info("API key from %s", where)
        except KeyError as e:
            if not args.plan_json:
                logger.error("no API key for --api: %s", e.args[0])
                return 2
            logger.warning("no API key (%s); backups get no exposure times",
                           e.args[0])
    if args.plan_json:
        plan = json.load(open(args.plan_json))
    elif args.api and args.key:
        plan = fetch_plan(args.api, args.key, args.date, args.instrument)
    else:
        logger.error("give --plan-json, or --api and --key")
        return 2
    # twilight visits before the planner's night, in both outputs
    rs = _script("run_sheet")
    try:
        frames = rs.parse_frames(args.frames)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    plan = rs.snap_frames(rs.add_pre_dark(plan, args.pre_dark), frames)
    # the run sheet is made from this same answer, untouched, so it and the
    # request show the same night
    import copy
    sheet_plan = copy.deepcopy(plan)
    for w in plan.get("warnings", []):
        logger.warning("PLAN: %s", w)
    if not plan.get("timeline"):
        logger.error("no targets scheduled for %s — nothing to submit", args.date)
        return 1

    pi = meta["pi"]
    inst = meta["instrument"]
    mmdd = args.date[5:7] + args.date[8:10]
    yyyy = args.date[:4]
    stem = f"{pi}_Magellan_{mmdd}"
    pkg = os.path.join(os.path.expanduser(args.out_dir), f"{stem}_{yyyy}")
    obsplan = os.path.join(pkg, "ObsPlan")
    finders = os.path.join(pkg, "Finders")
    for d in (pkg, obsplan, finders):
        os.makedirs(d, exist_ok=True)

    # sibling files the PDF points at
    from orchestrator.obsfiles import split_subexposures
    rows = []
    for e in plan["timeline"]:
        n_exp, exp_sec = _frames(e)
        rows.append({"name": e["target"], "ra": e["ra"], "dec": e["dec"],
                     "mag": e.get("mag"), "priority": e.get("tier"),
                     "n_exp": n_exp, "exp_sec": exp_sec,
                     "start": (e.get("utc") or "").split("-")[0],
                     "notes": ""})
    # Pointing list = timeline rows + the planner's bright standards, which
    # hold time in the plan but are not timeline rows. Standards get Gaia
    # proper motions (ref/standard_proper_motions.csv) in both catalogues.
    std_rows = planner_standard_rows(plan, args.date)
    # in observing order, so the GUI's Catalog tab opens in the run sheet's
    # order: start standard first, a mid-night one at its UT, end one last
    pointings = timeline_with_standards(rows, std_rows)
    queue = fetch_queue(args.api, args.key) if (args.api and args.key) else {}
    meta["backup"] = plan_to_backup(plan, queue)
    # Backups with a position: listed at the bottom of the LLAMAS GUI
    # catalogue and given finder charts, so taking one mid-night needs no
    # typing and no chart made on the spot.
    backup_rows = [{"name": b["name"], "ra": b["ra"], "dec": b["dec"],
                    "mag": b.get("mag"),
                    "priority": f"backup {b.get('priority') or ''}".strip()}
                   for b in meta["backup"]
                   if b.get("ra") is not None and b.get("dec") is not None]
    cat_name = f"{stem}_catalog"
    with open(os.path.join(obsplan, cat_name), "w") as f:
        f.write(tcs_catalog(pointings, instrument=inst))
    with open(os.path.join(obsplan, f"{stem}_timeline"), "w") as f:
        f.write(night_plan(pointings))
    if inst.upper() == "LLAMAS":
        # The LLAMAS GUI loads its own CSV from llamas1, not LCO's upload
        # ("Operating LLAMAS" v1.1.0, Catalogs).
        from orchestrator.obsfiles import llamas_gui_catalog
        with open(os.path.join(obsplan, f"{stem}_llamas.csv"), "w") as f:
            f.write(llamas_gui_catalog(pointings, backups=backup_rows))
    made, missing = _write_finders(rows + backup_rows, finders,
                                   skip=args.no_finders)
    if missing:
        with open(os.path.join(finders, "README.txt"), "w") as f:
            f.write("No finder chart could be made for:\n"
                    + "".join(f"  {n}\n" for n in missing)
                    + "Make these by hand before submission.\n")

    if inst.upper() == "LLAMAS":
        meta["catalog_file"] = f"{stem}_llamas.csv"
        meta["catalog_note"] = (
            "This is the LLAMAS GUI catalogue: copy it to "
            "/home/llamas-admin/images/catalogs on llamas1 and load it from the "
            "Catalog tab. It lists the night's pointings in observing order, "
            "then the backups. The night's pointings in LCO TCS format are "
            f"in {cat_name}. Standards carry Gaia proper motions in both.")
    else:
        meta["catalog_file"] = cat_name
    # the run sheet's airmass chart, drawn once from the same plan, also goes
    # under the request's timeline
    sheet_plan.setdefault("date", args.date)
    run_sheet = _script("run_sheet")
    chart = run_sheet.airmass_chart(sheet_plan, pkg,
                                    "Airmass_" + args.date.replace("-", ""))
    night = plan_to_night(plan, queue)
    if chart:
        night["airmass_chart"] = chart
    tex = request_package([night], meta)

    base = f"{inst}_{args.date.replace('-', '')}_{pi}"
    tex_path = os.path.join(pkg, base + ".tex")
    with open(tex_path, "w") as f:
        f.write(tex)
    logger.info("wrote %s", tex_path)

    notes = {}
    if args.notes:
        notes = {str(k): str(v) for k, v in
                 (yaml.safe_load(open(args.notes)) or {}).items()}
    else:
        logger.warning("run sheet without per-target notes: pass --notes "
                       "<stage dir>/notes.yaml to fill its Note column")
    sheet_rc, _ = run_sheet.write_run_sheet(
        sheet_plan, args.date, args.api, pkg, notes=notes,
        pdf=not args.no_compile, chart=chart)

    if args.no_compile:
        print(pkg)
        return sheet_rc
    if not shutil.which("pdflatex"):
        logger.error("pdflatex not on PATH — .tex written, compile it yourself")
        return 1
    proc = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
         "-output-directory", pkg, tex_path],
        capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.strip().split("\n")[-25:])
        logger.error("pdflatex failed:\n%s", tail)
        return 1
    for ext in (".aux", ".log", ".out"):
        try:
            os.remove(os.path.join(pkg, base + ext))
        except OSError:
            pass
    logger.info("wrote %s", os.path.join(pkg, base + ".pdf"))
    print(pkg)
    return sheet_rc


if __name__ == "__main__":
    raise SystemExit(main())
