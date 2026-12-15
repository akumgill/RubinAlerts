#!/usr/bin/env python
"""Import the collaboration's target spreadsheet into the queue API.

The MAGNETS groups already keep their targets in one shared workbook, one
sheet per instrument/run ("LLAMAS 15th Dec - full night", "LDSS3 12th Sept
- full night", ...). Nobody is going to retype targets into a web form while
that sheet exists, so the adoption path is to read what they already maintain
rather than ask them to maintain something else.

This is also a standing conformance check on the interface: when the sheet
grows a column or changes a convention, the importer's warnings say how the
real interface has drifted from our model.

The sheet's own conventions, handled here:

  * ``Apparent Mag & Band`` is FREE TEXT: "22 in r", "20.5 in g", "~21.5",
    and for host targets surface brightnesses like "~21.5 mag/as^2 in r".
    Parsed into (value, band, kind); a surface brightness is submitted as
    mag_kind=surface_brightness so the point-source ETC refuses it instead of
    quietly sizing it.
  * ``Exposure Time`` is "3x1200s", "3x600", "3×1200 s (4×1200 s preferred)"
    -> n_exposures + exposure_seconds from the first N x T in the cell. Any
    other words in the cell go into the notes.
  * ``Priority (1-5; if 4 or 5, added to backup plan)`` -> a queue tier. How
    the sheet's 1-5 maps onto tiers is a choice made per run (--tiers): on a
    night that belongs to us, the group's suggestions come in as backups
    unless named in --promote. P0 is never inferred.
  * --reserve NAME holds the row a fixed slot (the planner's reserved pass,
    as for a warm-up) at the sheet's own priority. --promote alone is not
    always enough: a long visit (4 x 1200 s) at P1 still loses to our short
    ones and stays a backup. Every row is posted with its reserved state, so
    an import without --reserve releases a slot an earlier one held.
  * ``Requested By`` is a PERSON, not a program. The program comes from the
    API key; the person is carried through as requested_by.
  * Coordinates: the degree columns when filled, else RA/Dec in sexagesimal.
  * ``Additional Note/Order``, ``Best Observed (UTC):`` and ``Phot?`` go into
    the notes, which the run sheet shows. LLAMAS takes no images, so a
    photometry request is flagged.

Every imported target's notes start with "group sheet:". That marks it as
ours to replace: --replace withdraws queued targets carrying the mark that
are no longer on the sheet, and nothing else.

A row at the position of a target already queued under the same program and
not from the sheet (a target of our own ranking, say) is SKIPPED: the queue
merges same-position targets, so posting it would overwrite our entry.

Usage:
  # look first: reads the sheet straight from its link, posts nothing
  python scripts/import_sheet.py "<sheet link>" --sheet "15th Dec" --dry-run

  # then post, with the key in $MAGNETS_API_KEY
  python scripts/import_sheet.py "<sheet link>" --sheet "15th Dec" \\
      --api https://magnets-collab.onrender.com --promote 2026amin --replace

  # hold one a fixed slot (it keeps the sheet's priority too)
  python scripts/import_sheet.py "<sheet link>" --sheet "15th Dec" \\
      --api https://magnets-collab.onrender.com --reserve 2025amlc --replace

  # a downloaded copy works too (File > Download > .xlsx, or .csv of one tab)
  python scripts/import_sheet.py "MAGNETS Targets.xlsx" --sheet "15th Dec" --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import tempfile
import urllib.request

logger = logging.getLogger(__name__)

TAG = "group sheet:"
# Rows whose Requested By names our own group are ours: they are on the sheet
# so the others see our plan, and we stage them from our ranking. Never
# ingested (Akum, Dec 15: "Anything on the spreadsheet that's marked as
# Stubbs, you can ignore all the time"). Imported, the faint ones our S/N cut
# had dropped came back as requests at the old 3x200-250 s.
OURS = ("stubbs",)
MATCH_ARCSEC = 2.0   # the queue's same-object radius (api/service.py)

# Column headers as they appear in the workbook, after newlines in the header
# cell are folded to spaces. A pattern matches as a case-insensitive
# substring, or exactly when it starts with "=", so a renamed or re-wrapped
# header does not silently drop a field.
FIELD_PATTERNS = {
    "target":   ("target",),
    "ra_deg":   ("ra (j2000 deg)", "ra deg"),
    "dec_deg":  ("dec (j2000 deg)", "dec deg"),
    "ra_sex":   ("=ra",),
    "dec_sex":  ("=dec",),
    "priority": ("priority",),
    "phot":     ("phot?",),
    "mag":      ("apparent", "mag & band"),
    "exposure": ("exposure time",),
    "by":       ("requested by",),
    "desc":     ("description",),
    "link":     ("link",),
    "best":     ("best observed",),
    "order":    ("additional note",),
}

# "22 in r" / "20.5 in g" / "22.1 mag arcsec^-2 in r at Re = 3.6"" /
# "20 mag/arcs^2" / "~21.5 mag/as^2 in r"
_SB_MARKERS = ("arcsec", "arcs^2", "arcsec^-2", "arcsec⁻²", "/arcs", "mag/arc",
               "/as^2", "/as2", "mag/as", "as^-2", "as⁻²")

# Sheet priority -> queue tier, per --tiers. "backup" puts the group's rows
# below every tier our own ranking stages (P1/P2), so they fill time ours
# cannot use and never displace them. Not P3: the planner doubles the value
# of a target about to set, which lifts a P3 level with a P1 (on the Dec 15
# test a setting P3 took the last hour from four of our P1s). A doubled P4
# still sits under a P2.
TIER_MAPS = {
    "as-written": {1: "P1", 2: "P2", 3: "P3", 4: "P4", 5: "P5"},
    "backup":     {1: "P4", 2: "P4", 3: "P4", 4: "P5", 5: "P5"},
}

_EXPOSURE = re.compile(r"(\d+)\s*[xX×*]\s*(\d+\.?\d*)")
_EXPOSURE_ONLY = re.compile(r"^\s*\d+\s*[xX×*]\s*\d+\.?\d*\s*(s|sec|seconds)?\s*$")


def _blank(v) -> bool:
    s = str(v if v is not None else "").strip()
    return not s or s.lower() == "nan"


def parse_mag(raw) -> tuple:
    """Free-text magnitude -> (value, band, kind, band_was_stated).

    Returns (nan, 'r', 'point', False) when nothing numeric is present. The
    band defaults to r only when the text does not name one; guessing a band
    we were not told is how a g magnitude ends up in an r-indexed ETC.
    """
    s = str(raw or "").strip()
    if not s or s.lower() == "nan":
        return float("nan"), "r", "point", False
    kind = ("surface_brightness"
            if any(m in s.lower() for m in _SB_MARKERS) else "point")
    m = re.search(r"(-?\d+\.?\d*)", s)
    value = float(m.group(1)) if m else float("nan")
    b = re.search(r"\bin\s+([ugrizyGVBRIco])\b", s)
    band, said_band = (b.group(1), True) if b else ("r", False)
    return value, band, kind, said_band


def parse_exposure(raw) -> tuple:
    """'3x1200s', '3x600', '3×1200 s (4×1200 s preferred)' -> (3, 1200.0),
    from the first N x T in the cell. (None, nan) when there is none."""
    m = _EXPOSURE.search(str(raw or ""))
    if not m:
        return None, float("nan")
    return int(m.group(1)), float(m.group(2))


def parse_priority(raw):
    """The sheet's 1-5 as an int, or None (with a warning) when it is not."""
    try:
        n = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        logger.warning("unreadable priority %r", raw)
        return None
    if not 1 <= n <= 5:
        logger.warning("priority %r is outside the sheet's 1-5", raw)
        return None
    return n


def tier_for(n, tiers: str = "as-written") -> str:
    """Sheet priority -> queue tier. Unreadable -> the map's tier for 3.
    P0 belongs to us (an interrupt) and is never produced here."""
    table = TIER_MAPS[tiers]
    return table.get(n, table[3])


def parse_coords(ra_deg, dec_deg, ra_sex, dec_sex) -> tuple:
    """(ra, dec, source): the degree columns when both read as numbers, else
    sexagesimal RA (hours) and Dec (degrees), else (nan, nan, None)."""
    try:
        ra, dec = float(str(ra_deg).strip()), float(str(dec_deg).strip())
        if math.isfinite(ra) and math.isfinite(dec):
            return ra, dec, "deg"
    except (TypeError, ValueError):
        pass
    if not (_blank(ra_sex) or _blank(dec_sex)):
        try:
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            c = SkyCoord(str(ra_sex).strip(), str(dec_sex).strip(),
                         unit=(u.hourangle, u.deg))
            return float(c.ra.deg), float(c.dec.deg), "sexagesimal"
        except Exception:
            pass
    return float("nan"), float("nan"), None


def _match_columns(columns) -> dict:
    """Map our field names onto the workbook's actual headers."""
    flat = {" ".join(str(c).split()): str(c) for c in columns}
    lowered = {k.lower(): v for k, v in flat.items()}
    found = {}
    for field, pats in FIELD_PATTERNS.items():
        for pat in pats:
            if pat.startswith("="):
                hit = lowered.get(pat[1:])
            else:
                hit = next((orig for low, orig in lowered.items() if pat in low),
                           None)
            if hit is not None:
                found[field] = hit
                break
    return found


def pick_sheet(names, want):
    """The tab called ``want``: exact, then ignoring case and outer spaces
    (the Dec 15 tab is named " LLAMAS 15th Dec - full night"), then the one
    tab containing it. None when nothing or more than one tab matches."""
    if want is None:
        return names[0] if names else None
    if want in names:
        return want
    w = " ".join(want.split()).lower()
    same = [n for n in names if " ".join(n.split()).lower() == w]
    if len(same) == 1:
        return same[0]
    part = [n for n in names if w in " ".join(n.split()).lower()]
    return part[0] if len(part) == 1 else None


def _key(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def is_ours(requested_by) -> bool:
    """A sheet row our group put there (Requested By names Stubbs)."""
    return (not _blank(requested_by)
            and any(k in str(requested_by).lower() for k in OURS))


def rows_to_items(df, instrument: str = "LLAMAS", tiers: str = "as-written",
                  promote=(), reserve=()) -> tuple:
    """Sheet rows -> POST /v1/targets items. Returns (items, warnings).

    ``promote`` names rows that keep the sheet's own priority (as-written)
    whatever ``tiers`` says. ``reserve`` names rows that also hold a fixed
    slot (``reserved``); a reserved row is promoted too. Every item carries
    ``reserved`` (True or False), so a later import without the name releases
    the slot. Each item also carries ``sheet_priority`` (the sheet's 1-5) for
    review; it is stripped before posting."""
    cols = _match_columns(df.columns)
    warnings = []
    for required in ("target", "priority", "exposure"):
        if required not in cols:
            raise ValueError(f"sheet has no {required!r} column; "
                             f"found {sorted(cols)}")
    missing = [f for f in FIELD_PATTERNS if f not in cols]
    if missing:
        warnings.append(f"columns not found (skipped): {', '.join(missing)}")
    reserve = {_key(p) for p in reserve if str(p).strip()}
    promote = {_key(p) for p in promote if str(p).strip()} | reserve

    def cell(r, field):
        return r[cols[field]] if field in cols else None

    items, ours = [], []
    for _, r in df.iterrows():
        name = str(cell(r, "target") or "").strip()
        if _blank(name):
            continue
        if is_ours(cell(r, "by")):
            ours.append(name)
            continue
        sheet_pri = parse_priority(cell(r, "priority"))
        if sheet_pri is None:
            warnings.append(f"{name}: priority {cell(r, 'priority')!r} "
                            "unreadable, treated as 3")
        promoted = _key(name) in promote
        item = {
            "name": name,
            "priority": tier_for(sheet_pri, "as-written" if promoted else tiers),
            "reserved": _key(name) in reserve,
            "instrument": instrument,
            "sheet_priority": sheet_pri,
        }
        ra, dec, src = parse_coords(cell(r, "ra_deg"), cell(r, "dec_deg"),
                                    cell(r, "ra_sex"), cell(r, "dec_sex"))
        if src:
            item["ra"], item["dec"] = round(ra, 6), round(dec, 6)
            if src == "sexagesimal":
                warnings.append(f"{name}: no degree coordinates; "
                                "used RA/Dec in sexagesimal")
        else:
            warnings.append(f"{name}: no readable coordinates; the queue "
                            "will try to resolve the name")

        mag, band, kind, said_band = parse_mag(cell(r, "mag"))
        if math.isfinite(mag):
            item["mag"] = mag
            item["band"] = band
            item["mag_kind"] = kind
            if not said_band:
                warnings.append(f"{name}: no band stated, assuming r")
            if kind == "surface_brightness":
                warnings.append(
                    f"{name}: magnitude is a SURFACE BRIGHTNESS; the "
                    "point-source ETC cannot size it, the exposure comes "
                    "from the sheet")
        else:
            warnings.append(f"{name}: no readable magnitude")

        raw_exp = cell(r, "exposure")
        n_exp, exp_sec = parse_exposure(raw_exp)
        extra = []
        if n_exp:
            item["n_exposures"] = n_exp
            item["exposure_seconds"] = exp_sec
            if not _EXPOSURE_ONLY.match(str(raw_exp)):
                extra.append(f"exposure on the sheet: {str(raw_exp).strip()}")
                warnings.append(f"{name}: exposure {str(raw_exp).strip()!r} "
                                f"read as {n_exp} x {exp_sec:g} s")
        else:
            warnings.append(f"{name}: unreadable exposure {raw_exp!r}; the "
                            "queue rejects a target without one")

        if not _blank(cell(r, "order")):
            extra.append(f"note: {str(cell(r, 'order')).strip()}")
        if not _blank(cell(r, "best")):
            extra.append(f"best observed (UTC): {str(cell(r, 'best')).strip()}")
        phot = cell(r, "phot")
        if not _blank(phot) and str(phot).strip().lower() not in ("-", "no", "n"):
            extra.append(f"photometry asked: {str(phot).strip()}")
            warnings.append(f"{name}: asks for photometry ({str(phot).strip()}); "
                            "LLAMAS takes spectra only")
        desc = "" if _blank(cell(r, "desc")) else str(cell(r, "desc")).strip()
        item["notes"] = " ".join([TAG, "; ".join([d for d in [desc] + extra if d])])

        for key, field in (("requested_by", "by"), ("link", "link")):
            if not _blank(cell(r, field)):
                item[key] = str(cell(r, field)).strip()
        items.append(item)
    if ours:
        warnings.append(f"skipped {len(ours)} row(s) of our own (Requested By "
                        f"names Stubbs): {', '.join(ours)}")
    return items, warnings


def _sep_arcsec(ra1, dec1, ra2, dec2) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    a = (math.sin((d2 - d1) / 2) ** 2
         + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2)
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(a)))) * 3600.0


def clashes(items, queued) -> dict:
    """name -> the queued target (not from the sheet) at the same position.
    Posting such a row would merge into that target and overwrite it."""
    def pos(t):
        ra = t.get("canonical_ra", t.get("ra"))
        dec = t.get("canonical_dec", t.get("dec"))
        ok = all(isinstance(v, (int, float)) and math.isfinite(v)
                 for v in (ra, dec))
        return (ra, dec) if ok else None

    out = {}
    for it in items:
        if "ra" not in it:
            continue
        for t in queued:
            p = pos(t)
            if (p and t.get("status") == "queued"
                    and not str(t.get("notes") or "").startswith(TAG)
                    and t.get("instrument") == it["instrument"]
                    and _sep_arcsec(it["ra"], it["dec"], *p) <= MATCH_ARCSEC):
                out[it["name"]] = t
                break
    return out


def stale(queued, keep_ids, instrument: str) -> list:
    """Queued targets from an earlier import that this one did not post."""
    keep = set(keep_ids)
    return [t for t in queued
            if t.get("status") == "queued"
            and str(t.get("notes") or "").startswith(TAG)
            and t.get("instrument") == instrument
            and t.get("id") not in keep]


def _workbook_path(source: str) -> str:
    """A local path for ``source``: the file itself, or a Google Sheets link
    downloaded as .xlsx (works while the sheet is shared by link)."""
    m = re.search(r"/spreadsheets/d/([A-Za-z0-9_-]+)", source)
    if not m:
        return source
    url = (f"https://docs.google.com/spreadsheets/d/{m.group(1)}"
           "/export?format=xlsx")
    with urllib.request.urlopen(url, timeout=60) as resp:
        body = resp.read()
        ctype = resp.headers.get("Content-Type", "")
    if "spreadsheetml" not in ctype:
        raise SystemExit(
            "the sheet did not come back as a workbook (it may need a "
            "sign-in): download it (File > Download > .xlsx) and pass the "
            "file instead")
    tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
    tmp.write(body)
    tmp.close()
    return tmp.name


def read_table(source: str, sheet: str | None):
    """(DataFrame, tab name) from a Google Sheets link, an .xlsx or a .csv."""
    import pandas as pd
    path = _workbook_path(source)
    if path.lower().endswith(".csv"):
        return pd.read_csv(path, dtype=str), os.path.basename(path)
    xl = pd.ExcelFile(path)
    tab = pick_sheet(xl.sheet_names, sheet)
    if tab is None:
        raise SystemExit(f"no single tab matches {sheet!r}; the workbook has: "
                         + ", ".join(repr(n) for n in xl.sheet_names))
    return xl.parse(tab, dtype=str), tab


def _request(method, api, key, path, body=None):
    req = urllib.request.Request(
        api.rstrip("/") + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def review_table(items) -> str:
    """What would be posted, one line per target, for a person to read."""
    lines = ["| Target | Sheet | Tier | Mag | Exposure | RA, Dec | Requested by |",
             "|---|---|---|---|---|---|---|"]
    for it in items:
        if "mag" in it:
            sb = " per arcsec2" if it.get("mag_kind") == "surface_brightness" else ""
            mag = f"{it['band']} {it['mag']:g}{sb}"
        else:
            mag = "--"
        exp = (f"{it['n_exposures']} x {it['exposure_seconds']:g} s"
               if it.get("n_exposures") else "--")
        pos = f"{it['ra']:.5f}, {it['dec']:+.5f}" if "ra" in it else "--"
        tier = it["priority"] + (", reserved" if it.get("reserved") else "")
        lines.append(f"| {it['name']} | {it.get('sheet_priority') or '?'} | "
                     f"{tier} | {mag} | {exp} | {pos} | "
                     f"{it.get('requested_by', '')} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", help="the sheet's link, or a downloaded .xlsx/.csv")
    ap.add_argument("--sheet", default=None,
                    help="tab name, or a unique part of it ('15th Dec'); "
                         "default the first tab")
    ap.add_argument("--instrument", default="LLAMAS",
                    choices=("LLAMAS", "LDSS3", "EITHER"))
    ap.add_argument("--tiers", default="backup", choices=sorted(TIER_MAPS),
                    help="how the sheet's 1-5 become tiers. backup (default): "
                         "1-3 -> P4, 4-5 -> P5, below everything our ranking "
                         "stages. as-written: 1-5 -> P1-P5")
    ap.add_argument("--promote", default="",
                    help="comma-separated targets that keep the sheet's own "
                         "priority (1 -> P1 ...) whatever --tiers says")
    ap.add_argument("--reserve", default="",
                    help="comma-separated targets that hold a fixed slot in "
                         "the plan (implies --promote for them)")
    ap.add_argument("--api", help="API base URL (omit with --dry-run)")
    ap.add_argument("--key", default=os.environ.get("MAGNETS_API_KEY"),
                    help="bearer key, default $MAGNETS_API_KEY (keeps it off "
                         "the command line); its program owns the targets")
    ap.add_argument("--replace", action="store_true",
                    help="after posting, withdraw targets an earlier import "
                         "posted that are no longer on the sheet")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would be posted; post nothing")
    ap.add_argument("--json", action="store_true",
                    help="with --dry-run, print the items as JSON")
    ap.add_argument("--list-sheets", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.list_sheets:
        import pandas as pd
        for s in pd.ExcelFile(_workbook_path(args.source)).sheet_names:
            print(repr(s))
        return 0

    df, tab = read_table(args.source, args.sheet)
    promote = [p for p in args.promote.split(",") if p.strip()]
    reserve = [p for p in args.reserve.split(",") if p.strip()]
    items, warnings = rows_to_items(df, args.instrument, args.tiers, promote,
                                    reserve)
    on_sheet = {_key(i["name"]) for i in items}
    for flag, names in (("--promote", promote), ("--reserve", reserve)):
        unknown = [p for p in names if _key(p) not in on_sheet]
        if unknown:
            logger.error("%s names not on the sheet: %s", flag, ", ".join(unknown))
            return 2
    for w in warnings:
        logger.warning("%s", w)
    logger.info("%d target(s) on tab %r; tiers %s%s%s", len(items), tab,
                args.tiers, f", promoted: {', '.join(promote)}" if promote else "",
                f", reserved: {', '.join(reserve)}" if reserve else "")

    queued = []
    if args.api and args.key:
        queued = _request("GET", args.api, args.key, "/v1/targets")
    hit = clashes(items, queued)
    for name, t in hit.items():
        logger.warning("%s: same position as queued %s (%s); skipped, so the "
                       "queue keeps that entry as it is", name, t.get("name"),
                       t.get("priority"))
    post = [i for i in items if i["name"] not in hit]

    print(review_table(post))
    if args.dry_run:
        if args.json:
            print(json.dumps(post, indent=2))
        if not (args.api and args.key):
            logger.info("dry run without --api and a key: positions were not "
                        "checked against the queue")
        return 0
    if not (args.api and args.key):
        logger.error("--api and a key ($MAGNETS_API_KEY or --key) are needed "
                     "without --dry-run")
        return 2

    body = [{k: v for k, v in i.items() if k != "sheet_priority"} for i in post]
    results = _request("POST", args.api, args.key, "/v1/targets", body)
    ok = [r for r in results if r.get("status") == "ok"]
    for item, r in zip(post, results):
        if r.get("status") != "ok":
            logger.warning("rejected %s: %s", item["name"], r.get("error"))
        elif r.get("shared_with"):
            logger.info("%s is also queued by %s", item["name"],
                        ", ".join(r["shared_with"]))
    logger.info("posted %d/%d", len(ok), len(post))

    withdrawn = []
    if args.replace:
        if len(ok) != len(post):
            logger.warning("--replace: nothing withdrawn, because %d row(s) "
                           "were rejected", len(post) - len(ok))
        else:
            for t in stale(queued, [r["id"] for r in ok], args.instrument):
                _request("DELETE", args.api, args.key, f"/v1/targets/{t['id']}")
                withdrawn.append(t.get("name") or str(t["id"]))
            logger.info("--replace: withdrew %d earlier import(s) no longer "
                        "on the sheet%s", len(withdrawn),
                        (": " + ", ".join(withdrawn)) if withdrawn else "")
    print(json.dumps({"posted": len(ok), "total": len(post),
                      "skipped": sorted(hit), "withdrawn": withdrawn}))
    return 0 if len(ok) == len(post) else 1


if __name__ == "__main__":
    raise SystemExit(main())
