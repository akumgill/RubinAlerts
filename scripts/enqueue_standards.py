#!/usr/bin/env python
"""Enqueue spectrophotometric standards as airmass-binned pseudo-targets.

Standards are calibration measurements AT a specific airmass, so each standard
is submitted once per airmass bin as a pseudo-target named
``<name>@am<lo>-<hi>`` (e.g. ``GD71@am1.0-1.3``) carrying that bin as its
[airmass_min, airmass_max] hard scheduling range (stamped #5). The queue's
coordinate dedupe keeps bins distinct (dedup is per airmass-range spec), and
re-running the script upserts rather than duplicates.

Input: a CSV (or JSON list) of standards with columns/keys
  name, ra, dec, mag[, exposure_minutes]
(ra/dec in decimal degrees). See ref/standards_example.csv.

Usage:
  # the nightly case: one or two RA-appropriate standards, three airmass bins
  python scripts/enqueue_standards.py ref/boyd2025_wdfs_standards.csv \
      --names GD71,GD153 --api http://localhost:8000 --key <bearer> \
      --exposure-minutes 6
  # custom bins / tier:
  ... --bins 1.0-1.2,1.2-1.5,1.5-1.74 --priority P2 --dry-run

The program charged is whichever the --key resolves to. Exposure is required
by the queue API: give --exposure-minutes or a per-row exposure_minutes
column. The actual standards list arrives later — this script is the
ingestion vehicle.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import urllib.request

logger = logging.getLogger(__name__)

# Top edge 1.74: the LLAMAS ADC compensates down to 35 deg elevation
# ("Operating LLAMAS" v1.1.0); operations stop at 2.0 (+30 deg). The old
# 1.7-2.3 bin was half unobservable.
DEFAULT_BINS = "1.0-1.2,1.2-1.5,1.5-1.74"


def parse_bins(spec: str) -> list[tuple[float, float]]:
    """'1.0-1.3,1.3-1.7' -> [(1.0, 1.3), (1.3, 1.7)]; validated."""
    bins = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo_s, hi_s = part.split("-")
        lo, hi = float(lo_s), float(hi_s)
        if not (1.0 <= lo < hi):
            raise ValueError(f"bad airmass bin {part!r}: need 1.0 <= lo < hi")
        bins.append((lo, hi))
    if not bins:
        raise ValueError("no airmass bins given")
    return bins


def load_standards(path: str) -> list[dict]:
    """CSV (name, ra, dec, mag[, exposure_minutes]) or a JSON list of dicts.

    Leading ``#`` comment lines and blank lines are skipped — the shipped
    catalogues carry a provenance header (see
    ref/boyd2025_wdfs_standards.csv), and DictReader would otherwise take the
    first comment line as the field names.
    """
    if path.lower().endswith(".json"):
        with open(path) as f:
            rows = json.load(f)
    else:
        with open(path, newline="") as f:
            lines = [ln for ln in f
                     if ln.strip() and not ln.lstrip().startswith("#")]
        rows = list(csv.DictReader(lines))
    out = []
    for r in rows:
        out.append({
            "name": str(r["name"]).strip(),
            "ra": float(r["ra"]), "dec": float(r["dec"]),
            "mag": float(r["mag"]) if r.get("mag") not in (None, "") else None,
            "exposure_minutes": (float(r["exposure_minutes"])
                                 if r.get("exposure_minutes") not in (None, "")
                                 else None),
        })
    return out


def select_names(standards: list[dict], spec: str | None) -> list[dict]:
    """Keep only the named standards, in the order given on the command line.

    The nightly workflow is "pick one or two RA-appropriate standards", not
    "enqueue the whole catalogue" — a 35-object catalogue times 3 airmass bins
    would be 105 pseudo-targets. Matching is case-insensitive; an unknown name
    is an error rather than a silent omission.
    """
    if not spec:
        return standards
    by_name = {s["name"].upper(): s for s in standards}
    wanted, missing = [], []
    for raw in spec.split(","):
        name = raw.strip()
        if not name:
            continue
        std = by_name.get(name.upper())
        if std is None:
            missing.append(name)
        else:
            wanted.append(std)
    if missing:
        raise ValueError(
            f"unknown standard(s) {', '.join(missing)} — catalogue has: "
            f"{', '.join(s['name'] for s in standards)}")
    if not wanted:
        raise ValueError("--names matched nothing")
    return wanted


def _amfmt(x: float) -> str:
    """Compact airmass label that always keeps a decimal point: 1.0, 1.3, 2.35."""
    s = f"{x:g}"
    return s if "." in s else s + ".0"


def pseudo_name(name: str, lo: float, hi: float) -> str:
    """GD71 + (1.0, 1.3) -> 'GD71@am1.0-1.3' (the queue entry's identity)."""
    return f"{name}@am{_amfmt(lo)}-{_amfmt(hi)}"


def build_pseudo_targets(standards: list[dict],
                         bins: list[tuple[float, float]],
                         priority: str = "P1",
                         exposure_minutes: float | None = None,
                         instrument: str = "LLAMAS",
                         band: str = "G",
                         reserved: bool = True) -> list[dict]:
    """One POST /v1/targets item per standard per airmass bin, each holding a
    reserved slot by default (see the note in main)."""
    items = []
    for std in standards:
        exp = std.get("exposure_minutes") or exposure_minutes
        if exp is None or not math.isfinite(exp):
            raise ValueError(
                f"{std['name']}: no exposure — give --exposure-minutes or an "
                f"exposure_minutes column (the queue requires one)")
        for lo, hi in bins:
            items.append({
                "name": pseudo_name(std["name"], lo, hi),
                "ra": std["ra"], "dec": std["dec"],
                "mag": std.get("mag"),
                # The shipped Boyd catalogue quotes Gaia DR3 G, not V. Saying
                # so matters downstream: the observing request prints the band
                # beside the number, and "V mag = 18.7" for a Gaia G magnitude
                # is a wrong statement in a document an observer acts on.
                "band": band,
                "priority": priority,
                "reserved": bool(reserved),
                "instrument": instrument,
                "exposure_minutes": float(exp),
                "airmass_min": lo, "airmass_max": hi,
                "notes": f"spectrophotometric standard {std['name']}, "
                         f"airmass bin {lo:g}-{hi:g}",
            })
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("standards", help="CSV/JSON of standards (name, ra, dec, mag)")
    ap.add_argument("--api", required=True, help="API base URL")
    ap.add_argument("--key", default=os.environ.get("MAGNETS_API_KEY"),
                    help="bearer key — its program owns the pseudo-targets "
                         "(default: $MAGNETS_API_KEY)")
    ap.add_argument("--names", default=None,
                    help="comma-separated subset to enqueue (e.g. GD71,GD153); "
                         "default: the whole file")
    ap.add_argument("--bins", default=DEFAULT_BINS,
                    help=f"comma-separated lo-hi airmass bins (default {DEFAULT_BINS})")
    # RESERVED BY DEFAULT, which is not the obvious choice and needs saying.
    # An airmass ladder is a MULTI-POINT measurement: two legs of the same star
    # give an extinction curve, one leg gives only a flux-calibration visit.
    # Unreserved, the legs compete independently against science and the
    # scheduler will happily take one and drop the other: verified on the
    # 2026-11-14 night, where the 1.7-2.3 leg lost to science and the ladder
    # silently produced nothing. A reserved slot books every leg before the
    # greedy fill, so the ladder survives as a unit; it cost 0.17 h of science
    # on that night. Until Dec 14 the reservation came from tier P0, which now
    # means an interrupt (a target of opportunity); a standard is P1, reserved.
    ap.add_argument("--priority", default="P1",
                    help="queue tier (default P1; every leg is reserved anyway)")
    ap.add_argument("--no-reserve", action="store_true",
                    help="do NOT reserve the legs (they then compete with "
                         "science and a ladder can lose a leg; see the source)")
    ap.add_argument("--instrument", default="LLAMAS")
    ap.add_argument("--band", default="G",
                    help="photometric band the catalogue's mag is in "
                         "(default G — ref/boyd2025_wdfs_standards.csv is Gaia DR3 G)")
    ap.add_argument("--exposure-minutes", type=float, default=None,
                    help="per-visit exposure when the CSV has no column")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the submission items without POSTing")
    args = ap.parse_args(argv)
    if not args.key and not args.dry_run:
        ap.error("give --key or set MAGNETS_API_KEY")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    items = build_pseudo_targets(select_names(load_standards(args.standards),
                                              args.names),
                                 parse_bins(args.bins),
                                 priority=args.priority,
                                 exposure_minutes=args.exposure_minutes,
                                 instrument=args.instrument,
                                 band=args.band,
                                 reserved=not args.no_reserve)
    if args.dry_run:
        print(json.dumps(items, indent=2))
        return 0

    req = urllib.request.Request(
        args.api.rstrip("/") + "/v1/targets",
        data=json.dumps(items).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {args.key}"},
        method="POST")
    with urllib.request.urlopen(req) as resp:
        results = json.loads(resp.read())
    n_ok = sum(1 for r in results if r.get("status") == "ok")
    for r in results:
        if r.get("status") != "ok":
            logger.warning("rejected: %s", r)
    logger.info("enqueued %d/%d standard pseudo-targets", n_ok, len(items))
    print(json.dumps({"ok": n_ok, "total": len(items)}))
    return 0 if n_ok == len(items) else 1


if __name__ == "__main__":
    raise SystemExit(main())
