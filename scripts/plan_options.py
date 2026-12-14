#!/usr/bin/env python
"""Schedule one night under several observing choices, offline, and tabulate.

The site's plan comes from its queue: tabletop_night stages the science picks
(and warm-ups) from a night's candidates.csv, enqueue_standards adds the WDFS
airmass legs, and the planner bridge hands the queue to run_nightly. This
script builds the same queue in memory and runs the planner once per option,
so a PI decision (readout, sub-exposures, standards, warm-ups, a ZTF floor)
can be made from the schedules it produces rather than from arithmetic.

Usage:
  python scripts/plan_options.py --night-dir nights/dec15_replay/ut20261215 \\
      --date 2026-12-15 --standards WDFS0238-36,WDFS0956-38 --out options.md
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import importlib.util
import io
import logging
import math
import os
import sys
import tempfile
from types import SimpleNamespace

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
logger = logging.getLogger(__name__)


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_REPO, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclasses.dataclass
class Option:
    label: str
    sub_exposures: int = 3
    readout_seconds: float = None   # None = LLAMASConfig's (67 s, the GUI's)
    std_minutes: float = 10.0
    mid_standard: bool = True
    warmups: int = 1                 # staged: one, nearest peak (Dec 14)
    min_ztf: int = 0


def queue_rows(night_dir, date, top, standards, bins, opt, config, exclude=()):
    tt = _load("tabletop_night")
    es = _load("enqueue_standards")
    items = tt.build_items(night_dir, date, top, config, min_ztf=opt.min_ztf,
                           warmups=opt.warmups > 0, exclude=exclude,
                           max_warmups=opt.warmups)
    if standards:
        stds = es.select_names(es.load_standards(os.path.join(
            _REPO, "ref", "boyd2025_wdfs_standards.csv")), standards)
        items += es.build_pseudo_targets(stds, es.parse_bins(bins),
                                         priority="P1",
                                         exposure_minutes=opt.std_minutes)
    return items


def materialize(items, path):
    """The planner bridge's CSV (api.scheduler_bridge._materialize_csv)."""
    from api.scheduler_bridge import _TIER_MAP, _keywords_for, _is_reserved
    cols = ["name", "ra", "dec", "priority", "mag", "redshift", "exposure",
            "program", "keywords", "notes", "airmass_min", "airmass_max"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for it in items:
            pri = _TIER_MAP.get(it["priority"], (3, False))[0]
            mandatory = _is_reserved(SimpleNamespace(
                priority=it["priority"], reserved=it.get("reserved", False)))
            w.writerow({
                "name": it["name"], "ra": f"{it['ra']:.6f}",
                "dec": f"{it['dec']:.6f}", "priority": pri,
                "mag": "" if it.get("mag") is None else f"{it['mag']:.3f}",
                "redshift": "", "exposure": f"{it['exposure_minutes']:.1f}",
                "program": "CfA-Stubbs",
                "keywords": _keywords_for(SimpleNamespace(
                    notes=it.get("notes", "")), mandatory),
                "notes": it.get("notes", ""),
                "airmass_min": it.get("airmass_min", ""),
                "airmass_max": it.get("airmass_max", ""),
            })


def run_option(night_dir, date, top, standards, bins, opt, exclude=()):
    from orchestrator.config import LLAMASConfig
    from orchestrator.run_nightly import run_nightly
    from api.scheduler_bridge import night_length_for, _moon_phase_for
    kw = ({} if opt.readout_seconds is None
          else {"readout_seconds": opt.readout_seconds})
    cfg = LLAMASConfig(sub_exposures=opt.sub_exposures, **kw)
    if not opt.mid_standard:
        cfg.standard_interleave_hours = 0.0
    items = queue_rows(night_dir, date, top, standards, bins, opt, cfg, exclude)
    kind = {}
    for it in items:
        n = it["notes"]
        kind[it["name"]] = ("standard" if "@am" in it["name"] else
                            "warmup" if n.startswith("warm-up") else
                            "ztf" if "ZTF slot" in n else "science")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "queue.csv")
        materialize(items, path)
        with contextlib.redirect_stdout(io.StringIO()):
            plan = run_nightly(
                date=date, candidates_path=path,
                allocations_path=os.path.join(
                    _REPO, "ref", "allocations_LLAMAS_2026B.yaml"),
                moon_phase=_moon_phase_for(date), output_dir=tmp,
                from_rubinalerts=False, config=cfg,
                night_length=night_length_for(date, "LLAMAS"),
                target_ledger_path=os.path.join(tmp, "ledger.json"))
    rows = []
    for e in plan.scheduled:
        rows.append((e.target.name, kind.get(e.target.name, "?"),
                     e.start.datetime.strftime("%H:%M"),
                     e.end.datetime.strftime("%H:%M"),
                     f"{e.n_exp}x{e.exp_sec}s"))
    mids = [m.get("name") for m in (plan.standards_mid or [])]
    return rows, mids, items


def _survey_map(night_dir):
    import pandas as pd
    tt = _load("tabletop_night")
    df = pd.read_csv(os.path.join(night_dir, "candidates.csv"))
    return {tt.target_name(r): ("Rubin" if tt._is_rubin(r) else "ZTF")
            for _, r in df.iterrows()}


DEFAULT_OPTIONS = [
    Option("As planned before: 3x200 s, fast readout (no readout cost)",
           readout_seconds=0.0),
    Option("3x200 s, slow readout (science mode, 67 s reads)"),
    Option("2x300 s slow", sub_exposures=2),
    Option("1x600 s slow", sub_exposures=1),
    Option("3x200 s slow, WDFS visits 5 min", std_minutes=5.0),
    Option("3x200 s slow, no mid-night bright standard", mid_standard=False),
    Option("3x200 s slow, 3 warm-ups (the Dec 13 staging)", warmups=3),
    Option("3x200 s slow, 2 warm-ups", warmups=2),
    Option("3x200 s slow, no warm-ups", warmups=0),
    Option("2x300 s slow, WDFS 5 min, no mid-night std, no warm-ups",
           sub_exposures=2, std_minutes=5.0, mid_standard=False, warmups=0),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--night-dir", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--standards", default="WDFS0238-36,WDFS0956-38")
    ap.add_argument("--bins", default="1.0-1.2,1.5-1.74")
    ap.add_argument("--out", default=None, help="write a Markdown table here")
    ap.add_argument("--exclude", default="",
                    help="comma-separated names to leave out (as tabletop_night)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    survey = _survey_map(args.night_dir)
    base_names = None
    lines = ["| Option | SNe (Rubin / ZTF) | Warm-ups | WDFS legs | "
             "Mid-night bright std | Science ends | Dropped vs row 2 | Added vs row 2 |",
             "|---|---|---|---|---|---|---|---|"]
    detail = []
    for i, opt in enumerate(DEFAULT_OPTIONS):
        rows, mids, _ = run_option(args.night_dir, args.date, args.top,
                                   args.standards, args.bins, opt,
                                   exclude=[n for n in args.exclude.split(",")
                                            if n.strip()])
        sci = [r for r in rows if r[1] in ("science", "ztf")]
        n_r = sum(1 for r in sci if survey.get(r[0]) == "Rubin")
        n_wu = sum(1 for r in rows if r[1] == "warmup")
        n_std = sum(1 for r in rows if r[1] == "standard")
        names = {r[0] for r in sci}
        if i == 1:
            base_names = names
        dropped = sorted(base_names - names) if base_names and i > 1 else []
        added = sorted(names - base_names) if base_names and i > 1 else []
        lines.append(
            f"| {opt.label} | {len(sci)} ({n_r} / {len(sci) - n_r}) | {n_wu} "
            f"| {n_std} | {', '.join(mids) or 'none'} | "
            f"{max((r[3] for r in rows), default='-')} | "
            f"{', '.join(dropped) or '-'} | {', '.join(added) or '-'} |")
        detail.append((opt.label, rows))
    out = "\n".join(lines)
    out += "\n\n" + "\n\n".join(
        f"**{lab}**\n\n" + "\n".join(f"- {a}-{b} {n} ({k}, {x})"
                                     for n, k, a, b, x in rows)
        for lab, rows in detail)
    print(out)
    if args.out:
        with open(args.out, "w") as f:
            f.write(out + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
