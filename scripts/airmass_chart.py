#!/usr/bin/env python
"""Airmass chart of a night's plan: each visit's airmass during its own slot.

A thick line is the visit as planned; a thin line of the same colour is the
same target over the whole night, so a target taken far from its best shows
at a glance. WDFS legs are grey, a target another group asked for is red,
the planner's bright standards are black dots. Made from the same plan answer
as the run sheet (write_run_sheet calls it), so the chart and the table
always show the same night.

    python scripts/airmass_chart.py plan.json --date 2026-12-15 --out Airmass.png

Needs matplotlib, which prod does not install; the run sheet is built on a
laptop, and skips the chart with a warning when matplotlib is missing.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

logger = logging.getLogger(__name__)

STYLE = os.path.join(_HERE, "mplstyle.txt")
STEP_MIN = 2.0          # sample every 2 min, as in Conor's charts


def _hours(hhmm: str) -> float:
    """'01:12' -> hours from UT midnight inside the night ('23:40' -> -0.33)."""
    h, m = str(hhmm).strip()[:5].split(":")
    v = int(h) + int(m) / 60.0
    return v - 24.0 if v > 15 else v


def _tex(s: str, usetex: bool) -> str:
    if not usetex:
        return s
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                 ("&", r"\&"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def _short(name: str) -> str:
    """The GUI's catalogue name, without the WDFS airmass-bin suffix."""
    from orchestrator.obsfiles import catalog_name
    return catalog_name(name.split("@")[0])


def tracks(plan: dict, step_min: float = STEP_MIN) -> list:
    """One dict per timed visit: name, kind, slot (t0, t1 in hours), and the
    airmass over the slot and over the whole night."""
    import numpy as np
    import astropy.units as u
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time
    from orchestrator.config import LLAMAS_CONFIG

    midnight = Time(f"{plan['date']}T00:00:00") + 1 * u.day
    tw0, tw1 = _hours(plan["twilight_start"]), _hours(plan["twilight_end"])
    night = np.arange(tw0, tw1 + 1e-9, step_min / 60.0)
    site = LLAMAS_CONFIG.location

    def airmass(ra, dec, hrs):
        alt = SkyCoord(ra * u.deg, dec * u.deg).transform_to(
            AltAz(obstime=midnight + hrs * u.hour, location=site)).alt.deg
        return 1.0 / np.sin(np.radians(np.clip(alt, 1.0, 90.0)))

    out = []
    for e in plan.get("timeline", []):
        if e.get("ra") is None or e.get("dec") is None:
            continue
        start, _, end = str(e.get("utc") or "").partition("-")
        if not start or ":" not in start:
            continue
        t0 = _hours(start)
        t1 = _hours(end) if end else t0 + 1 / 60.0
        if t1 <= t0:
            t1 = t0 + 1 / 60.0
        slot = np.append(np.arange(t0, t1, step_min / 60.0), t1)
        kind = ("wdfs" if "@am" in e["target"]
                else "asked" if "requested_by" in e else "science")
        out.append({"name": _short(e["target"]), "kind": kind,
                    "t0": t0, "t1": t1,
                    "slot_t": slot, "slot_x": airmass(e["ra"], e["dec"], slot),
                    "night_t": night, "night_x": airmass(e["ra"], e["dec"], night)})
    for s in plan.get("standards") or []:
        if s.get("role") == "mid" and s.get("utc") and s.get("ra") is not None:
            t = _hours(s["utc"])
            x = airmass(s["ra"], s["dec"], np.array([t]))
            out.append({"name": _short(s["name"]), "kind": "standard",
                        "t0": t, "t1": t, "slot_t": np.array([t]), "slot_x": x,
                        "night_t": None, "night_x": None})
    return out


def plot_night(plan: dict, out_path: str, title: str = None) -> str | None:
    """Write the chart to out_path (.png or .pdf). Returns the path, or None
    when matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib not installed: no airmass chart")
        return None
    from orchestrator.config import LLAMAS_CONFIG

    # matplotlib logs a line per text label at INFO when usetex has no
    # matching sans-serif font; the run sheet logs at INFO
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    plt.style.use(STYLE)
    # the style sets usetex; keep it where LaTeX exists, otherwise turn off
    # only that
    usetex = bool(shutil.which("latex"))
    if not usetex:
        plt.rcParams["text.usetex"] = False

    rows = tracks(plan)
    tw0, tw1 = _hours(plan["twilight_start"]), _hours(plan["twilight_end"])
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.axvspan(tw0, tw1, color="C0", alpha=0.06, lw=0)
    for x in (tw0, tw1):
        ax.axvline(x, color="k", lw=1)
    limit = float(LLAMAS_CONFIG.max_airmass)
    ax.axhline(limit, color="k", ls=":", lw=1)
    ax.text(tw1 + 0.05, limit, _tex(f"limit {limit:g}", usetex), fontsize=8,
            va="center", ha="left")
    ax.axhline(2.0, color="k", ls="--", lw=1)

    colours, n = {}, 0
    for r in rows:
        if r["kind"] == "standard":
            ax.plot(r["slot_t"], r["slot_x"], "o", color="k", ms=4)
            ax.text(r["t0"], r["slot_x"][0] + 0.03, _tex(r["name"], usetex),
                    rotation=90, ha="center", va="top", fontsize=7)
            continue
        if r["kind"] == "wdfs":
            c = "0.55"
        elif r["kind"] == "asked":
            c = "C3"
        else:
            c = colours.get(r["name"])
            if c is None:
                c = colours[r["name"]] = f"C{n % 3}"
                n += 1
        if r["kind"] != "wdfs":
            ax.plot(r["night_t"], r["night_x"], "-", color=c, lw=0.6, alpha=0.35)
        ax.plot(r["slot_t"], r["slot_x"], "-", color=c, lw=2.5)
        ax.text(0.5 * (r["t0"] + r["t1"]), r["slot_x"].max() + 0.03,
                _tex(r["name"], usetex), rotation=90, ha="center", va="top",
                fontsize=7, color="C3" if r["kind"] == "asked" else "k")

    ax.set_ylim(2.1, 0.97)
    ax.set_xlim(tw0 - 0.4, tw1 + 0.4)
    first, last = int(np.floor(tw0 - 0.4)), int(np.ceil(tw1 + 0.4))
    ticks = list(range(first, last + 1))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{h % 24:02d}:00" for h in ticks])
    tz = plan.get("tz_offset") or "UTC-3"
    off = re.sub(r"[^\d-]", "", tz) or "-3"
    ax.set_xlabel(_tex(f"UT (Chile = UT {off[0] if off.startswith('-') else '+'} "
                       f"{off.lstrip('-')} h)", usetex))
    ax.set_ylabel("Airmass")
    # altitude on the right, as in Conor's charts: the main axis's own right
    # ticks would read as altitude, so only the twin draws there
    ax.tick_params(axis="y", which="both", right=False)
    alts = [90, 60, 50, 40, 30]
    twin = ax.twinx()
    twin.set_ylim(ax.get_ylim())
    twin.set_yticks([1.0 / np.sin(np.radians(a)) for a in alts])
    twin.set_yticklabels([str(a) for a in alts])
    twin.minorticks_off()
    twin.set_ylabel("Altitude [deg]")
    n_vis = sum(r["kind"] != "standard" for r in rows)
    ax.set_title(_tex(title or f"Airmass, night of {plan['date']} "
                      f"({n_vis} visits; thin line: the same target all night)",
                      usetex), fontsize=11)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plan", help="a plan answer (/v1/plan/preview) as JSON")
    ap.add_argument("--out", required=True, help=".png or .pdf")
    ap.add_argument("--title")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with open(args.plan) as f:
        plan = json.load(f)
    return 0 if plot_night(plan, args.out, args.title) else 1


if __name__ == "__main__":
    sys.exit(main())
