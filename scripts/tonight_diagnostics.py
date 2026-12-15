"""Standalone diagnostic plots for a night's plan (not part of the site).

  python scripts/tonight_diagnostics.py --plan-json PLAN.json \
      --candidates nights/.../candidates.csv --out-dir DIR \
      [--pre-dark pre_dark.yaml] [--label "Plan 1"]

Writes, from the plan as the run sheet shows it (frames snapped, twilight
row added):
  SkyMap_<date>.png/.pdf    RA and Dec of every visit, coloured by start
                            time (UT); the order of the night as a path;
                            backups as open circles; the moon until it sets.
  ZMag_<date>.png/.pdf      our SNe: catalogue redshift (TNS spec-z, NED
                            host z, Legacy photo-z) against the r magnitude
                            expected tonight; SNe with no catalogue z in a
                            strip on the left; all ranked candidates in grey.
Uses scripts/mplstyle.txt (Akum's style).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

STYLE = os.path.join(_HERE, "mplstyle.txt")
SCHED = "#1f77b4"        # our SNe tonight (filled) and their backups (open)
POOL = "#c4c4c4"         # every ranked candidate
GREY = "#555555"
M_IA = -19.3             # SN Ia peak, for the reference line only
SPEC_Z = {"tns_specz": "TNS spec-z", "ned_host": "NED host z"}
PHOT_Z = {"legacy_photz": "Legacy photo-z"}
LCO_LAT = -29.0146


def _hours(hhmm: str) -> float:
    h, m = hhmm.split(":")
    return int(h) + int(m) / 60.0


def _tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                 ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def short(name: str) -> str:
    """'AT 2026akll' -> 'akll'; calibrators by star; others as given."""
    n = name.split("@")[0]
    for p in ("AT 2026", "SN 2026"):
        if n.startswith(p):
            return n[len(p):]
    return n


def ra_x(ra_deg: float) -> float:
    """RA in hours for the map's x axis, wrapped so 18-24 h sits left of
    0 h (west of the night's targets: the moon tonight is at ~22-23 h)."""
    h = (ra_deg / 15.0) % 24.0
    return h - 24.0 if h >= 18.0 else h


def is_calibrator(name: str) -> bool:
    return name.startswith(("BB0", "WDFS"))


def night_plan(plan_json: str, pre_dark: str | None) -> dict:
    import run_sheet as rs
    plan = json.load(open(plan_json))
    return rs.snap_frames(rs.add_pre_dark(plan, pre_dark) if pre_dark else plan)


def load_candidates(path: str):
    import pandas as pd
    from orchestrator.config import LLAMAS_CONFIG
    from tabletop_night import fade
    c = pd.read_csv(path, dtype={"diaObjectId": str, "object_id": str})
    c["mag_tonight"] = [fade(p, d, LLAMAS_CONFIG)
                        if isinstance(d, float) and math.isfinite(d) else p
                        for p, d in zip(c["peak_mag"], c["delta_t"])]
    keys = {}
    for i, r in c.iterrows():
        for k in (r.get("tns_name"), r.get("diaObjectId"), r.get("object_id")):
            if isinstance(k, str) and k:
                keys[k] = i
    return c, keys


def sky_map(plan: dict, out_stem: str, label: str, date: str) -> list:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from astropy.coordinates import EarthLocation, get_body, AltAz
    from astropy.time import Time
    import astropy.units as u

    tl = [e for e in plan["timeline"] if e.get("target") and e.get("utc")]
    t0 = [_hours(e["utc"].split("-")[0]) for e in tl]
    ra = np.array([ra_x(e["ra"]) for e in tl])
    dec = np.array([e["dec"] for e in tl])
    cmap = LinearSegmentedColormap.from_list(
        "night", plt.cm.Blues(np.linspace(0.35, 1.0, 256)))
    norm = Normalize(min(t0), max(t0))

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    # backups (ours and requests): open circles, no labels
    ob = [o for o in plan.get("overflow", [])
          if o.get("ra") is not None and not is_calibrator(o["target"])]
    if ob:
        ax.scatter([ra_x(o["ra"]) for o in ob], [o["dec"] for o in ob], s=28,
                   facecolors="none", edgecolors=GREY, linewidths=0.8,
                   label="backups", zorder=2)
    # the order of the night
    ax.plot(ra, dec, color=POOL, lw=0.8, zorder=1)
    # the moon, while it is up (it moves ~2 deg before it sets: one marker)
    loc = EarthLocation.of_site("Las Campanas Observatory")
    day = Time(date) + 1 * u.day
    hs = np.arange(math.floor(min(t0)) * 60, 9 * 60 + 1) / 60.0   # 1-min grid
    ts = day + hs * u.hour
    moon = get_body("moon", ts, loc)
    up = moon.transform_to(AltAz(obstime=ts, location=loc)).alt.deg >= 0
    down = np.nonzero(~up)[0]
    mset = hs[down[0]] if len(down) and up[0] else None
    sel = up if up.any() else np.zeros_like(up)
    mra = [ra_x(d) for d in moon.ra.deg[sel]]
    mdec = list(moon.dec.deg[sel])
    if mra:
        mx, my = float(np.mean(mra)), float(np.mean(mdec))
        ax.scatter([mx], [my], marker="o", s=70, color=GREY, zorder=2,
                   label="moon")
        txt = ("moon, up until %02d:%02d" % (int(mset), round(60 * (mset % 1)) % 60)
               if mset is not None else "moon, up all night")
        ax.annotate(txt, (mx, my), xytext=(-8, 6), textcoords="offset points",
                    fontsize=8, color=GREY, ha="right")
        mra = [mx]
    ax.axhline(LCO_LAT, ls=":", color=GREY, lw=0.8)
    ax.text(11.9, LCO_LAT + 1.2, "zenith (Dec $-29$)", fontsize=8, color=GREY,
            ha="left")

    # visit numbers are the run sheet's # column (its timeline order)
    num = list(range(1, len(tl) + 1))
    # calibrators: one star per star, all its visit numbers in the label
    cal = {}
    for e, t, k in zip(tl, t0, num):
        if is_calibrator(e["target"]):
            cal.setdefault(short(e["target"]), []).append((e, t, k))
    for i, (n, vs) in enumerate(cal.items()):
        e = vs[0][0]
        ax.scatter([ra_x(e["ra"])], [e["dec"]], marker="*", s=200,
                   color="#e6e6e6", edgecolors="k", linewidths=0.6, zorder=4)
        ks = ", ".join(str(k) for _, _, k in vs)
        ax.annotate(r"\textbf{%s}\ \ %s" % (ks, _tex(n)), (ra_x(e["ra"]), e["dec"]),
                    xytext=(10, -14 if i % 2 else 8),
                    textcoords="offset points", fontsize=8)

    # science and requests: coloured by start time, labelled name + UT
    off = {"amom": (-8, -14, "right"), "2025amlc": (8, -12, "left"),
           "amnp": (8, 4, "left"), "alag": (8, 4, "left"),
           "akll": (8, 4, "left")}
    sc = None
    for e, t, k in zip(tl, t0, num):
        if is_calibrator(e["target"]):
            continue
        n = short(e["target"])
        sc = ax.scatter([ra_x(e["ra"])], [e["dec"]], s=90, c=[t], cmap=cmap,
                        norm=norm, edgecolors="k", linewidths=0.6, zorder=5,
                        marker="D" if not e["target"].startswith(("AT", "SN"))
                        else "o")
        dx, dy, ha = off.get(n, (8, 4, "left"))
        ax.annotate(r"\textbf{%d}\ \ %s" % (k, _tex(f"{n} {e['utc'].split('-')[0]}")),
                    (ra_x(e["ra"]), e["dec"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9, ha=ha, zorder=6)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                      pad=0.02)
    ticks = np.arange(math.ceil(min(t0)), math.floor(max(t0)) + 1)
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{int(h):02d}:00" for h in ticks])
    cb.set_label("start (UT)")
    # legend entries for the marker shapes
    ax.scatter([], [], s=70, marker="o", color=SCHED, edgecolors="k",
               linewidths=0.6, label="our SNe")
    ax.scatter([], [], s=70, marker="D", color=SCHED, edgecolors="k",
               linewidths=0.6, label="requests")
    ax.scatter([], [], s=160, marker="*", color="#e6e6e6", edgecolors="k",
               linewidths=0.6, label="calibration stars (every visit number)")
    lo = min([-0.5] + [x - 0.8 for x in list(ra) + mra])
    ax.set_xlim(12.5, lo)
    ax.set_ylim(-60, 30)
    xt = list(range(12, int(math.floor(lo)), -2))
    ax.set_xticks(xt)
    ax.set_xticklabels([str(int(x % 24)) for x in xt])
    ax.set_xlabel("RA (h)")
    ax.set_ylabel("Dec (deg)")
    ax.set_title(_tex(f"{label}, night of {date}: bold numbers are the run "
                      "sheet's visit order (the grey line joins them)"),
                 fontsize=11)
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, out_stem)


def z_mag(plan: dict, cand, keys: dict, out_stem: str, label: str) -> list:
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.cosmology import Planck18

    ours = []
    for e, kind in ([(e, "tonight") for e in plan["timeline"]]
                    + [(o, "backup") for o in plan.get("overflow", [])]):
        n = e.get("target", "")
        if is_calibrator(n) or n not in keys:
            continue                      # requests and stars: not ours
        r = cand.loc[keys[n]]
        z = r.get("z_best")
        mag = e.get("mag")
        mag = float(mag) if mag is not None else float(r["mag_tonight"])
        ours.append(dict(name=short(n), kind=kind, mag=mag,
                         z=float(z) if isinstance(z, float) and math.isfinite(z) else None,
                         src=r.get("z_source"), zerr=r.get("z_phot_err")))

    fig, (axn, ax) = plt.subplots(
        1, 2, sharey=True, figsize=(9.5, 5.8),
        gridspec_kw={"width_ratios": [1.4, 6], "wspace": 0.05})
    pool = cand[np.isfinite(cand["z_best"])]
    ax.scatter(pool["z_best"], pool["mag_tonight"], s=12, color=POOL,
               zorder=1, label=f"all ranked candidates with a z ({len(pool)})")
    zz = np.linspace(0.01, 0.2, 200)
    ax.plot(zz, M_IA + Planck18.distmod(zz).value, ls="--", color=GREY,
            lw=1.0, zorder=1, label=r"SN Ia at peak, $M=-19.3$ (no K-corr.)")
    for a in (ax, axn):
        a.axhline(20.0, ls=":", color=GREY, lw=0.8)
    ax.text(0.198, 19.93, "S/N 30 brighter, $\\sim$10 fainter", fontsize=8,
            color=GREY, ha="right", va="bottom")

    nz = [o for o in ours if o["z"] is None]
    for i, o in enumerate(sorted(nz, key=lambda o: (o["kind"], o["mag"]))):
        x = 0.72 + 0.16 * (i % 2) if o["kind"] == "backup" else 0.2
        filled = o["kind"] == "tonight"
        axn.scatter([x], [o["mag"]], s=60 if filled else 34,
                    facecolors=SCHED if filled else "none", edgecolors=SCHED,
                    linewidths=1.0, zorder=3)
        if filled:
            axn.annotate(_tex(o["name"]), (x, o["mag"]), xytext=(6, -3),
                         textcoords="offset points", fontsize=8)
    for o in [o for o in ours if o["z"] is not None]:
        filled = o["kind"] == "tonight"
        phot = o["src"] in PHOT_Z
        if phot and isinstance(o["zerr"], float) and math.isfinite(o["zerr"]):
            ax.errorbar([o["z"]], [o["mag"]], xerr=[o["zerr"]], fmt="none",
                        ecolor=SCHED, lw=0.8, zorder=2)
        ax.scatter([o["z"]], [o["mag"]], s=60 if filled else 34,
                   marker="s" if phot else "o",
                   facecolors=SCHED if filled else "none", edgecolors=SCHED,
                   linewidths=1.0, zorder=3)
        if filled:
            ax.annotate(_tex(o["name"]), (o["z"], o["mag"]), xytext=(6, -3),
                        textcoords="offset points", fontsize=9)
    for m, fc, txt in (("o", SCHED, "ours, tonight"), ("o", "none", "ours, backup"),
                       ("s", "none", "photo-z (square)")):
        ax.scatter([], [], marker=m, s=40, facecolors=fc, edgecolors=SCHED,
                   label=txt)
    ax.set_xlim(0, 0.2)
    ax.set_xticks([0.05, 0.10, 0.15, 0.20])
    ax.set_ylim(20.9, 17.4)
    ax.set_xlabel("redshift (catalogue)")
    axn.set_ylabel("$r$ expected tonight (mag)")
    axn.set_xlim(0, 1)
    axn.set_xticks([0.5])
    axn.set_xticklabels(["no z"])
    n_t = sum(o["kind"] == "tonight" for o in ours)
    n_tz = sum(o["kind"] == "tonight" and o["z"] is not None for o in ours)
    ax.set_title(_tex(f"{label}: our SNe, {n_tz} of {n_t} tonight have a "
                      "catalogue z (spec-z or host photo-z)"), fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, out_stem)


def _save(fig, stem: str) -> list:
    import matplotlib.pyplot as plt
    out = []
    for ext in (".png", ".pdf"):
        fig.savefig(stem + ext)
        out.append(stem + ext)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan-json", required=True, help="saved plan preview")
    ap.add_argument("--candidates", required=True, help="the ranking's candidates.csv")
    ap.add_argument("--pre-dark", help="twilight rows, as for the run sheet")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--label", default="Tonight")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(STYLE)
    plan = night_plan(a.plan_json, a.pre_dark)
    date = plan.get("date") or "night"
    cand, keys = load_candidates(a.candidates)
    os.makedirs(a.out_dir, exist_ok=True)
    stem = date.replace("-", "")
    files = sky_map(plan, os.path.join(a.out_dir, f"SkyMap_{stem}"), a.label, date)
    files += z_mag(plan, cand, keys, os.path.join(a.out_dir, f"ZMag_{stem}"), a.label)
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
