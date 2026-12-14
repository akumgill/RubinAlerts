#!/usr/bin/env python
"""Rerun a night's selection with fresh photometry and compare it with the plan.

The Dec 15 to-do: on the day, rerun the selection with the newest photometry
and change the staged plan only for a clear reason (a TNS classification that
is not a SN Ia, or a target faded out of reach). This makes that one command
and one page. It reads and writes local files only; nothing goes to the site.

  python scripts/rerun_compare.py nights/dec15_cuts_stage --run
      reruns the selection for the stage's night into nights/<stage>_rerun/
      (about an hour), then compares
  python scripts/rerun_compare.py nights/dec15_cuts_stage \
      --rerun-dir nights/dec15_cuts_rerun/ut20261215
      compares a run that already exists

The stage folder is the one restage_prod.py uses: stage.yaml names the ranking
the plan was staged from (night_dir), the night (date) and the top N, and
prod_check/ holds the run sheet read back from the site, which says which
targets are scheduled and which are backups.

The report (compare.md in the rerun folder, also printed) has a verdict line,
then every target the plan holds (warm-up, scheduled, backups): its rank and
predicted r on the night, then and now, any new TNS type, and whether the
rerun dropped it; then the newcomers to the top N. A stage folder for the
rerun is written beside it, so restaging from it is one restage_prod.py run.

FIT LIMIT. Wide mode fits at most --fit-cap Rubin objects (300) and drops the
rest before any light curve is fetched. On the staged Dec 15 run 266 reached
that step. A Dec 14 run whose 30-day window began on Nov 14 had 1,013 and
dropped 713, among them two scheduled targets. A rerun for the same night has
the same window as the staged run, so the limit should not bind, but the rerun
raises it anyway (it costs nothing when it does not bind) and the report warns
if anything still went over it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import date as _date, datetime, timezone

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

RERUN_FIT_CAP = 2000
# The faintest science target the Dec 15 plan accepted (AT 2026ajis, r 23.0,
# 3 x 410 s). A scheduled target predicted fainter than this is out of reach.
FAINT_LIMIT = 23.0
# A target this much fainter than the staged prediction is worth a look.
FADE_FLAG = 0.5


# -- reading ---------------------------------------------------------------

def run_night_date(night_dir: str) -> _date:
    stamp = os.path.basename(os.path.normpath(night_dir)).replace("ut", "")
    return _date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))


def load_ranked(night_dir: str, target_date: str):
    """candidates.csv with name, key, predicted r on the target night and the
    staging rank (score_rate order without the warm-ups, as tabletop_night
    picks the top N)."""
    import pandas as pd
    from orchestrator.config import LLAMAS_CONFIG
    from tabletop_night import _is_warmup, _name_key, fade, target_name

    df = pd.read_csv(os.path.join(night_dir, "candidates.csv"),
                     dtype={"diaObjectId": str, "object_id": str})
    shift = (_date.fromisoformat(str(target_date))
             - run_night_date(night_dir)).days
    df["name"] = df.apply(target_name, axis=1)
    df["key"] = df["name"].map(_name_key)
    df["is_warmup"] = df.apply(_is_warmup, axis=1)

    def mag(row):
        peak, dt = row.get("peak_mag"), row.get("delta_t")
        if not (isinstance(peak, (int, float)) and math.isfinite(peak)):
            return float("nan")
        dt = float(dt) + shift if (isinstance(dt, (int, float))
                                   and math.isfinite(dt)) else float("nan")
        return fade(float(peak), dt, LLAMAS_CONFIG)

    df["r_night"] = df.apply(mag, axis=1)
    df["phase_night"] = pd.to_numeric(df.get("delta_t"), errors="coerce") + shift
    sci = df[~df["is_warmup"]].sort_values("score_rate", ascending=False)
    df["rank"] = float("nan")
    df.loc[sci.index, "rank"] = range(1, len(sci) + 1)
    return df


def plan_roles(run_sheet_md: str) -> dict:
    """{name key: 'warm-up' | 'scheduled' | 'backup'} from a run sheet's
    Markdown (scripts/run_sheet.py): the visit table's What column and the
    Backups table. Standards are left out."""
    from tabletop_night import _name_key
    roles, header, in_backups = {}, None, False
    for line in open(run_sheet_md):
        if line.startswith("**Backups**"):
            in_backups, header = True, None
            continue
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        row = dict(zip(header, cells))
        name = row.get("GUI name", "").replace("*", "").strip()
        if not name:
            continue
        what = row.get("What", "")
        if in_backups:
            roles.setdefault(_name_key(name), "backup")
        elif what.startswith("science"):
            roles[_name_key(name)] = "scheduled"
        elif what.startswith("warm-up"):
            roles[_name_key(name)] = "warm-up"
    return roles


def funnel_meta(night_dir: str) -> dict:
    try:
        return json.load(open(os.path.join(night_dir, "funnel.json")))
    except (OSError, ValueError):
        return {}


def over_cap(funnel: dict) -> int:
    for s in funnel.get("stages", []):
        if str(s.get("stage", "")).startswith("wide fit cap"):
            return int(((s.get("drops") or {}).get("over the cap") or {})
                       .get("total", 0))
    return 0


def why_dropped(object_id: str, night_dir: str, cap_bound: bool) -> str:
    """Where in the rerun an object fell out, from its pipeline.log."""
    try:
        log = open(os.path.join(night_dir, "pipeline.log")).read()
    except OSError:
        return "not in the rerun"
    oid = str(object_id)
    if f"Fitting {oid}" in log:
        return "fit, then cut on its light curve or fit"
    if oid in log:
        return "light curve fetched, then cut"
    return ("cut before its light curve was fetched"
            + (" (selection cuts or the fit limit)" if cap_bound
               else " (selection cuts)"))


# -- comparing ---------------------------------------------------------------

def _is_ia(tns_type) -> bool:
    return "Ia" in str(tns_type)


def _tns(v) -> str:
    s = "" if v is None else str(v).strip()
    return "" if s.lower() == "nan" else s


def compare(staged, rerun, roles: dict, top: int, rerun_dir: str,
            cap_bound: bool) -> dict:
    """Rows for every target the plan holds, the newcomers, and the verdict."""
    now = rerun.set_index("key")
    then = staged.set_index("key")
    order = {"warm-up": 0, "scheduled": 1, "backup": 2}
    keys = sorted(roles, key=lambda k: (order[roles[k]],
                                        then["rank"].get(k, 1e9)))
    rows = []
    for k in keys:
        role = roles[k]
        t = then.loc[k] if k in then.index else None
        n = now.loc[k] if k in now.index else None
        if t is not None and getattr(t, "ndim", 1) > 1:
            t = t.iloc[0]
        if n is not None and getattr(n, "ndim", 1) > 1:
            n = n.iloc[0]
        r = {"role": role, "name": (t["name"] if t is not None
                                    else n["name"] if n is not None else k),
             "rank_then": t["rank"] if t is not None else float("nan"),
             "rank_now": n["rank"] if n is not None else float("nan"),
             "r_then": t["r_night"] if t is not None else float("nan"),
             "r_now": n["r_night"] if n is not None else float("nan"),
             "phase_now": n["phase_night"] if n is not None else float("nan"),
             "tns_then": _tns(t.get("tns_type")) if t is not None else "",
             "tns_now": _tns(n.get("tns_type")) if n is not None else "",
             "change": [], "look": [], "info": []}
        if n is None:
            oid = t.get("object_id") if t is not None else k
            r["look"].append("dropped from the rerun: "
                             + why_dropped(oid, rerun_dir, cap_bound))
        else:
            if r["tns_now"] and not _is_ia(r["tns_now"]):
                r["change"].append(f"TNS now says {r['tns_now']}")
            elif r["tns_now"] and r["tns_now"] != r["tns_then"]:
                r["info"].append(f"TNS now says {r['tns_now']}")
            if math.isfinite(r["r_now"]) and r["r_now"] > FAINT_LIMIT:
                r["change"].append(f"predicted r {r['r_now']:.1f}, fainter "
                                   f"than the plan's limit {FAINT_LIMIT}")
            elif (math.isfinite(r["r_now"]) and math.isfinite(r["r_then"])
                  and r["r_now"] - r["r_then"] >= FADE_FLAG):
                r["look"].append(f"{r['r_now'] - r['r_then']:.1f} mag fainter "
                                 "than staged")
            if role != "warm-up" and math.isfinite(r["rank_now"]) \
                    and r["rank_now"] > top:
                r["look"].append(f"now ranks {int(r['rank_now'])}, outside "
                                 f"the top {top}")
        rows.append(r)

    # the warm-up staging would pick from the rerun (nearest peak)
    from tabletop_night import pick_warmups
    wu_now = pick_warmups(rerun, 1, 0.0)
    wu_now = list(wu_now["name"]) if len(wu_now) else []
    wu_then = [r["name"] for r in rows if r["role"] == "warm-up"]

    staged_top = set(staged[staged["rank"] <= top]["key"])
    new = rerun[(rerun["rank"] <= top) & ~rerun["key"].isin(staged_top)]
    new = new.sort_values("rank")

    plan = [r for r in rows if r["role"] in ("scheduled", "warm-up")]
    reasons = [f"{r['name']}: {'; '.join(r['change'])}"
               for r in plan if r["change"]]
    looks = [f"{r['name']}: {'; '.join(r['look'])}"
             for r in plan if r["look"]]
    if wu_now and wu_then and wu_now[0] != wu_then[0]:
        looks.append(f"warm-up: the rerun would pick {wu_now[0]} "
                     f"(staged: {wu_then[0]})")
    if reasons:
        verdict = "CHANGE: a clear reason to restage."
    elif looks:
        verdict = ("No clear reason to change; look at the rows marked "
                   "below before deciding.")
    else:
        verdict = "Keep the staged plan: nothing scheduled has a reason to change."
    return {"rows": rows, "new": new, "verdict": verdict, "reasons": reasons,
            "looks": looks}


# -- writing -----------------------------------------------------------------

def _f(v, fmt="{:.1f}", none="--"):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return none
    return fmt.format(v) if math.isfinite(v) else none


def _run_line(label: str, night_dir: str, funnel: dict) -> str:
    m = funnel.get("meta", {})
    return (f"- {label}: `{night_dir}`, run {m.get('run_utc', '?')} "
            f"at {m.get('commit', '?')}")


def report(res: dict, stage_dir: str, staged_dir: str, rerun_dir: str,
           staged_funnel: dict, rerun_funnel: dict, date: str, top: int,
           new_stage: str | None) -> str:
    out = [f"# Rerun vs staged plan, night of {date}", "",
           f"**{res['verdict']}**", ""]
    for x in res["reasons"]:
        out.append(f"- {x}")
    if res["reasons"]:
        out.append("")
    for x in res["looks"]:
        out.append(f"- look: {x}")
    if res["looks"]:
        out.append("")
    capped = over_cap(rerun_funnel)
    if capped:
        out += [f"WARNING: the rerun's fit limit dropped {capped} Rubin "
                "objects before fitting; rerun with a higher --fit-cap.", ""]
    out += [_run_line("Staged from", staged_dir, staged_funnel),
            _run_line("Rerun", rerun_dir, rerun_funnel), "",
            f"Predicted r is for the night of {date}. Rank is the order "
            f"staging uses (score per hour, warm-ups left out); the queue "
            f"takes the top {top}.", "",
            "## The plan's targets", "",
            "| Role | Target | Rank then | Rank now | r then | r now "
            "| Phase now | TNS now | Notes |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        notes = ([f"**{x}**" for x in r["change"]] + r["look"] + r["info"])
        out.append(
            f"| {r['role']} | {r['name']} | {_f(r['rank_then'], '{:.0f}')} "
            f"| {_f(r['rank_now'], '{:.0f}')} | {_f(r['r_then'])} "
            f"| {_f(r['r_now'])} | {_f(r['phase_now'], '{:+.0f} d')} "
            f"| {r['tns_now'] or '--'} | {'; '.join(notes)} |")
    out += ["", f"## New in the top {top}", ""]
    if len(res["new"]):
        out += ["| Rank | Target | Field | r | z | TNS | Best template |",
                "|---|---|---|---|---|---|---|"]
        for _, n in res["new"].iterrows():
            field = n.get("ddf_field")
            field = field if isinstance(field, str) and field else (
                "ZTF" if "Rubin" not in str(n.get("surveys")) else "--")
            out.append(
                f"| {_f(n['rank'], '{:.0f}')} | {n['name']} | {field} "
                f"| {_f(n['r_night'])} | {_f(n.get('redshift'), '{:.3f}')} "
                f"| {_tns(n.get('tns_type')) or '--'} "
                f"| {_tns(n.get('template_best')) or '--'} |")
        out += ["", "A newcomer is not by itself a reason to restage; "
                    "restaging adds it only if it ranks above a scheduled "
                    "target the sky allows it to replace."]
    else:
        out.append("None.")
    out += ["", "## If you restage", ""]
    if new_stage:
        out += [f"A stage folder for the rerun is ready at `{new_stage}`. "
                "Restaging withdraws whatever dropped out of the top "
                f"{top} and rebuilds the run sheet from the site:", "",
                "```", f"python scripts/restage_prod.py {new_stage}", "```", "",
                "Then rebuild the package (catalogue, finders, run sheet) "
                "before the catalogue goes to llamas1, with the key in "
                "$MAGNETS_API_KEY:", "",
                "```", f"python scripts/make_request_package.py --date {date} "
                "--api https://magnets-collab.onrender.com --out-dir "
                + re.sub(r"_stage/?$", "_package", new_stage), "```"]
    return "\n".join(out) + "\n"


def write_stage(stage_dir: str, stage: dict, rerun_dir: str,
                new_stage: str) -> str:
    import yaml
    os.makedirs(new_stage, exist_ok=True)
    s = dict(stage)
    s["night_dir"] = rerun_dir
    sheet = os.path.join(stage_dir, "prod_check",
                         f"RunSheet_{str(stage['date']).replace('-', '')}.md")
    if os.path.exists(sheet):
        s["compare_to"] = sheet          # what prod holds now
    with open(os.path.join(new_stage, "stage.yaml"), "w") as fh:
        fh.write(f"# Written by scripts/rerun_compare.py from {stage_dir}\n")
        yaml.safe_dump(s, fh, sort_keys=False)
    notes = os.path.join(stage_dir, "notes.yaml")
    if os.path.exists(notes):
        shutil.copy(notes, os.path.join(new_stage, "notes.yaml"))
    return new_stage


# -- running -----------------------------------------------------------------

def mjd_of(date: str) -> int:
    d = _date.fromisoformat(str(date))
    return (d - _date(1858, 11, 17)).days


def run_selection(date: str, out_base: str, fit_cap: int,
                  py: str = sys.executable) -> str:
    """run_tonight.py for the night, as the staged run was made (wide mode)
    but with the fit limit raised, no orchestrator step and the funnel history
    left alone (a one-off rerun is not a nightly data point)."""
    os.makedirs(out_base, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    log = os.path.join(out_base, f"run_{stamp}.log")
    argv = [py, os.path.join(_REPO, "run_tonight.py"), str(mjd_of(date)),
            "--sky-mode", "wide", "--fit-cap", str(fit_cap),
            "--no-orchestrate", "--funnel-history", "none",
            "--output-dir", out_base]
    print(f"Running the selection for {date} (MJD {mjd_of(date)}); "
          f"log: {log}", flush=True)
    with open(log, "w") as fh:
        status = subprocess.call(argv, cwd=_REPO, stdout=fh,
                                 stderr=subprocess.STDOUT)
    if status != 0:
        raise SystemExit(f"run_tonight.py exited {status}; see {log}")
    return os.path.join(out_base, "ut" + str(date).replace("-", ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage_dir", help="the stage folder the plan came from "
                                      "(stage.yaml, prod_check/)")
    ap.add_argument("--run", action="store_true",
                    help="rerun the selection first (about an hour)")
    ap.add_argument("--rerun-dir", help="compare this run instead of rerunning")
    ap.add_argument("--out-base", help="where --run writes (default "
                                       "nights/<stage name>_rerun)")
    ap.add_argument("--fit-cap", type=int, default=RERUN_FIT_CAP)
    ap.add_argument("--run-sheet", help="the plan's run sheet (default: the "
                                        "stage's prod_check copy, else compare_to)")
    args = ap.parse_args(argv)

    from restage_prod import load_stage
    stage = load_stage(args.stage_dir)
    if not stage.get("night_dir") or not stage.get("date"):
        ap.error(f"{args.stage_dir}/stage.yaml needs night_dir and date")
    date, top = str(stage["date"]), int(stage.get("top", 25))
    name = os.path.basename(os.path.normpath(args.stage_dir))
    base = re.sub(r"_stage$", "", name)

    if args.run:
        out_base = args.out_base or os.path.join("nights", base + "_rerun")
        rerun_dir = run_selection(date, out_base, args.fit_cap)
    elif args.rerun_dir:
        rerun_dir = args.rerun_dir
    else:
        ap.error("give --run or --rerun-dir")

    sheet = args.run_sheet or os.path.join(
        args.stage_dir, "prod_check", f"RunSheet_{date.replace('-', '')}.md")
    if not os.path.exists(sheet):
        sheet = stage.get("compare_to") or sheet
    if not os.path.exists(sheet):
        ap.error(f"no run sheet at {sheet}; give --run-sheet")
    roles = plan_roles(sheet)

    staged = load_ranked(stage["night_dir"], date)
    rerun = load_ranked(rerun_dir, date)
    rerun_funnel = funnel_meta(rerun_dir)
    res = compare(staged, rerun, roles, top, rerun_dir,
                  cap_bound=over_cap(rerun_funnel) > 0)
    # nights/dec15_cuts_rerun/ut20261215 -> nights/dec15_cuts_rerun_stage
    run_base = os.path.basename(os.path.dirname(os.path.normpath(rerun_dir)))
    new_stage = write_stage(
        args.stage_dir, stage, rerun_dir,
        os.path.join(os.path.dirname(os.path.normpath(args.stage_dir)),
                     run_base + "_stage"))
    text = report(res, args.stage_dir, stage["night_dir"], rerun_dir,
                  funnel_meta(stage["night_dir"]), rerun_funnel, date, top,
                  new_stage)
    path = os.path.join(rerun_dir, "compare.md")
    with open(path, "w") as fh:
        fh.write(text)
    print(text)
    print(f"(written to {path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
