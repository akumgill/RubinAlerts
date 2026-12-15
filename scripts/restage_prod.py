#!/usr/bin/env python
"""Restage the shared site from a ranking, in one command.

Runs, in order, and stops at the first failure:
  1. tabletop_night.py --replace   the queue (stale targets withdrawn)
  2. upload_selection_night.py     the SN Ia selection page
  3. run_sheet.py                  the run sheet, from the live plan
then says whether the run sheet changed since the last restage, and whether
it matches a reference sheet (the observing package's) if one is named.

THE KEY. Taken from $MAGNETS_API_KEY, else $STUBBS_KEY, else the program's
entry in ~/.magnets_credentials ($MAGNETS_CREDENTIALS names another file).
That file may be the GROUPS_JSON object ({program: {key, password}}), or
shell lines (STUBBS_KEY=..., MAGNETS_API_KEY=... or GROUPS_JSON='{...}').
The key goes to the three scripts in their environment, never on a command
line, and is never printed. Run this yourself: it is not for Claude to run
against the shared site.

SETTINGS live in <stage-dir>/stage.yaml, so the command stays short:

  python scripts/restage_prod.py nights/dec15_cuts_stage

  # stage.yaml
  night_dir: nights/dec15_cuts/ut20261215   # the ranking to stage
  date: 2026-12-15                          # the observing night
  top: 25
  standards: WDFS0238-36,WDFS0956-38
  exclude: ""                               # optional, names vetted out
  compare_to: nights/dec15_package_cuts/Stubbs_Magellan_1215_2026/RunSheet_20261215.md
  frames:                                   # optional: ours set by hand,
    AT 2026akll: 3x500                      # a split the planner makes

Notes for the run sheet come from <stage-dir>/notes.yaml when it exists; the
run sheet is written to <stage-dir>/prod_check/. Flags override stage.yaml.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
PROD_API = "https://magnets-collab.onrender.com"
KEY_ENV = "MAGNETS_API_KEY"
DEFAULT_CREDENTIALS = "~/.magnets_credentials"


class KeyNotFound(Exception):
    """No key could be found. Messages name files and programs, never keys."""


def _pick_group(groups: dict, program: str | None) -> str:
    names = [n for n, v in groups.items() if isinstance(v, dict) and v.get("key")]
    if program:
        hit = [n for n in names if n.lower() == program.lower()]
    else:
        hit = [n for n in names if "stubbs" in n.lower()]
    if len(hit) != 1:
        want = f"program {program!r}" if program else "one program named *Stubbs*"
        raise KeyNotFound(f"expected {want} among: {', '.join(sorted(names)) or 'none'}"
                          " (pick one with --program)")
    return groups[hit[0]]["key"]


def _shell_lines(text: str) -> dict:
    """NAME=value lines (optionally 'export', optionally quoted)."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        name, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[name.strip()] = value
    return out


def find_key(environ=None, credentials: str | None = None,
             program: str | None = None) -> tuple[str, str]:
    """(key, where it came from). Raises KeyNotFound."""
    environ = os.environ if environ is None else environ
    if not program:
        for var in (KEY_ENV, "STUBBS_KEY"):
            if environ.get(var):
                return environ[var], f"${var}"
    path = os.path.expanduser(credentials or environ.get("MAGNETS_CREDENTIALS")
                              or DEFAULT_CREDENTIALS)
    try:
        text = open(path).read()
    except OSError as e:
        raise KeyNotFound(f"cannot read {path} ({e.strerror}); set {KEY_ENV} "
                          "or MAGNETS_CREDENTIALS") from None
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        return _pick_group(data, program), path
    lines = _shell_lines(text)
    if "GROUPS_JSON" in lines:
        try:
            groups = json.loads(lines["GROUPS_JSON"])
        except ValueError:
            raise KeyNotFound(f"GROUPS_JSON in {path} is not valid JSON") from None
        return _pick_group(groups, program), path
    if not program:
        for var in (KEY_ENV, "STUBBS_KEY"):
            if lines.get(var):
                return lines[var], path
    raise KeyNotFound(f"no key found in {path}: expected a GROUPS_JSON object, "
                      f"or a {KEY_ENV}= / STUBBS_KEY= / GROUPS_JSON= line")


def load_stage(stage_dir: str | None) -> dict:
    if not stage_dir:
        return {}
    path = os.path.join(stage_dir, "stage.yaml")
    if not os.path.exists(path):
        return {}
    import yaml
    return yaml.safe_load(open(path)) or {}


def health(api: str) -> dict:
    try:
        with urllib.request.urlopen(api.rstrip("/") + "/healthz", timeout=60) as r:
            return json.loads(r.read())
    except Exception as e:                 # a cold or redeploying site
        return {"ok": False, "error": str(e)}


def commands(s: dict, api: str, py: str = sys.executable) -> list:
    """[(label, argv, quiet)] for the three steps. No key in any argv."""
    stage = [py, os.path.join(_HERE, "tabletop_night.py"),
             "--night-dir", s["night_dir"], "--date", str(s["date"]),
             "--api", api, "--top", str(s.get("top", 25)), "--replace"]
    for flag in ("standards", "exclude", "bins", "min_ztf", "max_warmups",
                 "std_exposure_minutes", "extra", "phase_mix", "snr_element",
                 "max_exposure", "snr_faint", "faint_mag"):
        if s.get(flag) not in (None, ""):
            stage += ["--" + flag.replace("_", "-"), str(s[flag])]
    if s.get("reserve_p1"):
        stage.append("--reserve-p1")
    for name, frames in (s.get("frames") or {}).items():
        stage += ["--frames", f"{name}={frames}"]
    out = [("queue", stage, False)]
    if not s.get("no_upload"):
        out.append(("selection page", [py, os.path.join(_HERE, "upload_selection_night.py"),
                                       s["night_dir"], "--api", api], False))
    sheet = [py, os.path.join(_HERE, "run_sheet.py"), "--date", str(s["date"]),
             "--api", api, "--out-dir", s["out_dir"]]
    if s.get("notes"):
        sheet += ["--notes", s["notes"]]
    if s.get("pre_dark"):
        sheet += ["--pre-dark", s["pre_dark"]]
    out.append(("run sheet", sheet, True))   # it prints the whole sheet
    return out


def compare(old: str | None, new: str, what: str, limit: int = 40,
            if_missing: str | None = None) -> str:
    if old is None:
        return "run sheet: " + (if_missing or f"{what} not found")
    if old == new:
        return f"run sheet: identical to {what}"
    diff = [l for l in difflib.unified_diff(old.splitlines(), new.splitlines(),
                                            lineterm="", n=0)
            if not l.startswith(("---", "+++", "@@"))]
    more = f"\n  ... {len(diff) - limit} more" if len(diff) > limit else ""
    return (f"run sheet: {len(diff)} line(s) differ from {what}:\n  "
            + "\n  ".join(diff[:limit]) + more)


def _read(path: str | None) -> str | None:
    if path and os.path.exists(path):
        return open(path).read()
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage_dir", nargs="?",
                    help="folder with stage.yaml (and notes.yaml); the run "
                         "sheet goes to its prod_check/")
    ap.add_argument("--api", default=PROD_API)
    ap.add_argument("--program", help="which group's key to use from the "
                                      "credentials file (default: the *Stubbs* one)")
    ap.add_argument("--credentials", help=f"default ${{MAGNETS_CREDENTIALS}} "
                                          f"or {DEFAULT_CREDENTIALS}")
    ap.add_argument("--night-dir")
    ap.add_argument("--date")
    ap.add_argument("--top", type=int)
    ap.add_argument("--standards")
    ap.add_argument("--exclude")
    ap.add_argument("--notes")
    ap.add_argument("--out-dir")
    ap.add_argument("--compare-to")
    ap.add_argument("--no-upload", action="store_true",
                    help="skip the selection page (it takes ~4 min)")
    args = ap.parse_args(argv)

    s = load_stage(args.stage_dir)
    for k in ("night_dir", "date", "top", "standards", "exclude", "notes",
              "out_dir", "compare_to"):
        v = getattr(args, k)
        if v is not None:
            s[k] = v
    s["no_upload"] = args.no_upload or bool(s.get("no_upload"))
    if args.stage_dir:
        notes = os.path.join(args.stage_dir, "notes.yaml")
        s.setdefault("notes", notes if os.path.exists(notes) else None)
        s.setdefault("out_dir", os.path.join(args.stage_dir, "prod_check"))
    missing = [k for k in ("night_dir", "date", "out_dir") if not s.get(k)]
    if missing:
        ap.error("missing " + ", ".join(missing) + " (stage.yaml or flags)")

    try:
        key, source = find_key(credentials=args.credentials, program=args.program)
    except KeyNotFound as e:
        print(f"restage: {e}", file=sys.stderr)
        return 2
    print(f"restage: key from {source}")

    h = health(args.api)
    if not h.get("ok"):
        print(f"restage: {args.api} is not answering ({h.get('error')}); "
              "try again in a minute", file=sys.stderr)
        return 1
    print(f"restage: {args.api} at {h.get('commit') or 'a local build'}, "
          f"started {h.get('started')}")
    local = any(h_ in args.api for h_ in ("localhost", "127.0.0.1"))
    if h.get("db_on_disk") is False and not local:
        print("restage: WARNING the site's database is not on its persistent "
              "disk, so the next deploy or restart will empty this queue again")

    env = dict(os.environ)
    env[KEY_ENV] = key
    sheet_path = os.path.join(s["out_dir"],
                              "RunSheet_" + str(s["date"]).replace("-", "") + ".md")
    previous = _read(sheet_path)
    for label, cmd, quiet in commands(s, args.api):
        print(f"restage: {label} ...", flush=True)
        # paths in stage.yaml are relative to where you run this
        rc = subprocess.run(cmd, env=env,
                            stdout=subprocess.DEVNULL if quiet else None).returncode
        if rc != 0:
            print(f"restage: {label} failed (exit {rc}); stopped", file=sys.stderr)
            return rc
    new = _read(sheet_path) or ""
    print(f"restage: done; run sheet {sheet_path}")
    print(compare(previous, new, "the last restage",
                  if_missing="first restage into this folder, nothing earlier "
                             "to compare with"))
    if s.get("compare_to"):
        print(compare(_read(s["compare_to"]), new, s["compare_to"]))
    return check_after(h, health(args.api), new)


def check_after(before: dict, after: dict, sheet: str) -> int:
    """1 (with the reason printed) if the site restarted during the run, which
    loses what was staged before the restart, or the plan came back empty."""
    if after.get("ok") and after.get("started") != before.get("started"):
        print(f"restage: PROBLEM the site restarted during this run (started "
              f"{after.get('started')}), so what was staged before the restart "
              "is gone. Run it again.", file=sys.stderr)
        return 1
    if " 0 visits," in sheet:
        print("restage: PROBLEM the plan has 0 visits. Is the queue empty?",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
