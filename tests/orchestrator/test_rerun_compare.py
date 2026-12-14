"""scripts/rerun_compare.py: the run sheet's roles, the flags that decide
whether a rerun is a reason to restage, the report and the stage folder it
leaves, and the selection command it runs."""
import importlib.util
import json
import os
import sys

import pandas as pd
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "scripts"))
_spec = importlib.util.spec_from_file_location(
    "rerun_compare", os.path.join(_REPO, "scripts", "rerun_compare.py"))
rc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rc
_spec.loader.exec_module(rc)

SHEET = """# Run sheet, 2026-12-15

| # | UT | Chile | Latest start | GUI name | What | Mag | Observe (Single, SLOW) | Shorten to | Acquisition | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | before 01:12 | twilight | -- | **CD-34d241** | bright std, pointing check | V 11.23 | 1 x 60 s | -- | bright |  |
| 2 | 01:12-01:31 | 22:12 | 04:36 | **SN2026wu** | warm-up (SN Ia) | r 18.8 | 3 x 200 s | 3 x 60 s | easy |  |
| 3 | 01:33-01:52 | 22:33 | 04:00 | **WDFS0238-36** | WDFS leg, airmass 1.0-1.2 | G 18.2 | 3 x 200 s | -- | easy |  |
| 4 | 01:52-02:14 | 22:52 | 07:00 | **AT2026aaa** | science P1 | r 21 | 3 x 200 s | no | faint |  |
| 5 | 02:14-02:33 | 23:14 | 07:03 | **AT2026bbb** | science P2 | r 21 | 3 x 200 s | no | faint |  |
| 6 | 02:33-02:53 | 23:33 | 07:03 | **AT2026ccc** | science P2 | r 21 | 3 x 200 s | no | faint |  |
| 7 | 02:53-03:12 | 23:53 | 07:16 | **171000000000000001** | science P2 | r 21 | 3 x 200 s | no | faint |  |

**Backups** (in the planner's order):

| GUI name | Tier | Mag | Observe | Window (UT) | Latest start | Note |
|---|---|---|---|---|---|---|
| AT2026ddd | P2 | r 20.2 | 3 x 200 s | 05:10-08:03 | 07:43 |  |
"""


def cand(name, score, peak=21.0, dt=0.0, tns_type="", oid=None, warmup=False,
         rubin=True):
    oid = oid or name.replace(" ", "")
    return {"diaObjectId": oid if rubin else "", "object_id": oid,
            "tns_name": name if not name.isdigit() else "",
            "ztf_oid": "" if rubin else oid,
            "surveys": "Rubin" if rubin else "ZTF", "keywords":
            "warm-up" if warmup else "", "peak_mag": peak, "delta_t": dt,
            "score_rate": score, "tns_type": tns_type, "ddf_field":
            "COSMOS" if rubin else "", "redshift": 0.2, "template_best": "Ia"}


def night(tmp_path, folder, rows, log="", capped=0):
    d = tmp_path / folder / "ut20261215"
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(d / "candidates.csv", index=False)
    (d / "pipeline.log").write_text(log)
    (d / "funnel.json").write_text(json.dumps({
        "meta": {"run_utc": "2026-12-15T13:00:00Z", "commit": "abc1234"},
        "stages": [{"stage": "wide fit cap 2000", "drops": {
            "over the cap": {"total": capped}}}]}))
    return str(d)


STAGED = [cand("AT 2026aaa", 9), cand("AT 2026bbb", 8), cand("AT 2026ccc", 7),
          cand("171000000000000001", 6), cand("AT 2026ddd", 5),
          cand("SN 2026wu", 0.1, peak=18.8, tns_type="SN Ia", warmup=True,
               rubin=False)]


def stage_dir(tmp_path, staged_dir, top=4):
    s = tmp_path / "dec15_cuts_stage"
    (s / "prod_check").mkdir(parents=True)
    (s / "prod_check" / "RunSheet_20261215.md").write_text(SHEET)
    (s / "notes.yaml").write_text("AT 2026aaa: a note\n")
    (s / "stage.yaml").write_text(
        f"night_dir: {staged_dir}\ndate: 2026-12-15\ntop: {top}\n"
        "standards: WDFS0238-36,WDFS0956-38\nexclude: ''\n")
    return str(s)


def run_compare(tmp_path, rerun_rows, log="", capped=0, top=4):
    staged = night(tmp_path, "staged", STAGED)
    rerun = night(tmp_path, "rerun", rerun_rows, log, capped)
    roles = rc.plan_roles(str(tmp_path / stage_dir(tmp_path, staged, top)
                              / "prod_check" / "RunSheet_20261215.md"))
    return rc.compare(rc.load_ranked(staged, "2026-12-15"),
                      rc.load_ranked(rerun, "2026-12-15"), roles, top, rerun,
                      cap_bound=capped > 0)


def flags(res, name):
    r = next(r for r in res["rows"] if r["name"] == name)
    return r["change"], r["look"], r["info"]


def test_roles_from_the_run_sheet_leave_out_standards(tmp_path):
    p = tmp_path / "sheet.md"
    p.write_text(SHEET)
    assert rc.plan_roles(str(p)) == {
        "SN2026WU": "warm-up", "AT2026AAA": "scheduled",
        "AT2026BBB": "scheduled", "AT2026CCC": "scheduled",
        "171000000000000001": "scheduled", "AT2026DDD": "backup"}


def test_unchanged_rerun_keeps_the_plan(tmp_path):
    res = run_compare(tmp_path, STAGED)
    assert res["verdict"].startswith("Keep the staged plan")
    assert not res["reasons"] and not res["looks"] and res["new"].empty


def test_non_ia_classification_is_a_reason(tmp_path):
    rows = [dict(r) for r in STAGED]
    rows[1]["tns_type"] = "SN II"
    rows[0]["tns_type"] = "SN Ia"
    res = run_compare(tmp_path, rows)
    assert res["verdict"].startswith("CHANGE")
    assert flags(res, "AT 2026bbb")[0] == ["TNS now says SN II"]
    assert flags(res, "AT 2026aaa")[2] == ["TNS now says SN Ia"]


def test_out_of_reach_is_a_reason_and_a_fade_is_a_look(tmp_path):
    rows = [dict(r) for r in STAGED]
    rows[0]["peak_mag"] = 23.4          # past the plan's r 23.0 limit
    rows[2]["peak_mag"] = 21.6          # 0.6 mag fainter, still in reach
    res = run_compare(tmp_path, rows)
    assert res["verdict"].startswith("CHANGE")
    assert "fainter than the plan's limit" in flags(res, "AT 2026aaa")[0][0]
    assert flags(res, "AT 2026ccc")[1] == ["0.6 mag fainter than staged"]


def test_a_dropped_target_says_where_it_fell_out(tmp_path):
    rows = [r for r in STAGED if r["tns_name"] not in ("AT 2026bbb",
                                                       "AT 2026ccc")]
    res = run_compare(tmp_path, rows, log="[1/9] Fitting AT2026bbb\n")
    assert res["verdict"].startswith("No clear reason")
    assert "fit, then cut" in flags(res, "AT 2026bbb")[1][0]
    assert "before its light curve was fetched (selection cuts)" in \
        flags(res, "AT 2026ccc")[1][0]
    res = run_compare(tmp_path / "capped", rows, capped=12)
    assert "or the fit limit" in flags(res, "AT 2026ccc")[1][0]


def test_newcomers_and_rank_falls(tmp_path):
    rows = [dict(r) for r in STAGED] + [cand("AT 2026new", 9.5)]
    rows[3]["score_rate"] = 1           # 171... falls to rank 6 of 6
    res = run_compare(tmp_path, rows)
    assert list(res["new"]["name"]) == ["AT 2026new"]
    assert flags(res, "171000000000000001")[1] == \
        ["now ranks 6, outside the top 4"]


def test_report_and_stage_folder(tmp_path, capsys):
    staged = night(tmp_path, "staged", STAGED)
    rerun = night(tmp_path, "dec15_cuts_rerun", STAGED, capped=3)
    stage = stage_dir(tmp_path, staged)
    assert rc.main([stage, "--rerun-dir", rerun]) == 0
    text = open(os.path.join(rerun, "compare.md")).read()
    assert "**Keep the staged plan" in text
    assert "fit limit dropped 3 Rubin objects" in text
    assert "| warm-up | SN 2026wu |" in text
    new_stage = tmp_path / "dec15_cuts_rerun_stage"
    import yaml
    s = yaml.safe_load(open(new_stage / "stage.yaml"))
    assert s["night_dir"] == rerun and s["top"] == 4
    assert s["compare_to"].endswith("prod_check/RunSheet_20261215.md")
    assert (new_stage / "notes.yaml").read_text() == "AT 2026aaa: a note\n"
    assert f"restage_prod.py {new_stage}" in text
    assert str(tmp_path / "dec15_cuts_rerun_package") in text


def test_run_selection_command(tmp_path, monkeypatch):
    seen = {}

    def fake_call(argv, cwd, stdout, stderr):
        seen["argv"] = argv
        return 0
    monkeypatch.setattr(rc.subprocess, "call", fake_call)
    out = rc.run_selection("2026-12-15", str(tmp_path / "base"), 2000,
                           py="python")
    assert out == str(tmp_path / "base" / "ut20261215")
    argv = seen["argv"]
    assert argv[2] == "61389" == str(rc.mjd_of("2026-12-15"))
    for flag, val in (("--sky-mode", "wide"), ("--fit-cap", "2000"),
                      ("--funnel-history", "none"),
                      ("--output-dir", str(tmp_path / "base"))):
        assert argv[argv.index(flag) + 1] == val
    assert "--no-orchestrate" in argv and "--replay" not in argv

    monkeypatch.setattr(rc.subprocess, "call", lambda *a, **k: 1)
    with pytest.raises(SystemExit):
        rc.run_selection("2026-12-15", str(tmp_path / "base"), 2000)
