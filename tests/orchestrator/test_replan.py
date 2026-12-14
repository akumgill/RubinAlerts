"""Mid-night re-plan and the driver's run sheet (scripts/run_sheet.py).

We drive LLAMAS ourselves, so the static timeline goes stale with the first
slow acquisition. /v1/plan/preview takes ``from_ut`` and ``done`` to plan the
rest of the night; the run sheet prints either plan with each target's latest
start."""
import importlib
import json

import pytest


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("GROUPS_JSON", json.dumps({
        "CfA-Stubbs": {"key": "k-stubbs", "password": "ps"}}))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "queue.db"))
    monkeypatch.setenv("SEED_DEMO", "0")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setenv("MAGNETS_ALLOCATIONS", "ref/allocations_LLAMAS_2026B.yaml")
    monkeypatch.setenv("WARM_CACHE", "0")
    import api.app as app_mod
    importlib.reload(app_mod)
    from starlette.testclient import TestClient
    return TestClient(app_mod.app)


STUBBS = {"Authorization": "Bearer k-stubbs"}
DATE = "2026-12-15"


def _hm(s):
    h, m = (int(x) for x in s.split(":"))
    return (h * 60 + m - 720) % 1440


def test_night_time_rolls_over_ut_midnight():
    from api.scheduler_bridge import night_time
    assert night_time(DATE, "05:10").iso.startswith("2026-12-16 05:10")
    assert night_time(DATE, "23:50").iso.startswith("2026-12-15 23:50")


def test_match_done_ignores_spacing_and_prefix_but_not_leg():
    from api.scheduler_bridge import match_done
    names = ["AT 2026akwc", "SN 2026ajdq", "171264332324667429",
             "WDFS0238-36@am1.0-1.2", "WDFS0238-36@am1.5-1.74", "LTT1020"]
    got, miss = match_done(["at2026akwc", "2026ajdq", "171264332324667429",
                            "WDFS0238-36@am1.0-1.2", "WDFS0238-36", "ltt1020",
                            "nope"], names)
    assert got == ["AT 2026akwc", "SN 2026ajdq", "171264332324667429",
                   "WDFS0238-36@am1.0-1.2", "LTT1020"]
    assert miss[0].startswith("WDFS0238-36 (ambiguous")
    assert miss[1] == "nope"


def test_replan_starts_at_from_ut_and_drops_done(client):
    rows = [{"name": n, "ra": ra, "dec": dec, "mag": 20.0, "priority": "P1",
             "instrument": "LLAMAS", "exposure_minutes": 10}
            for n, ra, dec in [("early-a", 40.0, -30.0), ("early-b", 45.0, -28.0),
                               ("late-a", 150.0, -5.0), ("late-b", 155.0, -10.0),
                               ("late-c", 140.0, -20.0)]]
    assert all(r["status"] == "ok" for r in
               client.post("/v1/targets", headers=STUBBS, json=rows).json())
    full = client.get(f"/v1/plan/preview?date={DATE}&instrument=LLAMAS",
                      headers=STUBBS).json()
    assert full["replanned_from"] is None
    names = [e["target"] for e in full["timeline"]]
    assert "early-a" in names
    # every visit carries its window and latest start
    for e in full["timeline"]:
        assert "window" in e and "latest_start" in e
        assert _hm(e["utc"].split("-")[0]) <= _hm(e["latest_start"])

    re_ = client.get(f"/v1/plan/preview?date={DATE}&instrument=LLAMAS"
                     f"&from_ut=05:00&done=early-a,LTT1020", headers=STUBBS).json()
    assert re_["replanned_from"] == "05:00"
    assert re_["done"] == ["early-a", "LTT1020"]
    assert all(_hm(e["utc"].split("-")[0]) >= _hm("05:00") for e in re_["timeline"])
    assert "early-a" not in [e["target"] for e in re_["timeline"]]
    assert "early-a" not in [o["target"] for o in re_["overflow"]]
    roles = {s["role"] for s in re_["standards"]}
    assert "start" not in roles            # no twilight standard mid-night
    for s in re_["standards"]:
        assert s["name"] != "LTT1020"
        if s["role"] == "mid":
            assert _hm(s["utc"]) > _hm("05:00")


def test_bad_from_ut_is_refused(client):
    r = client.get(f"/v1/plan/preview?date={DATE}&from_ut=5am", headers=STUBBS)
    assert r.status_code == 400


def test_resolve_done_picks_the_leg_and_flags_partial():
    from scripts.run_sheet import resolve_done
    full = {"timeline": [
        {"target": "WDFS0238-36@am1.0-1.2", "n_exp": 3},
        {"target": "AT 2026akwc", "n_exp": 3},
        {"target": "WDFS0238-36@am1.5-1.74", "n_exp": 3}], "overflow": []}
    names, notes = resolve_done([("WDFS0238-36", 3, 1.62),
                                 ("AT2026akwc", 2, None)], full)
    assert names == ["WDFS0238-36@am1.5-1.74", "AT2026akwc"]
    assert any("airmass 1.62" in n for n in notes)
    assert any(n.startswith("AT2026akwc: 2 of 3 frames") and "--redo AT2026akwc" in n
               for n in notes)
    # typed by hand, no airmass: the earliest leg not yet taken
    names, _ = resolve_done([("WDFS0238-36", None, None)], full)
    assert names == ["WDFS0238-36@am1.0-1.2"]
    names, _ = resolve_done([("WDFS0238-36", None, None),
                             ("WDFS0238-36", None, None)], full)
    assert names == ["WDFS0238-36@am1.0-1.2", "WDFS0238-36@am1.5-1.74"]


def test_run_sheet_rows_order_standards_and_gui_names():
    from scripts.run_sheet import build_rows
    plan = {"tz_offset": "UTC-3", "twilight_start": "01:12", "twilight_end": "08:03",
            "timeline": [
                {"target": "SN 2026ajdq", "utc": "01:12-01:31", "tier": "P0",
                 "mag": 19.4, "n_exp": 3, "exp_sec": 200, "latest_start": "03:40"},
                {"target": "WDFS0956-38@am1.5-1.74", "utc": "04:49-05:09",
                 "tier": "P0", "mag": 18.0, "n_exp": 3, "exp_sec": 200},
                {"target": "AT 2026ajis", "utc": "05:51-06:21", "tier": "P2",
                 "mag": 23.0, "n_exp": 3, "exp_sec": 410}],
            "overflow": [{"target": "AT 2026amjw", "tier": "P2", "mag": 19.9,
                          "reason": "below the line for tonight (time/priority)",
                          "n_exp": 3, "exp_sec": 200, "window": "05:30-08:03",
                          "latest_start": "07:44"},
                         {"target": "WDFS0238-36@am1.0-1.2", "reason": "x"}],
            "standards": [
                {"name": "CD-34d241", "role": "start", "vmag": 11.23, "utc": None},
                {"name": "LTT1020", "role": "mid", "vmag": 11.52, "utc": "04:42"},
                {"name": "HILT600", "role": "end", "vmag": 10.44, "utc": None}]}
    visits, backups = build_rows(plan, {"AT 2026ajis": "host 1.7\" away"})
    assert [v["gui"] for v in visits] == [
        "CD-34d241", "SN2026ajdq", "LTT1020", "WDFS0956-38", "AT2026ajis",
        "HILT600"]
    assert visits[1]["chile"] == "22:12" and visits[1]["latest"] == "03:40"
    assert visits[3]["what"] == "WDFS leg, airmass 1.5-1.74"
    assert visits[4]["acq"].startswith("faint") and visits[4]["note"]
    assert visits[4]["observe"] == "3 x 410 s"
    assert [b["gui"] for b in backups] == ["AT2026amjw"]

    plan["replanned_from"] = "05:00"
    visits, _ = build_rows(plan)
    assert "CD-34d241" not in [v["gui"] for v in visits]


def test_replan_counts_a_taken_leg_toward_the_ladder(client):
    """With one WDFS leg already taken, a re-plan that schedules the other
    must not warn that the ladder is a single flux-calibration visit."""
    rows = [{"name": f"WDFS0238-36@am{b}", "ra": 39.6037, "dec": -36.0398,
             "mag": 18.2, "priority": "P0", "instrument": "LLAMAS",
             "exposure_minutes": 10, "airmass_min": lo, "airmass_max": hi}
            for b, lo, hi in [("1.0-1.2", 1.0, 1.2), ("1.5-1.74", 1.5, 1.74)]]
    rows.append({"name": "filler", "ra": 45.0, "dec": -28.0, "mag": 20.0,
                 "priority": "P1", "instrument": "LLAMAS",
                 "exposure_minutes": 10})
    assert all(r["status"] == "ok" for r in
               client.post("/v1/targets", headers=STUBBS, json=rows).json())
    re_ = client.get(f"/v1/plan/preview?date={DATE}&instrument=LLAMAS"
                     f"&from_ut=04:00&done=WDFS0238-36@am1.0-1.2",
                     headers=STUBBS).json()
    names = [e["target"] for e in re_["timeline"]]
    assert "WDFS0238-36@am1.5-1.74" in names
    assert not any("WDFS0238-36" in w for w in re_["warnings"]), re_["warnings"]


def test_run_sheet_shorten_column_only_on_bright_targets():
    """Running late, the driver cuts bright targets back toward the S/N
    calculator's time (twice it, at least 3 min, three frames kept); faint
    targets show 'no', standards '--', and the header gives the reserve."""
    from scripts.run_sheet import (shortest_exposure, build_rows, _header,
                                   RULES)
    assert shortest_exposure("warm-up", 17.6, 3, 200) == ("3 x 60 s", 7.0)
    assert shortest_exposure("science", 22.6, 3, 250) == ("no", 0.0)
    # a cut that saves under 2 min is not offered
    assert shortest_exposure("science", 21.4, 3, 200)[0] == "no"
    assert shortest_exposure("wdfs", 18.0, 3, 200) == ("--", 0.0)
    assert shortest_exposure("science", None, 3, 200) == ("no", 0.0)

    plan = {"tz_offset": "UTC-3", "twilight_start": "01:12",
            "twilight_end": "08:03", "n_scheduled": 2,
            "timeline": [
                {"utc": "01:12-01:31", "target": "SN 2026ajya", "tier": "P0",
                 "mag": 17.6, "n_exp": 3, "exp_sec": 200},
                {"utc": "01:31-01:52", "target": "AT 2026akwc", "tier": "P1",
                 "mag": 22.6, "n_exp": 3, "exp_sec": 250}],
            "standards": [{"name": "LTT1020", "role": "mid", "utc": "04:42",
                           "vmag": 11.52}]}
    visits, _ = build_rows(plan)
    assert [v["shorten"] for v in visits] == ["3 x 60 s", "no", "--"]
    head = " ".join(_header(plan, "2026-12-15", visits))
    assert "Reserve if running late: about 7 min" in head
    assert "Do not shorten" not in " ".join(RULES)


def test_run_sheet_warm_up_comes_from_the_plan_flag_not_p0():
    """P0 is now an interrupt: a P0 science target is not a warm-up. Plans
    carry a ``warmup`` flag; one without it (before Dec 14) still reads P0 as
    a warm-up."""
    from scripts.run_sheet import build_rows
    base = {"tz_offset": "UTC-3", "twilight_start": "01:12", "twilight_end": "08:03",
            "overflow": [], "standards": []}
    row = {"utc": "01:12-01:31", "mag": 19.4, "n_exp": 3, "exp_sec": 200}
    new = dict(base, timeline=[
        dict(row, target="SN 2026ajdq", tier="P1", reserved=True, warmup=True),
        dict(row, target="AT 2026zzz", utc="01:31-01:50", tier="P0",
             reserved=True, warmup=False)])
    visits, _ = build_rows(new, {})
    assert [v["what"] for v in visits] == ["warm-up (SN Ia)", "science P0"]
    old = dict(base, timeline=[dict(row, target="SN 2026ajdq", tier="P0")])
    visits, _ = build_rows(old, {})
    assert visits[0]["what"] == "warm-up (SN Ia)"
