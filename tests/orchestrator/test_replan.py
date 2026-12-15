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
    assert visits[3]["what"] == "flux standard, airmass 1.5-1.74"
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


def test_run_sheet_shows_snr_and_no_shorten_column():
    """Dec 15: every visit is planned to its S/N (ours to 30 per resolution
    element, requests as asked), so the run sheet no longer offers to cut
    frames. It shows the estimated S/N per resolution element instead: an SN
    from the staging ETC (dark sky, the moon's stretch divided out), a
    calibration star from Chris's table, '--' for the bright standards."""
    from core.snr_etc import element_snr, star_element_snr
    from scripts.run_sheet import build_rows, _header, render_markdown, RULES
    plan = {"tz_offset": "UTC-3", "twilight_start": "01:12",
            "twilight_end": "08:03", "n_scheduled": 3,
            "timeline": [
                {"utc": "01:12-01:31", "target": "SN 2026ajya", "tier": "P0",
                 "mag": 17.6, "n_exp": 3, "exp_sec": 200},
                {"utc": "01:31-01:52", "target": "AT 2026akwc", "tier": "P1",
                 "mag": 20.0, "n_exp": 3, "exp_sec": 600, "moon_factor": 1.2},
                {"utc": "02:00-02:12", "target": "WDFS0238-36@am1.0-1.2",
                 "mag": 18.2, "n_exp": 3, "exp_sec": 200}],
            "standards": [{"name": "LTT1020", "role": "mid", "utc": "04:42",
                           "vmag": 11.52}]}
    visits, _ = build_rows(plan)
    assert all("shorten" not in v for v in visits)
    # one-exposure S/N, less the read noise of the other frames (ETC model)
    from scripts.run_sheet import ETC_SKY_E_PER_S as b, ETC_READ_VAR as rv
    rn = lambda n, sec: ((b * sec + rv) / (b * sec + n * rv)) ** 0.5
    assert [v["snr"] for v in visits] == [
        f"~{element_snr(17.6, 10.0) * rn(3, 600):.0f}",
        f"~{element_snr(20.0, 30.0 / 1.2) * rn(3, 1800):.0f}",
        f"~{star_element_snr(18.2, 600) * rn(3, 600):.0f}", "--"]
    head = " ".join(_header(plan, "2026-12-15", visits))
    assert "per spectral resolution element" in head
    assert "Reserve if running late" not in head
    assert "never cut frames" in " ".join(RULES)
    assert "Shorten to" not in render_markdown(plan, visits, [], "2026-12-15",
                                               "http://x", [])


def test_run_sheet_snaps_our_frames_to_the_standard_times():
    """Dec 15 (Chris: "consolidate to 3-4 standard exposure times", one dark
    stack each: 30, 200, 500, 1200 s). Our visits are snapped to those times
    at the least shutter-plus-readout cost, never under three frames and
    keeping 97% of the planner's split's S/N with read noise counted (so six
    150 s frames would not pass for three of 290 s); a request keeps what was
    asked; the timeline is re-timed and the header lists the frame times."""
    from scripts.run_sheet import (standard_frames, snap_frames, build_rows,
                                   _header, acquisition_note, RULES)
    assert standard_frames(3, 200) == (3, 200)
    assert standard_frames(3, 290) == (5, 200)
    assert standard_frames(3, 230) == (4, 200)
    assert standard_frames(3, 510) == (3, 500)      # 2% short: S/N x0.99
    assert standard_frames(3, 140) == (3, 200)
    assert standard_frames(3, 30) == (3, 30)
    assert standard_frames(3, 750) == (5, 500)
    # read noise: six 150 s frames carry less S/N than three of 290 s
    assert standard_frames(3, 290, times=(150, 1200)) == (7, 150)
    plan = {"tz_offset": "UTC-3", "twilight_start": "01:12",
            "twilight_end": "08:03", "warnings": [],
            "timeline": [
                {"utc": "01:12-01:31", "target": "SN A", "tier": "P1",
                 "mag": 18.8, "n_exp": 3, "exp_sec": 230,
                 "latest_start": "04:36"},
                {"utc": "01:31-02:21", "target": "2025amlc", "tier": "P1",
                 "mag": 22.8, "n_exp": 3, "exp_sec": 900,
                 "requested_by": "Wenkai"},
                {"utc": "02:30-02:41", "target": "BB060432-365105@am1.1-1.2",
                 "mag": 17.4, "n_exp": 3, "exp_sec": 30,
                 "latest_start": "02:30"}],
            "overflow": [{"target": "SN B", "tier": "P2", "mag": 19.4,
                          "n_exp": 3, "exp_sec": 290, "latest_start": "07:00"}]}
    out = snap_frames(plan)
    a, amlc, bb = out["timeline"]
    assert (a["n_exp"], a["exp_sec"]) == (4, 200)
    assert a["utc"] == "01:12-01:34" and a["latest_start"] == "04:33"
    # the request keeps its frames and follows on when the one before ends
    assert (amlc["n_exp"], amlc["exp_sec"]) == (3, 900)
    assert amlc["utc"] == "01:34-02:24"
    assert bb["utc"] == "02:30-02:41"
    assert (out["overflow"][0]["n_exp"], out["overflow"][0]["exp_sec"]) == (5, 200)
    assert out["overflow"][0]["latest_start"] == "06:56"
    assert out["frame_times"] == {"visits": [30.0, 200.0, 900.0],
                                  "backups_only": []}
    assert plan["timeline"][0]["n_exp"] == 3          # the input is untouched
    head = " ".join(_header(out, "2026-12-15", build_rows(out)[0]))
    assert "Frame times tonight: 30, 200, 900 s" in head
    # Chris: SLOW readout for every frame, no FAST acquisition looks
    assert "FAST" not in acquisition_note("science", 19.0)
    assert "No FAST acquisition frames" in RULES[0]
    # a request at a frame time with no darks is dropped from the backups
    # (as asked or not at all) and flagged if scheduled
    odd = dict(plan, overflow=plan["overflow"] + [
        {"target": "2026anie", "tier": "P4", "mag": 19.0, "n_exp": 3,
         "exp_sec": 900, "requested_by": "Conor"}])
    got = snap_frames(odd)
    assert [o["target"] for o in got["overflow"]] == ["SN B"]
    assert any("2026anie (3 x 900 s)" in w for w in got["warnings"])
    assert any("2025amlc: 3 x 900 s as asked" in w for w in got["warnings"])
    # running late past a latest start is flagged
    tight = dict(plan, timeline=[dict(plan["timeline"][0], utc="01:12-02:40"),
                                 dict(plan["timeline"][2])])
    assert any("after its latest start" in w
               for w in snap_frames(tight)["warnings"])


def test_snap_tops_up_bright_sns_to_snr_30_only_when_it_fits():
    """Dec 15 (Chris and Akum): S/N > 30 for r < 20, ~10 fainter. An SN of
    ours under r 20 and under S/N 30 gets more frames of its own time when
    nothing later starts late; not when a calibration leg would; a request
    never (it runs as asked)."""
    from scripts.run_sheet import snap_frames, snr_value
    sn = {"utc": "05:30-05:50", "target": "AT 2026alri", "tier": "P2",
          "mag": 19.1, "n_exp": 3, "exp_sec": 200, "latest_start": "07:19"}
    assert snr_value("science", 19.1, 3, 200) < 30 <= snr_value("science", 19.1, 4, 200)
    wd = {"utc": "06:01-06:21", "target": "WDFS0238-36@am1.7-1.89",
          "mag": 18.2, "n_exp": 3, "exp_sec": 200, "latest_start": "06:05"}
    base = {"twilight_end": "08:03", "warnings": [], "overflow": []}
    out = snap_frames(dict(base, timeline=[dict(sn), dict(wd)]))
    a, w = out["timeline"]
    assert (a["n_exp"], a["exp_sec"], a["topped_up"]) == (4, 200, 1)
    assert a["utc"] == "05:30-05:54" and w["utc"] == "06:01-06:21"
    # no room: the WDFS leg right behind would start late, so no top-up
    tight = snap_frames(dict(base, timeline=[
        dict(sn), dict(wd, utc="05:50-06:10", latest_start="05:52")]))
    assert tight["timeline"][0]["n_exp"] == 3 and not tight["warnings"]
    # r 20 and fainter, or a request: never topped up
    for row in (dict(sn, mag=20.3, n_exp=3, exp_sec=500),
                dict(sn, requested_by="Conor")):
        got = snap_frames(dict(base, timeline=[row, dict(wd)]))["timeline"][0]
        assert got["n_exp"] == 3 and "topped_up" not in got


def test_run_sheet_frames_by_hand_and_snr_for_the_moon_and_airmass():
    """Dec 15, Plan 1: akll is 31 deg from a 39% moon, and the planner keeps
    the moon out of a reserved visit's exposure, so the sheet's S/N was the
    dark-sky one. The S/N column now takes each science visit's moon and
    airmass from the planner's sky model, against the ETC's dark sky at
    airmass 1.2; frames set by hand (akll 7 x 200 s) re-time the sheet; a
    request keeps what was asked."""
    from scripts.run_sheet import (snap_frames, parse_frames, build_rows,
                                   snr_value)
    assert parse_frames(["AT 2026akll=7x200", "SN X = 4 x 500"]) == {
        "AT 2026akll": (7, 200.0), "SN X": (4, 500.0)}
    for bad in ("AT 2026akll=7x290", "AT 2026akll", "=3x200"):
        with pytest.raises(ValueError):
            parse_frames([bad])
    sci = {"tier": "P1", "reserved": True, "moon_factor": 1.0}
    plan = {"date": DATE, "tz_offset": "UTC-3", "twilight_start": "01:12",
            "twilight_end": "08:03", "warnings": [], "overflow": [],
            "timeline": [
                dict(sci, utc="01:41-02:09", target="AT 2026akll", mag=19.5,
                     ra=11.1689, dec=-11.9637, n_exp=5, exp_sec=200,
                     latest_start="02:50"),
                {"utc": "02:17-02:37", "target": "WDFS0238-36@am1.0-1.2",
                 "ra": 39.604, "dec": -36.0398, "mag": 18.2, "n_exp": 3,
                 "exp_sec": 200, "latest_start": "04:03"},
                {"utc": "02:38-02:49", "target": "BB060432-365105@am1.15-1.25",
                 "ra": 91.1335, "dec": -36.8516, "mag": 17.4, "n_exp": 3,
                 "exp_sec": 30, "latest_start": "02:38"},
                dict(sci, utc="02:57-03:30", target="AT 2026amom", mag=19.4,
                     ra=61.7606, dec=-48.5876, n_exp=6, exp_sec=200,
                     latest_start="06:49"),
                dict(sci, utc="04:01-05:30", target="2025amlc", mag=22.8,
                     ra=58.766, dec=-49.2119, n_exp=4, exp_sec=1200,
                     requested_by="Wenkai", latest_start="05:41"),
                dict(sci, utc="05:30-06:04", target="AT 2026aklf", mag=19.9,
                     ra=124.2837, dec=4.204, n_exp=3, exp_sec=500,
                     latest_start="07:28")]}
    out = snap_frames(plan, {"AT 2026akll": (7, 200.0),
                             "2025amlc": (5, 1200.0), "SN gone": (3, 200.0)})
    akll, wd, bb, amom, amlc, aklf = out["timeline"]
    # two more 200 s frames (+8.9 min with readout): WDFS follows on and the
    # extinction leg still starts at its latest start, so no warning
    assert (akll["n_exp"], akll["exp_sec"]) == (7, 200)
    assert akll["frames_set"] == "5 x 200 s" and "topped_up" not in akll
    assert akll["utc"] == "01:41-02:18" and akll["latest_start"] == "02:41"
    assert wd["utc"] == "02:18-02:38" and bb["utc"] == "02:38-02:49"
    assert not any("latest start" in w for w in out["warnings"])
    assert (amlc["n_exp"], amlc["exp_sec"]) == (4, 1200)
    assert any(w.startswith("2025amlc: a request runs as asked")
               for w in out["warnings"])
    assert any("SN gone, which is not on the plan" in w
               for w in out["warnings"])
    # the moon: akll pays ~x1.4 at 31 deg; aklf has it set
    assert 1.35 < akll["sky_moon"] < 1.55 and 30 < akll["moon_sep"] < 32
    assert aklf["sky_moon"] == 1.0 and aklf["moon_sep"] is None
    # airmass against the ETC's 1.2: amom near the zenith is cheaper, aklf at
    # 1.3 dearer, akll at 1.2 about even
    assert amom["sky_airmass"] < 0.85 < 1.1 < aklf["sky_airmass"]
    assert 0.95 < akll["sky_airmass"] < 1.1
    assert "sky_moon" not in wd and "sky_moon" not in bb
    visits, _ = build_rows(out, {})
    row = {v["name"]: v for v in visits}
    want = snr_value("science", 19.5, 7, 200, akll["sky_moon"],
                     akll["sky_airmass"])
    assert row["AT 2026akll"]["snr"] == f"~{want:.0f}"
    assert want < snr_value("science", 19.5, 7, 200)
    assert row["AT 2026akll"]["observe"] == "7 x 200 s"
    assert "was 5 x 200 s" in row["AT 2026akll"]["note"]
    assert "moon 31 deg away" in row["AT 2026akll"]["note"]
    assert "moon" not in row["AT 2026aklf"]["note"]
    # the input is untouched
    assert plan["timeline"][0]["n_exp"] == 5 and "sky_moon" not in plan["timeline"][0]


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


def test_a_persons_target_keeps_its_frames_and_is_never_shortened(client):
    """A target someone asked for (here from the group sheet) keeps the frame
    count they gave: the planner's 900 s cap turned 3 x 1200 s into
    4 x 900 s. The run sheet names who asked, quotes their note without the
    importer's mark, shows their band, and never offers to shorten it. Our
    own ranking's targets are unchanged."""
    from scripts.run_sheet import build_rows
    rows = [
        {"name": "2026amin", "ra": 66.018133, "dec": -54.687046, "mag": 21.5,
         "priority": "P1", "instrument": "LLAMAS", "n_exposures": 3,
         "exposure_seconds": 1200, "requested_by": "Conor",
         "notes": "group sheet: rising shadow transient"},
        {"name": "2025amlc", "ra": 58.766029, "dec": -49.211928, "mag": 23.0,
         "band": "i", "priority": "P5", "instrument": "LLAMAS",
         "n_exposures": 3, "exposure_seconds": 1200, "requested_by": "Wenkai",
         "notes": "group sheet: blue TDE candidate"},
        {"name": "AT 2026akzd", "ra": 54.0, "dec": -28.0, "mag": 18.9,
         "priority": "P2", "instrument": "LLAMAS", "exposure_minutes": 10,
         "requested_by": "tabletop_night", "notes": "rank 19"}]
    assert all(r["status"] == "ok" for r in
               client.post("/v1/targets", headers=STUBBS, json=rows).json())
    plan = client.get(f"/v1/plan/preview?date={DATE}&instrument=LLAMAS",
                      headers=STUBBS).json()
    by = {e["target"]: e for e in plan["timeline"]}
    by.update({o["target"]: o for o in plan["overflow"]})

    amin = by["2026amin"]
    assert amin["n_exp"] == 3 and amin["exp_sec"] >= 1200
    # as asked: the moon stretches only our own targets (it made 1440 s)
    if "utc" in amin:
        assert amin["exp_sec"] == 1200 and amin.get("moon_factor", 1.0) == 1.0
    assert amin["requested_by"] == "Conor"
    assert amin["request_note"] == "rising shadow transient"
    assert amin.get("shorten_to") in (None, "no")
    ours = by["AT 2026akzd"]
    assert "requested_by" not in ours and "request_note" not in ours

    visits, backups = build_rows(plan)
    row = {v["name"]: v for v in visits}["2026amin"]
    assert row["what"] == "science P1, for Conor"
    assert row["observe"].startswith("3 x ") and "shorten" not in row
    assert row["note"] == "rising shadow transient"
    # scheduled or a backup, depending on room: either way it is theirs
    amlc = {r["name"]: r for r in visits + backups}["2025amlc"]
    assert "for Wenkai" in amlc.get("what", amlc.get("tier", ""))
    assert amlc["mag"] == "i 23" and amlc["observe"].startswith("3 x ")


def test_submitted_split_keeps_the_frame_count():
    from api.scheduler_bridge import submitted_split, request_fields

    class Q:
        n_exposures, exposure_seconds = 3, 1200.0
        requested_by, notes, band = "Conor", "group sheet: x", "r"

    assert submitted_split(Q, 4, 900) == (3, 1200)
    # the planner stretched the visit to fill a gap: same frames, longer each
    assert submitted_split(Q, 4, 970) == (3, 1290)

    class Ours:
        n_exposures, exposure_seconds = None, float("nan")
        requested_by, notes, band = "tabletop_night", "rank 3", "r"

    assert submitted_split(Ours, 3, 200) == (3, 200)
    assert request_fields(Ours) == {} and request_fields(None) == {}
    assert request_fields(Q)["request_note"] == "x"
