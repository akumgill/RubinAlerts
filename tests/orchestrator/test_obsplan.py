"""Tests for the operator observing-plan bundle (item G): the TCS catalog
serializer against the REAL ref/march_obs_run/catalog.cat row format, the
plan-sheet golden line, the provisional LLAMAS macro, and the /v1/obsplan
endpoint (auth, 1-6 batch validation, triplet arithmetic, ordering)."""
import importlib
import json
import os

import pytest

from orchestrator.obsfiles import (dec_dms, exp_str, llamas_macro, plan_sheet,
                                   ra_hms, tcs_catalog)

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# the real LTT2415 row from ref/march_obs_run/catalog.cat (line 5)
LTT2415_RA = (5 + 56 / 60 + 24.30 / 3600) * 15.0
LTT2415_DEC = -(27 + 51 / 60 + 28.80 / 3600)


def test_tcs_catalog_matches_real_row_column_for_column():
    with open(os.path.join(_REPO, "ref", "march_obs_run", "catalog.cat")) as f:
        real = f.read().splitlines()[4].split("\t")     # the LTT2415 row
    assert real[1] == "LTT2415"
    # the real file is an LDSS3 catalogue with zero proper motions
    ours = tcs_catalog([{"name": "LTT2415", "ra": LTT2415_RA,
                         "dec": LTT2415_DEC, "n_exp": 3, "exp_sec": 60}],
                       proper_motions={})
    fields = ours.strip().split("\t")
    assert len(real) == 15 and len(fields) == 16
    # column-for-column on the real file's 15; ours renumbers from 1 and
    # appends the epoch that LCO's current format page lists as field 16
    assert fields[1:15] == real[1:]
    assert fields[0] == "1"
    assert fields[15] == "2000.0"


def test_tcs_catalog_numbering_and_shape():
    rows = [{"name": f"T{i}", "ra": 10.0 * i + 1, "dec": -5.0 * i,
             "n_exp": 3, "exp_sec": 600} for i in range(3)]
    lines = tcs_catalog(rows).strip().split("\n")
    assert [l.split("\t")[0] for l in lines] == ["1", "2", "3"]
    for l in lines:
        f = l.split("\t")
        assert len(f) == 16
        assert f[4:9] == ["2000.0", "0.0", "0.0", "-62.5", "HRZ"]
        assert f[9:12] == f[12:15] == ["00:00:00.0", "+00:00:00", "2000.0"]
        assert f[15] == "2000.0"


def test_tcs_catalog_names_have_no_whitespace_and_standards_list_once():
    rows = [{"name": "AT 2026akwg", "ra": 169.3, "dec": -3.0},
            {"name": "WDFS0238-36@am1.0-1.2", "ra": 39.6, "dec": -36.0},
            {"name": "WDFS0238-36@am1.5-2.0", "ra": 39.6, "dec": -36.0}]
    lines = tcs_catalog(rows).strip().split("\n")
    assert [l.split("\t")[1] for l in lines] == ["AT2026akwg", "WDFS0238-36"]
    assert [l.split("\t")[0] for l in lines] == ["1", "2"]


def test_plan_sheet_golden_line():
    row = {"name": "2026anl", "ra": 106.353417, "dec": 19.069708,
           "mag": 19.5, "priority": "P1", "instrument": "LLAMAS",
           "n_exp": 3, "exp_sec": 900, "notes": "Priority target"}
    line = plan_sheet([row], date="2026-01-23").strip()
    assert line == ("2026anl\t07:05:24.82\t+19:04:10.95\t106.353417\t"
                    "19.069708\t1\t2026-01-23\tLLAMAS\t19.5\t3x900s\t"
                    "Priority target\tN/A")


def test_tcs_catalog_llamas_rotator_and_standard_proper_motion():
    """LLAMAS lines carry rotator 0.0 EQU ("Operating LLAMAS" v1.1.0), and a
    standard its proper motion in the TCS units (RA s of time/yr, Dec "/yr)
    with the position carried back to 2000.0."""
    pms = {"LTT1020": (28.7110175, -27.4776256, 2016.0, 0.3110, -0.2321)}
    rows = [{"name": "AT 2026akwc", "ra": 61.6962, "dec": -47.7446},
            {"name": "LTT1020", "ra": 28.707, "dec": -27.4749}]
    sci, ltt = [l.split("\t") for l in
                tcs_catalog(rows, instrument="LLAMAS",
                            proper_motions=pms).strip().split("\n")]
    assert sci[5:9] == ["0.0", "0.0", "0.0", "EQU"]
    assert ltt[2] == "01:54:50.27" and ltt[3].startswith("-27:28:35.7")
    assert abs(float(ltt[5]) - 0.3110 / 0.887 / 15) < 2e-4   # s/yr, no cos
    assert float(ltt[6]) == -0.2321 and ltt[7:9] == ["0.0", "EQU"]
    # any other instrument keeps the LDSS3 file's rotator
    assert tcs_catalog(rows[:1]).split("\t")[7:9] == ["-62.5", "HRZ"]


def test_llamas_macro_is_a_readable_summary():
    row = {"name": "SN-X", "ra": 150.0, "dec": -29.0, "n_exp": 3,
           "exp_sec": 600}
    macro = llamas_macro([row])
    assert "Single, SLOW, 3 x 600s" in macro and "SN-X" in macro
    assert ra_hms(150.0) in macro and dec_dms(-29.0) in macro


def test_exp_str_triplets():
    assert exp_str({"n_exp": 3, "exp_sec": 900}) == "3x900s"
    assert exp_str({"n_exp": 1, "exp_sec": 120}) == "1x120s"


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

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


def test_obsplan_endpoint(client):
    # auth required
    assert client.post("/v1/obsplan",
                       json={"target_ids": [1]}).status_code == 401

    ids = []
    for i, extra in enumerate([
            {"n_exposures": 3, "exposure_seconds": 1170},
            {"exposure_minutes": 30},          # -> 3 x 600 s triplet
            {"exposure_minutes": 45}]):
        item = {"name": f"SN-{i}", "ra": 280.0 + 5 * i, "dec": -29.0,
                "priority": "P1", "instrument": "LLAMAS", "mag": 19.0}
        item.update(extra)
        r = client.post("/v1/targets", headers=STUBBS, json=[item])
        assert r.json()[0]["status"] == "ok"
        ids.append(r.json()[0]["id"])

    # batch-size validation: empty and >6 rejected with the protocol message
    assert client.post("/v1/obsplan", headers=STUBBS,
                       json={"target_ids": []}).status_code == 422
    seven = client.post("/v1/obsplan", headers=STUBBS,
                        json={"target_ids": list(range(1, 8))})
    assert seven.status_code == 422 and "batches of 4-6" in seven.json()["detail"]
    # unknown id
    assert client.post("/v1/obsplan", headers=STUBBS,
                       json={"target_ids": [999]}).status_code == 422

    r = client.post("/v1/obsplan", headers=STUBBS, json={
        "target_ids": ids, "instrument": "LLAMAS", "date": "2026-08-16"})
    assert r.status_code == 200
    b = r.json()
    assert sorted(b["order"]) == ["SN-0", "SN-1", "SN-2"]
    # TCS catalog: 3 rows x 15 tab fields
    cat_lines = b["catalog_cat"].strip().split("\n")
    assert len(cat_lines) == 3
    assert all(len(l.split("\t")) == 16 for l in cat_lines)
    # triplet arithmetic: explicit spec kept; totals split into 3 x N (10 s
    # rounding)
    assert "3x1170s" in b["plan_txt"]
    assert "3x600s" in b["plan_txt"]       # 30 min -> 600 s subs
    assert "3x900s" in b["plan_txt"]       # 45 min -> 900 s subs
    assert "SLOW" in b["instrument_macro"]
    # LLAMAS: rotator EQU in the TCS lines, and the GUI's own catalogue
    assert all(l.split("\t")[8] == "EQU" for l in cat_lines)
    assert b["llamas_csv"].startswith("Object,RA,Dec,Epoch")
    # ordering follows tonight's observability windows: RA 280 rises (and
    # sets) before RA 290 on any night, so SN-0 precedes SN-2
    assert b["order"].index("SN-0") < b["order"].index("SN-2")


def test_night_plan_matches_the_collaboration_convention():
    """The observer's night plan follows the table Yize circulates: pipe-
    delimited name/ra/dec/mag/exposure/nexp/exptime/start, absolute UTC start,
    and none of the plan-sheet's tool-facing columns."""
    from datetime import datetime
    from orchestrator.obsfiles import night_plan
    rows = [{"name": "LTT6248", "ra": 234.749167, "dec": -28.592778,
             "mag": 11.797, "n_exp": 1, "exp_sec": 60,
             "start": datetime(2026, 9, 5, 23, 35, 35)},
            {"name": "2024lwa", "ra": 338.196074, "dec": -9.447009,
             "mag": 20, "n_exp": 3, "exp_sec": 900,
             "start": datetime(2026, 9, 6, 0, 17, 35)}]
    out = night_plan(rows).strip().split("\n")
    assert out[0].split("|")[1].strip() == "name"
    assert [c.strip() for c in out[0].split("|")[1:-1]] == [
        "name", "ra", "dec", "mag", "exposure", "nexp", "exptime", "start"]
    first = [c.strip() for c in out[1].split("|")[1:-1]]
    assert first[0] == "LTT6248"
    assert first[4] == "1x60" and first[5] == "1.0" and first[6] == "60.0"
    assert first[7] == "2026-09-05 23:35:35"
    # a row with no start is tolerated rather than crashing the bundle
    assert "—" in night_plan([{"name": "x", "ra": 10.0, "dec": -5.0,
                               "mag": None, "n_exp": 3, "exp_sec": 900}])


def test_overhead_is_flat_with_no_slew_term():
    """Calibrated against real plans: a 96-deg slew cost no more than a 7-deg
    one, so the slew term is disabled and must not reintroduce itself (nor
    divide by a zero rate)."""
    from orchestrator.config import LLAMASConfig
    c = LLAMASConfig()
    assert c.overhead_minutes == 7.0
    assert c.acquisition_buffer_minutes == 0.0
    assert c.slew_rate_deg_per_min == 0.0


def test_block_planning_spreads_targets_across_consecutive_nights(client):
    """Adjacent nights must not be planned independently.

    24 h apart the sky barely moves, so scheduling each night on its own picks
    almost the same targets twice — which is exactly what our planner did when
    backtested against Yize Dong's real Sep 6/7 plans. Sharing the ledger
    across the block makes the pool spread instead.
    """
    # a pool of well-placed targets, more than one night can hold
    pool = [("blk-a", 320.0), ("blk-b", 324.0), ("blk-c", 328.0),
            ("blk-d", 332.0), ("blk-e", 336.0), ("blk-f", 340.0)]
    for name, ra in pool:
        r = client.post("/v1/targets", headers=STUBBS, json=[{
            "name": name, "ra": ra, "dec": -29.0, "mag": 20.0,
            "priority": "P2", "instrument": "LLAMAS",
            "n_exposures": 3, "exposure_seconds": 900}])
        assert r.json()[0]["status"] == "ok"

    blk = client.get("/v1/plan/block?date=2026-09-06&instrument=LLAMAS",
                     headers=STUBBS).json()
    # Sep 6 + Sep 7 are calendar-adjacent LLAMAS nights -> one block
    assert blk["block"] == ["2026-09-06", "2026-09-07"]
    per_night = [{e["target"] for e in n["timeline"]} for n in blk["nights"]]
    assert all(per_night), "each night of the block should schedule something"
    # THE point: no target is planned twice across the block
    assert not (per_night[0] & per_night[1]), (
        f"target scheduled on both nights: {per_night[0] & per_night[1]}")
    # and the block genuinely covers more of the pool than one night alone
    solo = {e["target"] for e in client.get(
        "/v1/plan/preview?date=2026-09-06&instrument=LLAMAS",
        headers=STUBBS).json()["timeline"]}
    assert len(per_night[0] | per_night[1]) > len(solo)


def test_block_for_isolated_night_is_just_that_night(client):
    from api.scheduler_bridge import block_for, night_blocks
    assert [str(n["date"]) for n in block_for("2026-12-15", "LLAMAS")] == \
        ["2026-12-15"]
    # blocks never merge across instruments or non-adjacent dates
    for b in night_blocks():
        assert len({n.get("instrument") for n in b}) == 1


def test_split_subexposures_matches_the_collaboration_convention():
    """Their plans vary the COUNT and keep sub-exposures at 900-1200 s. Naive
    total/3 produced a 2140 s sub-exposure for a mag-22 target, which is
    unusable for cosmic rays and tracking."""
    from orchestrator.obsfiles import split_subexposures as sx
    assert sx(30) == (3, 600.0)      # these three strings appear verbatim
    assert sx(45) == (3, 900.0)      # in Yize's Sep 6/7 and Oct 3 packages
    assert sx(60) == (3, 1200.0)
    n, sec = sx(107)
    assert sec <= 1200 and n * sec == pytest.approx(107 * 60, abs=60)
    assert sx(None)[0] == 3 and sx(0)[1] == 0.0     # degrades, never divides by 0


def test_request_package_escapes_generated_names_but_not_authored_prose():
    """The YAML is LaTeX the PI wrote and legitimately contains maths; target
    names come out of the queue and legitimately contain underscores. Escaping
    the first breaks the document, not escaping the second breaks the build."""
    from orchestrator.obsfiles import request_package
    meta = {"pi": "Stubbs", "instrument": "LLAMAS", "contact_name": "A Gill",
            "contact_email": "a@example.org", "contact_phone": "555",
            "science_program": r"Counts of $\sim 20{,}000$ per frame.",
            "catalog_file": "Stubbs_Magellan_1102_catalog",
            "calibrations_day": [r"flats at $\sim 30{,}000$"]}
    night = {"date": "2026-11-02", "targets": [
        {"name": "2026adpo_image", "priority": "P1", "mag": 22.0,
         "n_exp": 3, "exp_sec": 1200},
        {"name": "LTT9239", "mag": 12.07, "is_standard": True,
         "n_exp": 1, "exp_sec": 60}]}
    tex = request_package([night], meta)
    # authored maths survives verbatim
    assert r"$\sim 20{,}000$" in tex and r"flats at $\sim 30{,}000$" in tex
    # generated underscore is escaped, or pdflatex fails
    assert r"2026adpo\_image" in tex
    assert r"Stubbs\_Magellan\_1102\_catalog" in tex
    # the shapes the reference package uses
    assert "November 02, 2026 LLAMAS Stubbs Observing Request Package" in tex
    assert "(1st Priority)" in tex
    assert "Spectroscopic Standard Star LTT9239 (V mag = 12.07)" in tex
    assert "Spectrum: 3x1200s" in tex
    assert tex.rstrip().endswith(r"\end{document}")


def test_request_package_puts_a_nights_airmass_chart_under_its_timeline():
    """The chart sits after the night's list, before Data Transfer, with
    graphicx loaded; a night without one leaves the document as it was."""
    from orchestrator.obsfiles import request_package
    meta = {"pi": "Stubbs", "instrument": "LLAMAS", "contact_name": "A",
            "contact_email": "a@b.c", "contact_phone": "1",
            "science_program": "x", "catalog_file": "cat"}
    targets = [{"name": "AT 2026akwc", "priority": "P1", "mag": 22.6,
                "n_exp": 3, "exp_sec": 250}]
    plain = request_package([{"date": "2026-12-15", "targets": targets}], meta)
    assert "graphicx" not in plain and "includegraphics" not in plain
    tex = request_package([{"date": "2026-12-15", "targets": targets,
                            "airmass_chart": "Airmass_20261215.png"}], meta)
    assert "\\usepackage{graphicx}" in tex
    at = tex.index("{Airmass_20261215.png}")
    assert tex.index("AT 2026akwc") < at < tex.index("\\section{Data Transfer}")
    assert "Airmass of each target through the night" in tex


def test_request_package_refuses_an_incomplete_submission():
    """An observing request goes out under the PI's name; a half-filled one is
    worse than an error."""
    from orchestrator.obsfiles import request_package
    with pytest.raises(ValueError, match="missing"):
        request_package([{"date": "2026-11-02", "targets": []}],
                        {"pi": "Stubbs", "instrument": "LLAMAS"})
    with pytest.raises(ValueError, match="no nights"):
        request_package([], {"pi": "S", "instrument": "L", "contact_name": "n",
                             "contact_email": "e", "contact_phone": "p",
                             "science_program": "s", "catalog_file": "c"})


def test_standard_prints_the_band_its_magnitude_is_actually_in():
    """The classic flux standards are quoted in V, but the Boyd HST white
    dwarfs are Gaia DR3 G. Printing one as the other is a false statement in a
    document the observer acts on."""
    from orchestrator.obsfiles import request_package
    meta = {"pi": "Stubbs", "instrument": "LLAMAS", "contact_name": "A",
            "contact_email": "a@b.c", "contact_phone": "1",
            "science_program": "x", "catalog_file": "cat"}
    night = {"date": "2026-11-14", "targets": [
        {"name": "WDFS0122-30@am1.0-1.3", "mag": 18.66, "band": "G",
         "is_standard": True, "n_exp": 3, "exp_sec": 340},
        {"name": "LTT9239", "mag": 12.07, "band": "V",
         "is_standard": True, "n_exp": 1, "exp_sec": 60},
        {"name": "no-band-given", "mag": 11.0, "is_standard": True,
         "n_exp": 1, "exp_sec": 60}]}
    tex = request_package([night], meta)
    assert "(Gaia G = 18.66)" in tex
    assert "(V mag = 12.07)" in tex
    assert "(V mag = 11)" in tex          # V remains the sensible default
    assert "V mag = 18.66" not in tex     # the bug this covers


def test_request_package_lists_the_planners_bright_standards_in_order():
    """The planner's mid-night and end-of-night bright standards hold time in
    the plan but are not timeline rows. They were in both catalogues with no
    instruction to take them; the PDF and the timeline file must list them at
    their UT, with the start standard first and the end standard last. An
    airmass leg with no queue to ask prints its Gaia G band, not V."""
    from scripts.make_request_package import (plan_to_night,
                                              planner_standard_rows,
                                              timeline_with_standards)
    plan = {"date": "2026-12-15", "timeline": [
        {"target": "SN A", "ra": 10.0, "dec": -20.0, "exp_min": 10,
         "utc": "01:12-01:31", "tier": "P1"},
        {"target": "WDFS0238-36@am1.0-1.2", "ra": 39.6, "dec": -36.0,
         "exp_min": 10, "utc": "04:07-04:26", "mag": 18.2},
        {"target": "SN B", "ra": 150.0, "dec": 1.0, "exp_min": 10,
         "utc": "04:49-05:09", "tier": "P1"}],
        "standards": [
        {"name": "CD-34d241", "role": "start", "ra": 10.4, "dec": -33.6,
         "vmag": 11.23, "utc": None},
        {"name": "LTT1020", "role": "mid", "ra": 28.7, "dec": -27.5,
         "vmag": 11.52, "utc": "04:42"},
        {"name": "HILT600", "role": "end", "ra": 101.3, "dec": 2.1,
         "vmag": 10.44, "utc": None}]}
    names = [t["name"] for t in plan_to_night(plan)["targets"]]
    assert names == ["SN A", "WDFS0238-36@am1.0-1.2", "LTT1020", "SN B",
                     "HILT600"]
    wd = plan_to_night(plan)["targets"][1]
    assert wd["band"] == "G"
    # the Cooke extinction star's magnitude is SDSS g, not Gaia G (the Dec 15
    # packet printed "Gaia G = 17.43" for it)
    bb = dict(plan, timeline=[{"target": "BB060432-365105@am1.7-1.89",
                               "ra": 91.1, "dec": -36.9, "exp_min": 1.5,
                               "utc": "00:35-00:46", "mag": 17.4, "band": "g"}],
              standards=[])
    assert plan_to_night(bb)["targets"][0]["band"] == "g"

    rows = [{"name": e["target"], "start": e["utc"].split("-")[0]}
            for e in plan["timeline"]]
    std_rows = planner_standard_rows(plan, plan["date"])
    order = [r["name"] for r in timeline_with_standards(rows, std_rows)]
    assert order == ["CD-34d241", "SN A", "WDFS0238-36@am1.0-1.2",
                     "LTT1020", "SN B", "HILT600"]
    # the people-facing table shows tonight's position, not the list's:
    # LTT1020 is 20" from its standards.txt position by 2026
    (ltt,) = [r for r in std_rows if r["name"] == "LTT1020"]
    years = 2026 + 11 / 12 + 14 / 365.25 - 2016.0
    assert abs(ltt["dec"] - (-27.4776256 - 0.2321 * years / 3600)) < 1e-6


def test_preview_exp_min_is_shutter_time_not_the_charged_slot(client):
    """exp_min is split into sub-exposures by the plan table, the exports and
    the request package, so it must be shutter-open time. It used to carry the
    charged figure (exposure + 7 min setup), which put 3x340 s on the Dec 15
    sheet for a 10-min LLAMAS exposure and would have slipped the night by
    ~7 min per target."""
    from orchestrator.config import LLAMASConfig
    from scripts.make_request_package import plan_to_night
    r = client.post("/v1/targets", headers=STUBBS, json=[{
        "name": "shutter-a", "ra": 320.0, "dec": -29.0, "mag": 19.0,
        "priority": "P1", "instrument": "LLAMAS", "exposure_minutes": 10}])
    assert r.json()[0]["status"] == "ok"
    p = client.get("/v1/plan/preview?date=2026-09-06&instrument=LLAMAS",
                   headers=STUBBS).json()
    (e,) = [x for x in p["timeline"] if x["target"] == "shutter-a"]
    overhead = LLAMASConfig().overhead_minutes
    assert e["exp_min"] >= 10.0 - 0.2
    assert e["exp_min"] + overhead <= e["slot_min"] + 0.2
    if e["slot_min"] <= 10.0 + overhead + 0.2:      # not gap-filled
        (row,) = [t for t in plan_to_night(p)["targets"]
                  if t["name"] == "shutter-a"]
        assert (row["n_exp"], row["exp_sec"]) == (3, 200.0)


def test_llamas_gui_catalog_format_and_proper_motion():
    """The LLAMAS GUI's CSV ("Operating LLAMAS" v1.1.0): header, EQU rotator,
    one line per star, and its PM RA in seconds of time per year. EG 21 is
    the manual's own example: Gaia pmra* 39.7 mas/yr at dec -68.6 must come
    out as 0.007248, and pmdec -103.2 mas/yr as -0.1032 "/yr."""
    from orchestrator.obsfiles import llamas_gui_catalog, LLAMAS_GUI_HEADER
    pms = {"EG21": (47.62917, -68.60094, 2000.0, 0.039668, -0.103237),
           "LTT1020": (28.7110175, -27.4776256, 2016.0, 0.3110, -0.2321)}
    rows = [{"name": "AT 2026akwc", "ra": 61.6962, "dec": -47.7446},
            {"name": "EG21@am1.0-1.2", "ra": 47.62917, "dec": -68.60094},
            {"name": "EG21@am1.5-2.0", "ra": 47.62917, "dec": -68.60094},
            {"name": "LTT1020", "ra": 28.707, "dec": -27.4749}]
    out = llamas_gui_catalog(rows, pms).strip().splitlines()
    assert out[0] == LLAMAS_GUI_HEADER
    sci = out[1].split(",")
    assert sci[0] == "AT2026akwc" and sci[3:] == ["2000", "0.000000", "0.000000",
                                                  "0.0", "EQU"]
    eg = out[2].split(",")
    assert eg[0] == "EG21" and abs(float(eg[4]) - 0.007248) < 2e-6
    assert abs(float(eg[5]) + 0.103237) < 1e-6
    assert sum(1 for l in out if l.startswith("EG21,")) == 1   # legs listed once
    # LTT1020 (a planner standard, passed as a row) gets its Gaia position
    # carried back 16 yr to 2000.0: 0.311"/yr * 16 / cos(-27.48) = 5.6" =
    # 0.37 s of RA: Gaia 01:54:50.64 -> 50.27
    ltt = [l for l in out if l.startswith("LTT1020,")][0].split(",")
    assert ltt[1] == "01:54:50.27" and ltt[2].startswith("-27:28:35.7")
    # stars in the PM file that are not rows are NOT appended
    assert len(out) == 1 + 3


def test_dec_seconds_places_and_carry():
    """The LLAMAS GUI catalogue writes Dec with one decimal on the seconds
    (the GUI's parser took only SS.S); the TCS catalogue keeps two."""
    d = -(33 + 39 / 60 + 8.43 / 3600)
    assert dec_dms(d) == "-33:39:08.43"
    assert dec_dms(d, places=1) == "-33:39:08.4"
    # 59.97" rounds up to the next minute at 1 decimal, not to '60.0'
    d = -(10 + 59.97 / 3600)
    assert dec_dms(d) == "-10:00:59.97"
    assert dec_dms(d, places=1) == "-10:01:00.0"
    assert dec_dms(5.5, places=1) == "+05:30:00.0"


def test_llamas_gui_catalog_backups_go_last_with_one_decimal_dec():
    """Backups follow the night's pointings, once each, and every Dec in the
    GUI file has exactly one decimal on the seconds; RA keeps two."""
    import re
    from orchestrator.obsfiles import llamas_gui_catalog
    rows = [{"name": "AT 2026akwc", "ra": 61.6962, "dec": -47.7446},
            {"name": "WDFS0238-36@am1.0-1.2", "ra": 39.6037, "dec": -36.0398}]
    backups = [{"name": "AT 2026amjw", "ra": 150.11, "dec": 2.2},
               {"name": "AT 2026akwc", "ra": 61.6962, "dec": -47.7446}]
    out = llamas_gui_catalog(rows, {}, backups=backups).strip().splitlines()
    names = [l.split(",")[0] for l in out[1:]]
    assert names == ["AT2026akwc", "WDFS0238-36", "AT2026amjw"]
    for line in out[1:]:
        ra, dec = line.split(",")[1:3]
        assert re.fullmatch(r"\d{2}:\d{2}:\d{2}\.\d{2}", ra), ra
        assert re.fullmatch(r"[+-]\d{2}:\d{2}:\d{2}\.\d", dec), dec


def test_plan_backups_carry_their_position():
    """plan_to_backup keeps the overflow's position, so the package can put
    the backups in the GUI catalogue; sky-ruled-out targets and standards
    stay out, as before."""
    from scripts.make_request_package import plan_to_backup
    plan = {"overflow": [
        {"target": "AT 2026amjw", "tier": "P2", "ra": 150.11, "dec": 2.2,
         "reason": "below the line for tonight (time/priority)"},
        {"target": "AT 2026zzz", "tier": "P2",
         "reason": "never inside its airmass range"},
        {"target": "WDFS0956-38@am1.0-1.2", "tier": "P0", "ra": 149.2,
         "dec": -38.7, "reason": "below the line for tonight"}]}
    queue = {"AT 2026amjw": {"mag": 20.2, "n_exposures": 3,
                             "exposure_seconds": 200.0}}
    (b,) = plan_to_backup(plan, queue)
    assert (b["name"], b["ra"], b["dec"]) == ("AT 2026amjw", 150.11, 2.2)
    assert (b["n_exp"], b["exp_sec"]) == (3, 200.0)
