"""Exports of the observing plan (catalog / CSV / print sheet).

Focus: the sub-exposure breakdown ('N x Y s') is carried into the observer's
sheets — a submitter's requested cadence must not be lost — and the three
formats render without error.
"""
from api import plan_export


def _dash(target_extra=None):
    tgt = {"name": "SN-A", "obs_start": "01:00", "obs_end": "05:00",
           "obs_best": "03:00", "min_airmass": 1.1, "window_note": "up most of the night",
           "notes": "bumpy IIn"}
    tgt.update(target_extra or {})
    return {
        "plan": {"date": "2026-08-13", "instrument": "LDSS3", "moon": "grey",
                 "n_scheduled": 1, "twilight_start": "00:30", "twilight_end": "09:00",
                 "timeline": [{"utc": "01:00-01:30", "target": "SN-A",
                               "program": "CfA-Villar", "tier": "P1",
                               "ra": 10.0, "dec": -5.0, "mag": 19.0, "exp_min": 30}]},
        "targets": [tgt],
    }


def test_submitter_subexposure_spec_survives_to_sheets():
    dash = _dash({"n_exposures": 3, "exposure_seconds": 600})
    csv = plan_export.observing_csv(dash)
    txt = plan_export.observing_text(dash)
    assert "exp_spec" in csv.splitlines()[0]      # header present
    assert "3x600s" in csv
    assert "3x600s" in txt


def test_subexposure_derived_from_total_when_unspecified():
    # No submitter spec -> a cosmic-ray split is derived from the 30-min total.
    csv = plan_export.observing_csv(_dash())
    # the scheduler's split: the CR triplet, 900 s cap -> 3 x 600 s
    assert "3x600s" in csv


def test_all_three_formats_render():
    dash = _dash({"n_exposures": 2, "exposure_seconds": 900})
    assert "SN-A" in plan_export.catalog_text(dash)
    assert "SN-A" in plan_export.observing_csv(dash)
    assert "SN-A" in plan_export.observing_text(dash)


def test_llamas_catalog_export_is_the_gui_csv_with_planner_standards():
    """For LLAMAS the catalogue export is the GUI's own CSV ("Operating
    LLAMAS" v1.1.0): EQU rotator, and the planner's bright standards (the
    plan's ``standards``, not timeline rows) included with Gaia proper
    motions from ref/standard_proper_motions.csv."""
    dash = _dash()
    dash["plan"]["instrument"] = "LLAMAS"
    dash["plan"]["standards"] = [{"name": "LTT1020", "role": "mid",
                                  "ra": 28.707, "dec": -27.4749}]
    out = plan_export.catalog_text(dash).strip().splitlines()
    assert out[0].startswith("Object,RA,Dec,Epoch")
    names = [l.split(",")[0] for l in out[1:]]
    assert names == ["SN-A", "LTT1020"]
    ltt = out[2].split(",")
    assert ltt[7] == "EQU" and float(ltt[4]) > 0.02    # 0.311"/yr -> s/yr


def test_llamas_catalog_lists_standards_in_observing_order():
    """The GUI's Catalog tab opens in file order, so the catalogue follows
    the run sheet: start standard first, a mid-night one before the first
    visit after it, the end one last."""
    dash = _dash()
    dash["plan"]["instrument"] = "LLAMAS"
    dash["plan"]["timeline"].append(
        {"utc": "05:00-05:30", "target": "SN-B", "program": "CfA-Villar",
         "tier": "P1", "ra": 20.0, "dec": -5.0, "mag": 19.0, "exp_min": 30})
    dash["plan"]["standards"] = [
        {"name": "CD-34d241", "role": "start", "ra": 10.4454, "dec": -33.6524},
        {"name": "LTT1020", "role": "mid", "utc": "04:42", "ra": 28.707, "dec": -27.4749},
        {"name": "HILT600", "role": "end", "ra": 101.3057, "dec": 2.1374}]
    out = plan_export.catalog_text(dash).strip().splitlines()
    assert [l.split(",")[0] for l in out[1:]] == [
        "CD-34d241", "SN-A", "LTT1020", "SN-B", "HILT600"]


def test_sheets_list_the_planners_bright_standards_in_time_order():
    """The print sheet and CSV carry the planner's bright standards where they
    fall in the night: start first, a mid-night one before the first visit
    that starts after it (across 00 UT), end last."""
    dash = _dash()
    plan = dash["plan"]
    plan["timeline"] = [
        {"utc": "23:50-00:20", "target": "SN-A", "program": "CfA-Villar",
         "tier": "P1", "ra": 10.0, "dec": -5.0, "mag": 19.0, "exp_min": 10},
        {"utc": "04:49-05:09", "target": "SN-B", "program": "CfA-Villar",
         "tier": "P1", "ra": 11.0, "dec": -5.0, "mag": 19.0, "exp_min": 10},
    ]
    plan["standards"] = [
        {"name": "HILT600", "role": "end", "ra": 101.3, "dec": 2.1,
         "vmag": 10.44, "airmass": 1.4, "utc": None},
        {"name": "LTT1020", "role": "mid", "ra": 28.7, "dec": -27.5,
         "vmag": 11.52, "airmass": 1.51, "utc": "04:42"},
        {"name": "CD-34d241", "role": "start", "ra": 10.4, "dec": -33.7,
         "vmag": 11.23, "airmass": 1.04, "utc": None},
    ]
    order = [r[1]["name"] if r[0] == "std" else r[2]["target"]
             for r in plan_export.plan_rows(plan)]
    assert order == ["CD-34d241", "SN-A", "LTT1020", "SN-B", "HILT600"]

    csv_rows = plan_export.observing_csv(dash).splitlines()[1:]
    assert [r.split(",")[2] for r in csv_rows] == order
    assert "1x60s" in csv_rows[2] and "evening twilight" in csv_rows[0]
    # visit numbers are unchanged by the standards
    assert csv_rows[1].startswith("1,") and csv_rows[3].startswith("2,")

    txt = plan_export.observing_text(dash)
    assert "+ 3 bright standards" in txt
    lines = [l for l in txt.splitlines() if any(n in l for n in order)]
    assert [next(n for n in order if n in l) for l in lines] == order

    # nothing scheduled: no standards either
    plan["timeline"] = []
    assert plan_export.plan_rows(plan) == []


def test_shorten_to_reaches_the_csv_and_the_print_sheet():
    """The site's "Shorten to" (run sheet rule 4) is carried into the CSV as
    its own column and into the print sheet as "(late: ...)"; "no" stays a
    plain "no" in the CSV and adds nothing to the print sheet."""
    dash = _dash({"n_exposures": 3, "exposure_seconds": 200})
    plan = dash["plan"]
    plan["timeline"][0]["shorten_to"] = "1 x 200 s"
    plan["timeline"].append(
        {"utc": "05:00-05:30", "target": "SN-B", "program": "CfA-Villar",
         "tier": "P1", "ra": 20.0, "dec": -5.0, "mag": 22.6, "exp_min": 13,
         "shorten_to": "no"})
    rows = plan_export.observing_csv(dash).splitlines()
    header = rows[0].split(",")
    col = header.index("shorten_to")
    assert header[col + 1] == "note"
    assert rows[1].split(",")[col] == "1x200s"
    assert rows[2].split(",")[col] == "no"
    txt = plan_export.observing_text(dash)
    assert "3x200s (late: 1x200s)" in txt
    assert "late: no" not in txt and "(late:" not in txt.split("SN-B")[1]
    # older plans (no field) and standards leave it empty
    assert plan_export._shorten_text(None) == ""
    assert plan_export._shorten_text("--") == ""
