"""The collaboration spreadsheet is the real submission interface.

These pin the sheet's own conventions (free-text magnitudes with bands and
surface brightnesses, 'NxMs' exposures, a 1-5 priority scale, a person in
Requested By) so a change in the workbook shows up as a failing test rather
than as a silently mis-sized exposure. The rows are the real ones from the
group's LLAMAS tabs.
"""
import importlib.util
import os
import sys

import pandas as pd
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The real header row, newlines and trailing spaces included.
H = {"target": "Target", "ra": "RA", "dec": "Dec",
     "ra_deg": "RA\n(J2000 deg)", "dec_deg": "Dec\n(J2000 deg)",
     "pri": "Priority \n(1-5; if 4 or 5, added to backup plan)",
     "phot": "Phot?\n(If yes, what bands)", "mag": "Apparent \nMag & Band",
     "exp": "Exposure Time", "by": "Requested By",
     "desc": 'Description \n(e.g, "interacting SNIc")', "link": "link",
     "best": "Best Observed (UTC):", "order": "Additional Note/Order "}


def _mod():
    path = os.path.join(_REPO, "scripts", "import_sheet.py")
    spec = importlib.util.spec_from_file_location("import_sheet", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _row(**kw):
    return {H[k]: v for k, v in kw.items()}


def test_parse_mag_keeps_band_and_spots_surface_brightness():
    m = _mod()
    assert m.parse_mag("22 in r") == (22.0, "r", "point", True)
    assert m.parse_mag("20.5 in g") == (20.5, "g", "point", True)
    assert m.parse_mag("23 in i") == (23.0, "i", "point", True)
    sb = m.parse_mag('22.1 mag arcsec⁻² in r at Re = 3.6"')
    assert sb[0] == pytest.approx(22.1) and sb[1] == "r"
    assert sb[2] == "surface_brightness"
    # the Dec 8 tab writes it "mag/as^2"
    assert m.parse_mag("~21.5 mag/as^2 in r")[:3] == (21.5, "r",
                                                     "surface_brightness")
    # no band stated -> r, but SAYS it was assumed, so the caller warns
    val, band, kind, said = m.parse_mag("20 mag/arcs^2")
    assert (val, band, kind, said) == (20.0, "r", "surface_brightness", False)
    assert m.parse_mag("16?")[:2] == (16.0, "r")
    assert m.parse_mag("")[0] != m.parse_mag("")[0]        # nan


def test_parse_exposure_reads_the_sheets_spellings():
    m = _mod()
    assert m.parse_exposure("3x1200s") == (3, 1200.0)
    assert m.parse_exposure("5 X 900") == (5, 900.0)
    assert m.parse_exposure("3x600") == (3, 600.0)
    # a multiplication sign, and a preference after the first spec
    assert m.parse_exposure("3×1200 s (4×1200 s preferred)") == (3, 1200.0)
    assert m.parse_exposure("whenever")[0] is None


def test_priority_and_tiers():
    m = _mod()
    assert m.parse_priority(1) == 1 and m.parse_priority("4") == 4
    assert m.parse_priority(0) is None and m.parse_priority("junk") is None
    assert [m.tier_for(n, "as-written") for n in (1, 2, 3, 4, 5)] == [
        "P1", "P2", "P3", "P4", "P5"]
    # on our night the group's rows sit below our P1/P2 ranking. Not P3:
    # the planner doubles a setting target's value, which lifts P3 to P1.
    assert [m.tier_for(n, "backup") for n in (1, 2, 3, 4, 5)] == [
        "P4", "P4", "P4", "P5", "P5"]
    # P0 is ours (an interrupt) and never comes from a sheet
    assert m.tier_for(None, "as-written") == "P3"
    assert "P0" not in {m.tier_for(n, t) for n in range(6) for t in m.TIER_MAPS}


def test_pick_sheet_finds_the_dec15_tab_despite_its_leading_space():
    m = _mod()
    names = [" LLAMAS 15th Dec - full night", "LLAMAS 8th Dec 2nd Half",
             "LDSS3 4th Oct - full night", "LDSS3 3rd Oct - first-half"]
    assert m.pick_sheet(names, "LLAMAS 15th Dec - full night") == names[0]
    assert m.pick_sheet(names, "15th Dec") == names[0]
    assert m.pick_sheet(names, "8th dec") == names[1]
    assert m.pick_sheet(names, "Oct") is None          # two tabs match
    assert m.pick_sheet(names, "Jan") is None
    assert m.pick_sheet(names, None) == names[0]


def test_rows_to_items_maps_the_real_column_names():
    m = _mod()
    df = pd.DataFrame([_row(
        target="2025amlc", ra="03:55:03.85", dec="-49:12:42.94",
        ra_deg="58.766029", dec_deg="-49.211928", pri="3",
        mag="23 in i", exp="3×1200 s (4×1200 s preferred)", by="Wenkai",
        desc="Unusually Blue Rubin TDE Candidate in AGN",
        link="https://lasair.lsst.ac.uk/objects/313871013537906708/",
        best="05:00", order="after 2026amin", phot="")])
    items, warnings = m.rows_to_items(df, instrument="LLAMAS")
    assert len(items) == 1
    it = items[0]
    assert it["name"] == "2025amlc" and it["priority"] == "P3"
    assert it["sheet_priority"] == 3
    assert (it["ra"], it["dec"]) == (58.766029, -49.211928)
    assert (it["band"], it["mag"], it["mag_kind"]) == ("i", 23.0, "point")
    assert (it["n_exposures"], it["exposure_seconds"]) == (3, 1200.0)
    # the PERSON is carried; the program comes from the API key, not the sheet
    assert it["requested_by"] == "Wenkai" and "program" not in it
    assert it["link"].startswith("https://lasair")
    # the importer's mark first, then everything an observer should read
    assert it["notes"].startswith("group sheet: Unusually Blue")
    for part in ("preferred", "after 2026amin", "best observed (UTC): 05:00"):
        assert part in it["notes"]
    assert any("read as 3 x 1200 s" in w for w in warnings)


def test_sexagesimal_when_degrees_are_blank_and_photometry_is_flagged():
    m = _mod()
    df = pd.DataFrame([_row(target="2026aabq", ra="23:23:45.523",
                            dec="-29:23:36.22", ra_deg="", dec_deg="",
                            pri="2", mag="18.6 in r", exp="3x600s", by="Brian",
                            desc="Fast declining IIb", phot="g, r")])
    items, warnings = m.rows_to_items(df)
    it = items[0]
    assert it["ra"] == pytest.approx(350.939679, abs=1e-5)
    assert it["dec"] == pytest.approx(-29.393394, abs=1e-5)
    assert any("sexagesimal" in w for w in warnings)
    assert "photometry asked: g, r" in it["notes"]
    assert any("spectra only" in w for w in warnings)


def test_backup_tiers_with_a_promoted_row():
    m = _mod()
    df = pd.DataFrame([
        _row(target="2026amin", ra_deg="66.018133", dec_deg="-54.687046",
             pri="1", mag="~21.5", exp="3x1200", by="Conor"),
        _row(target="2026alof", ra_deg="80.645913", dec_deg="-11.501575",
             pri="1", mag="16?", exp="3x600", by="Brian"),
        _row(target="2026adpo", ra_deg="56.301452", dec_deg="-35.571882",
             pri="4", mag="22 in r", exp="4x1200s", by="Conor")])
    items, _ = m.rows_to_items(df, tiers="backup", promote=["2026 AMIN"])
    assert [i["priority"] for i in items] == ["P1", "P4", "P5"]
    # nothing reserved unless named, and every row says so (a re-import
    # without --reserve releases a slot an earlier one held)
    assert [i["reserved"] for i in items] == [False, False, False]


def test_a_reserved_row_holds_a_slot_at_the_sheets_priority():
    """2025amlc (Wenkai, Dec 15): 4 x 1200 s at P1 still lost to our short
    visits and stayed a backup; --reserve holds it a fixed slot, and a
    reserved row keeps the sheet's priority without --promote."""
    m = _mod()
    df = pd.DataFrame([
        _row(target="2025amlc", ra_deg="58.766029", dec_deg="-49.211928",
             pri="1", mag="22.8 in g", exp="4×1200 s (5×1200 s preferred)",
             by="Wenkai"),
        _row(target="2026adpo", ra_deg="56.301452", dec_deg="-35.571882",
             pri="2", mag="22 in r", exp="4x1200s", by="Conor")])
    items, _ = m.rows_to_items(df, tiers="backup", reserve=["2025 AMLC"])
    assert [(i["name"], i["priority"], i["reserved"]) for i in items] == [
        ("2025amlc", "P1", True), ("2026adpo", "P4", False)]
    assert "P1, reserved" in m.review_table(items)


def test_reserve_naming_a_row_not_on_the_sheet_stops(tmp_path, capsys):
    m = _mod()
    csv = tmp_path / "tab.csv"
    pd.DataFrame([_row(target="2025amlc", ra_deg="58.766029",
                       dec_deg="-49.211928", pri="1", mag="22.8 in g",
                       exp="4x1200", by="Wenkai")]).to_csv(csv, index=False)
    assert m.main([str(csv), "--dry-run", "--reserve", "2025amlx"]) == 2
    assert m.main([str(csv), "--dry-run", "--json", "--reserve", "2025amlc"]) == 0
    out = capsys.readouterr().out
    assert '"reserved": true' in out and "P1, reserved" in out


def test_missing_required_column_is_an_error_not_a_silent_skip():
    m = _mod()
    with pytest.raises(ValueError, match="exposure"):
        m.rows_to_items(pd.DataFrame([{"Target": "x", "Priority": 1}]))


def test_a_row_on_one_of_our_targets_is_skipped_not_merged():
    """The queue merges same-position targets within a program, so posting a
    sheet row that sits on a target of our ranking would overwrite it (and,
    as a backup tier, demote it). The importer leaves such rows out."""
    m = _mod()
    items = [{"name": "AT 2026akwc", "ra": 52.0, "dec": -28.0,
              "instrument": "LLAMAS"},
             {"name": "2026amin", "ra": 66.018133, "dec": -54.687046,
              "instrument": "LLAMAS"}]
    queued = [
        {"id": 1, "name": "AT2026akwc", "status": "queued", "priority": "P1",
         "instrument": "LLAMAS", "canonical_ra": 52.0002, "canonical_dec": -28.0,
         "notes": "rank 4", "requested_by": "tabletop_night"},
        # an earlier import of the same row is ours to update, not a clash
        {"id": 2, "name": "2026amin", "status": "queued", "priority": "P4",
         "instrument": "LLAMAS", "canonical_ra": 66.018133,
         "canonical_dec": -54.687046, "notes": "group sheet: rising"},
        # withdrawn targets do not count
        {"id": 3, "name": "old", "status": "withdrawn", "instrument": "LLAMAS",
         "canonical_ra": 66.018133, "canonical_dec": -54.687046, "notes": ""}]
    assert list(m.clashes(items, queued)) == ["AT 2026akwc"]


def test_replace_withdraws_only_earlier_imports():
    m = _mod()
    queued = [
        {"id": 1, "status": "queued", "instrument": "LLAMAS",
         "notes": "group sheet: kept"},
        {"id": 2, "status": "queued", "instrument": "LLAMAS",
         "notes": "group sheet: taken off the sheet"},
        {"id": 3, "status": "queued", "instrument": "LLAMAS",
         "notes": "rank 3", "requested_by": "tabletop_night"},
        {"id": 4, "status": "queued", "instrument": "LDSS3",
         "notes": "group sheet: another instrument"},
        {"id": 5, "status": "observed", "instrument": "LLAMAS",
         "notes": "group sheet: done"}]
    assert [t["id"] for t in m.stale(queued, keep_ids=[1],
                                     instrument="LLAMAS")] == [2]


def test_our_own_rows_are_never_ingested():
    """Rows Requested By our group (Stubbs) are on the sheet for the others to
    see; we stage them from our ranking, so the importer skips them (Akum,
    Dec 15). Otherwise the faint ones our S/N cut dropped come back as
    requests at the old exposures."""
    m = _mod()
    df = pd.DataFrame([
        _row(target="AT 2026ameg", ra_deg="40.0", dec_deg="-30.0", pri="2",
             mag="22.0 in r", exp="3x200s", by="Akum (Stubbs/CfA)"),
        _row(target="2026anie", ra_deg="51.58", dec_deg="-35.10", pri="3",
             mag="19 in r", exp="3x900s", by="Conor")])
    items, warnings = m.rows_to_items(df, instrument="LLAMAS")
    assert [i["name"] for i in items] == ["2026anie"]
    assert any("skipped 1 row(s) of our own" in w and "AT 2026ameg" in w
               for w in warnings)
    assert m.is_ours("Chris Stubbs") and not m.is_ours("Wenkai")
