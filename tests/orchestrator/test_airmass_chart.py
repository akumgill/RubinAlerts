"""The run sheet's airmass chart is drawn from the same plan as the table, so
the airmass it shows for a visit must be the planner's airmass for it."""
import importlib.util
import os

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Two visits and the mid standard from the Dec 15 plan (local copy, Dec 15).
PLAN = {
    "date": "2026-12-15", "twilight_start": "01:12", "twilight_end": "08:03",
    "tz_offset": "UTC-3",
    "timeline": [
        {"utc": "01:12-01:31", "target": "SN 2026alag", "warmup": True,
         "ra": 33.4953, "dec": -16.5691, "mag": 18.8, "airmass": 1.02,
         "n_exp": 3, "exp_sec": 200},
        {"utc": "01:33-01:52", "target": "WDFS0238-36@am1.0-1.2",
         "ra": 39.604, "dec": -36.0398, "mag": 18.2, "airmass": 1.01,
         "n_exp": 3, "exp_sec": 200},
        {"utc": "02:15-03:44", "target": "2025amlc", "requested_by": "Wenkai",
         "ra": 58.766029, "dec": -49.211928, "mag": 22.8, "airmass": 1.07,
         "n_exp": 4, "exp_sec": 1200}],
    "standards": [{"name": "LTT1020", "role": "mid", "utc": "04:42",
                   "ra": 28.707, "dec": -27.4749, "vmag": 11.52}]}


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_REPO, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_chart_airmass_is_the_planners():
    rows = _load("airmass_chart").tracks(PLAN)
    by = {r["name"]: r for r in rows}
    assert set(by) == {"SN2026alag", "WDFS0238-36", "2025amlc", "LTT1020"}
    for e in PLAN["timeline"]:
        r = by["WDFS0238-36" if "@" in e["target"] else
               e["target"].replace(" ", "")]
        assert r["slot_x"].min() == pytest.approx(e["airmass"], abs=0.03)
    assert by["2025amlc"]["kind"] == "asked"
    assert by["WDFS0238-36"]["kind"] == "wdfs"
    assert by["LTT1020"]["kind"] == "standard"
    # a slot spans its UT range, and the night line spans twilight
    assert by["2025amlc"]["t0"] == pytest.approx(2.25)
    assert by["2025amlc"]["t1"] == pytest.approx(3 + 44 / 60)
    assert by["SN2026alag"]["night_t"][0] == pytest.approx(1.2)


def test_chart_is_written_and_the_sheet_links_it(tmp_path):
    pytest.importorskip("matplotlib")
    rs = _load("run_sheet")
    name = rs.airmass_chart(PLAN, str(tmp_path), "Airmass_20261215")
    assert name == "Airmass_20261215.png"
    assert (tmp_path / name).stat().st_size > 10_000
    visits, backups = rs.build_rows(PLAN)
    md = rs.render_markdown(PLAN, visits, backups, "2026-12-15", None, [], name)
    tex = rs.render_tex(PLAN, visits, backups, "2026-12-15", None, [], name)
    assert f"]({name})" in md
    assert r"\includegraphics" in tex and name in tex
    # no chart, no page and no link
    assert "includegraphics" not in rs.render_tex(PLAN, visits, backups,
                                                  "2026-12-15", None, [])
    assert "Airmass" not in rs.render_markdown(PLAN, visits, backups,
                                               "2026-12-15", None, [])
