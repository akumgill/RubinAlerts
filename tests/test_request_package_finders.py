"""Finder-chart bookkeeping in the request package (offline: skip=True)."""
import importlib.util
import os

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mod():
    spec = importlib.util.spec_from_file_location(
        "mrp", os.path.join(_REPO, "scripts", "make_request_package.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_one_finder_per_catalogue_name(tmp_path):
    rows = [{"name": "AT 2026akwg", "ra": 169.35, "dec": -3.0},
            {"name": "WDFS0238-36@am1.0-1.2", "ra": 39.6, "dec": -36.0},
            {"name": "WDFS0238-36@am1.5-2.0", "ra": 39.6, "dec": -36.0}]
    made, missing = _mod()._write_finders(rows, str(tmp_path), skip=True)
    # names match the catalogue (no spaces, one per star), and a skipped
    # chart is reported missing, never silently dropped
    assert made == []
    assert missing == ["AT2026akwg", "WDFS0238-36"]


def test_flat_legacy_cutout_falls_back_to_dss2(monkeypatch):
    """Off the DR10 footprint the cutout service returns a flat grey image
    rather than an error (WDFS0956-38 came back uniform 32). That must count
    as no image, so the chart falls through to DSS2 instead of being blank."""
    import io
    import numpy as np
    from PIL import Image
    import orchestrator.finders as fd

    def _jpg(arr):
        b = io.BytesIO()
        Image.fromarray(arr.astype("uint8")).save(b, format="JPEG")
        return b.getvalue()

    flat = _jpg(np.full((64, 64, 3), 32))
    rng = np.random.default_rng(0)
    stars = _jpg(rng.integers(0, 255, (64, 64, 3)))
    monkeypatch.setattr(fd, "_get", lambda url, timeout=60.0:
                        flat if "legacysurvey" in url else stars)
    img, source = fd.fetch_cutout(149.2375, -38.6917)
    assert source == "DSS2" and img is not None


def test_package_writes_the_run_sheet_from_the_same_plan(tmp_path):
    """One build, one plan: the run sheet lands in the package folder and
    lists the request's visits in the same order."""
    import json
    import re
    plan = {"tz_offset": "UTC-3", "twilight_start": "01:12", "twilight_end": "08:03",
            "timeline": [
                {"target": "SN 2026alag", "utc": "01:12-01:31", "tier": "P2",
                 "ra": 33.4953, "dec": -16.5691, "mag": 18.8, "n_exp": 3,
                 "exp_sec": 200, "exp_min": 10.0, "latest_start": "04:36"},
                {"target": "AT 2026ajis", "utc": "05:51-06:21", "tier": "P2",
                 "ra": 53.5272, "dec": -28.0146, "mag": 23.0, "n_exp": 3,
                 "exp_sec": 410, "exp_min": 20.5, "latest_start": "06:30"}],
            "overflow": [],
            "standards": [
                {"name": "CD-34d241", "role": "start", "vmag": 11.23, "utc": None}]}
    pj = tmp_path / "plan.json"
    pj.write_text(json.dumps(plan))
    notes = tmp_path / "notes.yaml"
    notes.write_text('"AT 2026ajis": host 1.7 arcsec away\n')
    rc = _mod().main(["--date", "2026-12-15", "--plan-json", str(pj),
                      "--meta", os.path.join(_REPO, "ref", "request_package_stubbs.yaml"),
                      "--notes", str(notes), "--out-dir", str(tmp_path),
                      "--no-finders", "--no-compile"])
    assert rc == 0
    pkg = tmp_path / "Stubbs_Magellan_1215_2026"
    sheet = (pkg / "RunSheet_20261215.md").read_text()
    names = re.findall(r"^\| \d+ \|(?:[^|]*\|){3} \*\*([^*]+)\*\*", sheet, re.M)
    gui = [l.split(",")[0] for l in
           (pkg / "ObsPlan" / "Stubbs_Magellan_1215_llamas.csv").read_text().splitlines()[1:]]
    assert names == gui == ["CD-34d241", "SN2026alag", "AT2026ajis"]
    assert "host 1.7 arcsec away" in sheet
    # the re-plan line on the sheet points at the shared site
    assert "magnets-collab.onrender.com" in sheet


def test_package_draws_one_airmass_chart_for_the_request_and_the_sheet(tmp_path):
    """The request PDF shows the run sheet's airmass chart under its
    timeline: one PNG in the package, named in both documents."""
    import json
    import pytest
    pytest.importorskip("matplotlib")
    plan = {"date": "2026-12-15", "tz_offset": "UTC-3",
            "twilight_start": "01:12", "twilight_end": "08:03",
            "timeline": [
                {"target": "AT 2026akwc", "utc": "01:52-02:14", "tier": "P1",
                 "ra": 41.0, "dec": -32.0, "mag": 22.6, "n_exp": 3,
                 "exp_sec": 250, "exp_min": 12.5, "latest_start": "07:00"}],
            "overflow": [], "standards": []}
    pj = tmp_path / "plan.json"
    pj.write_text(json.dumps(plan))
    rc = _mod().main(["--date", "2026-12-15", "--plan-json", str(pj),
                      "--meta", os.path.join(_REPO, "ref", "request_package_stubbs.yaml"),
                      "--out-dir", str(tmp_path), "--no-finders", "--no-compile"])
    assert rc == 0
    pkg = tmp_path / "Stubbs_Magellan_1215_2026"
    assert [p.name for p in pkg.glob("Airmass_*.png")] == ["Airmass_20261215.png"]
    tex = (pkg / "LLAMAS_20261215_Stubbs.tex").read_text()
    assert "{Airmass_20261215.png}" in tex
    assert "Airmass_20261215.png" in (pkg / "RunSheet_20261215.md").read_text()
