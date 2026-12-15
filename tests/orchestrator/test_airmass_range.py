"""Tests for per-target airmass ranges (stamped #5): API validation/storage,
planner hard-constraint windows (max-only AND min-only), the standards-as-
pseudo-targets helper, and the range-aware coordinate dedupe."""
import importlib
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u

from orchestrator.config import LLAMASConfig
from orchestrator.models import Target as OTarget
from orchestrator.planner import (_airmass_bounds, _am_ok, _find_window,
                                  compute_observability)

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# API: submission, validation, dashboard passthrough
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


def _item(name, **over):
    d = {"name": name, "ra": 150.0, "dec": -29.0, "priority": "P2",
         "instrument": "LLAMAS", "mag": 13.0, "exposure_minutes": 6}
    d.update(over)
    return d


def test_submit_with_range_stored_and_returned(client):
    r = client.post("/v1/targets", headers=STUBBS, json=[
        _item("std-a", airmass_min=1.3, airmass_max=1.7)])
    assert r.status_code == 200 and r.json()[0]["status"] == "ok"
    rows = client.get("/v1/targets", headers=STUBBS).json()
    assert rows[0]["airmass_min"] == 1.3 and rows[0]["airmass_max"] == 1.7
    # rangeless target: both null (default = minimize airmass)
    client.post("/v1/targets", headers=STUBBS, json=[_item("sn", ra=10.0)])
    rows = client.get("/v1/targets", headers=STUBBS).json()
    plain = next(t for t in rows if t["name"] == "sn")
    assert plain["airmass_min"] is None and plain["airmass_max"] is None


def test_range_validation(client):
    # min >= max is nonsense
    bad = client.post("/v1/targets", headers=STUBBS, json=[
        _item("bad", airmass_min=1.7, airmass_max=1.3)])
    assert bad.json()[0]["status"] == "error"
    assert "airmass_min" in bad.json()[0]["error"]
    # airmass < 1 is unphysical
    bad2 = client.post("/v1/targets", headers=STUBBS, json=[
        _item("bad2", airmass_min=0.5)])
    assert bad2.json()[0]["status"] == "error"
    # PATCH into an invalid pair is rejected (422 via ValueError)
    ok = client.post("/v1/targets", headers=STUBBS, json=[
        _item("p", airmass_min=1.2, airmass_max=1.6)])
    tid = ok.json()[0]["id"]
    assert client.patch(f"/v1/targets/{tid}", headers=STUBBS,
                        json={"airmass_min": 2.0}).status_code == 422


def test_same_coords_distinct_bins_do_not_upsert(client):
    # one standard, two airmass bins -> TWO queue entries (dedup is per
    # airmass-range spec), and re-sending a bin upserts it
    r = client.post("/v1/targets", headers=STUBBS, json=[
        _item("GD71@am1.0-1.3", airmass_min=1.0, airmass_max=1.3),
        _item("GD71@am1.3-1.7", airmass_min=1.3, airmass_max=1.7)])
    res = r.json()
    assert [x["status"] for x in res] == ["ok", "ok"]
    assert res[0]["id"] != res[1]["id"]
    assert not res[0]["updated"] and not res[1]["updated"]
    again = client.post("/v1/targets", headers=STUBBS, json=[
        _item("GD71@am1.0-1.3", airmass_min=1.0, airmass_max=1.3)])
    assert again.json()[0]["updated"] is True
    assert again.json()[0]["id"] == res[0]["id"]


# ---------------------------------------------------------------------------
# Planner: hard-constraint windows
# ---------------------------------------------------------------------------

CFG = LLAMASConfig()
EVENING = Time("2026-08-16T01:00:00")
MORNING = Time("2026-08-16T09:00:00")


def _zenith_ra_deg():
    """RA (deg) transiting mid-window at LCO -> passes within ~deg of zenith
    for dec = site latitude."""
    mid = EVENING + (MORNING - EVENING) / 2
    return float(mid.sidereal_time("apparent",
                                   longitude=CFG.location.lon).deg)


def test_find_window_max_only_and_band():
    ra = _zenith_ra_deg()
    coord = SkyCoord(ra=ra * u.deg, dec=CFG.latitude * u.deg)  # transits at zenith
    # max-only: the classic window, best point near airmass 1
    tr, min_am, ws, we = _find_window(coord, EVENING, MORNING,
                                      CFG.location, max_airmass=1.5)
    assert tr is not None and min_am == pytest.approx(1.0, abs=0.02)
    # high-airmass band [1.4, 2.0]: the best ALLOWED point is inside the
    # band, not at the (excluded) zenith transit
    tr2, min_am2, ws2, we2 = _find_window(coord, EVENING, MORNING,
                                          CFG.location, max_airmass=2.0,
                                          min_airmass=1.4)
    assert tr2 is not None
    assert 1.4 <= min_am2 <= 2.0
    # the envelope brackets the excluded transit (non-contiguous band)
    assert ws2 < tr < we2


def test_range_overrides_global_airmass_limit():
    # a target culminating at airmass ~1.8 from LCO: alt = asin(1/1.8) ->
    # zenith distance ~56.3 deg -> dec = lat + 56.3 (northern sky)
    dec = CFG.latitude + math.degrees(math.asin(1 / 1.8) - math.pi / 2) * -1
    t_plain = OTarget(name="plain", ra_deg=_zenith_ra_deg(), dec_deg=dec,
                      exposure_minutes=10.0)
    t_range = OTarget(name="binned", ra_deg=_zenith_ra_deg(), dec_deg=dec,
                      exposure_minutes=10.0,
                      airmass_min=1.7, airmass_max=2.3)
    # global limit 1.6: the plain target never gets low enough -> dropped;
    # the explicit range OVERRIDES the global limit -> kept
    obs = compute_observability([t_plain, t_range], EVENING, MORNING, CFG)
    names = [t.name for t in obs]
    assert "plain" not in names and "binned" in names
    got = obs[0]
    assert 1.7 <= got.min_airmass <= 2.3


def test_airmass_bounds_and_slot_check():
    t_none = OTarget(name="a", ra_deg=0, dec_deg=0)
    assert _airmass_bounds(t_none, CFG) == (1.0, CFG.max_airmass)
    t_max = OTarget(name="b", ra_deg=0, dec_deg=0, airmass_max=1.5)
    assert _airmass_bounds(t_max, CFG) == (1.0, 1.5)
    t_min = OTarget(name="c", ra_deg=0, dec_deg=0, airmass_min=1.8)
    lo, hi = _airmass_bounds(t_min, CFG)
    assert lo == 1.8 and hi == float("inf")     # min-only: top unbounded
    # per-slot enforcement (catches the mid-window violation of a min band)
    assert not _am_ok(t_min, 1.2, CFG)
    assert _am_ok(t_min, 2.5, CFG)
    assert _am_ok(t_max, 1.4, CFG) and not _am_ok(t_max, 1.55, CFG)


# ---------------------------------------------------------------------------
# Standards-as-pseudo-targets helper
# ---------------------------------------------------------------------------

def _load_script():
    path = os.path.join(_REPO, "scripts", "enqueue_standards.py")
    spec = importlib.util.spec_from_file_location("enqueue_standards", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pseudo_target_naming_and_build():
    mod = _load_script()
    bins = mod.parse_bins("1.0-1.3,1.3-1.7,1.7-2.3")
    stds = mod.load_standards(os.path.join(_REPO, "ref", "standards_example.csv"))
    items = mod.build_pseudo_targets(stds, bins, priority="P2",
                                     exposure_minutes=6.0)
    assert len(items) == 2 * 3
    names = [i["name"] for i in items]
    assert "FAKE-STD1@am1.0-1.3" in names and "FAKE-STD2@am1.7-2.3" in names
    first = items[0]
    assert (first["airmass_min"], first["airmass_max"]) == (1.0, 1.3)
    assert first["priority"] == "P2" and first["instrument"] == "LLAMAS"
    # per-row exposure column wins over the CLI default
    std1 = next(i for i in items if i["name"].startswith("FAKE-STD1"))
    assert std1["exposure_minutes"] == 6.0
    # bad bins rejected
    with pytest.raises(ValueError):
        mod.parse_bins("0.8-1.3")
    with pytest.raises(ValueError):
        mod.parse_bins("1.7-1.3")


def test_loads_the_shipped_catalogue_with_its_comment_header():
    """The real Boyd et al. 2025 file carries a '#' provenance header — the
    loader must skip it rather than reading it as the field names (which made
    the documented nightly command crash with KeyError: 'name')."""
    mod = _load_script()
    stds = mod.load_standards(
        os.path.join(_REPO, "ref", "boyd2025_wdfs_standards.csv"))
    assert len(stds) == 35
    names = {s["name"] for s in stds}
    assert {"GD71", "GD153", "G191B2B"} <= names
    gd71 = next(s for s in stds if s["name"] == "GD71")
    assert gd71["ra"] == pytest.approx(88.115437, abs=1e-6)
    assert gd71["dec"] == pytest.approx(15.886239, abs=1e-6)
    assert gd71["mag"] == pytest.approx(13.0, abs=1e-3)


def test_names_filter_selects_a_nightly_subset():
    """The nightly workflow is one or two RA-appropriate standards, so --names
    must subset the catalogue (order preserved, case-insensitive) and reject an
    unknown name instead of silently dropping it."""
    mod = _load_script()
    stds = mod.load_standards(
        os.path.join(_REPO, "ref", "boyd2025_wdfs_standards.csv"))
    picked = mod.select_names(stds, "gd153,GD71")
    assert [s["name"] for s in picked] == ["GD153", "GD71"]
    assert len(mod.select_names(stds, None)) == 35
    items = mod.build_pseudo_targets(picked, mod.parse_bins("1.0-1.3,1.3-1.7"),
                                     exposure_minutes=6.0)
    assert len(items) == 2 * 2
    with pytest.raises(ValueError):
        mod.select_names(stds, "GD71,NOT-A-STANDARD")


def test_dropped_targets_are_reported_with_a_reason():
    """compute_observability must be able to say WHY it filtered a target.

    Without the out-parameter an unreachable airmass bin vanished from both the
    timeline and the overflow — submitted, then silently gone.
    """
    dec = CFG.latitude + math.degrees(math.asin(1 / 1.8) - math.pi / 2) * -1
    # asks for a low-airmass bin this target never reaches (it culminates ~1.8)
    unreachable = OTarget(name="unreachable", ra_deg=_zenith_ra_deg(),
                          dec_deg=dec, exposure_minutes=10.0,
                          airmass_min=1.0, airmass_max=1.3)
    reachable = OTarget(name="reachable", ra_deg=_zenith_ra_deg(),
                        dec_deg=dec, exposure_minutes=10.0,
                        airmass_min=1.7, airmass_max=2.3)
    dropped: list = []
    obs = compute_observability([unreachable, reachable], EVENING, MORNING,
                               CFG, dropped=dropped)
    assert [t.name for t in obs] == ["reachable"]
    assert len(dropped) == 1
    tgt, reason = dropped[0]
    assert tgt.name == "unreachable"
    assert "1.0-1.3" in reason            # names the range it could not reach
    # backward compatible: callers that pass no list still just get the survivors
    assert len(compute_observability([unreachable, reachable], EVENING,
                                     MORNING, CFG)) == 1


def test_unreachable_bin_appears_in_the_plan_overflow(client):
    """A bin the star cannot reach must show up in the plan's overflow with a
    reason — the demo failure mode was 6 submitted, 4 planned, 0 explained."""
    # GD71 (dec +15.9) from LCO in September: reaches the 1.7-2.3 band but
    # never the low ones.
    for lo, hi in ((1.0, 1.3), (1.7, 2.3)):
        client.post("/v1/targets", headers=STUBBS, json=[
            _item(f"GD71@am{lo}-{hi}", ra=88.115437, dec=15.886239,
                  exposure_minutes=10, airmass_min=lo, airmass_max=hi)])
    # 2026-09-20 is deliberately OFF the observing calendar, so it plans as a
    # full night: GD71's only reachable bin sits at ~08:20 UT, which a
    # first-half night (like the real 2026-09-06) would correctly exclude.
    plan = client.get("/v1/plan/preview?date=2026-09-20&instrument=LLAMAS",
                      headers=STUBBS).json()
    scheduled = {e["target"] for e in plan["timeline"]}
    assert "GD71@am1.7-2.3" in scheduled
    over = {o["target"]: o["reason"] for o in plan["overflow"]}
    assert "GD71@am1.0-1.3" in over
    assert "1.0-1.3" in over["GD71@am1.0-1.3"]
    # nothing may be silently absent: every submission is scheduled or explained
    assert scheduled | set(over) == {"GD71@am1.0-1.3", "GD71@am1.7-2.3"}


def test_plan_sheet_stamps_when_to_shoot_each_pointing(client, monkeypatch):
    """Three pseudo-targets of one standard are three IDENTICAL pointings on
    the sheet; the notes column has to carry the window (and say so when a row
    cannot be shot at all). The 12-column convention must not change.

    Moon avoidance is switched off here: on this date a 28%-lit moon rises
    17.5 deg from GD71 just as it enters the 1.7-2.3 bin, which (correctly)
    cuts the window to 8 min. The sheet's notes are what is under test."""
    import orchestrator.planner as pl
    monkeypatch.setattr(pl, "_moon_ok_grid",
                        lambda coord, times, loc, cfg: np.ones(len(times), bool))
    monkeypatch.setattr(pl, "_moon_ok", lambda coord, time, cfg: True)
    ids = []
    for lo, hi in ((1.0, 1.3), (1.7, 2.3)):
        r = client.post("/v1/targets", headers=STUBBS, json=[
            _item(f"GD71@am{lo}-{hi}", ra=88.115437, dec=15.886239,
                  exposure_minutes=10, airmass_min=lo, airmass_max=hi)])
        ids.append(r.json()[0]["id"])
    bundle = client.post("/v1/obsplan", headers=STUBBS, json={
        "date": "2026-09-06", "instrument": "LLAMAS", "target_ids": ids}).json()
    rows = [ln.split("\t") for ln in bundle["plan_txt"].strip().split("\n")]
    assert {len(r) for r in rows} == {12}      # convention preserved
    notes = {r[0]: r[10] for r in rows}
    assert "observe" in notes["GD71@am1.7-2.3"]
    assert "UT" in notes["GD71@am1.7-2.3"]
    assert "NOT OBSERVABLE" in notes["GD71@am1.0-1.3"]


def test_half_night_shortens_the_scheduling_window(client):
    """Magellan nights are routinely split. A first-half night must not book
    time in the second half — GD71's only reachable airmass bin from LCO in
    September falls at ~08:20 UT, so it is schedulable on the full night and
    NOT on the first half of the very same night."""
    client.post("/v1/targets", headers=STUBBS, json=[
        _item("GD71@am1.7-2.3", ra=88.115437, dec=15.886239,
              exposure_minutes=10, airmass_min=1.7, airmass_max=2.3)])
    # 2026-09-06 is on the calendar as first-half; 2026-09-20 is not on it at all
    half = client.get("/v1/plan/preview?date=2026-09-06&instrument=LLAMAS",
                      headers=STUBBS).json()
    full = client.get("/v1/plan/preview?date=2026-09-20&instrument=LLAMAS",
                      headers=STUBBS).json()
    assert full["dark_hours"] > 1.9 * half["dark_hours"] - 0.5
    assert "GD71@am1.7-2.3" in {e["target"] for e in full["timeline"]}
    assert "GD71@am1.7-2.3" not in {e["target"] for e in half["timeline"]}
    # and it is still explained rather than silently missing
    assert "GD71@am1.7-2.3" in {o["target"] for o in half["overflow"]}


def test_night_window_splits_at_the_midpoint():
    from astropy.time import Time
    from orchestrator.planner import night_window
    ev, mo = Time("2026-09-06 23:49:00"), Time("2026-09-07 09:31:00")
    assert night_window(ev, mo, "full") == (ev, mo)
    s1, e1 = night_window(ev, mo, "first-half")
    s2, e2 = night_window(ev, mo, "second-half")
    assert s1 == ev and e2 == mo and e1 == s2          # contiguous, no overlap
    assert abs((e1 - s1).to_value("hr") - (e2 - s2).to_value("hr")) < 1e-6
    # legacy/garbage values degrade rather than raise
    assert night_window(ev, mo, "half")[1] == e1       # ambiguous -> first half
    assert night_window(ev, mo, "weird") == (ev, mo)   # unknown -> full night
    assert night_window(ev, mo, "FIRST_HALF")[1] == e1


def test_band_and_mag_kind_round_trip_and_validate(client):
    """A magnitude without its band and kind is not enough information. The
    sheet mixes g and r freely and quotes host targets as surface
    brightnesses; flattening either to a float mis-sizes the exposure."""
    ok = client.post("/v1/targets", headers=STUBBS, json=[
        _item("sb-host", ra=12.0, dec=-20.0, mag=22.1, band="r",
              mag_kind="surface_brightness", requested_by="Wenkai (UA)",
              link="https://example.org/x")])
    assert ok.json()[0]["status"] == "ok"
    row = next(t for t in client.get("/v1/targets", headers=STUBBS).json()
               if t["name"] == "sb-host")
    assert row["band"] == "r" and row["mag_kind"] == "surface_brightness"
    assert row["requested_by"] == "Wenkai (UA)"
    assert row["link"] == "https://example.org/x"
    # defaults stay point/r so existing submitters are unaffected
    client.post("/v1/targets", headers=STUBBS, json=[
        _item("plain", ra=13.0, dec=-20.0, mag=20.0)])
    plain = next(t for t in client.get("/v1/targets", headers=STUBBS).json()
                 if t["name"] == "plain")
    assert plain["band"] == "r" and plain["mag_kind"] == "point"
    # nonsense is rejected rather than coerced
    bad = client.post("/v1/targets", headers=STUBBS, json=[
        _item("bad-kind", ra=14.0, dec=-20.0, mag=20.0, mag_kind="vibes")])
    assert bad.json()[0]["status"] == "error"
    bad2 = client.post("/v1/targets", headers=STUBBS, json=[
        _item("bad-band", ra=15.0, dec=-20.0, mag=20.0, band="q")])
    assert bad2.json()[0]["status"] == "error"


def test_dashboard_names_who_a_sheet_target_is_for(client):
    """The site shows a person's target under the program whose key sent it
    in (CfA-Stubbs for the whole sheet), so the dashboard carries the person
    too. Our own ranking's targets name nobody."""
    r = client.post("/v1/targets", headers=STUBBS, json=[
        _item("2025amlc", ra=58.766, dec=-49.2119, mag=22.8, band="g",
              priority="P1", requested_by="Wenkai",
              notes="group sheet: Unusually Blue Rubin TDE Candidate"),
        _item("AT 2026akwc", ra=61.6962, dec=-47.7446, mag=22.6,
              requested_by="tabletop_night"),
        _item("plain", ra=59.0, dec=-45.0, mag=20.0)]).json()
    assert all(x["status"] == "ok" for x in r)
    d = client.get("/v1/dashboard?date=2026-12-15&instrument=LLAMAS",
                   headers=STUBBS).json()
    for rows in (d["queue_targets"], d["targets"]):
        by = {t["name"]: t.get("requested_by") for t in rows}
        assert by == {"2025amlc": "Wenkai", "AT 2026akwc": None, "plain": None}


def test_etc_refuses_what_it_cannot_legitimately_size(client):
    """The curve is apparent-r, point-source. Returning a confident number for
    a g magnitude or a surface brightness is worse than refusing."""
    assert client.get("/v1/etc?mag=20", headers=STUBBS).status_code == 200
    g = client.get("/v1/etc?mag=20&band=g", headers=STUBBS)
    assert g.status_code == 422 and "apparent r" in g.json()["detail"]
    sb = client.get("/v1/etc?mag=22.1&mag_kind=surface_brightness",
                    headers=STUBBS)
    assert sb.status_code == 422 and "POINT" in sb.json()["detail"]


def test_partial_ladder_is_flagged_by_the_real_preview(client):
    """Drive preview_plan itself rather than re-implementing its logic."""
    # two legs submitted, but the high one is unreachable on this date, so only
    # one can ever be scheduled -> the preview must say the ladder is incomplete
    for lo, hi in ((1.0, 1.3), (2.4, 2.6)):
        client.post("/v1/targets", headers=STUBBS, json=[{
            "name": f"LADDER@am{lo}-{hi}", "ra": 20.503021, "dec": -30.867764,
            "mag": 18.7, "priority": "P0", "instrument": "LLAMAS",
            "exposure_minutes": 10, "airmass_min": lo, "airmass_max": hi}])
    plan = client.get("/v1/plan/preview?date=2026-12-15&instrument=LLAMAS",
                      headers=STUBBS).json()
    assert "warnings" in plan, "preview must carry the integrity result"
    sched = [e["target"] for e in plan["timeline"] if "LADDER" in e["target"]]
    if len(sched) < 2:
        assert any("LADDER" in w for w in plan["warnings"]), plan["warnings"]


def test_preview_carries_the_run_sheets_shorten_to(client):
    """LLAMAS science visits carry the run sheet's "Shorten to" so the site's
    plan table can show it; a bright target gets a shorter spec, a faint one
    "no", and an airmass-ladder leg (a standard) none."""
    from core.snr_etc import shorten_exposure
    client.post("/v1/targets", headers=STUBBS, json=[
        {"name": "BRIGHT", "ra": 60.0, "dec": -30.0, "mag": 18.0,
         "priority": "P1", "instrument": "LLAMAS", "exposure_minutes": 10},
        {"name": "FAINT", "ra": 75.0, "dec": -30.0, "mag": 22.8,
         "priority": "P1", "instrument": "LLAMAS", "exposure_minutes": 15}])
    plan = client.get("/v1/plan/preview?date=2026-12-15&instrument=LLAMAS",
                      headers=STUBBS).json()
    got = {e["target"]: e for e in plan["timeline"]}
    assert {"BRIGHT", "FAINT"} <= set(got), list(got)
    b = got["BRIGHT"]
    assert b["shorten_to"] == shorten_exposure(
        "science", 18.0, b["n_exp"], b["exp_sec"])[0]
    assert b["shorten_to"] not in ("no", "--", None)
    assert got["FAINT"]["shorten_to"] == "no"
    for name, e in got.items():
        if "@am" in name:
            assert e["shorten_to"] is None


def test_reserved_slot_is_separate_from_priority(client, tmp_path):
    """``reserved`` books a fixed slot at any tier; P0 (an interrupt) always
    holds one; a plain P1 does not. Upserts without the field keep it."""
    from types import SimpleNamespace
    from api.scheduler_bridge import _is_reserved, _keywords_for
    r = client.post("/v1/targets", headers=STUBBS, json=[
        _item("RES", priority="P1", reserved=True),
        _item("PLAIN", ra=151.0, priority="P1")]).json()
    assert all(x["status"] == "ok" for x in r)
    got = {t["name"]: t for t in client.get("/v1/targets", headers=STUBBS).json()}
    assert got["RES"]["reserved"] is True and got["PLAIN"]["reserved"] is False
    # an upsert that does not mention it leaves it alone
    client.post("/v1/targets", headers=STUBBS, json=[_item("RES", priority="P2")])
    got = {t["name"]: t for t in client.get("/v1/targets", headers=STUBBS).json()}
    assert got["RES"]["reserved"] is True and got["RES"]["priority"] == "P2"
    p = client.patch(f"/v1/targets/{got['PLAIN']['id']}", headers=STUBBS,
                     json={"reserved": True})
    assert p.status_code == 200 and p.json()["reserved"] is True

    t = lambda **k: SimpleNamespace(**{"priority": "P1", "reserved": False,
                                       "notes": "", **k})
    assert _is_reserved(t(priority="P0")) and _is_reserved(t(reserved=True))
    assert not _is_reserved(t())
    wu = t(reserved=True, notes="warm-up (bright TNS SN Ia); x")
    assert _keywords_for(wu, _is_reserved(wu)) == "mandatory; warmup"
    assert _keywords_for(t(), _is_reserved(t())) == ""


def test_reserved_target_crowded_out_says_so(client):
    """Two reserved targets that each need most of the same short UT window:
    the second cannot fit. Its overflow reason must say the other reserved
    visits took the slot, not that the target is unobservable (Dec 15: Conor's
    2026anie, held a slot, crowded out 2025amlc and the plan blamed amlc's
    airmass)."""
    for name, ra in (("crowdA", 334.0), ("crowdB", 336.0)):
        client.post("/v1/targets", headers=STUBBS, json=[
            _item(name, ra=ra, dec=-50.0, priority="P1", reserved=True,
                  mag=18.0, exposure_minutes=30,
                  notes="held a slot [UT 03:00-03:40]")])
    plan = client.get("/v1/plan/preview?date=2026-09-20&instrument=LLAMAS",
                      headers=STUBBS).json()
    scheduled = {e["target"] for e in plan["timeline"]}
    over = {o["target"]: o["reason"] for o in plan["overflow"]}
    assert len(scheduled & {"crowdA", "crowdB"}) == 1
    (lost,) = {"crowdA", "crowdB"} - scheduled
    assert "not observable" not in over[lost]
    assert "other reserved visits" in over[lost]
