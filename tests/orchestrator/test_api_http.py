"""End-to-end HTTP tests of the FastAPI queue API.

Unlike test_api_service.py (which drives the service layer directly), these hit
the REAL endpoints through Starlette's TestClient — routing, bearer/cookie auth,
JSON (de)serialization, status codes. The demo flow: add targets, see them in
the queue at the right priority, reprioritize, and remove — plus auth and
per-program write-scoping. Exercises the shared 1-5 scale (P0 mandatory +
P1..P5). Requires httpx (test-only; not a production/api dependency).
"""
import importlib
import json

import pytest


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("GROUPS_JSON", json.dumps({
        "CfA-Stubbs": {"key": "k-stubbs", "password": "ps"},
        "UA": {"key": "k-ua", "password": "pu"}}))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "queue.db"))
    monkeypatch.setenv("SEED_DEMO", "0")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setenv("MAGNETS_ALLOCATIONS", "ref/allocations_LLAMAS_2026B.yaml")
    monkeypatch.setenv("WARM_CACHE", "0")   # no background warm thread in tests
    import api.app as app_mod
    importlib.reload(app_mod)          # rebuild svc/GROUPS from the test env
    from starlette.testclient import TestClient
    return TestClient(app_mod.app)


STUBBS = {"Authorization": "Bearer k-stubbs"}
UA = {"Authorization": "Bearer k-ua"}


def test_add_in_queue_reprioritize_remove(client):
    # unauthenticated read AND write are rejected
    assert client.get("/v1/queue").status_code == 401
    assert client.post("/v1/targets", json=[]).status_code == 401

    # exposure is required (we don't auto-size a submitted target)
    noexp = client.post("/v1/targets", headers=STUBBS, json=[
        {"name": "noexp", "ra": 9.0, "dec": -5.0, "priority": "P1", "mag": 19.0}])
    assert noexp.status_code == 200 and noexp.json()[0]["status"] == "error"
    assert "exposure" in noexp.json()[0]["error"]

    # ADD three targets at different rungs of the 1-5 scale
    r = client.post("/v1/targets", headers=STUBBS, json=[
        {"name": "hi", "ra": 10.0, "dec": -5.0, "priority": "P1", "instrument": "LLAMAS", "mag": 19.0, "exposure_minutes": 30},
        {"name": "mid", "ra": 11.0, "dec": -5.0, "priority": "P3", "instrument": "LLAMAS", "mag": 19.0, "exposure_minutes": 30},
        {"name": "low", "ra": 12.0, "dec": -5.0, "priority": "P5", "instrument": "LLAMAS", "mag": 19.0, "exposure_minutes": 30},
    ])
    assert r.status_code == 200
    results = r.json()
    assert all(x["status"] == "ok" for x in results)
    ids = dict(zip(["hi", "mid", "low"], [x["id"] for x in results]))

    # IN QUEUE at the right priority (shared 1-5 counts)
    counts = client.get("/v1/queue", headers=STUBBS).json()["CfA-Stubbs"]["counts"]
    assert counts["P1"] == 1 and counts["P3"] == 1 and counts["P5"] == 1

    # REPRIORITIZE the lowest up to P0 (mandatory) via PATCH
    p = client.patch(f"/v1/targets/{ids['low']}", headers=STUBBS, json={"priority": "P0"})
    assert p.status_code == 200
    counts = client.get("/v1/queue", headers=STUBBS).json()["CfA-Stubbs"]["counts"]
    assert counts["P0"] == 1 and counts["P5"] == 0

    # WRITE-SCOPING: UA cannot patch or delete a Stubbs target (404, not 200)
    assert client.patch(f"/v1/targets/{ids['hi']}", headers=UA,
                        json={"priority": "P2"}).status_code == 404
    assert client.delete(f"/v1/targets/{ids['hi']}", headers=UA).status_code == 404

    # REMOVE (withdraw) one of our own
    assert client.delete(f"/v1/targets/{ids['mid']}", headers=STUBBS).status_code == 200
    counts = client.get("/v1/queue", headers=STUBBS).json()["CfA-Stubbs"]["counts"]
    assert counts["P3"] == 0

    # a priority off the 1-5 scale is rejected per-item (batch still 200)
    bad = client.post("/v1/targets", headers=STUBBS, json=[
        {"name": "bad", "ra": 13.0, "dec": -5.0, "priority": "P9", "instrument": "LLAMAS", "mag": 19.0}])
    assert bad.status_code == 200 and bad.json()[0]["status"] == "error"


def test_multiprogram_shared_queue_deterministic(client):
    # Two accounts submit to the shared queue for a FIXED, observable night
    # (coords 16 deg south of LCO's zenith on 2026-08-15 -> all well up, low
    # airmass, outside the 10 deg zenith cone, so priority drives the order
    # deterministically). Budget is uniform/full for
    # both programs (no usage), so the outcome is fully determined by priority +
    # observability.
    assert client.post("/v1/targets", headers=STUBBS, json=[
        {"name": "S-hi", "ra": 285.0, "dec": -45.0, "priority": "P1", "instrument": "LLAMAS", "mag": 19.0, "exposure_minutes": 30},
        {"name": "S-lo", "ra": 290.0, "dec": -45.0, "priority": "P4", "instrument": "LLAMAS", "mag": 19.0, "exposure_minutes": 30},
    ]).status_code == 200
    assert client.post("/v1/targets", headers=UA, json=[
        {"name": "U-hi", "ra": 295.0, "dec": -45.0, "priority": "P1", "instrument": "LLAMAS", "mag": 19.0, "exposure_minutes": 30},
        {"name": "U-lo", "ra": 300.0, "dec": -45.0, "priority": "P3", "instrument": "LLAMAS", "mag": 19.0, "exposure_minutes": 30},
    ]).status_code == 200

    p = client.get("/v1/dashboard?date=2026-08-15&instrument=LLAMAS", headers=STUBBS).json()["plan"]
    order = [e["target"] for e in p["timeline"]]
    tiers = [e["tier"] for e in p["timeline"]]

    assert p["n_scheduled"] == 4 and len(p["overflow"]) == 0
    # cross-account priority ordering: both P1s first, then P3, then P4
    assert tiers == ["P1", "P1", "P3", "P4"]
    # both programs share the night
    assert {e["program"] for e in p["timeline"]} == {"CfA-Stubbs", "UA"}
    # within-program order respected; the lowest rung (P4) is last
    assert order.index("S-hi") < order.index("S-lo")
    assert order.index("U-hi") < order.index("U-lo")
    assert order[-1] == "S-lo"


def test_etc_suggestion_endpoint(client):
    # auth required
    assert client.get("/v1/etc?mag=19").status_code == 401
    # happy path: finite minutes for mag 19, expressed as the canonical
    # 3-sub-exposure CR triplet rounded to 10 s
    r = client.get("/v1/etc?mag=19", headers=STUBBS)
    assert r.status_code == 200
    b = r.json()
    assert b["n_exposures"] == 3
    assert b["exposure_seconds"] > 0 and b["exposure_seconds"] % 10 == 0
    # triplet arithmetic: minutes IS the triplet total
    assert b["minutes"] == pytest.approx(3 * b["exposure_seconds"] / 60.0, abs=0.01)
    assert 0 < b["minutes"] <= 240.0
    assert b["snr"] > 0 and b["n_bin"] >= 1
    # a bright mag suggests less time than a faint one
    faint = client.get("/v1/etc?mag=21", headers=STUBBS).json()
    assert faint["minutes"] >= b["minutes"]
    # nonsense mag rejected
    assert client.get("/v1/etc?mag=nan", headers=STUBBS).status_code == 422


def test_etc_names_the_binding_constraint(client):
    """The S/N requirement and the operational floor are different kinds of
    number. At the default binned S/N target the floor wins for every
    magnitude we actually observe, so reporting only the total made a policy
    look like a calculation."""
    b = client.get("/v1/etc?mag=19", headers=STUBBS).json()
    # a mag-19 SN needs far less than the floor -> floor binds, and both
    # numbers are reported so the caller can say which is which
    assert b["binding"] == "floor"
    assert b["snr_minutes"] < b["floor_minutes"]
    assert b["minutes"] == pytest.approx(b["floor_minutes"], abs=0.5)
    # faint enough and the calculation actually binds
    faint = client.get("/v1/etc?mag=23.5", headers=STUBBS).json()
    assert faint["binding"] == "snr"
    assert faint["snr_minutes"] > faint["floor_minutes"]
    assert faint["minutes"] > b["minutes"]
    # the floor is never silently exceeded downward
    bright = client.get("/v1/etc?mag=13", headers=STUBBS).json()
    assert bright["minutes"] >= bright["floor_minutes"]
    assert bright["binding"] == "floor"


def test_login_cookie_auth(client):
    # program list is public (populates the login screen)
    assert client.get("/v1/programs").json()["programs"] == ["CfA-Stubbs", "UA"]
    # browser login sets a session cookie that authorizes reads without a key
    assert client.post("/login", data={"program": "CfA-Stubbs", "password": "ps"}).status_code == 200
    who = client.get("/v1/whoami")
    assert who.status_code == 200 and who.json()["program"] == "CfA-Stubbs"
    # wrong password rejected
    assert client.post("/login", data={"program": "UA", "password": "nope"}).status_code == 401


def test_web_files_revalidate_so_a_deploy_is_seen(client):
    """Pages and scripts carry Cache-Control: no-cache, so a browser checks
    for a new app.js / selection.js on every load instead of running a stale
    copy after a deploy; an unchanged file still comes back 304."""
    for path in ("/", "/app.js", "/selection.js", "/styles.css"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache", path
    etag = client.get("/selection.js").headers["etag"]
    assert client.get("/selection.js",
                      headers={"If-None-Match": etag}).status_code == 304


def test_healthz_says_whether_the_db_is_on_a_mounted_disk(client, monkeypatch):
    import api.app as app_mod
    h = client.get("/healthz").json()
    assert h["ok"] is True and h["db_on_disk"] is False   # tmp_path: no mount
    seen = []
    monkeypatch.setattr(app_mod.os.path, "ismount",
                        lambda p: seen.append(p) or True)
    assert client.get("/healthz").json()["db_on_disk"] is True
    assert seen == [app_mod.DATA_DIR]
