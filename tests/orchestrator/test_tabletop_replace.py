"""scripts/tabletop_night.py --replace against the real API (TestClient).

Restaging from a new ranking must leave the queue holding exactly the new set:
targets that fell out are withdrawn, targets added by hand under the same
program are not, and a run with a rejected item withdraws nothing.
"""
import importlib
import importlib.util
import json
import os
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location(
    "tabletop_night", os.path.join(_REPO, "scripts", "tabletop_night.py"))
tt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tt
_spec.loader.exec_module(tt)

KEY = "k-stubbs"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("GROUPS_JSON", json.dumps({
        "CfA-Stubbs": {"key": KEY, "password": "ps"},
        "UA": {"key": "k-ua", "password": "pu"}}))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "queue.db"))
    monkeypatch.setenv("SEED_DEMO", "0")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setenv("MAGNETS_ALLOCATIONS", "ref/allocations_LLAMAS_2026B.yaml")
    monkeypatch.setenv("WARM_CACHE", "0")
    import api.app as app_mod
    importlib.reload(app_mod)
    from starlette.testclient import TestClient
    c = TestClient(app_mod.app)

    def via_client(method, api, key, path, body=None):
        r = c.request(method, path, json=body,
                      headers={"Authorization": f"Bearer {key}"})
        r.raise_for_status()
        return r.json()

    monkeypatch.setattr(tt, "_request", via_client)
    return c


def sn(name, ra, exposure=12.0):
    return {"name": name, "ra": ra, "dec": -30.0, "mag": 21.0, "band": "r",
            "priority": "P2", "instrument": "LLAMAS",
            "exposure_minutes": exposure, "requested_by": tt.STAGED_BY}


def queued(client, key=KEY):
    r = client.get("/v1/targets", headers={"Authorization": f"Bearer {key}"})
    return sorted(t["name"] for t in r.json() if t["status"] == "queued")


STDS = tt.standard_items("WDFS0238-36", "1.0-1.2,1.5-1.74", 10.0)


def test_standard_items_match_enqueue_standards_and_are_tagged():
    assert [s["name"] for s in STDS] == ["WDFS0238-36@am1.0-1.2",
                                         "WDFS0238-36@am1.5-1.74"]
    assert all(s["reserved"] and s["priority"] == "P1"
               and s["band"] == "G" and s["requested_by"] == tt.STAGED_BY
               for s in STDS)


def test_replace_withdraws_only_what_fell_out(client):
    # a target Chris adds by hand under the same program, and one from
    # another program at a position the ranking will also stage
    client.post("/v1/targets", headers={"Authorization": f"Bearer {KEY}"},
                json=[{"name": "chris-too", "ra": 50.0, "dec": -20.0,
                       "mag": 19.0, "priority": "P1", "instrument": "LLAMAS",
                       "exposure_minutes": 20}])
    client.post("/v1/targets", headers={"Authorization": "Bearer k-ua"},
                json=[{"name": "ua-target", "ra": 12.0, "dec": -30.0,
                       "mag": 19.0, "priority": "P1", "instrument": "LLAMAS",
                       "exposure_minutes": 20}])

    out = tt.stage("http://x", KEY, [sn("A", 10), sn("B", 11), sn("C", 12)],
                   STDS, replace=True)
    assert out["enqueued"] == 3 and out["standards"] == 2
    assert out["withdrawn"] == []
    assert queued(client) == ["A", "B", "C", "WDFS0238-36@am1.0-1.2",
                              "WDFS0238-36@am1.5-1.74", "chris-too"]

    # new ranking: C falls out, D comes in; the ladder is restaged as before
    out = tt.stage("http://x", KEY, [sn("A", 10), sn("B", 11), sn("D", 13)],
                   STDS, replace=True)
    assert out["withdrawn"] == ["C"]
    assert queued(client) == ["A", "B", "D", "WDFS0238-36@am1.0-1.2",
                              "WDFS0238-36@am1.5-1.74", "chris-too"]
    assert queued(client, "k-ua") == ["ua-target"]      # other program untouched

    # C comes back: queued again (a new entry; the withdrawn one stays withdrawn)
    out = tt.stage("http://x", KEY, [sn("A", 10), sn("B", 11), sn("C", 12)],
                   STDS, replace=True)
    assert out["withdrawn"] == ["D"]
    assert queued(client) == ["A", "B", "C", "WDFS0238-36@am1.0-1.2",
                              "WDFS0238-36@am1.5-1.74", "chris-too"]

    # dropping the standards from the run withdraws the ladder too
    out = tt.stage("http://x", KEY, [sn("A", 10), sn("B", 11), sn("C", 12)],
                   [], replace=True)
    assert sorted(out["withdrawn"]) == ["WDFS0238-36@am1.0-1.2",
                                        "WDFS0238-36@am1.5-1.74"]


def test_without_replace_stale_targets_stay(client):
    tt.stage("http://x", KEY, [sn("A", 10), sn("C", 12)], [])
    out = tt.stage("http://x", KEY, [sn("A", 10), sn("D", 13)], [])
    assert out["withdrawn"] == []
    assert queued(client) == ["A", "C", "D"]


def test_a_rejected_item_blocks_the_withdrawal(client):
    tt.stage("http://x", KEY, [sn("A", 10), sn("C", 12)], [], replace=True)
    bad = sn("B", 11)
    bad.pop("exposure_minutes")              # the queue requires an exposure
    out = tt.stage("http://x", KEY, [sn("A", 10), bad], [], replace=True)
    assert out["rejected"] == 1 and out["withdrawn"] == []
    assert queued(client) == ["A", "C"]


def test_untagged_targets_from_before_the_tag_are_left_alone(client):
    # entries staged before requested_by was set (prod before Dec 14)
    old = sn("old", 20)
    old.pop("requested_by")
    tt.stage("http://x", KEY, [old], [])
    out = tt.stage("http://x", KEY, [sn("A", 10)], [], replace=True)
    assert out["withdrawn"] == []
    assert queued(client) == ["A", "old"]
    # restaging it with the tag adopts it, after which --replace can drop it
    tt.stage("http://x", KEY, [sn("A", 10), sn("old", 20)], [], replace=True)
    out = tt.stage("http://x", KEY, [sn("A", 10)], [], replace=True)
    assert out["withdrawn"] == ["old"]


def test_stale_targets_filter():
    listed = [
        {"id": 1, "status": "queued", "requested_by": tt.STAGED_BY, "instrument": "LLAMAS"},
        {"id": 2, "status": "queued", "requested_by": tt.STAGED_BY, "instrument": "LLAMAS"},
        {"id": 3, "status": "withdrawn", "requested_by": tt.STAGED_BY, "instrument": "LLAMAS"},
        {"id": 4, "status": "observed", "requested_by": tt.STAGED_BY, "instrument": "LLAMAS"},
        {"id": 5, "status": "queued", "requested_by": "Chris", "instrument": "LLAMAS"},
        {"id": 6, "status": "queued", "requested_by": tt.STAGED_BY, "instrument": "LDSS3"},
    ]
    assert [t["id"] for t in tt.stale_targets(listed, keep_ids=[1])] == [2]
