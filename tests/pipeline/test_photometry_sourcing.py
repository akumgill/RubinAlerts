"""Photometry sourcing: live Fink-ZTF light curves + the blackout guard.

Covers the downtime path — when alerts come from ZTF, light curves must come
from ZTF (Fink-ZTF /objects) — and the proactive guard that turns "0 light
curves from any source" into a detectable failure instead of a silent INFO log
found only by manual inspection.
"""
import logging

import numpy as np
import pandas as pd

import run_tonight as rt


class _FakeZTFClient:
    """Stands in for FinkZTFClient.get_light_curve with canned magnitudes."""
    def __init__(self, lcs):
        self._lcs = lcs  # objectId -> DataFrame(mjd, band, magnitude, mag_err) or None

    def get_light_curve(self, oid, include_forced=False):
        return self._lcs.get(str(oid))


def _lc(mjd, band, mag, mag_err=0.05):
    return pd.DataFrame({"mjd": mjd, "band": band, "magnitude": mag,
                         "mag_err": [mag_err] * len(mjd)})


def test_finkztf_photometry_batch_converts_mag_to_njy():
    client = _FakeZTFClient({
        "ZTF26aaa": _lc([61255.0, 61256.0], ["r", "g"], [19.0, 19.5]),
        "ZTF26bbb": None,                       # queried, no data -> omitted
        "ZTF26ccc": _lc([], [], []),            # empty -> omitted
    })
    oid_lookup = {"obj1": "ZTF26aaa", "obj2": "ZTF26bbb", "obj3": "ZTF26ccc"}
    out = rt.fetch_finkztf_photometry_batch(client, oid_lookup)

    assert set(out.keys()) == {"obj1"}          # only the one with data
    df = out["obj1"]
    # nJy schema present and flux matches the pipeline's AB→nJy convention
    assert set(["mjd", "flux", "flux_err", "magnitude", "mag_err",
                "band", "survey", "source"]).issubset(df.columns)
    expect_flux0 = 10 ** ((rt.AB_ZP_NJY - 19.0) / 2.5)
    assert df.iloc[0]["flux"] == expect_flux0
    assert (df["survey"] == "ZTF").all()
    assert list(df["band"]) == ["r", "g"]


def test_finkztf_photometry_batch_empty_inputs():
    assert rt.fetch_finkztf_photometry_batch(None, {"a": "ZTF1"}) == {}
    assert rt.fetch_finkztf_photometry_batch(_FakeZTFClient({}), {}) == {}


def test_photometry_coverage_counts_any_source():
    dia = ["a", "b", "c"]
    # covered by different sources
    n, tot = rt.photometry_coverage(dia, {"a": 1}, {"b": 1}, {})
    assert (n, tot) == (2, 3)
    # string/nonstring keys unify
    n, tot = rt.photometry_coverage([1, 2], {"1": 1}, {2: 1})
    assert (n, tot) == (2, 2)


def test_photometry_blackout_is_zero_coverage():
    # every source empty with candidates present -> the blackout condition
    n, tot = rt.photometry_coverage(["a", "b"], {}, {}, {})
    assert tot == 2 and n == 0            # this is what the guard flags


class _RecordingFink:
    """Fake Fink-LSST client that records which diaObjectIds it was asked for."""
    def __init__(self):
        self.fetched = []

    def get_light_curve(self, did, include_forced=True):
        self.fetched.append(str(did))
        return pd.DataFrame()          # queried OK, no photometry


def test_fink_lsst_skipped_for_ztf_only_candidates():
    # Optimization: a ZTF-only object (coord-based id, no rubin_dia_object_id)
    # must NOT trigger a Fink-LSST fetch — only the Rubin-identified one does.
    fink = _RecordingFink()
    cands = pd.DataFrame([
        {"diaObjectId": "123456", "ra": 10.0, "dec": -5.0,
         "rubin_dia_object_id": "123456", "ztf_oid": None},        # Rubin
        {"diaObjectId": "329.79_1.36", "ra": 329.79, "dec": 1.36,
         "rubin_dia_object_id": None, "ztf_oid": "ZTF26aaa"},      # ZTF-only
    ])
    rt.fetch_and_fit(fink, cands, mjd_now=61265,
                     fetch_ztf=False, fetch_atlas=False)
    assert fink.fetched == ["123456"]      # ZTF-only object was skipped


def test_fetch_and_fit_logs_blackout(caplog):
    # Candidates exist but no photometry sources return anything -> the pipeline
    # must emit a loud, greppable error, not swallow it.
    cands = pd.DataFrame([
        {"diaObjectId": "obj1", "ra": 100.0, "dec": -10.0},
        {"diaObjectId": "obj2", "ra": 101.0, "dec": -11.0},
    ])
    with caplog.at_level(logging.ERROR, logger="run_tonight"):
        # fink=None and fetch_ztf/atlas off -> no source yields photometry
        rt.fetch_and_fit(None, cands, mjd_now=61265,
                         fetch_ztf=False, fetch_atlas=False)
    assert any("PHOTOMETRY BLACKOUT" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# ATLAS for candidates without a Rubin light curve. The ATLAS batch used to be
# built only from Rubin light curves, so ZTF-only candidates never got ATLAS
# forced photometry and were fit on Fink-ZTF alerts alone (Dec 15 run: 134 of
# 341 had <= 4 points).
# ---------------------------------------------------------------------------

def test_atlas_targets_from_broker_mags_picks_bright_with_coords():
    cands = pd.DataFrame([
        {"diaObjectId": "bright", "ra": 10.0, "dec": -5.0, "brightest_mag": 19.2},
        {"diaObjectId": "faint", "ra": 11.0, "dec": -5.0, "brightest_mag": 20.4},
        {"diaObjectId": "queued", "ra": 12.0, "dec": -5.0, "brightest_mag": 18.0},
        {"diaObjectId": "nocoord", "ra": np.nan, "dec": -5.0, "brightest_mag": 18.0},
        # brightest_mag wins over a fainter last magnitude
        {"diaObjectId": "order", "ra": 13.0, "dec": -5.0, "brightest_mag": 19.9,
         "magnitude": 20.3},
        # falls back to the next column when brightest_mag is missing
        {"diaObjectId": "fallback", "ra": 14.0, "dec": -5.0, "brightest_mag": np.nan,
         "magnitude": 19.0},
    ])
    got = rt.atlas_targets_from_broker_mags(cands, skip_ids={"queued"}, mag_cut=20.0)
    # brightest first
    assert [d for d, _, _ in got] == ["fallback", "bright", "order"]
    assert got[1] == ("bright", 10.0, -5.0)


def _gate_lc(n_per_band, bands=("g", "r"), snr=10.0, span=10.0):
    rows = []
    for b in bands:
        for k in range(n_per_band):
            rows.append({"mjd": 61300.0 + span * k / max(n_per_band - 1, 1),
                         "band": b, "flux": 1000.0, "flux_err": 1000.0 / snr})
    return pd.DataFrame(rows)


def test_quality_gate_matches_fit_loop():
    assert rt.lc_passes_quality_gate(_gate_lc(3))                  # 6 points, 2 bands
    assert not rt.lc_passes_quality_gate(_gate_lc(2))              # 4 points
    assert not rt.lc_passes_quality_gate(_gate_lc(6, bands=("g",)))  # one band
    assert not rt.lc_passes_quality_gate(_gate_lc(3, snr=3.0))    # all S/N < 5
    assert not rt.lc_passes_quality_gate(_gate_lc(3, span=1.0))   # < 2 d
    assert not rt.lc_passes_quality_gate(None)


class _RecordingAtlas:
    targets = None

    def __init__(self, *a, **k):
        pass

    def fetch_batch_photometry(self, targets, mjd_min=None):
        _RecordingAtlas.targets = list(targets)
        return {}


def test_ztf_only_bright_candidate_goes_to_atlas(monkeypatch):
    monkeypatch.setattr(rt, "AtlasClient", _RecordingAtlas, raising=False)
    monkeypatch.setattr(rt, "HAS_ATLAS", True)
    cands = pd.DataFrame([
        {"diaObjectId": "123456", "ra": 10.0, "dec": -5.0, "brightest_mag": 22.0,
         "rubin_dia_object_id": "123456", "ztf_oid": None},          # faint Rubin
        {"diaObjectId": "329.79_1.36", "ra": 329.79, "dec": 1.36, "brightest_mag": 19.1,
         "rubin_dia_object_id": None, "ztf_oid": "ZTF26aaa"},        # bright ZTF-only
        {"diaObjectId": "330.00_1.00", "ra": 330.0, "dec": 1.0, "brightest_mag": 20.4,
         "rubin_dia_object_id": None, "ztf_oid": "ZTF26bbb"},        # faint ZTF-only
    ])
    rt.fetch_and_fit(_RecordingFink(), cands, mjd_now=61265,
                     fetch_ztf=False, fetch_atlas=True)
    assert [d for d, _, _ in _RecordingAtlas.targets] == ["329.79_1.36"]


def test_atlas_batch_results_are_cached(tmp_path, monkeypatch):
    """A rerun within the cache age reuses ATLAS results instead of queueing
    the same forced photometry again."""
    from broker_clients import atlas_client as ac
    calls = []

    def fake_uncached(self, targets, mjd_min=None):
        calls.append([t[0] for t in targets])
        return {oid: {"c": pd.DataFrame({"MJD": [61380.0], "uJy": [50.0]})}
                for oid, _, _ in targets if oid != "empty"}

    monkeypatch.setattr(ac.AtlasClient, "_fetch_batch_uncached", fake_uncached)
    client = ac.AtlasClient.__new__(ac.AtlasClient)
    targets = [("a", 10.0, -5.0), ("empty", 11.0, -5.0)]
    first = client.fetch_batch_photometry(targets, mjd_min=61359,
                                          cache_dir=str(tmp_path))
    second = client.fetch_batch_photometry(targets, mjd_min=61359,
                                           cache_dir=str(tmp_path))
    assert calls == [["a", "empty"], ["empty"]]   # 'a' served from the cache
    assert list(first) == list(second) == ["a"]
    assert second["a"]["c"]["uJy"].iloc[0] == 50.0
    # a different start date is a different request
    client.fetch_batch_photometry(targets[:1], mjd_min=61360,
                                  cache_dir=str(tmp_path))
    assert calls[-1] == ["a"]


def test_replay_fits_snapshot_photometry_without_fetching(monkeypatch):
    """With photometry given (--replay), fetch_and_fit queries nothing."""
    class _NoAtlas:
        def __init__(self, *a, **k):
            raise AssertionError("ATLAS queried during a replay")

    monkeypatch.setattr(rt, "AtlasClient", _NoAtlas, raising=False)
    monkeypatch.setattr(rt, "HAS_ATLAS", True)
    cands = pd.DataFrame([{"diaObjectId": "329.79_1.36", "ra": 329.79,
                           "dec": 1.36, "brightest_mag": 19.1,
                           "ztf_oid": "ZTF26aaa"}])
    phot = {"fink": {}, "ztf": {}, "atlas": {}}
    out = {}
    res = rt.fetch_and_fit(None, cands, mjd_now=61265, fetch_ztf=True,
                           fetch_atlas=True, photometry=phot,
                           photometry_out=out)
    assert res == {}
    assert out == phot


def test_snapshot_round_trip(tmp_path):
    cands = pd.DataFrame([{"diaObjectId": "a", "ra": 1.0, "dec": 2.0}])
    lc = pd.DataFrame({"mjd": [61380.0], "flux": [10.0], "flux_err": [1.0],
                       "band": ["r"]})
    rt.save_snapshot(str(tmp_path), cands, {"Fink": {"ok": True}},
                     {"fink": {"a": lc}, "ztf": {}, "atlas": {}}, 61389.0,
                     argv=["61389"])
    snap = rt.load_snapshot(str(tmp_path))          # the night dir works too
    assert snap["mjd_now"] == 61389.0
    assert snap["candidates"].equals(cands)
    assert snap["photometry"]["fink"]["a"].equals(lc)
    assert snap["broker_status"] == {"Fink": {"ok": True}}
