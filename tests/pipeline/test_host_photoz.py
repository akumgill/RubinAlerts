"""Offline tests for core.host_photoz (host association + cache rules)."""

import math

import pytest

from core import host_photoz as hp

RA, DEC = 150.0, 2.0


def _src(dra_arcsec, ddec_arcsec, typ="EXP", r=2.0, e1=0.0, e2=0.0):
    return {"ra": RA + dra_arcsec / 3600.0 / math.cos(math.radians(DEC)),
            "dec": DEC + ddec_arcsec / 3600.0, "type": typ,
            "shape_r": r, "e1": e1, "e2": e2}


def test_big_galaxy_beats_a_nearer_small_one():
    # 6" from a 4" galaxy (1.5 radii) vs 2" from a 0.5" galaxy (4 radii)
    big, small = _src(6, 0, r=4.0), _src(0, 2, r=0.5)
    host = hp.choose_host(RA, DEC, [small, big])
    assert host["shape_r"] == 4.0
    assert host["norm_dist"] == pytest.approx(1.5, rel=1e-3)


def test_hostless_beyond_four_radii_and_stars_ignored():
    assert hp.choose_host(RA, DEC, [_src(10, 0, r=1.0),
                                    _src(3, 0, typ="PSF")]) is None


def test_coincident_point_source_is_a_host():
    host = hp.choose_host(RA, DEC, [_src(0.3, 0, typ="PSF", r=0.0)])
    assert host is not None and host["type"] == "PSF"


def test_parse_vizier_tsv():
    text = ("#comment\n_r\tid\tzphot\te_zphot\tpstar\tfqual\ttype\n"
            "arcsec\t \t \t \t \t \t \n-----\t--\t--\t--\t--\t--\t--\n"
            " 0.176\t8000\t 1.733\t 0.658\t 0.067\t0\tPSF \n")
    (row,) = hp._parse_tsv(text)
    assert row["zphot"] == pytest.approx(1.733) and row["type"] == "PSF"


def test_failures_are_not_cached_but_answers_are(tmp_path, monkeypatch):
    cache = str(tmp_path / "c.json")
    state = {"up": False}

    def fake_lookup(ra, dec):
        if not state["up"]:
            raise hp.LookupFailed("down")
        return {"status": "host", "z_phot": 0.2, "z_phot_err": 0.05,
                "host_props": {"mag_r": 20.0}}

    monkeypatch.setattr(hp, "lookup", fake_lookup)
    (r,) = hp.lookup_many([(RA, DEC)], cache_path=cache, workers=1)
    assert r["status"] == "failed"
    state["up"] = True
    (r,) = hp.lookup_many([(RA, DEC)], cache_path=cache, workers=1)
    assert r["z_phot"] == 0.2
    state["up"] = False                      # now served from the cache
    (r,) = hp.lookup_many([(RA, DEC)], cache_path=cache, workers=1)
    assert r["z_phot"] == 0.2


def test_empty_box_is_no_coverage_not_hostless(monkeypatch):
    # Zero Tractor sources in a 60" box means a coverage hole, while one far
    # source means the transient really has no host.
    monkeypatch.setattr(hp, "_ls_sources", lambda ra, dec, half: [])
    assert hp.lookup(RA, DEC)["status"] == "no_coverage"
    monkeypatch.setattr(hp, "_ls_sources", lambda ra, dec, half: [_src(25, 0, r=1.0)])
    assert hp.lookup(RA, DEC)["status"] == "hostless"


def test_cached_host_without_props_is_refetched(tmp_path, monkeypatch):
    """Entries cached before host_props existed are looked up again (the
    faint-host photo-z rule needs the host magnitude); others are reused."""
    import json
    from core import host_photoz as hp
    cache = tmp_path / "c.json"
    old = {"status": "host", "z_phot": 0.3, "z_phot_err": 0.05}
    hostless = {"status": "hostless", "z_phot": float("nan"),
                "z_phot_err": float("nan")}
    cache.write_text(json.dumps({hp._key(10.0, -5.0): old,
                                 hp._key(11.0, -5.0): hostless}))
    asked = []

    def fake_lookup(ra, dec):
        asked.append(ra)
        return {**old, "host_props": {"mag_r": 21.4}}

    monkeypatch.setattr(hp, "lookup", fake_lookup)
    out = hp.lookup_many([(10.0, -5.0), (11.0, -5.0)], cache_path=str(cache))
    assert asked == [10.0]
    assert out[0]["host_props"]["mag_r"] == 21.4
    assert out[1]["status"] == "hostless"
