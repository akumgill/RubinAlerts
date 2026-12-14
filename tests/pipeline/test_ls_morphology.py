"""Offline tests for host morphology from LS DR10 (host_galaxy/ls_morphology)."""

import json
import math

import pytest

from core import host_photoz as hp
from core.magellan_planning import HOST_MORPHOLOGY_WEIGHTS
from host_galaxy import ls_morphology as lm

RA, DEC = 150.0, 2.0


def _mag_flux(m):
    """nanomaggies for an AB magnitude."""
    return 10 ** (-0.4 * (m - 22.5))


def _src(dra, ddec, typ="EXP", r=2.0, sersic=float("nan"), g=20.0, rr=19.6,
         i=19.5, plx=float("nan"), plx_ivar=0.0):
    return {"ra": RA + dra / 3600.0 / math.cos(math.radians(DEC)),
            "dec": DEC + ddec / 3600.0, "type": typ, "shape_r": r,
            "e1": 0.0, "e2": 0.0, "sersic": sersic,
            "flux_g": _mag_flux(g), "flux_r": _mag_flux(rr), "flux_i": _mag_flux(i),
            "flux_z": float("nan"),
            "flux_ivar_g": 1e4, "flux_ivar_r": 1e4, "flux_ivar_i": 1e4,
            "flux_ivar_z": 0.0,
            "mw_transmission_g": 1.0, "mw_transmission_r": 1.0,
            "mw_transmission_i": 1.0, "mw_transmission_z": 1.0,
            "parallax": plx, "parallax_ivar": plx_ivar}


@pytest.mark.parametrize("typ, sersic, g, r, i, want", [
    ("DEV", float("nan"), 20.9, 20.0, 19.6, "elliptical"),   # early + red
    ("SER", 4.0, 20.6, 20.0, 19.7, "elliptical"),            # early + green
    ("DEV", float("nan"), 20.2, 20.0, 20.0, "uncertain"),    # early but blue
    ("EXP", float("nan"), 20.3, 20.0, 19.95, "spiral"),      # late + blue
    ("SER", 1.0, 20.5, 20.0, 19.9, "spiral"),                # late + green
    ("EXP", float("nan"), 21.0, 20.0, 19.5, "uncertain"),    # late but red
    ("REX", float("nan"), 21.0, 20.0, 19.5, "elliptical"),   # compact: colour
    ("REX", float("nan"), 20.3, 20.0, 19.95, "spiral"),
    ("REX", float("nan"), 20.5, 20.0, 19.9, "uncertain"),
])
def test_structure_and_colour_map_to_merit_categories(typ, sersic, g, r, i, want):
    host = hp.choose_host(RA, DEC, [_src(2, 0, typ=typ, sersic=sersic, g=g, rr=r, i=i)])
    info = lm.from_props(hp.host_props(host))
    assert info["morphology"] == want
    assert info["morphology"] in HOST_MORPHOLOGY_WEIGHTS


def test_offsets_in_arcsec_and_half_light_radii(monkeypatch):
    monkeypatch.setattr(hp, "_ls_sources", lambda ra, dec, half: [_src(3, 0, r=2.0)])
    info = lm.classify(RA, DEC)
    assert info["offset_class"] == "offset"
    assert info["nuclear_offset_arcsec"] == pytest.approx(3.0, abs=0.01)
    assert info["host_norm_offset"] == pytest.approx(1.5, abs=0.01)
    assert info["host_tractor_type"] == "EXP"


def test_point_source_under_the_transient(monkeypatch):
    monkeypatch.setattr(hp, "_ls_sources",
                        lambda ra, dec, half: [_src(0.3, 0, typ="PSF", r=0.0)])
    info = lm.classify(RA, DEC)
    assert (info["morphology"], info["offset_class"]) == ("unresolved", "nuclear")
    # with a significant Gaia parallax it is a star
    monkeypatch.setattr(hp, "_ls_sources", lambda ra, dec, half: [
        _src(0.3, 0, typ="PSF", r=0.0, plx=2.0, plx_ivar=25.0)])
    assert lm.classify(RA, DEC)["morphology"] == "star"


def test_hostless_and_no_coverage(monkeypatch):
    monkeypatch.setattr(hp, "_ls_sources", lambda ra, dec, half: [_src(25, 0, r=1.0)])
    info = lm.classify(RA, DEC)
    assert (info["morphology"], info["offset_class"]) == ("hostless", "hostless")
    monkeypatch.setattr(hp, "_ls_sources", lambda ra, dec, half: [])
    info = lm.classify(RA, DEC)
    assert (info["morphology"], info["offset_class"]) == ("unknown", "unknown")


def test_host_props_dereddens_and_drops_low_sn():
    s = _src(1, 0)
    s.update(flux_r=10.0, mw_transmission_r=0.9, flux_g=0.01, flux_ivar_g=1.0)
    p = hp.host_props(hp.choose_host(RA, DEC, [s]))
    assert p["mag_r"] == pytest.approx(22.5 - 2.5 * math.log10(10.0 / 0.9), abs=1e-3)
    assert p["mag_g"] is None        # S/N 0.01 < 3
    assert p["mag_z"] is None        # no flux
    json.dumps(p)                    # cacheable as is


def test_photoz_cache_is_reused_without_a_query(tmp_path, monkeypatch):
    host = hp.choose_host(RA, DEC, [_src(2, 0, typ="DEV", g=20.9, rr=20.0, i=19.6)])
    pz = {hp._key(RA, DEC): {"status": "host", "host_props": hp.host_props(host)},
          hp._key(RA, DEC + 0.1): {"status": "hostless"}}
    pz_path = tmp_path / "pz.json"
    pz_path.write_text(json.dumps(pz))

    def boom(*a):
        raise AssertionError("queried Legacy Survey")
    monkeypatch.setattr(hp, "_ls_sources", boom)
    out = lm.classify_many([(RA, DEC), (RA, DEC + 0.1)],
                           cache_path=str(tmp_path / "m.json"),
                           photoz_cache_path=str(pz_path))
    assert [o["morphology"] for o in out] == ["elliptical", "hostless"]


def test_failures_and_empty_answers_are_not_cached(tmp_path, monkeypatch):
    calls = []

    def flaky(ra, dec, half):
        calls.append(dec)
        if dec > DEC + 0.05:
            raise hp.LookupFailed("down")
        if dec > DEC + 0.01:
            return []
        return [_src(2, 0)]
    monkeypatch.setattr(hp, "_ls_sources", flaky)
    path = tmp_path / "m.json"
    pos = [(RA, DEC), (RA, DEC + 0.02), (RA, DEC + 0.1)]
    out = lm.classify_many(pos, cache_path=str(path), photoz_cache_path=None)
    assert [o["status"] for o in out] == ["host", "no_coverage", "failed"]
    assert out[2]["morphology"] == "unknown"
    cached = json.loads(path.read_text())
    assert list(cached) == [hp._key(RA, DEC)]
    # second run: the host comes from the cache, the other two are retried
    calls.clear()
    lm.classify_many(pos, cache_path=str(path), photoz_cache_path=None)
    assert len(calls) == 2


def test_new_labels_score_like_unknown():
    for lab in ("hostless", "unresolved", "star"):
        assert HOST_MORPHOLOGY_WEIGHTS[lab] == HOST_MORPHOLOGY_WEIGHTS["unknown"]
