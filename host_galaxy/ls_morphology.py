"""Host morphology and nuclear offset from Legacy Survey DR10 Tractor.

Replaces the Pan-STARRS / SkyMapper / GLADE colours that MorphologyFilter
fetched from CDS VizieR: CDS has answered 404 since 2026-12-13 and the CfA
mirror carries none of those tables, so every southern host came back
'unknown'. The old path also took the nearest catalogued galaxy within 2',
not an associated host.

Host association is the one core/host_photoz uses (smallest separation in
circularised half-light radii, <= 4; a point source counts only within 1").
For that host:

- structure: DEV, or SER with Sersic n >= 2.5 -> early; EXP, or SER with
  n < 2.5 -> late; REX (resolved but too small for a shape) -> compact;
  PSF -> point.
- colour: dereddened g-r and r-i with the thresholds of
  CatalogQuery.classify_morphology (red g-r > 0.55 and r-i > 0.15, blue
  g-r < 0.45 and r-i < 0.15). Without i, g-r alone.
- morphology, in the categories the merit's w_host expects:
  early + not blue -> elliptical, late + not red -> spiral, early/late
  contradicted by colour -> uncertain; compact -> colour alone (red ->
  elliptical, blue -> spiral, else uncertain); point -> 'unresolved', or
  'star' if Gaia gives a parallax at S/N > 3; no host -> 'hostless'; no data
  -> 'unknown'.
- offset_class: 'nuclear' within 1" of the host centre (the old threshold),
  'offset' beyond, 'hostless' with no host.

Results are cached on disk by position. Hosts already looked up for a photo-z
(core/host_photoz cache entries carrying ``host_props``) are reused without a
query; failures and empty answers are not cached.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from core import host_photoz as hp

logger = logging.getLogger(__name__)

EARLY_SERSIC = 2.5
RED_GR, RED_RI = 0.55, 0.15
BLUE_GR, BLUE_RI = 0.45, 0.15
NUCLEAR_OFFSET_ARCSEC = 1.0
STAR_PARALLAX_SNR = 3.0

DEFAULT_CACHE = os.path.expanduser("~/.cache/RubinAlerts/host_morphology.json")
# An empty or unreadable Legacy Survey answer ('no_coverage') is retried
# next run, like a failure.
_CACHEABLE = ("host", "hostless")
_LOCK = threading.Lock()


def structure_of(props: dict) -> str:
    t = props.get("type", "")
    n = props.get("sersic")
    if t == "DEV" or (t == "SER" and n is not None and n >= EARLY_SERSIC):
        return "early"
    if t == "EXP" or (t == "SER" and n is not None and n < EARLY_SERSIC):
        return "late"
    if t == "REX":
        return "compact"
    if t == "PSF":
        return "point"
    return "other"


def colour_of(props: dict) -> str:
    g, r, i = props.get("mag_g"), props.get("mag_r"), props.get("mag_i")
    if g is None or r is None:
        return "none"
    gr = g - r
    ri = (r - i) if i is not None else None
    if gr > RED_GR and (ri is None or ri > RED_RI):
        return "red"
    if gr < BLUE_GR and (ri is None or ri < BLUE_RI):
        return "blue"
    return "green"


def morphology_of(structure: str, colour: str, parallax_snr=None) -> str:
    if structure == "point":
        if parallax_snr is not None and parallax_snr > STAR_PARALLAX_SNR:
            return "star"
        return "unresolved"
    if structure == "early":
        return "uncertain" if colour == "blue" else "elliptical"
    if structure == "late":
        return "uncertain" if colour == "red" else "spiral"
    # compact or other: structure says nothing, colour decides
    return {"red": "elliptical", "blue": "spiral"}.get(colour, "uncertain")


def from_props(props: dict) -> dict:
    """host_info entry (the keys build_summary_table reads, plus detail)."""
    structure = structure_of(props)
    colour = colour_of(props)
    sep = props.get("sep_arcsec")
    return {
        "morphology": morphology_of(structure, colour, props.get("parallax_snr")),
        "nuclear_offset_arcsec": sep if sep is not None else math.nan,
        "offset_class": ("nuclear" if sep is not None and sep < NUCLEAR_OFFSET_ARCSEC
                         else "offset"),
        "host_norm_offset": props.get("norm_dist"),
        "host_ra": props.get("ra"), "host_dec": props.get("dec"),
        "host_tractor_type": props.get("type"), "host_sersic": props.get("sersic"),
        "host_structure": structure, "host_colour": colour,
        "mag_g": props.get("mag_g"), "mag_r": props.get("mag_r"),
        "mag_i": props.get("mag_i"), "mag_z": props.get("mag_z"),
        "catalog": "LS-DR10", "redshift": None, "status": "host",
    }


def from_status(status: str) -> dict:
    """host_info entry when there is no host to describe."""
    hostless = status == "hostless"
    return {"morphology": "hostless" if hostless else "unknown",
            "nuclear_offset_arcsec": math.nan,
            "offset_class": "hostless" if hostless else "unknown",
            "host_norm_offset": None, "host_ra": None, "host_dec": None,
            "host_tractor_type": None, "catalog": "LS-DR10",
            "redshift": None, "status": status}


def classify(ra: float, dec: float) -> dict:
    """Morphology of the host of a transient at (ra, dec). Raises
    host_photoz.LookupFailed when Legacy Survey does not answer."""
    sources = hp._ls_sources(ra, dec, hp.SEARCH_RADIUS_ARCSEC)
    if not sources:
        return from_status("no_coverage")
    host = hp.choose_host(ra, dec, sources)
    if host is None:
        return from_status("hostless")
    return from_props(hp.host_props(host))


def _from_photoz_entry(entry: dict | None) -> dict | None:
    """A host photo-z cache entry that already answers the question."""
    if not entry:
        return None
    if entry.get("status") in ("hostless", "no_coverage"):
        return from_status(entry["status"])
    if entry.get("host_props"):
        return from_props(entry["host_props"])
    return None


def classify_many(positions: list[tuple[float, float]],
                  cache_path: str | None = DEFAULT_CACHE,
                  photoz_cache_path: str | None = hp.DEFAULT_CACHE,
                  workers: int = 6) -> list[dict]:
    """classify() for many positions, in order. Failures come back with
    status 'failed' (morphology 'unknown') and are not cached."""
    cache = hp._load_cache(cache_path) if cache_path else {}
    pz_cache = hp._load_cache(photoz_cache_path) if photoz_cache_path else {}
    results: dict[int, dict] = {}
    todo = []
    n_cached = n_reused = 0
    for i, (ra, dec) in enumerate(positions):
        key = hp._key(ra, dec)
        if key in cache:
            results[i] = cache[key]
            n_cached += 1
            continue
        reused = _from_photoz_entry(pz_cache.get(key))
        if reused is not None:
            results[i] = reused
            n_reused += 1
            if reused["status"] in _CACHEABLE:
                with _LOCK:
                    cache[key] = reused
            continue
        todo.append((i, ra, dec))

    def _one(item):
        i, ra, dec = item
        try:
            return i, classify(ra, dec)
        except hp.LookupFailed as e:
            logger.debug("host morphology failed at %.5f %+.5f: %s", ra, dec, e)
            r = from_status("failed")
            r["error"] = str(e)
            return i, r

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in ex.map(_one, todo):
                results[i] = res
                if res["status"] in _CACHEABLE:
                    with _LOCK:
                        cache[hp._key(*positions[i])] = res
    if cache_path and (todo or n_reused):
        hp._save_cache(cache_path, cache)
    out = [results[i] for i in range(len(positions))]
    logger.info("Host morphology (LS DR10): %d positions, %d cached, %d from the "
                "photo-z lookup, %d queried, %d failed", len(positions), n_cached,
                n_reused, len(todo), sum(1 for r in out if r["status"] == "failed"))
    return out


__all__ = ["classify", "classify_many", "from_props", "from_status",
           "structure_of", "colour_of", "morphology_of"]
