"""Host-galaxy photometric redshift for a transient, looked up ourselves.

Why this exists. Fink attaches a Legacy Survey DR8 host photo-z
(``f:xm_legacydr8_zphot``) only to alerts in its ``sn_near_galaxy_candidate``
tag, and that tag has emitted nothing since MJD 61233 (2026-07-13). The live
LSST tags (``extragalactic_new_candidate``, ``extragalactic_lt20mag_candidate``,
``most_likely_sn``) carry the column but leave it empty, so the wide-mode
redshift cut dropped every Rubin candidate (Dec 13: 63 -> 0). This module fills
the gap from the same catalogue Fink used.

Method.
1. Host association with Legacy Survey DR10 Tractor shapes (viewer
   ``cat.fits`` box query): among extended sources (REX/EXP/DEV/SER) pick the
   one with the smallest separation in units of its circularised half-light
   radius, r_e * sqrt(q). Accept it if that normalised distance is <= 4, the
   usual directional-light-radius cut (Sullivan et al. 2006; Gupta et al.
   2016). Circularised rather than directional because it does not depend on
   the Tractor position-angle convention; it ranks hosts the same way except
   for very elongated galaxies.
2. Photo-z of that host from Duncan (2022), "DESI Legacy Imaging Surveys DR8
   photometric redshifts", VizieR VII/292 (north and south), matched within
   1 arcsec. DR8 and DR10 share most imaging, so positions agree.

Services. VizieR is queried on the CfA mirror first (CDS Strasbourg was down
on 2026-12-13), then CDS. NOIRLab Data Lab would serve the DR10 photo-z
directly but refused connections on Dec 13 and 14 2026.

Results are cached on disk by position, so a nightly rerun costs nothing for
objects already seen. A failed lookup is NOT cached (it is retried next run);
a lookup that ran and found no host IS cached as hostless.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

LS_CAT_URL = "https://www.legacysurvey.org/viewer/ls-dr10/cat.fits"
VIZIER_MIRRORS = ("https://vizier.cfa.harvard.edu", "https://vizier.cds.unistra.fr")
VIZIER_TABLES = ("VII/292/south", "VII/292/north")

SEARCH_RADIUS_ARCSEC = 30.0   # box half-width for candidate hosts
MAX_NORM_DIST = 4.0           # host if sep / r_circ <= this (DLR-style cut)
MIN_RADIUS_ARCSEC = 0.5       # floor on r_circ: REX sources can be ~0.1"
PHOTOZ_MATCH_ARCSEC = 1.0     # DR10 host position -> DR8 photo-z row
EXTENDED_TYPES = {"REX", "EXP", "DEV", "SER", "COMP"}
# A point source within this of the transient counts as a coincident (compact
# or distant) host -- this is the case Fink's own 1"-scale cross-match caught.
PSF_COINCIDENT_ARCSEC = 1.0
# ...unless Duncan's colour GMM says it is probably a star.
MAX_PSTAR = 0.5

DEFAULT_CACHE = os.path.expanduser("~/.cache/RubinAlerts/host_photoz.json")
_CACHE_LOCK = threading.Lock()


class LookupFailed(RuntimeError):
    """A service did not answer; the result must not be cached."""


def _get(url: str, timeout: float = 45.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "RubinAlerts"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status != 200:
                raise LookupFailed(f"HTTP {r.status} from {url[:80]}")
            return r.read()
    except LookupFailed:
        raise
    except Exception as e:  # timeouts, DNS, HTTP errors
        raise LookupFailed(f"{type(e).__name__}: {e} ({url[:80]})") from e


def _sep_arcsec(ra1, dec1, ra2, dec2) -> float:
    """Small-angle separation, adequate inside a 30" box."""
    dra = (ra2 - ra1) * math.cos(math.radians(0.5 * (dec1 + dec2)))
    return 3600.0 * math.hypot(dra, dec2 - dec1)


def _ls_sources(ra: float, dec: float, half_arcsec: float) -> list[dict]:
    """Legacy Survey DR10 Tractor sources in a box around (ra, dec)."""
    from astropy.table import Table
    dd = half_arcsec / 3600.0
    dr = dd / max(math.cos(math.radians(dec)), 1e-3)
    q = urllib.parse.urlencode({"ralo": f"{ra - dr:.6f}", "rahi": f"{ra + dr:.6f}",
                                "declo": f"{dec - dd:.6f}", "dechi": f"{dec + dd:.6f}"})
    data = _get(f"{LS_CAT_URL}?{q}")
    if not data:
        return []
    try:
        t = Table.read(io.BytesIO(data), format="fits")
    except Exception as e:
        # an empty sky region comes back as a non-table response
        logger.debug("LS cat.fits unreadable at %.5f %+.5f: %s", ra, dec, e)
        return []
    extra = [c for c in _EXTRA_COLUMNS if c in t.colnames]
    out = []
    for row in t:
        s = {"ra": float(row["ra"]), "dec": float(row["dec"]),
             "type": str(row["type"]).strip(),
             "shape_r": float(row["shape_r"]),
             "e1": float(row["shape_e1"]), "e2": float(row["shape_e2"])}
        for c in extra:
            s[c] = float(row[c])
        out.append(s)
    return out


# Tractor columns kept for host morphology (host_galaxy/ls_morphology.py)
_EXTRA_COLUMNS = tuple(
    [f"{k}_{b}" for k in ("flux", "flux_ivar", "mw_transmission")
     for b in "griz"] + ["sersic", "parallax", "parallax_ivar"])


def _finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def host_props(host: dict) -> dict:
    """Morphology inputs of an associated host, JSON-safe (None = missing).

    Magnitudes are AB, corrected for Milky Way extinction, and left out
    below S/N 3."""
    def mag(b):
        f = _finite(host.get(f"flux_{b}"))
        ivar = _finite(host.get(f"flux_ivar_{b}"))
        trans = _finite(host.get(f"mw_transmission_{b}"))
        if f is None or f <= 0 or (ivar is not None and f * math.sqrt(ivar) < 3):
            return None
        if trans and trans > 0:
            f /= trans
        return round(22.5 - 2.5 * math.log10(f), 3)
    plx, plx_ivar = _finite(host.get("parallax")), _finite(host.get("parallax_ivar"))
    plx_snr = (plx * math.sqrt(plx_ivar)) if (plx is not None and plx_ivar) else None
    return {"type": host["type"], "sersic": _finite(host.get("sersic")),
            "shape_r": _finite(host.get("shape_r")),
            "e1": _finite(host.get("e1")), "e2": _finite(host.get("e2")),
            "r_circ": round(host["r_circ"], 3),
            "sep_arcsec": round(host["sep_arcsec"], 3),
            "norm_dist": round(host["norm_dist"], 3),
            "ra": host["ra"], "dec": host["dec"],
            **{f"mag_{b}": mag(b) for b in "griz"},
            "parallax_snr": None if plx_snr is None else round(plx_snr, 2)}


def choose_host(ra: float, dec: float, sources: list[dict],
                max_norm_dist: float = MAX_NORM_DIST) -> dict | None:
    """Most likely host among Tractor sources, or None (hostless).

    Normalised distance = separation / circularised half-light radius."""
    best = None
    for s in sources:
        sep = _sep_arcsec(ra, dec, s["ra"], s["dec"])
        if s["type"] in EXTENDED_TYPES:
            e = min(math.hypot(s["e1"], s["e2"]), 0.99)
            axis_ratio = (1.0 - e) / (1.0 + e)
            r_circ = max(s["shape_r"] * math.sqrt(axis_ratio), MIN_RADIUS_ARCSEC)
        elif s["type"] == "PSF" and sep <= PSF_COINCIDENT_ARCSEC:
            r_circ = MIN_RADIUS_ARCSEC
        else:
            continue
        d = sep / r_circ
        if best is None or d < best["norm_dist"]:
            best = dict(s, sep_arcsec=sep, r_circ=r_circ, norm_dist=d)
    if best is None or best["norm_dist"] > max_norm_dist:
        return None
    return best


def _vizier_photoz(ra: float, dec: float, radius_arcsec: float) -> dict | None:
    """Nearest Duncan (2022) photo-z row within radius, or None."""
    last_err = None
    for base in VIZIER_MIRRORS:
        rows = []
        try:
            for table in VIZIER_TABLES:
                q = urllib.parse.urlencode({
                    # no space between RA and Dec: "59.27 -49.96" urlencodes
                    # to "59.27+-49.96", which VizieR silently answers empty
                    "-source": table, "-c": f"{ra:.6f}{dec:+.6f}",
                    "-c.rs": f"{radius_arcsec:.2f}",
                    "-out.add": "_r", "-sort": "_r", "-out.max": "5"})
                text = _get(f"{base}/viz-bin/asu-tsv?{q}").decode("utf-8", "replace")
                rows += _parse_tsv(text)
        except LookupFailed as e:
            last_err = e
            continue
        if not rows:
            return None
        rows.sort(key=lambda r: r["_r"])
        return rows[0]
    raise LookupFailed(f"VizieR unavailable: {last_err}")


def _parse_tsv(text: str) -> list[dict]:
    """VizieR asu-tsv -> list of dicts (header, units, dashes, then data)."""
    lines = [l for l in text.splitlines() if l and not l.startswith("#")]
    if len(lines) < 3:
        return []
    header = lines[0].split("\t")
    out = []
    for l in lines[3:]:
        vals = l.split("\t")
        if len(vals) != len(header):
            continue
        rec = dict(zip(header, (v.strip() for v in vals)))
        try:
            out.append({"_r": float(rec["_r"]),
                        "zphot": float(rec["zphot"]) if rec.get("zphot") else math.nan,
                        "e_zphot": float(rec["e_zphot"]) if rec.get("e_zphot") else math.nan,
                        "pstar": float(rec["pstar"]) if rec.get("pstar") else math.nan,
                        "fqual": int(rec["fqual"]) if rec.get("fqual") else -1,
                        "type": rec.get("type", "")})
        except (KeyError, ValueError):
            continue
    return out


def lookup(ra: float, dec: float) -> dict:
    """Host association + photo-z for one transient. Raises LookupFailed."""
    sources = _ls_sources(ra, dec, SEARCH_RADIUS_ARCSEC)
    if not sources:
        # Not one Tractor source in a 60" box is a coverage hole (survey
        # edge, bright-star mask), not a hostless transient.
        return {"status": "no_coverage", "z_phot": math.nan, "z_phot_err": math.nan}
    host = choose_host(ra, dec, sources)
    if host is None:
        return {"status": "hostless", "z_phot": math.nan, "z_phot_err": math.nan}
    pz = _vizier_photoz(host["ra"], host["dec"], PHOTOZ_MATCH_ARCSEC)
    out = {"status": "host", "host_ra": host["ra"], "host_dec": host["dec"],
           "host_type": host["type"], "host_sep_arcsec": round(host["sep_arcsec"], 2),
           "host_norm_dist": round(host["norm_dist"], 2),
           "z_phot": math.nan, "z_phot_err": math.nan,
           # cached with the lookup so host morphology needs no refetch
           "host_props": host_props(host)}
    if pz is None:
        out["status"] = "host_no_photoz"
        return out
    out.update(pstar=pz["pstar"], fqual=pz["fqual"])
    if host["type"] == "PSF" and not (pz["pstar"] <= MAX_PSTAR):
        # A star under the transient: its "photo-z" is meaningless (5.2 for
        # one Fink match), and it hints at a stellar variable, not a SN.
        out["status"] = "star_coincident"
        return out
    out.update(z_phot=pz["zphot"], z_phot_err=pz["e_zphot"])
    return out


# ---------------------------------------------------------------------------
# Batch interface with a disk cache
# ---------------------------------------------------------------------------
def _key(ra: float, dec: float) -> str:
    return f"{ra:.5f},{dec:+.5f}"


def _load_cache(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_cache(path: str, cache: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, path)


def _stale(entry) -> bool:
    """A cache entry to (re)fetch: missing, or a host result saved before
    host_props (the host's magnitudes) were stored with it, 2026-12-13."""
    if entry is None:
        return True
    return (entry.get("status") in ("host", "host_no_photoz", "star_coincident")
            and "host_props" not in entry)


def lookup_many(positions: list[tuple[float, float]],
                cache_path: str = DEFAULT_CACHE, workers: int = 8) -> list[dict]:
    """Look up many (ra, dec); returns one result dict per position, in order.

    A position whose lookup failed gets ``{"status": "failed", ...}`` and is
    left out of the cache so the next run retries it."""
    cache = _load_cache(cache_path) if cache_path else {}
    todo = [(i, ra, dec) for i, (ra, dec) in enumerate(positions)
            if _stale(cache.get(_key(ra, dec)))]
    results: dict[int, dict] = {}

    def _one(item):
        i, ra, dec = item
        try:
            return i, lookup(ra, dec)
        except LookupFailed as e:
            logger.debug("host photo-z failed at %.5f %+.5f: %s", ra, dec, e)
            return i, {"status": "failed", "error": str(e),
                       "z_phot": math.nan, "z_phot_err": math.nan}

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in ex.map(_one, todo):
                results[i] = res
                if res["status"] != "failed":
                    with _CACHE_LOCK:
                        cache[_key(*positions[i])] = res
        if cache_path:
            _save_cache(cache_path, cache)

    out = []
    for i, (ra, dec) in enumerate(positions):
        out.append(results.get(i) or cache.get(_key(ra, dec)))
    n_fail = sum(1 for r in out if r["status"] == "failed")
    n_z = sum(1 for r in out if math.isfinite(r.get("z_phot", math.nan)))
    logger.info("Host photo-z: %d positions (%d cached), %d with a photo-z, "
                "%d hostless, %d failed", len(positions), len(positions) - len(todo),
                n_z, sum(1 for r in out if r["status"] == "hostless"), n_fail)
    return out
