"""TargetQueueService — the framework-agnostic core of the submission API.

Holds the queue in memory and implements the six operations from the spec.
A web layer (api.app) is a thin adapter over this; tests drive it directly.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
from dataclasses import fields as _dc_fields
from typing import Callable, Optional

from .models import Target, TIERS, INSTRUMENTS, BANDS, MAG_KINDS

logger = logging.getLogger(__name__)

MATCH_ARCSEC = 2.0  # canonical-object dedup radius

# Target dataclass fields that are floats and use NaN-as-missing; stored as
# SQL NULL and restored to float('nan') on load.
_FLOAT_FIELDS = frozenset({
    "ra", "dec", "mag", "redshift", "exposure_minutes", "exposure_seconds",
    "canonical_ra", "canonical_dec", "airmass_min", "airmass_max",
})
_COLUMNS = [f.name for f in _dc_fields(Target)]


def _as_bool(v) -> bool:
    """JSON true/false, 1/0 or "true"/"yes" from a form or CSV."""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(v)


class AuthError(Exception):
    """Unknown or missing API key."""


class NotFound(Exception):
    """Target id not found for this program."""


def _validate_airmass_range(am_lo: float, am_hi: float) -> Optional[str]:
    """Validate an optional per-target airmass range (stamped #5). Either
    bound may be absent (NaN). Returns an error string or None."""
    if math.isfinite(am_lo) and am_lo < 1.0:
        return "airmass_min must be >= 1.0 (airmass 1 is the zenith)"
    if math.isfinite(am_hi) and am_hi < 1.0:
        return "airmass_max must be >= 1.0 (airmass 1 is the zenith)"
    if math.isfinite(am_lo) and math.isfinite(am_hi) and not am_lo < am_hi:
        return "airmass_min must be strictly less than airmass_max"
    return None


def _sep_arcsec(ra1, dec1, ra2, dec2) -> float:
    """Angular separation in arcsec (small-angle-safe haversine)."""
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    dd, dr = d2 - d1, r2 - r1
    a = math.sin(dd / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin(dr / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(a)))) * 3600.0


def estimate_exposure_minutes(mag: float, redshift: float = float("nan")) -> float:
    """Queue-preview exposure estimate for the "requested hours" tally.

    Matches the scheduler's primary tier: the S/N ETC (Chris's LLAMAS SN Ia
    curve, binned S/N target, floored), so the preview and the actual plan agree.
    No moon factor here — the preview is night-agnostic; the scheduler applies
    moon. Falls back to the legacy magnitude scaling (mag 20 -> 45 min, 2.5x/mag)
    if the ETC can't produce a number."""
    if not (mag is not None and math.isfinite(mag)):
        return 45.0
    try:
        from core.snr_etc import (snr_exposure_minutes, MIN_EXPOSURE_MINUTES,
                                  MAX_EXPOSURE_MIN)
        t, _ = snr_exposure_minutes(mag)     # defaults: binned S/N=10, n_bin=10
        if math.isfinite(t):
            return float(min(MAX_EXPOSURE_MIN, max(MIN_EXPOSURE_MINUTES, t)))
    except Exception:
        pass
    return float(min(240.0, 45.0 * 2.5 ** (mag - 20.0)))


class TargetQueueService:
    def __init__(self, programs: dict, allocations_path: str,
                 resolver: Optional[Callable[[str], Optional[dict]]] = None,
                 db_path: Optional[str] = None,
                 require_exposure: bool = True):
        """
        programs : {api_key: program_name}
        allocations_path : YAML consumed by the orchestrator for budgets
        resolver : name -> {ra, dec, mag?, redshift?, scheme?} or None
        db_path : SQLite file path. If None, falls back to env ``DB_PATH``;
                  if that is also unset, an in-memory database is used (the
                  historical behavior — nothing is persisted). The deployment
                  layer (api.app) passes ``DB_PATH`` (default ./data/queue.db).
        require_exposure : if True (the deployment default), every submission
                  must carry an exposure (``exposure_minutes`` or ``n_exposures``
                  + ``exposure_seconds``). We size exposures only for our own
                  pipeline Ia candidates; a manual submitter owns their exposure
                  and must state it — we never silently apply the Ia-tuned ETC to
                  someone else's (possibly non-Ia) target.
        """
        self.allocations_path = allocations_path
        self._resolver = resolver
        self._require_exposure = require_exposure
        self._targets: list[Target] = []
        self._next_id = 1
        self._revision = 0   # bumped on every write; keys the dashboard cache
        self._lock = threading.RLock()

        # ---- open / init the backing store ----
        if db_path is None:
            db_path = os.environ.get("DB_PATH")
        self._db_path = db_path or ":memory:"
        if self._db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self._db_path))
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        # ---- program/keys config: constructor wins, else load from DB ----
        programs = dict(programs or {})
        if programs:
            self._programs = programs
            self._persist_config()
        else:
            self._programs = self._load_config()

        # ---- load persisted targets ----
        self._load_targets()

    # ---- persistence ----
    def _init_schema(self) -> None:
        cols = ", ".join(
            f"{c} INTEGER PRIMARY KEY" if c == "id" else f"{c}"
            for c in _COLUMNS
        )
        with self._conn:
            self._conn.execute(f"CREATE TABLE IF NOT EXISTS targets ({cols})")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS config "
                "(key TEXT PRIMARY KEY, value TEXT)")
            # Additive migration: bring an older DB up to the current columns
            # (e.g. n_exposures / exposure_seconds) without a manual migration.
            existing = {r[1] for r in
                        self._conn.execute("PRAGMA table_info(targets)")}
            for c in _COLUMNS:
                if c not in existing:
                    self._conn.execute(f"ALTER TABLE targets ADD COLUMN {c}")

    def _persist_config(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO config(key, value) VALUES (?, ?)",
                ("programs", json.dumps(self._programs)))

    def _load_config(self) -> dict:
        row = self._conn.execute(
            "SELECT value FROM config WHERE key = 'programs'").fetchone()
        return json.loads(row["value"]) if row else {}

    @staticmethod
    def _row_to_target(row: sqlite3.Row) -> Target:
        kwargs = {}
        for c in _COLUMNS:
            v = row[c]
            if v is None and c in _FLOAT_FIELDS:
                v = float("nan")
            if c == "reserved":           # NULL in rows written before it existed
                v = bool(v)
            kwargs[c] = v
        return Target(**kwargs)

    def _persist(self, t: Target) -> None:
        vals = []
        for c in _COLUMNS:
            v = getattr(t, c)
            if isinstance(v, float) and math.isnan(v):
                v = None
            vals.append(v)
        placeholders = ", ".join("?" for _ in _COLUMNS)
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT OR REPLACE INTO targets ({', '.join(_COLUMNS)}) "
                f"VALUES ({placeholders})", vals)
            self._revision += 1   # invalidates the dashboard cache

    def _load_targets(self) -> None:
        rows = self._conn.execute(
            "SELECT * FROM targets ORDER BY id").fetchall()
        self._targets = [self._row_to_target(r) for r in rows]
        self._next_id = (max((t.id for t in self._targets), default=0) + 1)

    # ---- auth ----
    def program_for(self, api_key: str) -> str:
        prog = self._programs.get(api_key)
        if not prog:
            raise AuthError("unknown API key")
        return prog

    # ---- helpers ----
    def active(self, instrument: Optional[str] = None) -> list[Target]:
        """Active (queued/scheduled) targets. If ``instrument`` is given,
        restrict to that instrument's universe — its own targets plus any
        flagged EITHER — since LLAMAS and LDSS3 schedule as parallel systems."""
        with self._lock:                       # snapshot: submit() appends here
            act = [t for t in self._targets if t.status in ("queued", "scheduled")]
        if instrument:
            inst = instrument.upper()
            act = [t for t in act if t.instrument in (inst, "EITHER")]
        return act

    def _find_same_object(self, program: str, ra: float, dec: float,
                          airmass_min: float = float("nan"),
                          airmass_max: float = float("nan")
                          ) -> Optional[Target]:
        """Coordinate-dedup within one program — but ONLY within the same
        airmass-range spec: a spectrophotometric standard deliberately
        enqueued once per airmass bin (stamped #5) is N distinct queue
        entries at identical coordinates, not one upserted target."""
        def _same_bound(a, b):
            fa, fb = math.isfinite(a), math.isfinite(b)
            return (fa == fb) and (not fa or abs(a - b) < 1e-9)
        for t in self.active():
            if t.program == program and math.isfinite(t.canonical_ra):
                if (_sep_arcsec(ra, dec, t.canonical_ra, t.canonical_dec) <= MATCH_ARCSEC
                        and _same_bound(t.airmass_min, airmass_min)
                        and _same_bound(t.airmass_max, airmass_max)):
                    return t
        return None

    def _shared_with(self, program: str, ra: float, dec: float) -> list[str]:
        others = set()
        for t in self.active():
            if t.program != program and math.isfinite(t.canonical_ra):
                if _sep_arcsec(ra, dec, t.canonical_ra, t.canonical_dec) <= MATCH_ARCSEC:
                    others.add(t.program)
        return sorted(others)

    # ---- operations ----
    def submit(self, api_key: str, items: list[dict]) -> list[dict]:
        """POST /v1/targets — upsert one or many. Returns a per-item result
        array so one bad target doesn't fail the batch."""
        program = self.program_for(api_key)
        results = []
        with self._lock:
            for raw in items:
                try:
                    results.append(self._submit_one(program, raw))
                except Exception as e:           # never let one item 500 the batch
                    results.append({"status": "error", "error": str(e),
                                    "submitted": raw})
        return results

    def revision(self) -> int:
        """Monotonic write counter — bumped on every submit/patch/withdraw. Keys
        the dashboard cache so it invalidates exactly when the queue changes."""
        return self._revision

    def has_targets(self) -> bool:
        """True if any targets are stored (used to gate demo seeding)."""
        return bool(self._targets)

    def _submit_one(self, program: str, raw: dict) -> dict:
        pri = str(raw.get("priority", "")).upper()
        if pri not in TIERS:
            return {"status": "error",
                    "error": f"priority must be one of {TIERS}"}
        inst = str(raw.get("instrument", "LLAMAS")).upper()
        if inst not in INSTRUMENTS:
            return {"status": "error",
                    "error": f"instrument must be one of {INSTRUMENTS}"}

        # Band and magnitude KIND. The collaboration sheet quotes magnitudes in
        # mixed bands and, for host/TDE-host targets, as surface brightnesses.
        # Both have to survive submission: the ETC curve is indexed by apparent
        # r for a POINT source, so flattening either one to a bare float
        # silently mis-sizes the exposure.
        band = str(raw.get("band") or "r").strip()
        if band not in BANDS:
            return {"status": "error",
                    "error": f"band must be one of {BANDS}"}
        mag_kind = str(raw.get("mag_kind") or "point").strip().lower()
        if mag_kind not in MAG_KINDS:
            return {"status": "error",
                    "error": f"mag_kind must be one of {MAG_KINDS}"}

        ra = raw.get("ra", float("nan"))
        dec = raw.get("dec", float("nan"))
        ra = float(ra) if ra is not None else float("nan")
        dec = float(dec) if dec is not None else float("nan")
        name = raw.get("name")
        mag = raw.get("mag", float("nan"))
        redshift = raw.get("redshift", float("nan"))
        resolved_from = "coords"

        # Resolve a name to coordinates when coords weren't given.
        if not (math.isfinite(ra) and math.isfinite(dec)):
            if name and self._resolver:
                hit = self._resolver(name)
                if not hit:
                    return {"status": "error", "name": name,
                            "error": "could not resolve identifier; send ra/dec"}
                ra, dec = float(hit["ra"]), float(hit["dec"])
                if mag in (None, "") or (isinstance(mag, float) and math.isnan(mag)):
                    mag = hit.get("mag", float("nan"))
                if redshift in (None, "") or (isinstance(redshift, float) and math.isnan(redshift)):
                    redshift = hit.get("redshift", float("nan"))
                resolved_from = f"name:{hit.get('scheme', 'unknown')}"
            else:
                return {"status": "error", "name": name,
                        "error": "no coordinates and no resolvable name"}

        mag = float(mag) if mag not in (None, "") else float("nan")
        redshift = float(redshift) if redshift not in (None, "") else float("nan")

        # A brand-new coords-only source we have no photometry for needs a mag
        # for exposure sizing.
        if resolved_from == "coords" and not math.isfinite(mag):
            return {"status": "error",
                    "error": "coords-only source needs an anticipated mag"}

        # Exposure. The submitter states it — either a total (exposure_minutes)
        # or a sub-exposure spec (n_exposures x exposure_seconds), which also
        # sets the total. We do NOT auto-size a submitted target: the Ia ETC is
        # for our own pipeline Ia candidates, not someone else's target.
        n_exp = raw.get("n_exposures")
        n_exp = int(n_exp) if n_exp not in (None, "") else None
        exp_sec = raw.get("exposure_seconds")
        exp_sec = float(exp_sec) if exp_sec not in (None, "") else float("nan")
        exp_min = raw.get("exposure_minutes")
        if exp_min not in (None, ""):
            exp_min = float(exp_min)
        elif n_exp and math.isfinite(exp_sec):
            exp_min = n_exp * exp_sec / 60.0
        else:
            exp_min = float("nan")
        if self._require_exposure and not math.isfinite(exp_min):
            return {"status": "error",
                    "error": "exposure required: give exposure_minutes, or "
                             "n_exposures + exposure_seconds"}

        # Optional airmass range (stamped #5): a HARD scheduling constraint.
        am_lo = raw.get("airmass_min")
        am_hi = raw.get("airmass_max")
        am_lo = float(am_lo) if am_lo not in (None, "") else float("nan")
        am_hi = float(am_hi) if am_hi not in (None, "") else float("nan")
        err = _validate_airmass_range(am_lo, am_hi)
        if err:
            return {"status": "error", "error": err}

        reserved = _as_bool(raw.get("reserved", False))

        existing = self._find_same_object(program, ra, dec, am_lo, am_hi)
        if existing:  # upsert
            existing.priority = pri
            if "reserved" in raw:
                existing.reserved = reserved
            existing.instrument = inst
            if math.isfinite(mag):
                existing.mag = mag
            if math.isfinite(redshift):
                existing.redshift = redshift
            if math.isfinite(exp_min):
                existing.exposure_minutes = exp_min
                existing.n_exposures = n_exp
                existing.exposure_seconds = exp_sec
            if math.isfinite(am_lo):
                existing.airmass_min = am_lo
            if math.isfinite(am_hi):
                existing.airmass_max = am_hi
            if name:
                existing.name = name
            if raw.get("valid_until"):
                existing.valid_until = raw["valid_until"]
            existing.band = band
            existing.mag_kind = mag_kind
            for fld in ("requested_by", "link", "notes"):
                if raw.get(fld):
                    setattr(existing, fld, str(raw[fld]))
            t = existing
            updated = True
        else:
            t = Target(
                priority=pri, reserved=reserved, instrument=inst, name=name, ra=ra, dec=dec, mag=mag,
                band=band, mag_kind=mag_kind, redshift=redshift,
                exposure_minutes=exp_min, n_exposures=n_exp,
                exposure_seconds=exp_sec,
                airmass_min=am_lo, airmass_max=am_hi,
                valid_until=raw.get("valid_until"),
                notes=str(raw.get("notes", "")),
                requested_by=str(raw.get("requested_by", "")),
                link=str(raw.get("link", "")),
                id=self._next_id, program=program, status="queued",
                canonical_ra=ra, canonical_dec=dec, resolved_from=resolved_from,
            )
            self._next_id += 1
            self._targets.append(t)
            updated = False

        self._persist(t)
        return {"status": "ok", "id": t.id, "updated": updated,
                "canonical_ra": round(ra, 5), "canonical_dec": round(dec, 5),
                "resolved_from": resolved_from,
                "shared_with": self._shared_with(program, ra, dec)}

    def list_targets(self, api_key: str) -> list[dict]:
        program = self.program_for(api_key)
        with self._lock:                       # snapshot: submit() appends here
            return [t.to_dict() for t in self._targets if t.program == program]

    def _owned(self, api_key: str, target_id: int) -> Target:
        program = self.program_for(api_key)
        for t in self._targets:
            if t.id == target_id and t.program == program:
                return t
        raise NotFound(f"target {target_id} not found for {program}")

    def patch(self, api_key: str, target_id: int, changes: dict) -> dict:
        t = self._owned(api_key, target_id)
        if "priority" in changes:
            pri = str(changes["priority"]).upper()
            if pri not in TIERS:
                raise ValueError(f"priority must be one of {TIERS}")
            t.priority = pri
        if "reserved" in changes:
            t.reserved = _as_bool(changes["reserved"])
        for k in ("mag", "redshift", "exposure_minutes",
                  "airmass_min", "airmass_max"):
            if k in changes and changes[k] is not None:
                setattr(t, k, float(changes[k]))
        if "airmass_min" in changes or "airmass_max" in changes:
            err = _validate_airmass_range(t.airmass_min, t.airmass_max)
            if err:
                raise ValueError(err)
        if "valid_until" in changes:
            t.valid_until = changes["valid_until"]
        self._persist(t)
        return t.to_dict()

    def withdraw(self, api_key: str, target_id: int) -> dict:
        t = self._owned(api_key, target_id)
        t.status = "withdrawn"
        self._persist(t)
        return {"status": "ok", "id": target_id, "new_status": "withdrawn"}

    def queue_summary(self, instrument: Optional[str] = None) -> dict:
        """GET /v1/queue — counts per tier per program + requested hours.

        ``instrument`` (LLAMAS / LDSS3) restricts to that instrument's universe,
        so the plan's per-program 'requested' reconciles with its per-instrument
        'scheduled'. Default None = all instruments (the shared-queue view)."""
        by_prog: dict = {}
        for t in self.active(instrument):
            p = by_prog.setdefault(
                t.program, {"counts": {tier: 0 for tier in TIERS},
                            "requested_hours": 0.0})
            p["counts"][t.priority] += 1
            exp = (t.exposure_minutes if math.isfinite(t.exposure_minutes)
                   else estimate_exposure_minutes(t.mag, t.redshift))
            p["requested_hours"] += exp / 60.0
        for p in by_prog.values():
            p["requested_hours"] = round(p["requested_hours"], 2)
        return by_prog

    def plan_preview(self, date: str, moon: Optional[str] = None,
                     instrument: str = "LLAMAS", from_ut: Optional[str] = None,
                     done: Optional[list] = None) -> dict:
        """GET /v1/plan/preview — live dry-run over the current queue for one
        instrument (LLAMAS or LDSS3): only that instrument's targets are
        scheduled, with that instrument's overhead."""
        from .scheduler_bridge import preview_plan
        return preview_plan(self, date, moon, instrument,
                            from_ut=from_ut, done=done)
