"""Cross-night target history: record what was observed, annotate candidates.

The persistent ledger (``config.default_target_ledger_path()``, by default
``nights/target_ledger.json``) holds OBSERVED integration only. Nightly plans
read it but charge their projected time to a per-run copy in the plan's
output dir, so re-planning a night never double-counts and a plan that was
never executed (weather) never counts.

A night gets into the history after it is observed:

    python -m orchestrator record-night --date 2026-12-15 \\
        --observations <FITS dir | site export .json | LLAMAS ObsLog .csv> \\
        --candidates nights/<run>/candidates.csv

The site export is the response of ``GET /v1/observations?night=YYYY-MM-DD``
saved to a file (the site holds the same records the FITS adapter POSTs).

The pipeline reads the history back through ``annotate_candidates`` (run_tonight
Step 6c): epochs, last observation and minutes per phase bucket per candidate,
plus the orchestrator's own satisfied-in-tonight's-bucket test.
"""

import importlib.util
import json
import logging
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LLAMAS_CONFIG
from .models import Target
from .normalize import estimate_llamas_exposure, parse_coordinates
from .target_ledger import TargetLedger, phase_bucket

logger = logging.getLogger(__name__)

PHASES = ('rising', 'peak', 'declining', 'all')

# Frames that are not science integration on a target, by OBJECT name.
_CALIB_RE = re.compile(
    r'\b(arcs?|flats?|domeflats?|skyflats?|twiflats?|twilight|bias(es)?|'
    r'zeros?|darks?|focus|test|calib\w*|lamps?|sky)\b', re.IGNORECASE)

# Same pointing as the site's association rule (api/observations.py).
POINTING_RADIUS_ARCSEC = 60.0

_ALIAS_COLS = ('tns_name', 'diaobjectid', 'ztf_oid')


def _id_str(v) -> str:
    """Identifier as a clean string: NaN/None -> '', 1.7e17 -> '170000...'."""
    if v is None:
        return ''
    if isinstance(v, float):
        if not math.isfinite(v):
            return ''
        if v.is_integer():
            return str(int(v))
    s = str(v).strip()
    return '' if s.lower() in ('nan', 'none') else s


def _name_key(v) -> str:
    """Case- and space-insensitive name for matching (SN 2026abc == SN2026ABC)."""
    return re.sub(r'\s+', '', _id_str(v)).lower()


def _num(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float('nan')
    return x if math.isfinite(x) else float('nan')


def _date_mjd(date: str) -> float:
    """Rough MJD of a night given its evening date: UT midnight after it
    (about 21h local at Las Campanas). Used only when a charge has no mjd."""
    from astropy.time import Time
    try:
        return float(Time(str(date)).mjd) + 1.0
    except Exception:
        return float('nan')


# ---------------------------------------------------------------------------
# Loading observation records
# ---------------------------------------------------------------------------

def _fits_adapter():
    path = Path(__file__).resolve().parent.parent / 'scripts' / 'ingest_fits_night.py'
    spec = importlib.util.spec_from_file_location('ingest_fits_night', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_observation_records(path: str) -> list:
    """Canonical observation records from a FITS directory, a site export
    (JSON ``{"observations": [...]}`` or a bare list) or a CSV log with the
    canonical columns (utc_start, mjd, ra, dec, object_name_raw, exptime_s,
    filename; optional program)."""
    p = Path(path)
    if p.is_dir():
        return _fits_adapter().load_night_dir(str(p))
    if p.suffix.lower() == '.json':
        with open(p) as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get('observations') or []
        return [dict(r) for r in data]
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    if {'Filename', 'Object', 'UTC'} <= set(df.columns):
        return llamas_obslog_records(df)
    return [{k: (None if (isinstance(v, float) and not math.isfinite(v)) else v)
             for k, v in r.items()} for r in df.to_dict('records')]


# The LLAMAS GUI's end-of-night ObsLog export ("Operating LLAMAS" v1.1.0,
# Generating, updating and commenting observing logs):
#   Filename,Object,Req.expo.time,UTC,Airmass,Readout,Comment (max. 45 chars)
#   /home/llamas-admin/images/20260224_25/LLAMAS_2026-02-24_02-51-19.7_SCI22_mef_white.fits,
#   sky,600.0,02:40:15,1.355,SLOW,sky background
_LLAMAS_FILE_RE = re.compile(
    r'LLAMAS_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})(?:\.\d+)?')
_LLAMAS_NIGHT_DIR_RE = re.compile(r'(\d{8})_\d{2}')
_LLAMAS_DERIVED_RE = re.compile(r'_(white|diff)(\.fits(?:\.gz)?)$', re.I)


def llamas_obslog_records(df: pd.DataFrame) -> list:
    """Canonical records from the LLAMAS ObsLog CSV export.

    The export has no coordinates, so association is by name: the catalogue
    names (TNS name without its space, Rubin diaObjectId, standard name)
    match candidates.csv. Exposure is the REQUESTED time; an exposure stopped
    early is overstated (the FITS headers' SEXPTIME are exact, so use the
    FITS directory when you have it). Quick-look copies (``*_white``) of one
    exposure collapse into it; difference images are dropped; FAST-readout
    frames are centering and quick looks (manual: SLOW for science), so they
    are marked acquisition and not charged. UTC is the start time; its date
    comes from the file name (write time, rolled back a day when the start
    was before UT midnight) or, failing that, the night directory
    (noon-to-noon local; at LCO local noon is 15-16 UT)."""
    from datetime import datetime, timedelta
    recs = []
    for r in df.to_dict('records'):
        fn = _id_str(r.get('Filename'))
        base = os.path.basename(fn)
        if re.search(r'_diff\.fits', base, re.I):
            continue
        utc = _id_str(r.get('UTC'))[:8]
        start = None
        m = _LLAMAS_FILE_RE.search(base)
        try:
            if m and utc:
                write = datetime.strptime(
                    f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}",
                    "%Y-%m-%d %H:%M:%S")
                st = datetime.strptime(f"{m.group(1)} {utc}", "%Y-%m-%d %H:%M:%S")
                if st > write + timedelta(minutes=5):
                    st -= timedelta(days=1)
                start = st.isoformat()
            elif utc:
                d = _LLAMAS_NIGHT_DIR_RE.search(fn)
                if d:
                    day = datetime.strptime(d.group(1), "%Y%m%d")
                    st = datetime.strptime(f"{day:%Y-%m-%d} {utc}", "%Y-%m-%d %H:%M:%S")
                    if st.hour < 15:
                        st += timedelta(days=1)
                    start = st.isoformat()
        except ValueError:
            start = None
        readout = _id_str(r.get('Readout')).upper()
        comment = next((_id_str(v) for k, v in r.items()
                        if str(k).startswith('Comment')), '')
        recs.append({
            'filename': _LLAMAS_DERIVED_RE.sub(r'\2', base),
            'object_name_raw': _id_str(r.get('Object')),
            'exptime_s': _num(r.get('Req.expo.time')),
            'utc_start': start,
            'airmass': _num(r.get('Airmass')),
            'readout': readout,
            'imagetyp': 'acquisition' if readout == 'FAST' else 'science',
            'comment': comment,
        })
    return recs


def _record_mjd(rec) -> float:
    mjd = _num(rec.get('mjd'))
    if math.isfinite(mjd):
        return mjd
    utc = rec.get('utc_start')
    if utc:
        from astropy.time import Time
        try:
            return float(Time(str(utc)).mjd)
        except Exception:
            pass
    return float('nan')


def science_records(records: list) -> tuple:
    """(science, dropped): drop calibration frames, zero exposures and the
    duplicate files of one exposure (same start, pointing and length)."""
    science, dropped, seen = [], [], set()
    for rec in records:
        name = _id_str(rec.get('object_name_raw') or rec.get('object'))
        imtype = _id_str(rec.get('imagetyp') or rec.get('obstype')).lower()
        exptime = _num(rec.get('exptime_s'))
        if not (exptime > 0):
            dropped.append((rec, 'no exposure time'))
            continue
        if imtype and imtype not in ('object', 'science'):
            dropped.append((rec, f'image type {imtype}'))
            continue
        if _CALIB_RE.search(name):
            dropped.append((rec, 'calibration frame'))
            continue
        ra, dec = _num(rec.get('ra')), _num(rec.get('dec'))
        key = (str(rec.get('utc_start') or ''), round(ra, 4) if ra == ra else None,
               round(dec, 4) if dec == dec else None, exptime)
        if rec.get('utc_start') and key in seen:
            dropped.append((rec, 'duplicate file of one exposure'))
            continue
        seen.add(key)
        science.append(rec)
    return science, dropped


# ---------------------------------------------------------------------------
# Candidate table and association
# ---------------------------------------------------------------------------

def load_candidate_table(paths) -> pd.DataFrame:
    """One table of the night's candidates (candidates.csv, manual lists).
    Lower-cased columns; ``_name`` from object_id/name; degree ``ra``/``dec``."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    frames = []
    for p in paths:
        # identifiers as text: an 18-digit Rubin diaObjectId parsed as a float
        # (the column has NaN on ZTF rows) loses its last digits, and the
        # ObsLog export can only be associated by name
        head = pd.read_csv(p, nrows=0).columns
        df = pd.read_csv(p, dtype={c: str for c in head
                                   if c.strip().lower() in
                                   ('object_id', 'name') + _ALIAS_COLS})
        df.columns = [c.strip().lower() for c in df.columns]
        if 'ra' not in df.columns or 'dec' not in df.columns:
            raise ValueError(f"{p}: candidate table needs ra and dec columns")
        name_col = next((c for c in ('object_id', 'name') if c in df.columns),
                        df.columns[0])
        df['_name'] = df[name_col].map(_id_str)
        ra_num = pd.to_numeric(df.get('ra'), errors='coerce')
        dec_num = pd.to_numeric(df.get('dec'), errors='coerce')
        if ra_num.isna().any() and 'ra' in df.columns:
            for i in df.index[ra_num.isna()]:
                try:
                    ra_num[i], dec_num[i] = parse_coordinates(df.at[i, 'ra'],
                                                              df.at[i, 'dec'])
                except Exception:
                    pass
        df['ra'], df['dec'] = ra_num, dec_num
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=['_name', 'ra', 'dec'])
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates('_name', keep='first').reset_index(drop=True)


def _sep_arcsec(ra0, dec0, ra, dec):
    r0, d0 = math.radians(ra0), math.radians(dec0)
    ra, dec = np.radians(ra), np.radians(dec)
    h = (np.sin((dec - d0) / 2) ** 2
         + np.cos(dec) * math.cos(d0) * np.sin((ra - r0) / 2) ** 2)
    sep = np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))) * 3600.0
    return np.where(np.isfinite(sep), sep, np.inf)


def associate(rec: dict, cands: pd.DataFrame,
              radius_arcsec: float = POINTING_RADIUS_ARCSEC) -> tuple:
    """(row index or None, method): nearest candidate within the pointing
    radius, else a name match on object_id / TNS name / diaObjectId /
    ztf_oid (the site's target_name too, for an exported row)."""
    ra, dec = _num(rec.get('ra')), _num(rec.get('dec'))
    if len(cands) and math.isfinite(ra) and math.isfinite(dec):
        sep = _sep_arcsec(ra, dec, cands['ra'].to_numpy(float),
                          cands['dec'].to_numpy(float))
        i = int(np.argmin(sep))
        if sep[i] <= radius_arcsec:
            return cands.index[i], 'pointing'
    names = {_name_key(rec.get(k)) for k in ('object_name_raw', 'target_name')}
    names.discard('')
    if names:
        for col in ('_name',) + _ALIAS_COLS:
            if col not in cands.columns:
                continue
            hit = cands[col].map(_name_key).isin(names)
            if hit.any():
                return cands.index[hit.to_numpy().argmax()], 'name'
    return None, 'unassociated'


def _row_target(row) -> Target:
    """The orchestrator's view of a candidates.csv row (as
    normalize.load_from_rubinalerts builds it)."""
    mag = _num(row.get('peak_mag'))
    if not math.isfinite(mag):
        mag = _num(row.get('mag'))
    return Target(name=_id_str(row.get('_name')),
                  ra_deg=_num(row.get('ra')), dec_deg=_num(row.get('dec')),
                  mag=mag, redshift=_num(row.get('redshift')),
                  delta_t=_num(row.get('delta_t')))


def _row_aliases(row) -> list:
    return [a for a in (_id_str(row.get(c)) for c in _ALIAS_COLS) if a]


def _row_redshift(row) -> float:
    z = _num(row.get('z_best'))
    return z if math.isfinite(z) else _num(row.get('redshift'))


# ---------------------------------------------------------------------------
# Recording a night
# ---------------------------------------------------------------------------

def record_night(date: str, records: list, candidates: pd.DataFrame,
                 ledger: TargetLedger, program: str = None,
                 radius_arcsec: float = POINTING_RADIUS_ARCSEC,
                 config=None, dry_run: bool = False) -> dict:
    """Associate a night's observation records to its candidates and write
    the observed time into ``ledger`` (replacing anything already recorded
    for ``date``, so recording a night twice is harmless).

    The phase bucket is judged at the time of observation (obs MJD minus the
    candidate's peak_mjd; the candidates.csv delta_t when there is no peak).
    Records that match no candidate (standards, manual targets not in the
    table) are returned, not charged.
    """
    config = config or LLAMAS_CONFIG
    window = config.phase_bucket_window_days
    science, dropped = science_records(records)
    groups, unassociated, matched = {}, [], []
    for rec in science:
        idx, method = associate(rec, candidates, radius_arcsec)
        if idx is None:
            unassociated.append(rec)
            continue
        row = candidates.loc[idx]
        obs_mjd = _record_mjd(rec)
        peak = _num(row.get('peak_mjd'))
        if math.isfinite(obs_mjd) and math.isfinite(peak):
            dt = obs_mjd - peak
        else:
            dt = _num(row.get('delta_t'))
        bucket = phase_bucket(dt, window)
        g = groups.setdefault((idx, bucket), {'seconds': 0.0, 'mjds': [],
                                               'program': None, 'files': []})
        g['seconds'] += _num(rec.get('exptime_s'))
        if math.isfinite(obs_mjd):
            g['mjds'].append(obs_mjd)
        g['program'] = g['program'] or _id_str(rec.get('program')) or program
        g['files'].append(_id_str(rec.get('filename')))
        matched.append({'filename': _id_str(rec.get('filename')),
                        'target': row['_name'], 'method': method,
                        'phase': bucket})

    observations = []
    for (idx, bucket), g in groups.items():
        row = candidates.loc[idx]
        observations.append({
            'target': _row_target(row),
            'aliases': _row_aliases(row),
            'seconds': g['seconds'],
            'phase': bucket,
            'program': g['program'] or None,
            'mag': _num(row.get('peak_mag')),
            'redshift': _row_redshift(row),
            'mjd': float(np.mean(g['mjds'])) if g['mjds'] else None,
        })
    if not dry_run:
        ledger.record_night(date, observations)
    return {
        'date': date,
        'n_records': len(records),
        'n_science': len(science),
        'dropped': [(_id_str(r.get('filename')) or _id_str(r.get('object_name_raw')),
                     why) for r, why in dropped],
        'associated': matched,
        'unassociated': [{'filename': _id_str(r.get('filename')),
                          'object': _id_str(r.get('object_name_raw')),
                          'ra': _num(r.get('ra')), 'dec': _num(r.get('dec'))}
                         for r in unassociated],
        'charges': [{'target': o['target'].name, 'phase': o['phase'],
                     'minutes': o['seconds'] / 60.0, 'program': o['program']}
                    for o in observations],
    }


# ---------------------------------------------------------------------------
# Reading the history back into the pipeline
# ---------------------------------------------------------------------------

def entry_history(ent) -> dict:
    """Epochs, last observation MJD and minutes per phase bucket."""
    by_date = {}
    for c in ent.charge_log:
        by_date.setdefault(c.get('date'), []).append(c)
    nights, last = 0, float('nan')
    for date, cs in by_date.items():
        if sum(_num(c.get('seconds')) for c in cs) <= 0:
            continue
        nights += 1
        mjds = [_num(c.get('mjd')) for c in cs]
        mjds = [m for m in mjds if math.isfinite(m)]
        m = max(mjds) if mjds else _date_mjd(date)
        if math.isfinite(m) and not (m <= last):
            last = m
    return {'n_epochs': nights, 'last_obs_mjd': last,
            'minutes': {ph: ent.cumulative_seconds_by_phase.get(ph, 0.0) / 60.0
                        for ph in PHASES}}


def annotate_candidates(df: pd.DataFrame, ledger: TargetLedger,
                        night_mjd: float, moon_phase: str = 'grey',
                        config=None) -> pd.DataFrame:
    """Add the observing history of each candidate from ``ledger``.

    Columns: ledger_n_epochs, ledger_last_obs_mjd, ledger_min_<bucket> for
    rising/peak/declining/all, ledger_phase (tonight's bucket),
    ledger_required_min, ledger_satisfied and observed_recently.

    ledger_satisfied is the orchestrator's own exclusion test (run_nightly):
    the LLAMAS ETC requirement at tonight's phase, judged against the time
    already in tonight's phase bucket. observed_recently = last observation
    within one phase-bucket half-width (config.phase_bucket_window_days) of
    tonight; it is informational, nothing ranks on it.
    """
    config = config or LLAMAS_CONFIG
    window = config.phase_bucket_window_days
    out = df.copy()
    n = len(out)
    cols = {'ledger_n_epochs': np.zeros(n, dtype=int),
            'ledger_last_obs_mjd': np.full(n, np.nan)}
    for ph in PHASES:
        cols[f'ledger_min_{ph}'] = np.zeros(n)
    cols['ledger_phase'] = np.array([''] * n, dtype=object)
    cols['ledger_required_min'] = np.full(n, np.nan)
    cols['ledger_satisfied'] = np.zeros(n, dtype=bool)

    lower = {c.lower(): c for c in out.columns}

    def get(row, key):
        c = lower.get(key)
        return row[c] if c is not None else None

    for i, (_, r) in enumerate(out.iterrows()):
        row = {'_name': get(r, 'object_id') if 'object_id' in lower else get(r, 'name'),
               'ra': get(r, 'ra'), 'dec': get(r, 'dec'),
               'peak_mag': get(r, 'peak_mag'), 'mag': get(r, 'mag'),
               'redshift': get(r, 'redshift'), 'delta_t': get(r, 'delta_t')}
        for c in _ALIAS_COLS:
            row[c] = get(r, c)
        t = _row_target(row)
        bucket = phase_bucket(t.delta_t, window)
        cols['ledger_phase'][i] = bucket
        ent = ledger.lookup(t, _row_aliases(row)) if ledger.entries else None
        if ent is None:
            continue
        h = entry_history(ent)
        cols['ledger_n_epochs'][i] = h['n_epochs']
        cols['ledger_last_obs_mjd'][i] = h['last_obs_mjd']
        for ph in PHASES:
            cols[f'ledger_min_{ph}'][i] = h['minutes'][ph]
        # Same requirement and test as run_nightly's exclusion loop.
        required, _ = estimate_llamas_exposure(t.redshift, t.mag, moon_phase,
                                               delta_t=t.delta_t)
        cols['ledger_required_min'][i] = required
        cols['ledger_satisfied'][i] = ledger.is_satisfied(t, required,
                                                          phase=bucket)
    for c, v in cols.items():
        out[c] = v
    last = out['ledger_last_obs_mjd']
    out['observed_recently'] = (last.notna()
                                & (last >= float(night_mjd) - window)).to_numpy()
    return out
