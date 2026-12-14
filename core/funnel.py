"""Per-run stage ledger: what goes into and comes out of each pipeline stage.

Every run of ``run_tonight.py`` records, for each selection stage, how many
objects went in, how many came out and why the rest were dropped, split by
survey:

    rubin   seen only by an LSST broker (Fink LSST, ALeRCE-LSST)
    ztf     seen only by a ZTF broker (Fink-ZTF, ALeRCE-ZTF)
    both    cross-matched across the two
    unknown no broker or id to go on

The ledger is written to ``funnel.json`` in the night directory and appended as
one line to a history file (``nights/funnel_history.jsonl`` by default), and
each run is compared with recent runs of the same sky mode so that a stage
whose pass rate suddenly changes (a broker goes stale, a cross-match column
starts arriving as the string 'nan', a cap starts truncating) is flagged in
the log instead of looking like an empty sky.

Stages are recorded through the module-level functions (``start``,
``record``, ``finish``) so that broker clients and the orchestrator can add
their own stages without the ledger being passed through every signature.
With no active ledger ``record`` does nothing, so library code and tests are
unaffected.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
from datetime import datetime, timezone
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SURVEYS = ('rubin', 'ztf', 'both', 'unknown')
LSST_BROKERS = ('Fink', 'ALeRCE-LSST')
ZTF_BROKERS = ('Fink-ZTF', 'ALeRCE-ZTF')
ID_COLUMNS = ('diaObjectId', 'object_id', 'unique_id', 'rubin_dia_object_id',
              'ztf_oid')

DEFAULT_HISTORY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'nights', 'funnel_history.jsonl')

# History comparison: flag a stage when its pass rate moves by more than this
# (absolute) from the median of recent runs, given at least MIN_IN objects in.
RATE_SHIFT_FLAG = 0.25
MIN_IN_FOR_RATE = 20
HISTORY_RUNS = 10


def _blank(s: pd.Series) -> pd.Series:
    s = s.fillna('').astype(str).str.strip()
    return s.where(~s.str.lower().isin(['nan', 'none', 'null']), '')


def surveys_of(df: pd.DataFrame) -> pd.Series:
    """Survey label ('rubin', 'ztf', 'both', 'unknown') for each row."""
    if df is None or len(df) == 0:
        return pd.Series([], dtype=object)
    idx = df.index

    def col(c):
        return _blank(df[c]) if c in df.columns else pd.Series('', index=idx)

    brokers = col('brokers_detected')
    brokers = brokers.where(brokers != '', col('broker'))
    # 'Fink' must not match 'Fink-ZTF'
    lsst_pat = r'(?:^|,)(?:' + '|'.join(LSST_BROKERS) + r')(?:,|$)'
    has_lsst = brokers.str.contains(lsst_pat, regex=True)
    has_ztf = brokers.str.contains('ZTF', regex=False)
    has_lsst |= col('rubin_dia_object_id') != ''
    has_ztf |= col('ztf_oid') != ''
    # Last resort, the id itself: Rubin diaObjectIds are integers, ZTF oids
    # start with 'ZTF'.
    none = ~has_lsst & ~has_ztf
    did = col('diaObjectId')
    has_lsst |= none & did.str.isdigit() & (did != '')
    has_ztf |= none & did.str.startswith('ZTF')
    out = np.select([has_lsst & has_ztf, has_lsst, has_ztf],
                    ['both', 'rubin', 'ztf'], 'unknown')
    return pd.Series(out, index=idx, dtype=object)


def _empty_counts() -> dict:
    return {s: 0 for s in SURVEYS} | {'total': 0}


class FunnelLedger:
    """Stage-by-stage in/out counts for one pipeline run."""

    def __init__(self, meta: Optional[dict] = None):
        self.meta = dict(meta or {})
        self.meta.setdefault('run_utc', datetime.now(timezone.utc)
                             .strftime('%Y-%m-%dT%H:%M:%SZ'))
        self.meta.setdefault('commit', _git_commit())
        self.stages: list[dict] = []
        self._id_survey: dict[str, str] = {}
        self._last_out: dict[str, dict] = {}

    # --- counting -------------------------------------------------------
    def register(self, df: pd.DataFrame) -> pd.Series:
        """Remember each row's survey under every id it carries."""
        labels = surveys_of(df)
        for c in ID_COLUMNS:
            if c not in df.columns:
                continue
            for key, lab in zip(_blank(df[c]), labels):
                if key and self._id_survey.get(key) in (None, 'unknown'):
                    self._id_survey[key] = lab
                elif key and self._id_survey[key] != lab and lab != 'unknown':
                    # rubin in one frame, ztf in another: cross-matched later
                    if {self._id_survey[key], lab} == {'rubin', 'ztf'}:
                        self._id_survey[key] = 'both'
        return labels

    def survey_of_id(self, key) -> str:
        return self._id_survey.get(str(key).strip(), 'unknown')

    def counts(self, x, survey: Optional[str] = None) -> dict:
        """Survey counts for a DataFrame, an iterable of ids, a ready-made
        {survey: n} mapping, or a bare number (attributed to ``survey``)."""
        c = _empty_counts()
        if x is None:
            return c
        if isinstance(x, pd.DataFrame):
            labels = self.register(x)
            for lab, n in labels.value_counts().items():
                c[lab] += int(n)
        elif isinstance(x, Mapping):
            for k, v in x.items():
                if k in c and k != 'total':
                    c[k] += int(v)
        elif isinstance(x, (int, np.integer)):
            c[survey or 'unknown'] += int(x)
        else:
            for key in x:
                c[self.survey_of_id(key)] += 1
        c['total'] = sum(c[s] for s in SURVEYS)
        return c

    # --- recording ------------------------------------------------------
    def record(self, stage: str, out, inp=None, drops=None, note: str = '',
               chain: str = 'main', survey: Optional[str] = None,
               unit: str = 'objects') -> dict:
        """Record one stage.

        ``inp`` defaults to the previous stage's output on the same ``chain``
        (chains are the parallel streams before the merge: 'rubin', 'ztf',
        ...). ``drops`` maps a reason to the objects dropped for it, in any
        form ``counts`` accepts. ``survey`` attributes bare numbers.
        """
        out_c = self.counts(out, survey)
        if inp is None:
            in_c = self._last_out.get(chain)
        else:
            in_c = self.counts(inp, survey)
        entry = {'stage': stage, 'chain': chain, 'unit': unit,
                 'in': in_c, 'out': out_c}
        if drops:
            entry['drops'] = {k: self.counts(v, survey)
                              for k, v in drops.items()}
        if note:
            entry['note'] = note
        self.stages.append(entry)
        self._last_out[chain] = out_c
        return entry

    # --- output -----------------------------------------------------------
    def to_dict(self) -> dict:
        return {'meta': self.meta, 'stages': self.stages}

    def format_table(self) -> list[str]:
        """Human-readable funnel: one line per stage, Rubin and ZTF split."""
        lines = [f"{'stage':40s} {'Rubin in>out':>15s} {'ZTF in>out':>13s} "
                 f"{'both':>9s} {'kept':>5s}  dropped (reason: Rubin/ZTF)"]
        for s in self.stages:
            i, o = s.get('in'), s['out']

            def io(k):
                if i is None:
                    return f"{o[k]:>d}"
                return f"{i[k]}>{o[k]}"
            kept = (f"{o['total'] / i['total']:5.0%}"
                    if i and i['total'] else '    -')
            drops = '; '.join(
                f"{r}: {d['rubin'] + d['both']}/{d['ztf']}"
                for r, d in (s.get('drops') or {}).items() if d['total'])
            name = s['stage'] if s['unit'] == 'objects' else \
                f"{s['stage']} [{s['unit']}]"
            lines.append(f"{name[:40]:40s} {io('rubin'):>15s} {io('ztf'):>13s} "
                         f"{io('both'):>9s} {kept}  {drops}")
            if s.get('note'):
                lines.append(f"{'':40s}   {s['note']}")
        return lines

    def write(self, night_dir: str) -> str:
        os.makedirs(night_dir, exist_ok=True)
        path = os.path.join(night_dir, 'funnel.json')
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=1, default=_json_default)
        return path

    def append_history(self, history_path: str = DEFAULT_HISTORY) -> str:
        d = os.path.dirname(history_path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(history_path, 'a') as f:
            f.write(json.dumps(self.to_dict(), default=_json_default) + '\n')
        return history_path

    def compare_to_history(self, history_path: str = DEFAULT_HISTORY,
                           n_runs: int = HISTORY_RUNS) -> list[str]:
        """Flags for stages whose pass rate departs from recent runs.

        Compares Rubin, ZTF and total pass rates (out/in) of each stage with
        the median over the last ``n_runs`` runs of the same sky mode, and
        flags any stage that let nothing through where it usually lets some.
        """
        past = load_history(history_path)
        mode = self.meta.get('sky_mode')
        past = [r for r in past if r.get('meta', {}).get('sky_mode') == mode
                and r.get('meta', {}).get('run_utc') != self.meta.get('run_utc')]
        past = past[-n_runs:]
        if not past:
            return []
        flags = []
        for s in self.stages:
            i, o = s.get('in'), s['out']
            prev = [st for r in past for st in r.get('stages', [])
                    if st.get('stage') == s['stage']]
            if not prev:
                continue
            for k in ('rubin', 'ztf', 'total'):
                outs = [p['out'][k] for p in prev]
                med_out = float(np.median(outs))
                if o[k] == 0 and med_out >= 5:
                    flags.append(f"{s['stage']}: 0 {k} out (median of last "
                                 f"{len(prev)} runs {med_out:.0f})")
                    continue
                if not i or i[k] < MIN_IN_FOR_RATE:
                    continue
                rates = [p['out'][k] / p['in'][k] for p in prev
                         if p.get('in') and p['in'][k] >= MIN_IN_FOR_RATE]
                if not rates:
                    continue
                med = float(np.median(rates))
                now = o[k] / i[k]
                if abs(now - med) > RATE_SHIFT_FLAG:
                    flags.append(f"{s['stage']}: kept {now:.0%} of {k} "
                                 f"(median of last {len(rates)} runs {med:.0%})")
        return flags


def load_history(history_path: str = DEFAULT_HISTORY) -> list[dict]:
    if not os.path.exists(history_path):
        return []
    runs = []
    with open(history_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    runs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return runs


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(o) else float(o)
    return str(o)


def _git_commit() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=here,
                             capture_output=True, text=True, timeout=5
                             ).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '-uno'],
                               cwd=here, capture_output=True, text=True,
                               timeout=5).stdout.strip()
        return (sha + ('-dirty' if dirty else '')) or 'unknown'
    except Exception:
        return 'unknown'


# --- module-level active ledger --------------------------------------------
_ACTIVE: Optional[FunnelLedger] = None


def start(meta: Optional[dict] = None) -> FunnelLedger:
    """Begin a run's ledger; later ``record`` calls go to it."""
    global _ACTIVE
    _ACTIVE = FunnelLedger(meta)
    return _ACTIVE


def active() -> Optional[FunnelLedger]:
    return _ACTIVE


def discard() -> None:
    global _ACTIVE
    _ACTIVE = None


def record(stage: str, out, **kw) -> Optional[dict]:
    """Record a stage on the active ledger; a no-op when none is active."""
    if _ACTIVE is None:
        return None
    try:
        return _ACTIVE.record(stage, out, **kw)
    except Exception as e:  # bookkeeping must never break a night
        logger.debug("funnel.record(%s) failed: %s", stage, e)
        return None


def register(df: pd.DataFrame) -> None:
    if _ACTIVE is not None and df is not None and len(df):
        try:
            _ACTIVE.register(df)
        except Exception as e:
            logger.debug("funnel.register failed: %s", e)


def finish(night_dir: str, history_path: str = DEFAULT_HISTORY,
           log: logging.Logger = logger) -> Optional[str]:
    """Log the table, compare with history, write funnel.json, append history."""
    global _ACTIVE
    led = _ACTIVE
    if led is None:
        return None
    try:
        log.info("Selection funnel (objects in > out per stage):")
        for line in led.format_table():
            log.info("  %s", line)
        flags = led.compare_to_history(history_path)
        for fl in flags:
            log.warning("FUNNEL SHIFT: %s", fl)
        led.meta['flags'] = flags
        path = led.write(night_dir)
        led.append_history(history_path)
        log.info("Funnel: %s (history %s)", path, history_path)
        return path
    except Exception as e:
        log.warning("Could not write the funnel ledger: %s", e)
        return None
    finally:
        _ACTIVE = None
