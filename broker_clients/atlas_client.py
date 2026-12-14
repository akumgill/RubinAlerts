"""ATLAS forced photometry client.

Adapted from astrostubbs/ATLAS-snagger. Fetches forced photometry
from the ATLAS forced photometry server for transient candidates.

This is an enrichment source, not a primary search broker — ATLAS
doesn't classify objects, but provides independent light curves in
cyan (c) and orange (o) filters.

Requires ATLAS credentials: set ATLAS_USERNAME and ATLAS_PASSWORD
environment variables, or create ~/.atlas_credentials with:
    [atlas]
    username = your_username
    password = your_password

Register at: https://fallingstar-data.com/forcedphot/
"""

import io
import os
import re
import time
import logging
import configparser
from typing import Optional, Dict, Any, List, Tuple
import requests
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

ATLAS_BASE_URL = "https://fallingstar-data.com/forcedphot"
ATLAS_POLL_INTERVAL_SEC = 10
ATLAS_POLL_TIMEOUT_SEC = 300
ATLAS_BATCH_POLL_TIMEOUT_SEC = 1800  # 30 min for large batches
ATLAS_BATCH_SIZE = 100  # server limit per radeclist POST
ATLAS_MJD_MIN = 57000  # ~July 2015
# Batch results are kept on disk for a few hours so a rerun on the same day
# (the 09:30 daily run, then a manual regeneration) does not queue the same
# forced photometry again: ATLAS works through one user's tasks at ~15 s each.
ATLAS_CACHE_DIR = os.path.expanduser('~/.cache/RubinAlerts/atlas')
ATLAS_CACHE_HOURS = 12.0

ATLAS_NUMERIC_COLS = [
    'MJD', 'm', 'dm', 'uJy', 'duJy', 'RA', 'Dec', 'chi/N',
    'x', 'y', 'maj', 'min', 'phi', 'apfit', 'mag5sig', 'Sky',
]

CREDENTIALS_FILE = os.path.expanduser("~/.atlas_credentials")


def get_atlas_credentials():
    """Get ATLAS API credentials from environment or config file."""
    username = os.environ.get('ATLAS_USERNAME')
    password = os.environ.get('ATLAS_PASSWORD')

    if username and password:
        return username, password

    if os.path.exists(CREDENTIALS_FILE):
        config = configparser.ConfigParser()
        config.read(CREDENTIALS_FILE)
        if 'atlas' in config:
            username = config['atlas'].get('username')
            password = config['atlas'].get('password')
            if username and password:
                return username, password

    raise RuntimeError(
        "ATLAS credentials not found. Set ATLAS_USERNAME and ATLAS_PASSWORD "
        "environment variables, or create ~/.atlas_credentials with:\n"
        "  [atlas]\n  username = your_username\n  password = your_password\n"
        "Register at: https://fallingstar-data.com/forcedphot/"
    )


class AtlasClient:
    """ATLAS forced photometry client for enriching transient candidates."""

    def __init__(self):
        self.token = None
        self._available = None
        self._verified = None

    @property
    def available(self) -> bool:
        """Check if ATLAS credentials are configured."""
        if self._available is None:
            try:
                get_atlas_credentials()
                self._available = True
            except RuntimeError:
                self._available = False
        return self._available

    def verify_credentials(self) -> Tuple[bool, str]:
        """Test ATLAS credentials by attempting authentication.

        Returns (success, message) tuple.
        """
        if not self.available:
            return False, "Credentials not configured"
        try:
            username, password = get_atlas_credentials()
            resp = requests.post(
                f"{ATLAS_BASE_URL}/api-token-auth/",
                data={'username': username, 'password': password},
            )
            if resp.status_code == 200:
                token = resp.json().get('token')
                if token:
                    self._verified = True
                    return True, f"Authentication successful (user: {username})"
            # Parse error message
            try:
                err = resp.json()
                msg = err.get('non_field_errors', [err])[0] if isinstance(err, dict) else str(err)
            except Exception:
                msg = resp.text
            self._verified = False
            return False, f"Authentication failed (HTTP {resp.status_code}): {msg}"
        except Exception as e:
            self._verified = False
            return False, f"Connection error: {e}"

    def _ensure_token(self, force: bool = False):
        """Authenticate and cache the ATLAS API token with retry/backoff.

        Parameters
        ----------
        force : bool
            If True, re-authenticate even if a token is already cached
            (used when a request gets a 401/403 indicating token expiry).
        """
        if self.token is not None and not force:
            return
        username, password = get_atlas_credentials()
        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = requests.post(
                    f"{ATLAS_BASE_URL}/api-token-auth/",
                    data={'username': username, 'password': password},
                    timeout=30,
                )
                if resp.status_code == 200:
                    self.token = resp.json().get('token')
                    if not self.token:
                        raise RuntimeError("ATLAS auth response missing 'token'")
                    logger.info("ATLAS authenticated successfully")
                    return
                elif resp.status_code == 429:
                    detail = resp.json().get('detail', '')
                    wait = self._parse_throttle_wait(detail)
                    logger.info("ATLAS auth rate limited, waiting %ds (attempt %d/%d)",
                                wait, attempt + 1, max_retries)
                    time.sleep(wait)
                else:
                    logger.warning("ATLAS auth failed (HTTP %d, attempt %d/%d): %s",
                                   resp.status_code, attempt + 1, max_retries, resp.text)
                    if attempt < max_retries - 1:
                        backoff = 2 ** attempt * 5
                        logger.info("Retrying ATLAS auth in %ds", backoff)
                        time.sleep(backoff)
            except requests.RequestException as e:
                logger.warning("ATLAS auth connection error (attempt %d/%d): %s",
                               attempt + 1, max_retries, e)
                if attempt < max_retries - 1:
                    backoff = 2 ** attempt * 5
                    time.sleep(backoff)
        raise RuntimeError(f"ATLAS auth failed after {max_retries} attempts")

    def _headers(self):
        return {'Authorization': f'Token {self.token}', 'Accept': 'application/json'}

    # ------------------------------------------------------------------
    # Single-target methods (kept for get_light_curve and direct use)
    # ------------------------------------------------------------------

    def fetch_photometry(self, ra: float, dec: float,
                         mjd_min: Optional[float] = None) -> Dict[str, pd.DataFrame]:
        """Fetch ATLAS forced photometry for a single coordinate.

        Returns dict with keys 'c' (cyan) and/or 'o' (orange),
        each containing a DataFrame of photometry. Either key may
        be absent if no data exists for that filter.
        """
        self._ensure_token()

        data = {'ra': ra, 'dec': dec}
        if mjd_min is not None:
            data['mjd_min'] = mjd_min

        task_url = self._submit_job(data)
        result_url = self._poll_job(task_url)
        text_data = self._download_results(result_url)
        self._cleanup(task_url)

        df = self._parse_data(text_data)
        return self._split_by_filter(df)

    def _request_with_reauth(self, method: str, url: str, **kwargs) -> requests.Response:
        """Make an authenticated request, re-authing once on 401/403."""
        kwargs.setdefault('headers', self._headers())
        kwargs.setdefault('timeout', 60)
        resp = requests.request(method, url, **kwargs)
        if resp.status_code in (401, 403):
            logger.info("ATLAS token expired (HTTP %d), re-authenticating", resp.status_code)
            self._ensure_token(force=True)
            kwargs['headers'] = self._headers()
            resp = requests.request(method, url, **kwargs)
        return resp

    def _submit_job(self, data: Dict) -> str:
        """Submit a single forced photometry job, handling rate limiting."""
        while True:
            resp = self._request_with_reauth(
                'POST', f"{ATLAS_BASE_URL}/queue/", data=data,
            )
            if resp.status_code == 201:
                task_url = resp.json().get('url')
                if not task_url:
                    raise RuntimeError("ATLAS queue response missing 'url'")
                return task_url
            elif resp.status_code == 429:
                detail = resp.json().get('detail', '')
                wait = self._parse_throttle_wait(detail)
                logger.info("ATLAS rate limited, waiting %ds", wait)
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"ATLAS submit failed (HTTP {resp.status_code}): {resp.text}"
                )

    def _poll_job(self, task_url: str) -> str:
        """Poll until a single job completes. Returns result_url."""
        elapsed = 0
        while elapsed < ATLAS_POLL_TIMEOUT_SEC:
            resp = self._request_with_reauth('GET', task_url)
            resp.raise_for_status()
            data = resp.json()
            if data.get('finishtimestamp'):
                result_url = data.get('result_url')
                if not result_url:
                    raise RuntimeError("ATLAS task finished but no result_url")
                return result_url
            time.sleep(ATLAS_POLL_INTERVAL_SEC)
            elapsed += ATLAS_POLL_INTERVAL_SEC
        raise TimeoutError(f"ATLAS job timed out after {ATLAS_POLL_TIMEOUT_SEC}s")

    def _download_results(self, result_url: str) -> str:
        resp = self._request_with_reauth('GET', result_url)
        resp.raise_for_status()
        return resp.text

    def _cleanup(self, task_url: str):
        try:
            self._request_with_reauth('DELETE', task_url)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Batch submission methods
    # ------------------------------------------------------------------

    def _submit_batch(self, coords: List[Tuple[Any, float, float]],
                      mjd_min: Optional[float] = None) -> List[Tuple[Any, str]]:
        """Submit up to 100 coordinates in one POST via radeclist.

        Parameters
        ----------
        coords : list of (df_idx, ra, dec) tuples
        mjd_min : optional MJD lower bound (shared across all targets)

        Returns
        -------
        list of (df_idx, task_url) tuples
        """
        radeclist = "\n".join(f"{ra},{dec}" for _, ra, dec in coords)
        data = {'radeclist': radeclist}
        if mjd_min is not None:
            data['mjd_min'] = mjd_min

        while True:
            resp = self._request_with_reauth(
                'POST', f"{ATLAS_BASE_URL}/queue/", data=data,
            )
            if resp.status_code == 201:
                body = resp.json()
                tasks = body if isinstance(body, list) else [body]
                result = []
                for i, task in enumerate(tasks):
                    task_url = task.get('url')
                    if task_url and i < len(coords):
                        result.append((coords[i][0], task_url))
                return result
            elif resp.status_code == 429:
                detail = resp.json().get('detail', '')
                wait = self._parse_throttle_wait(detail)
                logger.info("ATLAS rate limited on batch submit, waiting %ds", wait)
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"ATLAS batch submit failed (HTTP {resp.status_code}): {resp.text}"
                )

    def _poll_all_tasks(self, task_map: Dict[Any, str],
                        timeout: int = ATLAS_BATCH_POLL_TIMEOUT_SEC
                        ) -> Dict[Any, str]:
        """Poll all tasks until complete or timeout.

        Parameters
        ----------
        task_map : dict of df_idx -> task_url
        timeout : max seconds to wait

        Returns
        -------
        dict of df_idx -> result_url (only for successfully completed tasks)
        """
        results = {}
        pending = dict(task_map)
        elapsed = 0
        total = len(pending)

        while pending and elapsed < timeout:
            newly_done = []
            for df_idx, task_url in pending.items():
                try:
                    resp = self._request_with_reauth('GET', task_url)
                    resp.raise_for_status()
                    data = resp.json()
                    if data.get('finishtimestamp'):
                        result_url = data.get('result_url')
                        if result_url:
                            results[df_idx] = result_url
                        else:
                            err = data.get('error_msg', 'no result_url')
                            logger.debug("ATLAS task finished without result: %s", err)
                        newly_done.append(df_idx)
                except Exception as e:
                    logger.debug("Error polling ATLAS task: %s", e)

            for key in newly_done:
                pending.pop(key)

            if pending:
                logger.info("ATLAS poll: %d/%d complete, %d pending (elapsed %ds)",
                            len(results), total, len(pending), elapsed)
                time.sleep(ATLAS_POLL_INTERVAL_SEC)
                elapsed += ATLAS_POLL_INTERVAL_SEC

        if pending:
            logger.warning("ATLAS: %d/%d tasks timed out after %ds",
                           len(pending), total, timeout)
        return results

    # ------------------------------------------------------------------
    # Enrichment (batch version)
    # ------------------------------------------------------------------

    def enrich_candidates(self, candidates_df: pd.DataFrame,
                          mjd_min: Optional[float] = None) -> pd.DataFrame:
        """Fetch ATLAS photometry for candidates using batch submission.

        Submits coordinates in batches of 100 via the radeclist API,
        polls all tasks in parallel, then downloads and summarizes results.

        Adds columns: atlas_n_cyan, atlas_n_orange, atlas_has_data.
        """
        df = candidates_df.copy()
        df['atlas_n_cyan'] = 0
        df['atlas_n_orange'] = 0
        df['atlas_has_data'] = False

        if not self.available:
            logger.warning("ATLAS credentials not configured; skipping enrichment")
            return df

        self._ensure_token()

        # Build coordinate list with DataFrame indices
        coords = []
        for idx, row in df.iterrows():
            ra, dec = row.get('ra'), row.get('dec')
            if pd.notna(ra) and pd.notna(dec):
                coords.append((idx, float(ra), float(dec)))

        total = len(coords)
        if total == 0:
            logger.info("ATLAS: no valid coordinates to enrich")
            return df

        n_batches = (total + ATLAS_BATCH_SIZE - 1) // ATLAS_BATCH_SIZE
        logger.info("ATLAS batch enrichment: %d targets in %d batches of <=%d",
                     total, n_batches, ATLAS_BATCH_SIZE)

        # Phase 1: Submit all batches
        all_tasks = {}  # df_idx -> task_url
        for batch_num, batch_start in enumerate(
                range(0, total, ATLAS_BATCH_SIZE), start=1):
            batch = coords[batch_start:batch_start + ATLAS_BATCH_SIZE]
            logger.info("ATLAS: submitting batch %d/%d (%d targets)",
                        batch_num, n_batches, len(batch))
            try:
                task_pairs = self._submit_batch(batch, mjd_min=mjd_min)
                for df_idx, task_url in task_pairs:
                    all_tasks[df_idx] = task_url
                logger.info("ATLAS: batch %d submitted (%d tasks queued so far)",
                            batch_num, len(all_tasks))
            except Exception as e:
                logger.warning("ATLAS batch %d/%d submit failed: %s",
                               batch_num, n_batches, e)

        if not all_tasks:
            logger.warning("ATLAS: no tasks were submitted successfully")
            return df

        # Phase 2: Poll all tasks
        logger.info("ATLAS: %d tasks queued, polling for results...", len(all_tasks))
        result_urls = self._poll_all_tasks(all_tasks)
        logger.info("ATLAS: %d/%d tasks returned results",
                     len(result_urls), len(all_tasks))

        # Phase 3: Download and parse results
        n_downloaded = 0
        for df_idx, result_url in result_urls.items():
            try:
                text_data = self._download_results(result_url)
                phot_df = self._parse_data(text_data)
                by_filter = self._split_by_filter(phot_df)
                n_c = len(by_filter.get('c', []))
                n_o = len(by_filter.get('o', []))
                df.at[df_idx, 'atlas_n_cyan'] = n_c
                df.at[df_idx, 'atlas_n_orange'] = n_o
                df.at[df_idx, 'atlas_has_data'] = (n_c + n_o) > 0
                n_downloaded += 1
            except Exception as e:
                logger.debug("ATLAS result download failed for idx %s: %s",
                             df_idx, e)

        # Phase 4: Cleanup all tasks from server queue
        logger.info("ATLAS: cleaning up %d tasks from server queue", len(all_tasks))
        for task_url in all_tasks.values():
            self._cleanup(task_url)

        n_with = int(df['atlas_has_data'].sum())
        logger.info("ATLAS batch enrichment complete: %d/%d candidates have data "
                     "(%d results downloaded)", n_with, total, n_downloaded)
        return df

    # ------------------------------------------------------------------
    # Batch photometry retrieval (returns actual data per target)
    # ------------------------------------------------------------------

    def fetch_batch_photometry(self, targets: List[Tuple[str, float, float]],
                               mjd_min: Optional[float] = None,
                               cache_dir: Optional[str] = ATLAS_CACHE_DIR,
                               max_age_hours: float = ATLAS_CACHE_HOURS
                               ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Batch forced photometry, reusing results under ``max_age_hours``
        old from ``cache_dir`` (None turns the cache off). See
        :meth:`_fetch_batch_uncached` for the server side."""
        cached, todo = {}, []
        for oid, ra, dec in targets:
            hit = (_atlas_cache_get(cache_dir, ra, dec, mjd_min, max_age_hours)
                   if cache_dir else None)
            if hit is not None:
                cached[oid] = hit
            else:
                todo.append((oid, ra, dec))
        if cached:
            logger.info("ATLAS: %d of %d targets from the cache (< %.0f h old)",
                        len(cached), len(targets), max_age_hours)
        fresh = self._fetch_batch_uncached(todo, mjd_min=mjd_min) if todo else {}
        if cache_dir:
            for oid, ra, dec in todo:
                if oid in fresh:
                    _atlas_cache_put(cache_dir, ra, dec, mjd_min, fresh[oid])
        return {**cached, **fresh}

    def _fetch_batch_uncached(self, targets: List[Tuple[str, float, float]],
                              mjd_min: Optional[float] = None
                              ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Batch fetch ATLAS photometry for multiple targets.

        Submits coordinates in batches of 100 via the radeclist API,
        polls all tasks in parallel, then downloads and returns the
        actual per-filter photometry DataFrames for each target.

        Parameters
        ----------
        targets : list of (object_id, ra, dec) tuples
        mjd_min : optional MJD lower bound

        Returns
        -------
        dict of object_id -> {'c': DataFrame, 'o': DataFrame}
        """
        if not self.available:
            logger.warning("ATLAS credentials not configured; skipping batch fetch")
            return {}

        self._ensure_token()

        # Map object_id -> (index, ra, dec) for batch submission
        id_to_idx = {}
        coords = []
        for i, (oid, ra, dec) in enumerate(targets):
            coords.append((i, float(ra), float(dec)))
            id_to_idx[i] = oid

        total = len(coords)
        if total == 0:
            return {}

        n_batches = (total + ATLAS_BATCH_SIZE - 1) // ATLAS_BATCH_SIZE
        logger.info("ATLAS batch photometry: %d targets in %d batch(es)",
                     total, n_batches)

        # Phase 1: Submit all batches
        all_tasks = {}  # idx -> task_url
        for batch_start in range(0, total, ATLAS_BATCH_SIZE):
            batch = coords[batch_start:batch_start + ATLAS_BATCH_SIZE]
            batch_num = batch_start // ATLAS_BATCH_SIZE + 1
            logger.info("ATLAS: submitting batch %d/%d (%d targets)",
                        batch_num, n_batches, len(batch))
            try:
                task_pairs = self._submit_batch(batch, mjd_min=mjd_min)
                for idx, task_url in task_pairs:
                    all_tasks[idx] = task_url
            except Exception as e:
                logger.warning("ATLAS batch %d submit failed: %s", batch_num, e)

        if not all_tasks:
            logger.warning("ATLAS: no tasks submitted successfully")
            return {}

        # Phase 2: Poll all tasks
        logger.info("ATLAS: %d tasks queued, polling for results...", len(all_tasks))
        result_urls = self._poll_all_tasks(all_tasks)
        logger.info("ATLAS: %d/%d tasks returned results",
                     len(result_urls), len(all_tasks))

        # Phase 3: Download and parse results
        photometry = {}  # object_id -> {filter: DataFrame}
        for idx, result_url in result_urls.items():
            oid = id_to_idx.get(idx)
            if oid is None:
                continue
            try:
                text_data = self._download_results(result_url)
                phot_df = self._parse_data(text_data)
                by_filter = self._split_by_filter(phot_df)
                if by_filter:
                    photometry[oid] = by_filter
            except Exception as e:
                logger.debug("ATLAS result download failed for %s: %s", oid, e)

        # Phase 4: Cleanup
        for task_url in all_tasks.values():
            self._cleanup(task_url)

        n_with = len(photometry)
        logger.info("ATLAS batch complete: %d/%d targets have photometry", n_with, total)
        return photometry

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_throttle_wait(detail: str) -> int:
        m = re.search(r'available in (\d+) second', detail)
        if m:
            return int(m.group(1)) + 1
        m = re.search(r'available in (\d+) minute', detail)
        if m:
            return int(m.group(1)) * 60 + 1
        return 10

    @staticmethod
    def _parse_data(text_data: str) -> pd.DataFrame:
        # Extract column names from the ###-prefixed header line
        colnames = None
        for line in text_data.split('\n'):
            if line.startswith('###'):
                colnames = line.lstrip('#').split()
                break

        if colnames is None:
            logger.warning("ATLAS data has no header line; returning empty")
            return pd.DataFrame()

        df = pd.read_csv(
            io.StringIO(text_data),
            sep=r'\s+',
            header=None,
            names=colnames,
            comment='#',
            dtype=str,
            engine='python',
        )
        for c in ATLAS_NUMERIC_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.dropna(subset=['MJD']).copy()
        return df

    @staticmethod
    def _split_by_filter(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        result = {}
        for filt in ['c', 'o']:
            mask = df['F'] == filt
            if mask.any():
                result[filt] = df[mask].sort_values('MJD').reset_index(drop=True)
        return result

    # ------------------------------------------------------------------
    # Single-target light curve (uses single-target fetch_photometry)
    # ------------------------------------------------------------------

    def get_light_curve(self, ra: float, dec: float,
                        mjd_min: Optional[float] = None) -> Optional[pd.DataFrame]:
        """Get ATLAS light curve in standardized format for plotting.

        Returns DataFrame with columns: mjd, magnitude, mag_err, band, survey
        """
        try:
            phot = self.fetch_photometry(ra, dec, mjd_min=mjd_min)
        except Exception as e:
            logger.warning(f"ATLAS light curve fetch failed: {e}")
            return None

        frames = []
        filter_names = {'c': 'ATLAS-cyan', 'o': 'ATLAS-orange'}
        for filt, fdf in phot.items():
            if fdf is None or len(fdf) == 0:
                continue
            # Convert microJy flux to magnitude where flux > 0
            valid = fdf['uJy'] > 0
            if not valid.any():
                continue
            sub = fdf[valid].copy()
            sub['magnitude'] = -2.5 * np.log10(sub['uJy']) + 23.9  # AB mag
            sub['mag_err'] = 1.0857 * sub['duJy'] / sub['uJy']  # error propagation
            frames.append(pd.DataFrame({
                'mjd': sub['MJD'].values,
                'magnitude': sub['magnitude'].values,
                'mag_err': sub['mag_err'].values,
                'band': filter_names.get(filt, filt),
                'survey': 'ATLAS',
            }))

        if frames:
            df = pd.concat(frames, ignore_index=True).sort_values('mjd').reset_index(drop=True)
            logger.info(f"ATLAS light curve: {len(df)} points")
            return df
        return None


# ----------------------------------------------------------------------
# On-disk cache of batch results
# ----------------------------------------------------------------------

def _atlas_cache_path(cache_dir, ra, dec, mjd_min):
    return os.path.join(cache_dir, f"{float(ra):.5f}_{float(dec):+.5f}_"
                                   f"{int(mjd_min or 0)}.pkl")


def _atlas_cache_get(cache_dir, ra, dec, mjd_min, max_age_hours):
    path = _atlas_cache_path(cache_dir, ra, dec, mjd_min)
    try:
        if time.time() - os.path.getmtime(path) > max_age_hours * 3600:
            return None
        return pd.read_pickle(path)
    except Exception:
        return None


def _atlas_cache_put(cache_dir, ra, dec, mjd_min, by_filter):
    try:
        os.makedirs(cache_dir, exist_ok=True)
        pd.to_pickle(by_filter, _atlas_cache_path(cache_dir, ra, dec, mjd_min))
        # entries older than three days are never read again
        cutoff = time.time() - 3 * 86400
        for name in os.listdir(cache_dir):
            f = os.path.join(cache_dir, name)
            if name.endswith('.pkl') and os.path.getmtime(f) < cutoff:
                os.remove(f)
    except Exception as e:
        logger.debug("ATLAS cache write failed: %s", e)
