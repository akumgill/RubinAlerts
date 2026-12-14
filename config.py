"""Centralized configuration and constants for RubinAlerts pipeline.

This module consolidates magic numbers, thresholds, and configurable parameters
that were previously scattered throughout the codebase.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os


def default_target_ledger_path() -> str:
    """The persistent cross-night ledger of OBSERVED integration per target.

    One file for every night, written only from what was actually taken
    (``python -m orchestrator record-night``), read by every pipeline run and
    nightly plan. Lives under nights/ (gitignored, so per machine);
    RUBINALERTS_TARGET_LEDGER overrides it. The site's observations table
    (GET /v1/observations) holds the same records and can rebuild it.
    """
    env = os.environ.get('RUBINALERTS_TARGET_LEDGER', '').strip()
    if env:
        return env
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'nights', 'target_ledger.json')

# =============================================================================
# Photometry Constants
# =============================================================================

# AB magnitude zero point in nanojansky
# AB mag = -2.5 * log10(flux_nJy) + AB_ZP_NJY
AB_ZP_NJY = 31.4

# Band priority for peak fitting (prefer redder bands for SNe Ia)
BAND_PRIORITY = ['i', 'r', 'z', 'g', 'y', 'u']

# Band effective wavelengths (nm) for color calculations
BAND_WAVELENGTHS = {
    'u': 365, 'g': 480, 'r': 620, 'i': 760, 'z': 870, 'y': 1000,
    'zg': 480, 'zr': 640,  # ZTF bands
    'c': 530, 'o': 680,    # ATLAS bands
}


# =============================================================================
# Merit Function Parameters
# =============================================================================

@dataclass
class MeritConfig:
    """Configuration for the target merit/priority function."""

    # Time weight: Gaussian decay from peak
    tau_days: float = 10.0

    # Magnitude weight: optimal for Magellan spectroscopy
    mag_optimal: float = 20.5
    mag_sigma: float = 1.5
    mag_bright_limit: float = 18.0
    mag_faint_limit: float = 23.0

    # Host morphology weights
    host_weights: Dict[str, float] = field(default_factory=lambda: {
        'elliptical': 1.0,
        'spiral': 0.6,
        'irregular': 0.5,
        'uncertain': 0.7,
        'unknown': 0.7,
    })

    # Extinction penalty scale
    extinction_scale: float = 0.15  # exp(-E(B-V) / scale)

    # Multi-broker bonus
    broker_bonus_per_extra: float = 0.1  # 1.0 + 0.1 * (N - 1)


# =============================================================================
# Score Function Parameters (PI-approved ranking, 2026-08-18)
# =============================================================================

@dataclass
class ScoreConfig:
    """Configuration for the PI-approved selection score (2026-08-18).

    score = P x V(z) x G x U, computed ALONGSIDE the legacy merit (which stays
    in the outputs for continuity):

      P  — usable-cosmology-Ia probability: w_prob x w_iaspec x w_lcq x
           w_hostpos x w_cuts, where w_lcq is a light-curve-quality factor
           from the SALT2 color error, w_hostpos docks a nuclear or
           point-source host and w_cuts a SALT fit outside the cosmology
           cuts or on a fit bound (both 2026-12-14).
      V  — Hubble-diagram sample value: inverse density of the already-observed
           (+ community prior) sample in Delta-z bins.
      G  — information gain from a spectrum: near-zero when the object is
           already spec-typed AND has a spec-z, graded in between.
      U  — urgency: deadline-shaped in REST-FRAME days past peak (replaces the
           Gaussian w_time as the ranking's phase factor).

    EVERY DEFAULT BELOW IS PROVISIONAL pending PI (Chris) review — they encode
    the 2026-08-18 proposal, not a calibrated policy.
    """

    # --- P: light-curve-quality factor w_lcq from SALT2 color error ---
    # w_lcq = clip(1 / (1 + (salt_c_err / c_err_ref)^2), floor, 1.0);
    # missing/non-finite c_err -> neutral 1.0 (codebase convention).
    lcq_c_err_ref: float = 0.06     # provisional
    lcq_floor: float = 0.4          # provisional

    # --- V(z): Hubble-diagram sample-density value ---
    v_bin_width: float = 0.05       # Delta-z bin width over [0, v_z_max]
    v_z_max: float = 0.5
    # prior(bin) = v_prior_amp * exp(-z_mid / v_prior_scale): community low-z
    # saturation (nearby Hubble-diagram bins are already full). Provisional:
    # not fitted to any catalogue's counts. 30 (Aug 18) valued z 0.075 at
    # 1/12 of z 0.45; Akum lowered it to 5 on Dec 13 (z 0.075 -> 0.34,
    # z 0.175 -> 0.65 of the best bin). Calibrate against real per-bin counts
    # (Pantheon+, ZTF DR2) once the program's sample definition is settled.
    v_prior_amp: float = 5.0
    v_prior_scale: float = 0.08
    v_floor: float = 0.05           # after max-bin normalization to 1.0
    v_unknown_default: float = 0.5  # unknown z when NO night candidate has one
    # Ledger of past observations (orchestrator target ledger) counted into
    # n_eff per bin; missing/unreadable -> counts of 0 (prior only). Until
    # 2026-12-13 this was a relative 'target_ledger.json' nothing wrote, so
    # V(z) was always prior-only.
    ledger_path: str = field(default_factory=default_target_ledger_path)

    # --- G: information gain of taking a spectrum ---
    g_both: float = 0.05            # spec-typed AND spec-z: nearly nothing to gain
    # Chris decision 2026-08-18: an already-typed object without a spec-z is
    # worth LITTLE, not most-of-a-slot — host redshifts come later in batch
    # via MOS, so the missing z barely argues for a live spectrum now
    # (was 0.7 in the original proposal).
    g_type_only: float = 0.15
    g_z_only: float = 0.9           # spec-z but untyped: type is the gain
    g_neither: float = 1.0

    # --- E: east-rising observability-longevity factor (stamped #4) ---
    # A spectrum is only worth a slot if the POST-spectrum photometric light
    # curve stays gettable: an eastern (rising) target can be followed for
    # ~2 more months; a western (setting) one is about to be truncated by the
    # sun, wasting the slot. Weight from the hour angle at evening twilight:
    #   HA <= 0 (east of meridian, rising)          -> 1.0
    #   HA = 0 .. e_west_taper_hours (setting side) -> half-cosine taper
    #        e_meridian -> e_floor: E = floor + (mer - floor) * cos(pi/2 * HA/taper)
    #   HA >= e_west_taper_hours                    -> e_floor
    # Unknown coords / no twilight LST -> neutral 1.0. All provisional.
    e_meridian: float = 0.9         # weight when transiting at twilight
    e_floor: float = 0.3            # deep-west floor (never a hard veto)
    e_west_taper_hours: float = 6.0 # HA span of the meridian->floor taper

    # --- U: urgency, deadline-shaped in rest-frame days past peak ---
    # p = delta_t / (1 + z) (rest-frame; observer-frame when z unknown).
    # U = 1.0 for p <= u_flat_rest_days (including all pre-peak);
    # U = exp(-(p - flat) / u_tau_rest_days) beyond, floored at u_floor.
    u_flat_rest_days: float = 5.0   # provisional
    u_tau_rest_days: float = 12.0   # provisional
    u_floor: float = 0.05           # provisional

    # --- w_hostpos (part of P): where the transient sits on its host ---
    # Added 2026-12-14 (Akum: "if it's something we'd exclude by hand, it
    # belongs in the score"). The light-curve evidence in P cannot tell an
    # AGN flicker from a SN over a few nights; the host can. Each warning
    # multiplies P by its factor:
    #   nuclear: offset < host_nuclear_norm_offset of the host's light radius
    #            in that direction (host_norm_offset). The old 1" cut fired on
    #            47% of spectroscopic SNe Ia on Dec 15; this one on 1 of 43.
    #   point-source host: the Legacy Survey host is a PSF within
    #            host_psf_max_arcsec (a quasar, AGN or star).
    # A spectroscopically typed SN is exempt (the spectrum settles it);
    # missing host data -> neutral 1.0. The 0.5s are a guess, not fitted:
    # on Dec 15 they move AT 2026amdy from rank 4 to 35. Calibrate on
    # classified objects across nights.
    host_nuclear_norm_offset: float = 0.1
    host_psf_max_arcsec: float = 0.3
    host_nuclear_factor: float = 0.5    # provisional
    host_psf_factor: float = 0.5        # provisional

    # --- w_cuts (part of P): the SALT fit against the cosmology cuts ---
    # Added 2026-12-14. No broker gives a Rubin P(Ia) that separates Ia from
    # other SNe (Fink SN-vs-others AUC 0.46, ALeRCE Ia prob 0.49 on objects
    # TNS typed after their run); the SALT fit does. On 60 such objects (40 Ia,
    # 20 other SNe, 13 wide nights Jul-Dec): P(Ia) = 0.83 inside |x1| <= 3,
    # |c| <= 0.3; 0.67 outside them; 0.33 when the fit sits on a bound of
    # core.peak_fitting.fit_salt (x1 +-5, c +-0.5), which is the template
    # failing rather than thin data (median 16 points either way). Factors
    # are those purities relative to inside. Missing fit -> neutral 1.0.
    # Replace with a broker P(Ia) once one runs on Rubin alerts.
    cuts_x1_max: float = 3.0
    cuts_c_max: float = 0.3
    cuts_outside_factor: float = 0.8    # 0.67 / 0.83
    cuts_railed_factor: float = 0.4     # 0.33 / 0.83
    salt_x1_bound: float = 5.0          # fit_salt's bounds
    salt_c_bound: float = 0.5


# =============================================================================
# Observability Parameters
# =============================================================================

@dataclass
class ObservatoryConfig:
    """Las Campanas Observatory parameters."""

    name: str = "Las Campanas"
    latitude: float = -29.0146
    longitude: float = -70.6926
    elevation_m: float = 2380
    timezone: str = "America/Santiago"

    # Observability constraints
    max_airmass: float = 2.0
    min_altitude_deg: float = 30.0
    twilight_sun_altitude: float = -12.0  # nautical twilight

    # Typical night duration (hours)
    night_duration_hours: float = 10.0


# =============================================================================
# Broker Query Parameters
# =============================================================================

@dataclass
class BrokerConfig:
    """Configuration for broker queries."""

    # Default query parameters
    default_days_back: int = 30
    default_min_probability: float = 0.3
    default_max_candidates: int = 200

    # Cross-match tolerances (arcseconds)
    coord_match_tolerance: float = 2.0

    # Circuit breaker settings
    max_consecutive_failures: int = 3
    failure_reset_hours: int = 1

    # HTTP timeouts (seconds)
    http_timeout: int = 60
    http_timeout_short: int = 10


# =============================================================================
# Pipeline Thresholds
# =============================================================================

@dataclass
class PipelineConfig:
    """Pipeline processing thresholds."""

    # Minimum points for light curve fitting
    min_lc_points: int = 5
    min_snr_points: int = 5

    # Peak fitting constraints
    min_peak_snr: float = 3.0
    max_delta_t_days: float = 60.0

    # Quality cuts
    min_n_bands: int = 2
    max_fit_chi2: float = 10.0

    # Exposure time estimation (minutes)
    default_exposure_minutes: float = 30.0

    # Report generation
    max_light_curves_per_page: int = 4
    max_targets_in_sequence: int = 20


# =============================================================================
# File Paths
# =============================================================================

@dataclass
class PathConfig:
    """Default paths for data and outputs."""

    cache_dir: str = "./cache/data"
    output_base_dir: str = "./nights"
    log_dir: str = "./logs"

    # Style files
    mpl_style: str = "./utils/rubin.mplstyle"

    def ensure_dirs(self):
        """Create directories if they don't exist."""
        for path in [self.cache_dir, self.output_base_dir, self.log_dir]:
            os.makedirs(path, exist_ok=True)


# =============================================================================
# Default Instances
# =============================================================================

# Create default config instances for easy import
MERIT_CONFIG = MeritConfig()
SCORE_CONFIG = ScoreConfig()
OBSERVATORY_CONFIG = ObservatoryConfig()
BROKER_CONFIG = BrokerConfig()
PIPELINE_CONFIG = PipelineConfig()
PATH_CONFIG = PathConfig()


def get_config() -> Dict:
    """Return all configuration as a dictionary for logging/serialization."""
    return {
        'merit': MERIT_CONFIG.__dict__,
        'score': SCORE_CONFIG.__dict__,
        'observatory': OBSERVATORY_CONFIG.__dict__,
        'broker': BROKER_CONFIG.__dict__,
        'pipeline': PIPELINE_CONFIG.__dict__,
        'paths': PATH_CONFIG.__dict__,
    }
