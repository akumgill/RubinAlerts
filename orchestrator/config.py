"""LLAMAS-specific configuration for the MAGNETS observing plan generator."""

import logging
from dataclasses import dataclass, field

from astropy.coordinates import EarthLocation
import astropy.units as u

from core.snr_etc import SLOW_READOUT_SEC

logger = logging.getLogger(__name__)


@dataclass
class LLAMASConfig:
    """Configuration for the LLAMAS IFU spectrograph at Magellan/Baade."""

    # LCO site
    latitude: float = -29.0146
    longitude: float = -70.6926
    elevation_m: float = 2380

    # LLAMAS instrument. Per-target overhead is FLAT — calibrated 2026-09-08
    # against Yize Dong's real Sep 6/7 plans (n=11 consecutive slots): the gaps
    # between one exposure ending and the next starting were 5-9 min, mean 6.7,
    # with NO dependence on slew distance:
    #     gap = 7.49 min - 0.023 min/deg   (Pearson r = -0.50)
    # A 96-deg slew cost 6 min; a 7-deg slew cost 7. The telescope absorbs the
    # slew, so what dominates is fixed per-target cost (acquisition, guiding,
    # instrument config, readout). The old model (1 IFU + 2 acquisition + a
    # slew term) was both too small AND the wrong shape.
    # CAVEAT: those are PLANNED start times, so this may be the allowance a
    # working observer budgets rather than a measured cost. Re-derive from real
    # FITS DATE-OBS deltas once a night's headers land (scripts/ingest_fits_night).
    overhead_minutes: float = 7.0
    # Folded into overhead_minutes above; kept at zero so the slew/acquisition
    # code paths stay live for an instrument that does need them (LDSS3 slit
    # alignment) without silently double-charging LLAMAS.
    acquisition_buffer_minutes: float = 0.0
    slew_rate_deg_per_min: float = 0.0   # 0 disables the slew term (see above)
    # A target with less than this much slack left in its observing window is
    # treated as AT RISK: scheduling anything else first would lose it. Set to
    # roughly one short exposure block, which is what the next pick costs.
    # 30 min cleanly separates the real case it was built for (2026ejy, 19 min
    # of slack) from the comfortable field (224 min) — see planner.py.
    urgency_horizon_minutes: float = 30.0
    # Wall-clock block reserved for each MID-NIGHT standard: 1x60s (the
    # collaboration's own timelines) + 162 s GUI setup + 67 s read = 4.8 min.
    # Start/end standards live in twilight and consume no dark time.
    std_block_minutes: float = 6.0
    # Multi-program fairness tolerance: a program may not exceed its share of
    # tonight's allocations by more than this fraction WHILE an under-served
    # program still has a feasible in-window candidate (feasibility-
    # conditioned, so it never wastes sky). 0 disables the band; the
    # prospective nudge still applies. Within the band, merit rules.
    fairness_tolerance: float = 0.15
    # Budget is a single total pool per program (per instrument), NOT split by
    # moon phase — the collaboration allocates nights, not per-phase quotas. Moon
    # phase still drives feasibility and w_moon; it just isn't a budget dimension.
    # Set True to restore the phase-bucketed budget factor.
    budget_phase_aware: bool = False
    max_airmass: float = 1.6
    gap_fill_max_minutes: float = 5.0

    # Airmass reorder, after the greedy fill (planner.reorder_for_airmass).
    # The greedy step takes the lowest airmass NOW and never asks who gets
    # worse by waiting: on Dec 15 it took three setting targets at airmass
    # 1.41-1.52 that were at 1.1 at twilight, behind four that transit at
    # 03:15 and lose nothing by waiting. The reorder keeps the same visits
    # and every reserved block where it is, and reorders the rest between
    # them to lose the least effective exposure to airmass. The cost counts
    # time at fixed S/N as X**airmass_time_exponent: background-limited, the
    # time goes as seeing squared, and seeing as X**0.6 (extinction, ~0.1
    # mag per airmass in r, adds little). Off: reorder_for_airmass = False.
    reorder_for_airmass: bool = True
    airmass_time_exponent: float = 1.2
    reorder_min_gain_minutes: float = 1.0   # below this, keep the greedy order
    # A visit never ends up behind a lower-priority visit it was ahead of, so
    # a night cut short still has the important targets done. False lets the
    # reorder move a P1 later for airmass (Dec 15 with 2025amlc: 31.1 min
    # lost to airmass with the rule, 28.3 without, AT2026akwc 01:52 -> 05:51).
    reorder_keeps_priority: bool = True
    # Exposure time through the night (orchestrator/sky.py). A visit's time
    # to its S/N changes with airmass and with the moon: a faint target is
    # sky-limited and needs ~1.8x its dark time at 40% moon, a bright one
    # barely notices. On, the reorder's cost and a reserved visit's slot use
    # that model (source extinction, dark sky, Krisciunas & Schaefer
    # moonlight, seeing) in place of X**airmass_time_exponent, so faint
    # targets wait for moonset and bright ones take the moon (Chris Stubbs,
    # 2026-12-15). Visit LENGTHS stay as sized; only where they go changes.
    exposure_sky_model: bool = True
    # ...and the moon lengthens a greedy-fill visit's exposure: the S/N
    # calculator sizes for dark sky, so a visit under the moon is scaled by
    # how much longer it needs there (sky.moon_ratio_grid), capped. Dec 15,
    # 38% moon: x1.35-1.72 for r ~ 22 targets before moonset, x1.0 after.
    # Reserved visits (requests, standards) keep the exposure asked for.
    moon_scaled_exposures: bool = True
    moon_exposure_max_factor: float = 2.0

    # Zenith cone of avoidance: Baade's alt-az mount cannot track through
    # the zenith, so no visit may pass within this many degrees of it (Chris
    # Stubbs, 2026-12-15: 10 deg, airmass 1.0154). 0 disables.
    zenith_avoid_deg: float = 10.0

    # LCO's bright facility standards (CD-34d241, LTT1020, HILT600...) at
    # the start, middle and end of the night. Off since 2026-12-15: MAGNETS
    # calibrates on its own Boyd et al. white dwarfs and an extinction star,
    # queued as reserved targets ("We will definitely use our standards, the
    # Boyd et al. standards", Chris Stubbs).
    facility_standards: bool = False

    # Moon avoidance. A slot is refused while the moon is above the horizon,
    # at least moon_avoid_min_illum lit, and within moon_min_sep_deg of the
    # target (topocentric). Added 2026-12-13: the Dec 15 dry run through the
    # queue scheduled AT 2026akli first, 11 deg from a 39% moon — the selection
    # pipeline penalises moon proximity, but nothing reaching the queue carried
    # it and the scheduler never checked. 30 deg is the usual grey-time rule
    # of thumb; set moon_min_sep_deg = 0 to disable.
    moon_min_sep_deg: float = 30.0
    moon_avoid_min_illum: float = 0.10

    # Standard star criteria
    std_min_vmag: float = 9.0
    std_max_vmag: float = 12.0
    std_ideal_vmag: float = 10.5
    std_max_airmass: float = 1.5
    # Spectrophotometric standards are observed to measure the ATMOSPHERE, and
    # an extinction fit needs a lever arm in airmass. Minimising airmass at
    # every anchor — the old behaviour — produced 1.04/1.04/1.18 on a real
    # night: a span of 0.14, useless for a fit. With spread on, the end-of-night
    # anchor deliberately targets HIGH airmass and prefers re-observing the SAME
    # star seen at low airmass, since the star-times-telescope product is
    # invariant and only the atmosphere differs between the two
    # (Chris Stubbs, 2026-08-18 and 2026-11-11).
    std_airmass_spread: bool = True
    # LLAMAS ceiling: operations stop at airmass 2.0 (+30 deg elevation), but
    # the ADC compensates dispersion only down to 35 deg elevation, airmass
    # 1.74 ("Operating LLAMAS" v1.1.0, Instrument configuration; read
    # 2026-12-13). A standard is a flux measurement, so its legs stay where
    # the ADC still works. (The cookbook's "ADC limit 2.0" was the operating
    # limit; the old 2.6 ceiling planned legs the telescope cannot take.)
    std_high_airmass: float = 1.7         # airmass the high anchor aims for
    std_spread_max_airmass: float = 1.74  # ceiling when chasing the high anchor
    std_same_star_bonus: float = 12.0    # favours continuity for the fit
    # Cadence for mid-night standard insertion. In addition to the start/end
    # standards, insert one standard roughly every this many hours of night
    # so a long (6+ hr) night carries 2-3 standards for spectrophotometric
    # calibration (design spec: interleave=true, observe_per_night=2-3).
    # Nights shorter than this cadence get only the start/end pair.
    standard_interleave_hours: float = 3.5

    # Twilight
    twilight_sun_alt: float = -18.0      # astronomical twilight

    # Exposure table: (max_z, exposure_minutes, moon_constraint)
    # From Stubbs 2026B proposal Table 1
    exposure_table: list = field(default_factory=lambda: [
        (0.20, 35, 'bright'),
        (0.30, 95, 'grey'),
        (0.35, 100, 'grey'),    # midpoint of 45-160
        (0.40, 180, 'dark'),
    ])

    fallback_exposure_minutes: float = 45.0

    # ------------------------------------------------------------------
    # S/N-based exposure (Chris's LLAMAS SN Ia curve, core.snr_etc). When on,
    # this is the PRIMARY exposure tier (magnitude-driven), ahead of the
    # proposal-table/mag-scaling cascade. LLAMAS-only (the curve is
    # LLAMAS-calibrated; LDSS3 keeps the cascade). snr_target is the BINNED S/N
    # target — OPEN QUESTION for Chris (10 = comfortable typing default).
    # ------------------------------------------------------------------
    use_snr_etc: bool = True
    snr_target_binned: float = 10.0
    snr_binning: int = 10                # broad-feature binning; Ia-only (NOT
                                         # narrow-lined II/IIn — can't bin those)
    snr_min_minutes: float = 10.0        # operational floor (~2x the ~5-min
                                         # target-switch overhead; below this a
                                         # visit is overhead-dominated)
    # Moon multiplier on the ETC (the curve is dark-time; longer under moon).
    snr_moon_factor: dict = field(default_factory=lambda: {
        'dark': 1.0, 'grey': 1.4, 'bright': 2.0})

    # Size exposures at the mag AT OBSERVATION, not at the light-curve peak. A SN
    # observed off peak is fainter than peak_mag (both rising and declining), so
    # sizing at peak under-exposes it — and the pipeline schedules out to ~+/-25 d.
    # From the phase delta_t (signed days from peak, at the observation night) we
    # add an approximate optical fade. These are coarse rates (NOT a template) —
    # exposure sizing only needs ~few-tenths-mag accuracy. Set both rates to 0 to
    # size at peak_mag (the old behavior).
    mag_rise_per_day: float = 0.10       # pre-peak (delta_t < 0), r/g optical
    mag_decline_per_day: float = 0.05    # post-peak (delta_t > 0)
    mag_fade_cap: float = 3.0            # cap on magnitudes of fade applied

    # ------------------------------------------------------------------
    # Redshift preference w_z (composite-score source differentiator). Peaks
    # (=1.0) inside z_preference_range, Gaussian taper (z_preference_sigma)
    # outside, floored at z_preference_floor so nearby SNe are down-weighted but
    # NOT eliminated. Rationale: LLAMAS's niche is efficient FAINT high-z Ia
    # typing (z~0.6-0.8, Rubin-era) where few instruments compete; nearby SNe
    # are abundant and covered by everyone. During the ZTF-only Rubin downtime
    # every source is z<~0.15 -> all sit near the floor (uniformly low, so the
    # relative schedule is unchanged) until Rubin delivers high-z SNe that then
    # rise to the top automatically. Unknown z -> neutral (1.0): not penalized.
    # ------------------------------------------------------------------
    # DEFAULT OFF since 2026-08-18: superseded by the alert pipeline's V(z)
    # sample-density factor in the PI-approved score (score = P x V(z) x G x U)
    # — applying both would double-tilt the ranking in redshift. Re-enable only
    # for candidate lists that carry no score columns.
    z_preference_enabled: bool = False
    z_preference_range: tuple = (0.6, 0.8)
    z_preference_sigma: float = 0.2
    z_preference_floor: float = 0.3

    # ------------------------------------------------------------------
    # Light-curve phase preference (per-program peak vs rising)
    # ------------------------------------------------------------------
    # Gaussian width (days) of the phase weight w_time = exp(-dt²/2τ²). Matches
    # the alert-pipeline merit tau (core.magellan_planning) and
    # normalize.PHASE_WEIGHT_TAU_DAYS, so a program's phase factor is on the
    # same footing as the alert-sourced phase weight.
    phase_tau_days: float = 10.0
    # Preferred time-from-peak (delta_t, in DAYS) per phase preference. 'peak'
    # standardization science wants the SALT epoch (dt=0); 'rising' progenitor/
    # CSM/flash science wants ~7 d before peak (dt=-7). The exact rising offset
    # is a tunable science-policy choice, not a hard instrument constant.
    phase_preference_offsets: dict = field(default_factory=lambda: {
        'peak': 0.0, 'rising': -7.0,
    })
    # Half-width (days) of the 'peak' phase bucket used by the per-target
    # integration ledger (commit 2): |dt| <= window -> peak, dt < -window ->
    # rising, dt > window -> declining.
    phase_bucket_window_days: float = 5.0

    # Sub-exposure splitting. A long integration is broken into N sub-exposures
    # each no longer than ``max_single_exposure_sec`` to limit cosmic-ray
    # accumulation per frame (CR mitigation; frames are later co-added).
    # Per-frame exposure is rounded to a multiple of ``exposure_round_sec`` for
    # clean, schedulable exposure strings.
    max_single_exposure_sec: float = 900.0   # 15 min cap per sub-exposure (CR mitigation)
    exposure_round_sec: float = 10.0         # round per-frame exposure to this granularity
    # Minimum sub-exposures per visit: the cosmic-ray median triplet (Chris's
    # protocol; LLAMAS dithering is listed unavailable since May 2026, so the
    # frames are the only CR rejection). 1 restores single-frame visits.
    sub_exposures: int = 3

    # Readout. LLAMAS cookbook and manual v1.1.0 (read 2026-12-13): SLOW is
    # the science mode, ~1 min and < 3 e- read noise; FAST is ~10 s but 12 e-,
    # for centering and quick looks. 67 s is the figure the GUI itself uses
    # in its time estimates (manual, "t_read 67.0"; it calls them
    # conservative). At R ~ 2000 a 0.75" spaxel collects only tens of sky
    # electrons per pixel in a few minutes, so fast reads would dominate the
    # noise on an r ~ 22 target. ``overhead_minutes`` was calibrated on planned
    # gaps and is taken to cover ONE readout; each further sub-exposure adds
    # ``readout_seconds``. That may double-count if the calibration already
    # held all the reads, so the extra is an upper bound. 0 turns it off.
    # The 67 s itself is core.snr_etc.SLOW_READOUT_SEC, which the run sheet's
    # "Shorten to" reserve also uses.
    readout_seconds: float = SLOW_READOUT_SEC

    @property
    def visit_overhead_minutes(self) -> float:
        """Per-visit overhead: the calibrated setup plus the readouts the
        setup figure does not already hold (sub_exposures - 1)."""
        extra = max(0, int(self.sub_exposures) - 1) * float(self.readout_seconds)
        return float(self.overhead_minutes) + extra / 60.0

    def split_visit(self, total_exp_sec: float) -> tuple:
        """Total shutter seconds -> (n_exp, exp_sec): at least
        ``sub_exposures`` frames, none longer than ``max_single_exposure_sec``,
        each rounded to ``exposure_round_sec`` (10 s floor)."""
        import math as _m
        total = max(0.0, float(total_exp_sec))
        n = max(1, int(self.sub_exposures),
                _m.ceil(total / self.max_single_exposure_sec) if total else 1)
        sec = int(round(total / n / self.exposure_round_sec)
                  * self.exposure_round_sec)
        if sec < 10:
            return 1, 10
        return n, sec

    @property
    def location(self) -> EarthLocation:
        """Astropy EarthLocation for Las Campanas Observatory."""
        return EarthLocation(
            lat=self.latitude * u.deg,
            lon=self.longitude * u.deg,
            height=self.elevation_m * u.m,
        )


LLAMAS_CONFIG = LLAMASConfig()
