"""Exposure time as a function of time: airmass and moonlight.

The S/N calculator (core.snr_etc) sizes an exposure once, for the night. The
time it takes to reach that S/N changes through the night: the source dims
with airmass, the sky brightens with the moon, and seeing grows with airmass.
This module gives the RELATIVE exposure a target needs at each minute,

    T(t) / T_ref = (s a + b) / ((s + 1) a^2)

from S/N = S t / sqrt((S + B) t) with no read noise, where

  s  the source over the dark zenith sky inside the extraction aperture,
     10^(-0.4 (mag - M_EQ)). A bright source (s >> 1) is source-limited and
     only feels extinction; a faint one (s << 1) is sky-limited and feels the
     moon in full.
  a  the source's transmission, 10^(-0.4 K_SOURCE (X - 1)).
  b  the sky inside the aperture over the dark zenith sky: the sky surface
     brightness (dark sky plus moonlight, Krisciunas & Schaefer 1991, PASP
     103, 1033) times the aperture area, which follows the seeing,
     ~X^0.6 in FWHM, so X^seeing_area_exponent in area.

T_ref is dark sky at the zenith, so the factor is 1 there and larger
everywhere else. Only ratios are used: the planner compares a target's
minutes against each other, never this number against the S/N calculator.

The moonlight model is KS91 V band, weighted (MOON_WEIGHT) and with M_EQ
fitted to the LLAMAS ETC's red channel (see the constants), which is what
limits a SN. Blue-limited sources feel the moon more than this says.
"""
from __future__ import annotations

import math

import numpy as np

# Krisciunas & Schaefer (1991): V-band extinction they fit, and the dark
# zenith sky (79 nL is V ~ 21.6 mag/arcsec^2, a typical dark site).
K_V = 0.172
DARK_ZENITH_NL = 79.0
# Source extinction at LCO in r, mag per airmass.
K_SOURCE = 0.12
# Calibrated to the LLAMAS ETC (llamas-etc, observe.py, from Chris Stubbs
# 2026-12-15; KS91 moonlight with ESO SkyCalc colour, measured throughput,
# read noise and dark): its new/half/full-moon exposure times for the 30
# red-channel-limited white dwarfs of his Boyd/Cooke lists (G 16.5-19.8;
# airmass 1.2, moon 90 deg away at 45 deg altitude) are matched to 12% rms
# (log) by
#   M_EQ: the magnitude whose signal equals the dark-sky-plus-detector noise
#         floor of a fibre aperture (red channel), and
#   MOON_WEIGHT: KS91 V-band moonlight's weight against that floor in the
#         red channel (moonlight is blue; in V the moon counts in full).
# A faint SN at half moon then needs x1.35 (the ETC's plateau), not x1.9.
M_EQ = 17.75
MOON_WEIGHT = 0.35


def ks_airmass(zenith_deg):
    """K&S's airmass, finite at the horizon: (1 - 0.96 sin^2 Z)^-1/2."""
    z = np.radians(np.asarray(zenith_deg, dtype=float))
    return (1.0 - 0.96 * np.sin(z) ** 2) ** -0.5


def dark_sky_nl(zenith_deg, k=K_V):
    """Dark-sky surface brightness (nL) at zenith distance Z (K&S eq. 2)."""
    x = ks_airmass(zenith_deg)
    return DARK_ZENITH_NL * 10 ** (-0.4 * k * (x - 1.0)) * x


def moon_sky_nl(phase_angle_deg, sep_deg, moon_zenith_deg, zenith_deg,
                k=K_V):
    """Moonlight (nL) on the sky at zenith distance Z, ``sep_deg`` from the
    moon (K&S eqs. 15-21). Zero where the moon is below the horizon.

    phase_angle_deg: 0 at full moon, 180 at new."""
    a = abs(float(phase_angle_deg))
    i_star = 10 ** (-0.4 * (3.84 + 0.026 * a + 4e-9 * a ** 4))
    rho = np.clip(np.asarray(sep_deg, dtype=float), 10.0, 180.0)  # fit holds > 10 deg
    f = (10 ** 5.36 * (1.06 + np.cos(np.radians(rho)) ** 2)
         + 10 ** (6.15 - rho / 40.0))
    zm = np.asarray(moon_zenith_deg, dtype=float)
    up = zm < 90.0
    xm = ks_airmass(np.minimum(zm, 90.0))
    x = ks_airmass(zenith_deg)
    b = f * i_star * 10 ** (-0.4 * k * xm) * (1.0 - 10 ** (-0.4 * k * x))
    return np.where(up, b, 0.0)


def exposure_factor(mag, airmass, sky_ratio, seeing_area_exponent=1.2):
    """T(t) / T(dark zenith) for a source of magnitude ``mag`` (NaN: taken
    as bright as the sky, s = 1) at ``airmass`` under a sky ``sky_ratio``
    times the dark zenith sky (surface brightness, before the aperture)."""
    x = np.asarray(airmass, dtype=float)
    s = 1.0 if mag is None or not math.isfinite(mag) else 10 ** (-0.4 * (mag - M_EQ))
    a = 10 ** (-0.4 * K_SOURCE * (x - 1.0))
    b = np.asarray(sky_ratio, dtype=float) * x ** seeing_area_exponent
    return (s * a + b) / ((s + 1.0) * a * a)


def exposure_factor_grid(coord, times, location, mag, moon_altaz,
                         phase_angle_deg, seeing_area_exponent=1.2,
                         frame=None):
    """exposure_factor over a time grid for one target. ``moon_altaz`` is the
    moon in AltAz on the same grid and ``frame`` that AltAz frame (the
    planner caches both per night). Inf where the target is below the
    horizon."""
    from astropy.coordinates import AltAz
    if frame is None:
        frame = AltAz(obstime=times, location=location)
    tgt = coord.transform_to(frame)
    alt = tgt.alt.deg
    z = 90.0 - alt
    sep = tgt.separation(moon_altaz).deg
    sky = (dark_sky_nl(z) + MOON_WEIGHT * moon_sky_nl(
        phase_angle_deg, sep, 90.0 - moon_altaz.alt.deg, z))
    sky_ratio = sky / DARK_ZENITH_NL
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(alt > 0, 1.0 / np.sin(np.radians(np.maximum(alt, 1e-3))),
                     np.inf)
    out = exposure_factor(mag, np.where(np.isfinite(x), x, 1.0), sky_ratio,
                          seeing_area_exponent)
    return np.where(np.isfinite(x), out, np.inf)


def phase_angle_deg(illuminated_fraction):
    """Moon phase angle (deg; 0 full, 180 new) from its illuminated fraction."""
    f = min(max(float(illuminated_fraction), 0.0), 1.0)
    return math.degrees(math.acos(2.0 * f - 1.0))


def moon_ratio_grid(coord, times, location, mag, moon_altaz, phase_angle_deg,
                    seeing_area_exponent=1.2, frame=None):
    """How much longer a visit needs with the moon than without it, at each
    of ``times``: exposure_factor with moonlight over exposure_factor in dark
    sky, same airmass. 1 with the moon down or the target below the horizon.
    The S/N calculator sizes exposures for dark sky, so this is the factor
    to scale them by for the moon alone."""
    from astropy.coordinates import AltAz
    if frame is None:
        frame = AltAz(obstime=times, location=location)
    tgt = coord.transform_to(frame)
    alt = tgt.alt.deg
    z = np.clip(90.0 - alt, 0.0, 89.0)
    sep = tgt.separation(moon_altaz).deg
    dark = dark_sky_nl(z)
    moon = MOON_WEIGHT * moon_sky_nl(phase_angle_deg, sep,
                                     90.0 - moon_altaz.alt.deg, z)
    x = 1.0 / np.sin(np.radians(np.maximum(alt, 1.0)))
    with_moon = exposure_factor(mag, x, (dark + moon) / DARK_ZENITH_NL,
                                seeing_area_exponent)
    no_moon = exposure_factor(mag, x, dark / DARK_ZENITH_NL,
                              seeing_area_exponent)
    return np.where(alt > 0, with_moon / no_moon, 1.0)
