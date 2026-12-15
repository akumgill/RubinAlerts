"""S/N-based exposure-time estimator (ETC) for LLAMAS SN spectroscopy.

Digitized from Chris Stubbs's calibration curve "LLAMAS: exposure time to reach
SNR=5 on SN Ia peak vs redshift" (SNR=5 PER PIXEL over 5150-6250 A; 10-min
reference exposure), indexed by SN Ia peak apparent r magnitude. The curve's
solid segment (r<21) is within the LLAMAS fit range; r>21 is extrapolated and
flagged as such.

Two facts from Chris fold in on top of the raw curve:

  * BINNING. SNe have only broad spectral features, and LLAMAS's R~2000 is ~10x
    finer than needed, so we bin ~n_bin pixels in the wavelength direction.
    Photon-limited SNR ~ sqrt(N), so binning n_bin pixels gains sqrt(n_bin) in
    SNR -> to reach the SAME SNR target the net exposure is n_bin x SHORTER
    than the per-pixel curve (n_bin~10 -> ~10x shorter).
  * SNR ~ sqrt(t). A target other than SNR=5 scales the time by (target/5)^2.

    t_net(r) = t_curve_pp5(r) * (target_snr / 5)^2 / n_bin

Break the net exposure into 300-600 s sub-exposures for cosmic-ray rejection
(``split_exposure``). Caveats carried deliberately: the curve is a point-source
SN Ia *peak* calc (no explicit host-galaxy background term, so faint SNe on
bright hosts run optimistic), and r>21 is extrapolated beyond the calibration.

The digitized points are a pixel-extraction of the published PNG (see the _R/_T
note below), good to a few percent within the fit range; the r>21 extrapolated
segment inherits the curve author's extrapolation and is flagged on return.
"""
import bisect
import math

# (SN Ia peak apparent r, minutes to reach SNR=5 PER PIXEL) — PIXEL-DIGITIZED
# from docs/design/figures/llamas_snia_exptime_vs_z.png (blue curve extracted;
# y calibrated on the 10-min/60-min dotted reference lines, x->r via the top
# axis ticks). Cross-checks that held: curve crosses 10 min at r=21.4 and 60 min
# at r=23.2, box bottom reads t=0.0096 (=10^-2). r < 21 is the LLAMAS fit range
# (solid); r >= 21 is extrapolated (dashed).
_R = [17.4, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0,
      21.5, 22.0, 22.5, 23.0, 23.5, 24.0, 24.5, 24.8]
_T = [0.061, 0.302, 0.478, 0.751, 1.374, 2.315, 3.521, 6.311,
      11.787, 17.998, 28.753, 51.325, 88.291, 146.969, 244.645, 420.846]
_LOGT = [math.log10(t) for t in _T]

FIT_RANGE_MAX_R = 21.0          # solid/dashed boundary on the curve
REFERENCE_SNR = 5.0             # the curve's PER-PIXEL SNR target (Chris's chart)
# target_snr here is the BINNED (post-binning) SNR the observer wants. Chris's
# note gives the per-pixel reference (5) and the binning gain (sqrt(n_bin)); it
# does NOT state the target binned SNR. 10 is a comfortable typing default (t is
# 0.4x the curve time at n_bin=10). OPEN QUESTION for Chris — see notebook.
DEFAULT_TARGET_SNR = 10.0
DEFAULT_N_BIN = 10              # spectral binning (R~2000 -> ~10x too fine)
MIN_EXPOSURE_MINUTES = 10.0     # operational floor. A LLAMAS target switch costs
                                # ~3-6 min modelled (overhead 1 + acquisition 2 +
                                # slew) and ~5 min in practice; a 10-min minimum
                                # keeps the exposure ~2x the switch overhead
                                # (~70% science efficiency) instead of churning
                                # through overhead-dominated ~5-min visits.
MAX_EXPOSURE_MIN = 240.0        # cap (4 h); beyond this a target isn't feasible
DEFAULT_SUB_EXPOSURE_SEC = 300  # cosmic-ray split; 300 or 600 s per Chris


def snr_exposure_minutes(r_mag, target_snr=DEFAULT_TARGET_SNR,
                         n_bin=DEFAULT_N_BIN, max_minutes=MAX_EXPOSURE_MIN):
    """Net LLAMAS exposure (minutes) to reach ``target_snr`` on a binned
    resolution element for a source of apparent ``r_mag``.

    Returns ``(minutes, extrapolated)`` where ``extrapolated`` is True when
    r_mag is outside the LLAMAS fit range (r>21, or brighter than the curve's
    left edge). Returns ``(nan, False)`` for a non-finite magnitude.

    Uses log-linear interpolation of the per-pixel-SNR=5 curve (clamped at the
    endpoints), then applies the (target/5)^2 photon scaling and the /n_bin
    spectral-binning gain.
    """
    if r_mag is None or not math.isfinite(r_mag):
        return float("nan"), False
    r = min(max(r_mag, _R[0]), _R[-1])
    i = min(max(bisect.bisect_right(_R, r) - 1, 0), len(_R) - 2)
    frac = (r - _R[i]) / (_R[i + 1] - _R[i])
    t_pp5 = 10.0 ** (_LOGT[i] + frac * (_LOGT[i + 1] - _LOGT[i]))
    t = t_pp5 * (target_snr / REFERENCE_SNR) ** 2 / max(n_bin, 1)
    t = min(t, max_minutes)
    extrapolated = (r_mag > FIT_RANGE_MAX_R) or (r_mag < _R[0])
    return t, extrapolated


# S/N PER SPECTRAL RESOLUTION ELEMENT (Chris, Dec 15: "Normally we talk about
# SNR per spectral resolution element"; ">30 on the bright ones"). LLAMAS
# green is R ~2000 on ~1 A pixels (470-690 nm over 2048), so one element is
# ~2.6 pixels and S/N per element = sqrt(2.6) x S/N per pixel. The chart is
# scaled to Chris's llamas-etc run of Dec 15 (SN Ia template, AB 22.4, 1200 s,
# airmass 1.2, 0.8" seeing, dark: S/N ~5 per pixel; the chart says 26.2 min),
# and then agrees with his S/N 30 table to ~10% at r 19-20.
PIXELS_PER_RES_ELEMENT = 2.6
ETC_SCALE = 20.0 / 26.2
TARGET_SNR_ELEMENT = 30.0
# Chris's ETC.txt (Dec 15): seconds to S/N 30 per resolution element at AB
# mag 15-22 (V or g), dark. Used for the calibration stars (not SN-shaped).
_STAR_T30 = [(15, 12.0), (16, 30.0), (17, 75.0), (18, 195.0), (19, 530.0),
             (20, 1560.0), (21, 5760.0), (22, 25560.0)]


def element_minutes(r_mag, snr_element=TARGET_SNR_ELEMENT):
    """Dark-sky minutes for an SN Ia at r_mag to reach ``snr_element`` per
    resolution element (no floor, no cap); inf when the chart cannot say."""
    t, _ = snr_exposure_minutes(float(r_mag), target_snr=float(snr_element),
                                n_bin=PIXELS_PER_RES_ELEMENT, max_minutes=1e6)
    return ETC_SCALE * t if math.isfinite(t) else float("inf")


def element_snr(r_mag, minutes):
    """S/N per resolution element an SN Ia at r_mag reaches in ``minutes`` of
    dark-sky exposure (S/N grows as sqrt(t)); nan when unknown."""
    if not (isinstance(r_mag, (int, float)) and math.isfinite(r_mag)
            and minutes and minutes > 0):
        return float("nan")
    t30 = element_minutes(r_mag, 30.0)
    if not (math.isfinite(t30) and t30 > 0):
        return float("nan")
    return 30.0 * math.sqrt(minutes / t30)


def star_element_snr(mag, seconds):
    """S/N per resolution element for a calibration star of AB mag ``mag``
    in ``seconds``, from Chris's S/N 30 table (log-interpolated)."""
    if not (isinstance(mag, (int, float)) and math.isfinite(mag)
            and seconds and seconds > 0):
        return float("nan")
    ms, ts = [m for m, _ in _STAR_T30], [math.log10(t) for _, t in _STAR_T30]
    m = min(max(float(mag), ms[0]), ms[-1])
    i = max(1, min(len(ms) - 1, bisect.bisect_left(ms, m)))
    f = (m - ms[i - 1]) / (ms[i] - ms[i - 1])
    t30 = 10 ** (ts[i - 1] * (1 - f) + ts[i] * f)
    return 30.0 * math.sqrt(seconds / t30)


def split_exposure(net_minutes, sub_exposure_sec=DEFAULT_SUB_EXPOSURE_SEC):
    """Break a net exposure into equal sub-exposures for cosmic-ray rejection.

    Returns ``(n_sub, sub_exposure_sec)`` — at least one sub-exposure for any
    positive net time; ``(0, sub_exposure_sec)`` for a non-positive/non-finite
    net time.
    """
    if net_minutes is None or not math.isfinite(net_minutes) or net_minutes <= 0:
        return 0, sub_exposure_sec
    n = max(1, math.ceil(net_minutes * 60.0 / sub_exposure_sec))
    return n, sub_exposure_sec


# The 10-min exposure floor is padding on a bright target: the S/N calculator
# asks for far less. Running late, the driver may cut a bright target back,
# but only by DROPPING FRAMES, never by changing the frame time: a dropped
# frame saves its exposure plus one SLOW readout (SLOW_READOUT_SEC below),
# and the frame time stays what the run sheet and the headers say.
# The floor is the fewest frames that still give twice the calculator's time
# (S/N ~14 per binned element in dark time, ~12 under the grey moon), at
# least 3 min and at least one frame. A cut that saves under 2 min is not
# worth making and shows as "no". Used by the run sheet's "Shorten to" column
# and the site's plan table (LLAMAS only).
SHORTEN_ETC_FACTOR = 2.0
SHORTEN_MIN_MINUTES = 3.0
SHORTEN_MIN_SAVING = 2.0
# One LLAMAS SLOW readout: the GUI's own 67 s (manual v1.1.0, "t_read 67.0").
# The planner's LLAMASConfig.readout_seconds takes its default from here, so
# the plan and the late-running reserve use one figure. It lives in this light
# module, not in orchestrator.config, because that one imports astropy and
# this module must import on prod without it (core/__init__).
SLOW_READOUT_SEC = 67.0


def shorten_exposure(kind, mag, n_exp, exp_sec):
    """("1 x 200 s", minutes saved) for a bright warm-up or science visit: the
    fewest frames, at the planned frame time, it may be cut to. ("no", 0.0)
    when it cannot safely be shortened, ("--", 0.0) for standards. Minutes
    saved count each dropped frame's exposure and its readout.
    ``kind`` is "warm-up", "science", or anything else (a standard)."""
    if kind not in ("warm-up", "science"):
        return "--", 0.0
    if not (isinstance(mag, (int, float)) and math.isfinite(mag)
            and n_exp and exp_sec):
        return "no", 0.0
    etc, _ = snr_exposure_minutes(float(mag))
    if not math.isfinite(etc):
        return "no", 0.0
    n_exp, exp_sec = int(n_exp), int(exp_sec)
    need = max(SHORTEN_MIN_MINUTES, SHORTEN_ETC_FACTOR * etc) * 60.0
    keep = max(1, int(math.ceil(need / exp_sec - 1e-9)))
    if keep >= n_exp:
        return "no", 0.0
    saved = (n_exp - keep) * (exp_sec + SLOW_READOUT_SEC) / 60.0
    if saved < SHORTEN_MIN_SAVING:
        return "no", 0.0
    return f"{keep} x {exp_sec} s", round(saved, 1)
