"""Finder charts for LLAMAS acquisition.

With no support astronomer we place every target on GCAM2 ourselves: the TO
puts GCAM2 in the beam and we confirm the target sits in the orange LLAMAS
box (LCO LLAMAS cookbook). For an r = 18-22 supernova in a 34.5" field that
needs a chart per target showing the host and the surrounding field.

Each chart is a Legacy Survey DR10 colour cutout (North up, East left), 3'
across, with the full-IFU footprint (34.5" x 34.5") drawn at the target, a
crosshair, a 30" scale bar and compass arrows. LCO's Instrument Observing Plan
Form also asks for finder charts, so these go in the request package's
Finders/ folder.

The cutout service is public; only the target coordinates are sent. A target
outside the Legacy Survey footprint (or a failed download) falls back to
DSS2 colour from CDS hips2fits, and failing that the chart is skipped with a
warning rather than drawn empty.
"""
from __future__ import annotations

import io
import logging
import os
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

FOV_ARCSEC = 180.0          # chart width
IFU_ARCSEC = 34.5           # LLAMAS full IFU, cookbook
_LS_PIXSCALE = 0.35         # arcsec/pix -> 514 px for 3'
_STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "mplstyle.txt")


def _tex_escape(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                 ("&", r"\&"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def _get(url: str, timeout: float = 60.0) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "magnets-finder"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status != 200:
                return None
            return r.read()
    except Exception as e:  # network, 4xx/5xx
        logger.warning("finder download failed (%s): %s", e, url.split("?")[0])
        return None


def fetch_cutout(ra: float, dec: float):
    """RGB array for a FOV_ARCSEC cutout centred on (ra, dec), and its source."""
    import numpy as np
    from PIL import Image

    size = int(round(FOV_ARCSEC / _LS_PIXSCALE))
    q = urllib.parse.urlencode({"ra": f"{ra:.6f}", "dec": f"{dec:.6f}",
                                "layer": "ls-dr10", "pixscale": _LS_PIXSCALE,
                                "size": size})
    data = _get(f"https://www.legacysurvey.org/viewer/cutout.jpg?{q}")
    if data:
        img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        # Outside the footprint the service returns a flat image (uniform
        # grey 32 for WDFS0956-38, not black), so test for structure.
        if img.std() > 2.0:
            return img, "Legacy Survey DR10"
    q = urllib.parse.urlencode({"hips": "CDS/P/DSS2/color", "ra": f"{ra:.6f}",
                                "dec": f"{dec:.6f}", "fov": FOV_ARCSEC / 3600.0,
                                "width": 500, "height": 500,
                                "projection": "TAN", "format": "jpg"})
    data = _get(f"https://alasky.cds.unistra.fr/hips-image-services/hips2fits?{q}")
    if data:
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB")), "DSS2"
    return None, None


def make_finder(name: str, ra: float, dec: float, out_path: str,
                mag: float | None = None, note: str = "",
                band: str = "r") -> bool:
    """Draw one finder chart to ``out_path`` (PNG). Returns False if no image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from orchestrator.obsfiles import ra_hms, dec_dms

    img, source = fetch_cutout(ra, dec)
    if img is None:
        logger.warning("no finder image for %s", name)
        return False

    style = _STYLE if os.path.exists(_STYLE) else None
    with plt.style.context(style) if style else plt.style.context("default"):
        if not _latex_ok():
            plt.rcParams["text.usetex"] = False
        usetex = plt.rcParams["text.usetex"]
        esc = _tex_escape if usetex else (lambda s: s)
        h = FOV_ARCSEC / 2
        fig, ax = plt.subplots(figsize=(5.2, 5.6))
        # East left: offsets in RA increase to the left
        ax.imshow(img, extent=[h, -h, -h, h], origin="upper")
        box = IFU_ARCSEC / 2
        ax.add_patch(Rectangle((-box, -box), IFU_ARCSEC, IFU_ARCSEC,
                               fill=False, ec="orange", lw=1.6))
        for x0, x1, y0, y1 in ((4, 12, 0, 0), (-4, -12, 0, 0),
                               (0, 0, 4, 12), (0, 0, -4, -12)):
            ax.plot([x0, x1], [y0, y1], color="red", lw=1.4)
        # 30" scale bar, bottom right
        ax.plot([-h + 40, -h + 10], [-h + 12, -h + 12], color="white", lw=2)
        ax.text(-h + 25, -h + 16, '30"' if not usetex else r"30$''$",
                color="white", ha="center", va="bottom", fontsize=9)
        # compass, top left
        # (x grows to the LEFT here, so East = +x sits inside the frame)
        cx, cy = h - 40, h - 45
        ax.annotate("", xy=(cx, cy + 25), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="->", color="white", lw=1.4))
        ax.annotate("", xy=(cx + 25, cy), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="->", color="white", lw=1.4))
        ax.text(cx, cy + 29, "N", color="white", ha="center", fontsize=9)
        ax.text(cx + 31, cy, "E", color="white", va="center", ha="center",
                fontsize=9)
        ax.set_xlim(h, -h)
        ax.set_ylim(-h, h)
        ax.set_xlabel(r"$\Delta\alpha$ (arcsec)" if usetex else "dRA (arcsec)")
        ax.set_ylabel(r"$\Delta\delta$ (arcsec)" if usetex else "dDec (arcsec)")
        mag_s = (f", {band} = {mag:.1f}" if isinstance(mag, (int, float))
                 else "")
        ax.set_title(esc(f"{name}{mag_s}") + "\n"
                     + esc(f"{ra_hms(ra)} {dec_dms(dec)} (J2000)"), fontsize=10)
        foot = f"{source}, 3' field; orange = LLAMAS IFU 34.5\" x 34.5\""
        if note:
            foot += f"; {note}"
        fig.text(0.5, 0.005, esc(foot), ha="center", fontsize=7)
        fig.savefig(out_path)
        plt.close(fig)
    return True


_LATEX = None


def _latex_ok() -> bool:
    """usetex only where a LaTeX install exists (global style rule)."""
    global _LATEX
    if _LATEX is None:
        import shutil
        _LATEX = bool(shutil.which("latex"))
    return _LATEX
