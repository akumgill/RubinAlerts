"""Finder-chart bookkeeping in the request package (offline: skip=True)."""
import importlib.util
import os

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mod():
    spec = importlib.util.spec_from_file_location(
        "mrp", os.path.join(_REPO, "scripts", "make_request_package.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_one_finder_per_catalogue_name(tmp_path):
    rows = [{"name": "AT 2026akwg", "ra": 169.35, "dec": -3.0},
            {"name": "WDFS0238-36@am1.0-1.2", "ra": 39.6, "dec": -36.0},
            {"name": "WDFS0238-36@am1.5-2.0", "ra": 39.6, "dec": -36.0}]
    made, missing = _mod()._write_finders(rows, str(tmp_path), skip=True)
    # names match the catalogue (no spaces, one per star), and a skipped
    # chart is reported missing, never silently dropped
    assert made == []
    assert missing == ["AT2026akwg", "WDFS0238-36"]


def test_flat_legacy_cutout_falls_back_to_dss2(monkeypatch):
    """Off the DR10 footprint the cutout service returns a flat grey image
    rather than an error (WDFS0956-38 came back uniform 32). That must count
    as no image, so the chart falls through to DSS2 instead of being blank."""
    import io
    import numpy as np
    from PIL import Image
    import orchestrator.finders as fd

    def _jpg(arr):
        b = io.BytesIO()
        Image.fromarray(arr.astype("uint8")).save(b, format="JPEG")
        return b.getvalue()

    flat = _jpg(np.full((64, 64, 3), 32))
    rng = np.random.default_rng(0)
    stars = _jpg(rng.integers(0, 255, (64, 64, 3)))
    monkeypatch.setattr(fd, "_get", lambda url, timeout=60.0:
                        flat if "legacysurvey" in url else stars)
    img, source = fd.fetch_cutout(149.2375, -38.6917)
    assert source == "DSS2" and img is not None
