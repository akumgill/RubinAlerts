"""The API container ships only the folders the Dockerfile COPYs (no utils/,
no config.py). Every core import the API makes must work in that layout: an
eager import in core/__init__.py once made every plan preview on prod a 500
while the full checkout worked fine."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _container_layout(tmp_path):
    copied = []
    for line in (REPO / "Dockerfile").read_text().splitlines():
        m = re.match(r"COPY\s+(\S+)/\s+\./\S+/?$", line.strip())
        if m:
            shutil.copytree(REPO / m.group(1), tmp_path / m.group(1),
                            ignore=shutil.ignore_patterns("__pycache__"))
            copied.append(m.group(1))
    assert {"api", "core", "orchestrator"} <= set(copied)
    assert not (tmp_path / "utils").exists()
    assert not (tmp_path / "config.py").exists()
    return tmp_path


def _run(cwd, code):
    # -E: ignore PYTHONPATH, so only the copied folders are importable
    return subprocess.run([sys.executable, "-E", "-c", code], cwd=cwd,
                          capture_output=True, text=True, timeout=120)


def test_core_submodules_import_without_the_pipeline(tmp_path):
    app = _container_layout(tmp_path)
    r = _run(app, "import sys; from core.snr_etc import shorten_exposure; "
                  "from core import funnel; "
                  "assert 'core.alert_aggregator' not in sys.modules; "
                  "print(shorten_exposure('science', 19.3, 3, 200)[0])")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "3 x 60 s"


def test_api_modules_import_in_the_container(tmp_path):
    app = _container_layout(tmp_path)
    r = _run(app, "import api.scheduler_bridge, api.app; print('ok')")
    assert r.returncode == 0, r.stderr
