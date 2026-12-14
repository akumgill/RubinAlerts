"""The API must import on prod, which has the whole repo but few packages.

Prod (Render service MAGNETS-collab, see render.yaml) runs from a full
checkout of the repo, but the only packages are what its build command
installs: `pip install -r requirements-api.txt`. No scipy, sncosmo, iminuit,
matplotlib or broker clients. An eager import in core/__init__.py once pulled
in matplotlib (alert_aggregator -> utils) and scipy (peak_fitting) and made
every plan preview on prod a 500, while the full conda env imported fine.

These tests rebuild that: the files git would check out (tracked, plus
untracked files that are not ignored), and a Python in which any top-level
module that is not in the stdlib, not in the checkout and not installed by
render.yaml's buildCommand raises ModuleNotFoundError. "Installed by" is the
requirements files plus their dependencies, read from the metadata of the
packages in this environment.
"""
import os
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
import yaml

Requirement = pytest.importorskip("packaging.requirements").Requirement
canonicalize_name = pytest.importorskip("packaging.utils").canonicalize_name

REPO = Path(__file__).resolve().parents[2]

# Pipeline packages prod does not have; the model must refuse them.
PIPELINE_ONLY = ("scipy", "sncosmo", "iminuit", "matplotlib")


def _build_requirement_files():
    """The requirements files render.yaml's buildCommand installs."""
    spec = yaml.safe_load((REPO / "render.yaml").read_text())
    (svc,) = [s for s in spec["services"] if s.get("type") == "web"]
    assert svc["runtime"] == "python"
    cmd = svc["buildCommand"].strip()
    assert re.fullmatch(r"pip install(\s+-r\s+\S+)+", cmd), (
        f"render.yaml buildCommand {cmd!r} is not a plain 'pip install -r "
        f"...': update this test's model of prod")
    return [REPO / f for f in re.findall(r"-r\s+(\S+)", cmd)]


def _requirements(path):
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith(("-r ", "--requirement ")):
            yield from _requirements(path.parent / line.split(None, 1)[1])
        elif line and not line.startswith("-"):
            yield Requirement(line)


def _installed_closure(req_files):
    """Canonical names of the requirements and everything they depend on."""
    todo = [r for f in req_files for r in _requirements(f)]
    seen, names = set(), set()
    while todo:
        req = todo.pop()
        name = canonicalize_name(req.name)
        key = (name, frozenset(req.extras))
        if key in seen:
            continue
        seen.add(key)
        names.add(name)
        try:
            requires = metadata.distribution(req.name).requires or []
        except metadata.PackageNotFoundError:
            continue        # not installed here, so not importable here either
        for spec in requires:
            sub = Requirement(spec)
            if sub.marker is None or any(sub.marker.evaluate({"extra": e})
                                         for e in {"", *req.extras}):
                todo.append(sub)
    return names


def _importable_packages():
    dists = _installed_closure(_build_requirement_files())
    return sorted(mod for mod, owners in metadata.packages_distributions().items()
                  if any(canonicalize_name(o) in dists for o in owners))


# Runs before the test code: only the stdlib, the checkout and the build
# command's packages can be imported (a site .pth may have loaded something
# already; the sanity test below would catch a pipeline package among them).
_PRELUDE = '''
import os, sys, sysconfig, importlib.abc, importlib.machinery
_CHECKOUT = @CHECKOUT@
_OK = (frozenset(@PACKAGES@) | sys.stdlib_module_names
       | frozenset(sys.builtin_module_names))
# The stdlib folders also hold platform modules (_sysconfigdata_*, ...).
_STDLIB = sorted({sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib"),
                  os.path.join(sysconfig.get_path("platstdlib"), "lib-dynload")})

class _ProdPackagesOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if "." in name or name in _OK:
            return None
        if importlib.machinery.PathFinder.find_spec(name, [_CHECKOUT, *_STDLIB]):
            return None
        raise ModuleNotFoundError(
            "No module named %r (not installed on prod)" % name, name=name)

sys.meta_path.insert(0, _ProdPackagesOnly())
sys.path.insert(0, _CHECKOUT)
'''


@pytest.fixture(scope="module")
def prod(tmp_path_factory):
    """A copy of the checkout and a runner for code in the prod model."""
    root = tmp_path_factory.mktemp("prod")
    checkout = root / "src"
    try:
        files = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others",
             "--exclude-standard"], cwd=REPO, capture_output=True,
            check=True).stdout.decode().split("\0")
    except (OSError, subprocess.CalledProcessError):
        checkout = REPO     # not a git checkout: run in place
    else:
        for rel in filter(None, files):
            src = REPO / rel
            if src.is_file():   # skip tracked files deleted in the worktree
                (checkout / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, checkout / rel)

    prelude = (_PRELUDE.replace("@CHECKOUT@", repr(str(checkout)))
               .replace("@PACKAGES@", repr(_importable_packages())))
    env = {k: v for k, v in os.environ.items()
           if k not in ("SESSION_SECRET", "GROUPS_JSON", "MAGNETS_ALLOCATIONS",
                        "SEED_DEMO", "SECURE_COOKIES")}
    env.update(WARM_CACHE="0", DB_PATH=str(root / "data" / "queue.db"))

    def run(code):
        # -I: no PYTHONPATH, user site or current directory; the prelude puts
        # the checkout on sys.path.
        return subprocess.run([sys.executable, "-I", "-c", prelude + code],
                              cwd=checkout, env=env, capture_output=True,
                              text=True, timeout=120)
    return run


def test_model_refuses_pipeline_packages(prod):
    installed_here = []
    for name in PIPELINE_ONLY:
        try:
            metadata.distribution(name)
            installed_here.append(name)
        except metadata.PackageNotFoundError:
            pass
    r = prod(
        "import astropy, pandas, numpy, yaml, fastapi, config\n"
        f"for name in {installed_here!r}:\n"
        "    try:\n"
        "        __import__(name)\n"
        "    except ModuleNotFoundError:\n"
        "        continue\n"
        "    raise SystemExit(name + ' imported in the prod model')\n"
        # utils/__init__ imports utils.plotting (matplotlib): not on prod
        "try:\n"
        "    import utils\n"
        "except ModuleNotFoundError as e:\n"
        "    assert e.name == 'matplotlib', e\n"
        "else:\n"
        "    raise SystemExit('utils imported in the prod model')\n"
        "print('ok')")
    assert r.returncode == 0, r.stderr or r.stdout
    assert r.stdout.strip() == "ok"


def test_core_submodules_import_without_the_pipeline(prod):
    r = prod("import sys; from core.snr_etc import shorten_exposure; "
             "from core import funnel; "
             "assert 'core.alert_aggregator' not in sys.modules; "
             "print(shorten_exposure('science', 19.3, 3, 200)[0])")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "1 x 200 s"


def test_api_modules_import_on_prod(prod):
    r = prod("import api.scheduler_bridge, api.app; print('ok')")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"
