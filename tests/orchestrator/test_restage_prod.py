"""scripts/restage_prod.py: where the key comes from, that it never reaches a
command line or a message, and how stage.yaml becomes the three commands."""
import importlib.util
import json
import os
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location(
    "restage_prod", os.path.join(_REPO, "scripts", "restage_prod.py"))
rp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rp
_spec.loader.exec_module(rp)

SECRET = "s3cret-not-a-real-key"
GROUPS = {"CfA-Stubbs": {"key": SECRET, "password": "p1"},
          "UA": {"key": "ua-key", "password": "p2"}}


def write(tmp_path, text):
    p = tmp_path / "creds"
    p.write_text(text)
    return str(p)


def test_env_var_wins():
    key, src = rp.find_key({"MAGNETS_API_KEY": "a", "STUBBS_KEY": "b"})
    assert (key, src) == ("a", "$MAGNETS_API_KEY")
    assert rp.find_key({"STUBBS_KEY": "b"})[0] == "b"


def test_groups_json_file_picks_the_stubbs_group(tmp_path):
    path = write(tmp_path, json.dumps(GROUPS))
    assert rp.find_key({}, path) == (SECRET, path)
    assert rp.find_key({}, path, program="ua")[0] == "ua-key"
    # MAGNETS_CREDENTIALS names the file when --credentials is not given
    assert rp.find_key({"MAGNETS_CREDENTIALS": path})[0] == SECRET


@pytest.mark.parametrize("text", [
    f"export STUBBS_KEY={SECRET}\n",
    f'STUBBS_KEY="{SECRET}"\n',
    f"# comment\nMAGNETS_API_KEY='{SECRET}'\n",
    f"export GROUPS_JSON='{json.dumps(GROUPS)}'\n",
])
def test_shell_style_files(tmp_path, text):
    assert rp.find_key({}, write(tmp_path, text))[0] == SECRET


def test_errors_name_programs_but_never_keys(tmp_path):
    two = dict(GROUPS, **{"MAGNETS-Stubbs": {"key": "other-secret", "password": "x"}})
    with pytest.raises(rp.KeyNotFound) as e:
        rp.find_key({}, write(tmp_path, json.dumps(two)))
    msg = str(e.value)
    assert "CfA-Stubbs" in msg and "MAGNETS-Stubbs" in msg
    assert SECRET not in msg and "other-secret" not in msg
    with pytest.raises(rp.KeyNotFound) as e:
        rp.find_key({}, write(tmp_path, f"SOMETHING_ELSE={SECRET}\n"))
    assert SECRET not in str(e.value)
    with pytest.raises(rp.KeyNotFound) as e:
        rp.find_key({}, str(tmp_path / "missing"))
    assert "cannot read" in str(e.value)


def test_commands_from_stage_settings_carry_no_key():
    s = {"night_dir": "nights/x/ut20261215", "date": "2026-12-15", "top": 25,
         "standards": "WDFS0238-36,WDFS0956-38", "exclude": "",
         "notes": "stage/notes.yaml", "out_dir": "stage/prod_check"}
    cmds = rp.commands(s, "https://site", py="python")
    labels = [c[0] for c in cmds]
    assert labels == ["queue", "selection page", "run sheet"]
    queue = cmds[0][1]
    assert "--replace" in queue and "--standards" in queue
    assert "--exclude" not in queue            # empty settings are left out
    assert queue[queue.index("--top") + 1] == "25"
    assert all("--key" not in argv for _, argv, _ in cmds)
    assert cmds[2][2] is True                  # the run sheet's stdout is quiet
    s["no_upload"] = True
    assert [c[0] for c in rp.commands(s, "https://site")] == ["queue", "run sheet"]
    assert "--reserve-p1" not in queue and "--snr-faint" not in queue
    s.update(snr_element=30, snr_faint=10, reserve_p1=True)
    queue = rp.commands(s, "https://site")[0][1]
    assert queue[queue.index("--snr-faint") + 1] == "10"
    assert "--reserve-p1" in queue
    assert "--frames" not in queue
    s["frames"] = {"AT 2026akll": "3x500", "AT 2026aklf": "3x500"}
    queue = rp.commands(s, "https://site")[0][1]
    assert [queue[i + 1] for i, a in enumerate(queue) if a == "--frames"] == [
        "AT 2026akll=3x500", "AT 2026aklf=3x500"]


def test_compare_reports_identical_and_differences():
    assert rp.compare("a\nb\n", "a\nb\n", "X") == "run sheet: identical to X"
    out = rp.compare("a\nb\n", "a\nc\n", "X")
    assert "2 line(s) differ from X" in out and "-b" in out and "+c" in out
    assert rp.compare(None, "a", "X") == "run sheet: X not found"
    assert rp.compare(None, "a", "X", if_missing="first") == "run sheet: first"


def test_scripts_take_the_key_from_the_environment(monkeypatch, tmp_path):
    """run_sheet given only $MAGNETS_API_KEY calls the API with it."""
    spec = importlib.util.spec_from_file_location(
        "run_sheet", os.path.join(_REPO, "scripts", "run_sheet.py"))
    rs = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rs
    spec.loader.exec_module(rs)

    class Called(Exception):
        pass

    def fetch(api, key, *a, **k):
        raise Called(key == SECRET)

    monkeypatch.setenv("MAGNETS_API_KEY", SECRET)
    monkeypatch.setattr(rs, "fetch_plan", fetch)
    with pytest.raises(Called) as e:
        rs.main(["--date", "2026-12-15", "--api", "http://x",
                 "--out-dir", str(tmp_path), "--no-pdf"])
    assert e.value.args == (True,)


def test_check_after_catches_a_restart_and_an_empty_plan(capsys):
    ok = {"ok": True, "started": "t0"}
    sheet = "Twilight 01:12-08:03 UT. 19 visits, 6.3 h."
    assert rp.check_after(ok, ok, sheet) == 0
    assert rp.check_after(ok, {"ok": True, "started": "t1"}, sheet) == 1
    assert "restarted" in capsys.readouterr().err
    assert rp.check_after(ok, ok, "Twilight 01:12-08:03 UT. 0 visits, 0.0 h.") == 1
    assert "0 visits" in capsys.readouterr().err
    # a site that does not answer afterwards is not called a restart
    assert rp.check_after(ok, {"ok": False, "error": "timeout"}, sheet) == 0


def _load_package_script():
    spec = importlib.util.spec_from_file_location(
        "make_request_package", os.path.join(_REPO, "scripts", "make_request_package.py"))
    mrp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mrp
    spec.loader.exec_module(mrp)
    return mrp


def test_request_package_finds_the_key_in_the_credentials_file(
        monkeypatch, tmp_path, caplog):
    """A fresh tab with nothing exported: the key comes from the file, and
    the log says where it came from, never what it is."""
    mrp = _load_package_script()

    class Called(Exception):
        pass

    def fetch(api, key, *a, **k):
        raise Called(key == SECRET)

    monkeypatch.delenv("STUBBS_KEY", raising=False)
    monkeypatch.setenv("MAGNETS_API_KEY", "")   # an empty export, as in a new tab
    monkeypatch.setenv("MAGNETS_CREDENTIALS", write(tmp_path, json.dumps(GROUPS)))
    monkeypatch.setattr(mrp, "fetch_plan", fetch)
    caplog.set_level("INFO")
    with pytest.raises(Called) as e:
        mrp.main(["--date", "2026-12-15", "--api", "http://x",
                  "--meta", os.path.join(_REPO, "ref", "request_package_stubbs.yaml"),
                  "--out-dir", str(tmp_path), "--no-finders", "--no-compile"])
    assert e.value.args == (True,)
    assert "API key from" in caplog.text and SECRET not in caplog.text


def test_request_package_without_any_key_stops_and_says_where_it_looked(
        monkeypatch, tmp_path, caplog):
    mrp = _load_package_script()
    monkeypatch.delenv("STUBBS_KEY", raising=False)
    monkeypatch.delenv("MAGNETS_API_KEY", raising=False)
    monkeypatch.setenv("MAGNETS_CREDENTIALS", str(tmp_path / "missing"))
    rc = mrp.main(["--date", "2026-12-15", "--api", "http://x",
                   "--meta", os.path.join(_REPO, "ref", "request_package_stubbs.yaml"),
                   "--out-dir", str(tmp_path), "--no-finders", "--no-compile"])
    assert rc == 2 and "cannot read" in caplog.text
