"""Cross-night target history (Pipeline queue item 9).

Two simulated nights, offline, tmp_path ledgers: night 1 is planned (the plan
charges only its own per-run ledger), then recorded from an observation log
into the persistent history; night 2 sees that history, annotates the
candidates and excludes the satisfied target. Nothing here contacts the site.
"""

import json
import math
import sys

import numpy as np
import pandas as pd
import pytest

from orchestrator.models import Target
from orchestrator.night_history import (
    annotate_candidates, load_candidate_table, load_observation_records,
    record_night, science_records,
)
from orchestrator.target_ledger import TargetLedger

D1, D2 = '2026-12-15', '2026-12-16'
PEAK = 61389.0            # MJD of 2026-12-15 00:00 UT
OBS1 = 61390.10           # ~02:24 UT on Dec 16: the night of Dec 15
ARCSEC = 1.0 / 3600.0

ALLOC = ("semester: 2026B\n"
         "default_program: default\n"
         "programs:\n"
         "  - program: default\n"
         "    pi: test\n"
         "    allocated_hours: {dark: 100.0, grey: 100.0, bright: 100.0}\n")


def _cands(night_mjd, aa_name='SN2026aa', aa_dra=0.0, bb_ddec=0.0):
    """Candidates.csv rows: aa is bright (10-min ETC floor), bb faint (~37
    min dark), cc never observed."""
    return pd.DataFrame({
        'object_id': [aa_name, 'SN2026bb', 'SN2026cc'],
        'diaObjectId': [170000000000001, 170000000000002, 170000000000003],
        'ztf_oid': ['ZTF26aaaaaaa', None, None],
        'tns_name': ['SN 2026aa', 'SN 2026bb', None],
        'ra': [75.0 + aa_dra, 80.0, 70.0],
        'dec': [-30.0, -25.0 + bb_ddec, -35.0],
        'merit': [0.9, 0.8, 0.7],
        'peak_mag': [19.0, 23.5, 20.0],
        'peak_mjd': [PEAK, PEAK, PEAK],
        'delta_t': [night_mjd - PEAK] * 3,
        'redshift': [np.nan, np.nan, np.nan],
        'z_best': [0.05, 0.10, 0.07],
    })


def _obs_log():
    """Night-1 records, as the site export (GET /v1/observations?night=)."""
    def rec(fn, obj, ra, dec, exp, mjd, utc):
        return {'filename': fn, 'object_name_raw': obj, 'ra': ra, 'dec': dec,
                'exptime_s': exp, 'mjd': mjd, 'utc_start': utc,
                'instrument': 'LLAMAS', 'program': 'default'}
    off = 5 * ARCSEC          # telescope pointing 5" from the catalogue
    return {'night_stamp': 'ut20261216', 'observations': [
        rec('l0001.fits', 'SN2026aa', 75.0 + off, -30.0, 200, OBS1, '2026-12-16T02:24:00'),
        rec('l0002.fits', 'SN2026aa', 75.0 + off, -30.0, 200, OBS1 + 0.003, '2026-12-16T02:28:20'),
        rec('l0003.fits', 'SN2026aa', 75.0 + off, -30.0, 200, OBS1 + 0.006, '2026-12-16T02:32:40'),
        # the same exposure written twice (one file per camera)
        rec('l0003b.fits', 'SN2026aa', 75.0 + off, -30.0, 200, OBS1 + 0.006, '2026-12-16T02:32:40'),
        rec('l0004.fits', 'SN2026aa arc', 75.0 + off, -30.0, 30, OBS1 + 0.01, '2026-12-16T02:38:00'),
        rec('l0005.fits', 'SN2026bb', 80.0, -25.0, 300, OBS1 + 0.05, '2026-12-16T03:36:00'),
        rec('l0006.fits', 'LTT 1020', 28.7, -27.5, 60, OBS1 - 0.05, '2026-12-16T01:12:00'),
    ]}


def _plan(date, csv, out_dir, history, alloc):
    from orchestrator.run_nightly import run_nightly
    return run_nightly(date=date, candidates_path=str(csv),
                       allocations_path=str(alloc), moon_phase='dark',
                       output_dir=str(out_dir), from_rubinalerts=True,
                       history_ledger_path=str(history))


@pytest.fixture
def setup(tmp_path):
    alloc = tmp_path / 'alloc.yaml'
    alloc.write_text(ALLOC)
    return tmp_path, alloc, tmp_path / 'nights' / 'target_ledger.json'


# ---------------------------------------------------------------------------
# Two nights end to end
# ---------------------------------------------------------------------------

def test_two_nights_plan_record_annotate_exclude(setup):
    tmp, alloc, H = setup

    # Night 1: plan (twice) against an empty history.
    n1 = tmp / 'n1'
    n1.mkdir()
    csv1 = n1 / 'candidates.csv'
    _cands(PEAK + 0.5).to_csv(csv1, index=False)
    p1 = _plan(D1, csv1, n1 / 'llamas', H, alloc)
    assert 'SN2026aa' in [e.target.name for e in p1.scheduled]
    _plan(D1, csv1, n1 / 'llamas', H, alloc)
    # The plan charged only its own copy; the history is never charged.
    assert not H.exists()
    assert (n1 / 'llamas' / 'target_ledger.json').exists()

    # After the night: record what was taken.
    log = tmp / 'obs_d1.json'
    log.write_text(json.dumps(_obs_log()))
    ledger = TargetLedger.load(str(H))
    res = record_night(D1, load_observation_records(str(log)),
                       load_candidate_table(str(csv1)), ledger)
    charges = {c['target']: c for c in res['charges']}
    assert charges['SN2026aa']['minutes'] == pytest.approx(10.0)   # 3 x 200 s
    assert charges['SN2026aa']['phase'] == 'peak'
    assert charges['SN2026bb']['minutes'] == pytest.approx(5.0)
    assert [u['object'] for u in res['unassociated']] == ['LTT 1020']
    assert {why for _, why in res['dropped']} == {
        'calibration frame', 'duplicate file of one exposure'}
    assert H.exists()

    # Night 2: aa renamed by the pipeline and 1" off; bb 3" off (name match).
    n2 = tmp / 'n2'
    n2.mkdir()
    night2 = PEAK + 1.5
    c2 = _cands(night2, aa_name='170000000000001', aa_dra=1 * ARCSEC,
                bb_ddec=3 * ARCSEC)
    ann = annotate_candidates(c2, TargetLedger.load(str(H)), night_mjd=night2,
                              moon_phase='dark').set_index('object_id')
    aa, bb, cc = (ann.loc['170000000000001'], ann.loc['SN2026bb'],
                  ann.loc['SN2026cc'])
    assert aa['ledger_n_epochs'] == 1 and bb['ledger_n_epochs'] == 1
    assert cc['ledger_n_epochs'] == 0
    assert aa['ledger_last_obs_mjd'] == pytest.approx(OBS1 + 0.003, abs=0.01)
    assert aa['ledger_min_peak'] == pytest.approx(10.0)
    assert aa['ledger_min_rising'] == 0.0
    assert bb['ledger_min_peak'] == pytest.approx(5.0)
    assert bool(aa['observed_recently']) and bool(bb['observed_recently'])
    assert not bool(cc['observed_recently'])
    assert aa['ledger_phase'] == 'peak'
    assert bool(aa['ledger_satisfied'])            # 10 of 10 min at peak
    assert not bool(bb['ledger_satisfied'])        # 5 of ~37 min
    assert not bool(cc['ledger_satisfied'])

    csv2 = n2 / 'candidates.csv'
    ann.reset_index().to_csv(csv2, index=False)
    before = H.read_bytes()
    p2 = _plan(D2, csv2, n2 / 'llamas', H, alloc)
    completed = [t.name for t in p2.completed]
    scheduled = {e.target.name: e for e in p2.scheduled}
    # The annotation and the orchestrator agree on who is done.
    assert completed == ['170000000000001']
    assert '170000000000001' not in scheduled
    # bb gets only its remaining time.
    bb_t = scheduled['SN2026bb'].target
    assert bb_t.cumulative_minutes == pytest.approx(5.0)
    assert bb_t.exposure_minutes == pytest.approx(
        bb['ledger_required_min'] - 5.0)
    assert H.read_bytes() == before


def test_record_night_is_idempotent_and_nights_accumulate(setup):
    tmp, _, H = setup
    csv = tmp / 'c.csv'
    _cands(PEAK + 0.5).to_csv(csv, index=False)
    cands = load_candidate_table(str(csv))
    recs = _obs_log()['observations']

    ledger = TargetLedger.load(str(H))
    record_night(D1, recs, cands, ledger)
    first = H.read_text()
    record_night(D1, recs, cands, TargetLedger.load(str(H)))
    again = TargetLedger.load(str(H))
    aa = Target(name='SN2026aa', ra_deg=75.0, dec_deg=-30.0)
    assert again.cumulative_seconds(aa) == pytest.approx(600.0)
    assert len(again.entries) == len(json.loads(first)['entries']) == 2

    # A second night (aa at peak again, 2 x 200 s) adds an epoch.
    recs2 = [dict(r, mjd=r['mjd'] + 1.0) for r in recs[:2]]
    record_night(D2, recs2, cands, again)
    ent = again.lookup(aa)
    assert again.cumulative_seconds(aa, phase='peak') == pytest.approx(1000.0)
    assert sorted(ent.nights_observed) == [D1, D2]
    ann = annotate_candidates(_cands(PEAK + 2.5), again,
                              night_mjd=PEAK + 2.5).set_index('object_id')
    assert ann.loc['SN2026aa', 'ledger_n_epochs'] == 2

    # Recording a night as empty removes it.
    record_night(D2, [], cands, again)
    assert again.cumulative_seconds(aa) == pytest.approx(600.0)
    assert sorted(again.lookup(aa).nights_observed) == [D1]


def test_record_night_replaces_projected_charges_for_that_date(setup):
    """A legacy single-file ledger holding the night's schedule charges ends
    up with the observed time only."""
    tmp, _, H = setup
    csv = tmp / 'c.csv'
    _cands(PEAK + 0.5).to_csv(csv, index=False)
    ledger = TargetLedger.load(str(H))
    aa = Target(name='SN2026aa', ra_deg=75.0, dec_deg=-30.0)
    ledger.charge(aa, 45 * 60.0, D1, phase='peak')
    record_night(D1, _obs_log()['observations'],
                 load_candidate_table(str(csv)), ledger)
    assert ledger.cumulative_seconds(aa, phase='peak') == pytest.approx(600.0)
    assert {c['type'] for c in ledger.lookup(aa).charge_log} == {'observed'}
    # reconcile-target after a recorded night trues up, it does not add.
    assert ledger.reconcile(aa, 600.0, D1) == 0.0


def test_dry_run_writes_nothing(setup):
    tmp, _, H = setup
    csv = tmp / 'c.csv'
    _cands(PEAK + 0.5).to_csv(csv, index=False)
    res = record_night(D1, _obs_log()['observations'],
                       load_candidate_table(str(csv)), TargetLedger.load(str(H)),
                       dry_run=True)
    assert len(res['charges']) == 2
    assert not H.exists()


# ---------------------------------------------------------------------------
# Inputs: site export, CSV log, FITS directory
# ---------------------------------------------------------------------------

def test_loaders_json_list_csv_fits(tmp_path):
    data = _obs_log()
    j = tmp_path / 'a.json'
    j.write_text(json.dumps(data))
    assert len(load_observation_records(str(j))) == 7
    jl = tmp_path / 'b.json'
    jl.write_text(json.dumps(data['observations']))
    assert len(load_observation_records(str(jl))) == 7
    c = tmp_path / 'log.csv'
    pd.DataFrame(data['observations']).to_csv(c, index=False)
    recs = load_observation_records(str(c))
    assert recs[0]['exptime_s'] == 200 and recs[0]['object_name_raw'] == 'SN2026aa'

    from astropy.io import fits
    d = tmp_path / 'fits'
    d.mkdir()
    for i, (obj, exp) in enumerate([('SN2026aa', 300.0), ('Flat', 5.0)]):
        h = fits.Header()
        h['OBJECT'], h['RA'], h['DEC'] = obj, 75.0, -30.0
        h['DATE-OBS'], h['EXPTIME'] = f'2026-12-16T02:{10 + i}:00', exp
        fits.PrimaryHDU(header=h).writeto(d / f'f{i}.fits')
    recs = load_observation_records(str(d))
    assert len(recs) == 2
    science, dropped = science_records(recs)
    assert [r['object_name_raw'] for r in science] == ['SN2026aa']
    assert science[0]['mjd'] == pytest.approx(61390.09, abs=0.01)


def test_association_by_name_when_pointing_is_missing(tmp_path):
    csv = tmp_path / 'c.csv'
    _cands(PEAK).to_csv(csv, index=False)
    recs = [{'filename': 'x.fits', 'object_name_raw': 'sn 2026BB',
             'ra': None, 'dec': None, 'exptime_s': 120, 'mjd': OBS1}]
    res = record_night(D1, recs, load_candidate_table(str(csv)),
                       TargetLedger.load(str(tmp_path / 'h.json')))
    assert res['associated'][0]['method'] == 'name'
    assert res['charges'][0]['target'] == 'SN2026bb'


# ---------------------------------------------------------------------------
# Ranking hooks: top-N load, V(z), defaults, CLI
# ---------------------------------------------------------------------------

def test_top_n_load_skips_satisfied(tmp_path):
    from orchestrator.normalize import load_from_rubinalerts
    df = _cands(PEAK)
    df['ledger_satisfied'] = [True, False, False]
    csv = tmp_path / 'c.csv'
    df.to_csv(csv, index=False)
    names = [t.name for t in load_from_rubinalerts(str(csv), max_targets=2)]
    assert names == ['SN2026bb', 'SN2026cc']


def test_annotate_with_empty_ledger(tmp_path):
    ann = annotate_candidates(_cands(PEAK), TargetLedger.load(
        str(tmp_path / 'none.json')), night_mjd=PEAK)
    assert (ann['ledger_n_epochs'] == 0).all()
    assert not ann['ledger_satisfied'].any()
    assert not ann['observed_recently'].any()
    assert ann['ledger_last_obs_mjd'].isna().all()


def test_recorded_redshifts_feed_vz_counts(setup):
    from core.magellan_planning import ledger_redshift_counts
    tmp, _, H = setup
    csv = tmp / 'c.csv'
    _cands(PEAK + 0.5).to_csv(csv, index=False)
    record_night(D1, _obs_log()['observations'],
                 load_candidate_table(str(csv)), TargetLedger.load(str(H)))
    assert ledger_redshift_counts(str(H)).sum() == 2      # z 0.05 and 0.10


def test_default_ledger_path(monkeypatch, tmp_path):
    from config import default_target_ledger_path, ScoreConfig
    monkeypatch.delenv('RUBINALERTS_TARGET_LEDGER', raising=False)
    p = default_target_ledger_path()
    assert p.endswith('nights/target_ledger.json') and p.startswith('/')
    monkeypatch.setenv('RUBINALERTS_TARGET_LEDGER', str(tmp_path / 'x.json'))
    assert default_target_ledger_path() == str(tmp_path / 'x.json')
    assert ScoreConfig().ledger_path == str(tmp_path / 'x.json')


def test_cli_record_night_and_ledger(setup, monkeypatch, capsys):
    from orchestrator import cli
    tmp, _, H = setup
    csv = tmp / 'c.csv'
    _cands(PEAK + 0.5).to_csv(csv, index=False)
    log = tmp / 'obs.csv'
    pd.DataFrame(_obs_log()['observations']).to_csv(log, index=False)
    monkeypatch.setenv('RUBINALERTS_TARGET_LEDGER', str(H))
    monkeypatch.setattr(sys, 'argv', [
        'orchestrator', 'record-night', '--date', D1,
        '--observations', str(log), '--candidates', str(csv)])
    cli.main()
    out = capsys.readouterr().out
    assert 'SN2026aa' in out and 'LTT 1020' in out
    assert TargetLedger.load(str(H)).cumulative_seconds(
        Target(name='SN2026aa', ra_deg=75.0, dec_deg=-30.0)) == 600.0

    monkeypatch.setattr(sys, 'argv', ['orchestrator', 'ledger'])
    cli.main()
    assert 'SN2026aa' in capsys.readouterr().out


def test_llamas_obslog_export_is_read_and_associated_by_name(tmp_path):
    """The LLAMAS GUI's ObsLog CSV ("Operating LLAMAS" v1.1.0) has no
    coordinates: records associate by catalogue name, including an 18-digit
    Rubin diaObjectId that must not be read as a float. A quick-look copy
    collapses into its exposure, a difference image and a 'sky' frame are not
    science, FAST frames are centering, and a start just before UT midnight
    keeps the previous date though the file was written after it."""
    cands = pd.DataFrame({
        'object_id': ['SN2026aa', 'rubin1'],
        'diaObjectId': [np.nan, '171264332324667429'],
        'tns_name': ['SN 2026aa', None],
        'ra': [75.0, 80.0], 'dec': [-30.0, -25.0],
        'peak_mag': [19.0, 22.0], 'peak_mjd': [PEAK, PEAK],
        'delta_t': [1.0, 1.0], 'redshift': [np.nan, np.nan],
        'z_best': [0.05, 0.3]})
    cpath = tmp_path / 'cands.csv'
    cands.to_csv(cpath, index=False)
    d = '/home/llamas-admin/images/20261215_16/'
    log = pd.DataFrame({
        'Filename': [d + 'LLAMAS_2026-12-16_00-01-30.2_SCI01_mef.fits',
                     d + 'LLAMAS_2026-12-16_00-01-30.2_SCI01_mef_white.fits',
                     d + 'LLAMAS_2026-12-15_23-50-10.0_SCI00_mef.fits',
                     d + 'LLAMAS_2026-12-16_00-30-00.0_SCI02_mef.fits',
                     d + 'LLAMAS_2026-12-16_00-30-00.0_SCI02_diff.fits',
                     d + 'LLAMAS_2026-12-16_00-40-00.0_SCI03_mef.fits'],
        'Object': ['SN2026aa', 'SN2026aa', 'SN2026aa', '171264332324667429',
                   '171264332324667429', 'sky'],
        'Req.expo.time': [200.0, 200.0, 10.0, 600.0, 600.0, 600.0],
        'UTC': ['23:57:10', '23:57:10', '23:49:50', '00:19:00', '00:19:00',
                '00:29:00'],
        'Airmass': [1.1, 1.1, 1.1, 1.3, 1.3, 1.3],
        'Readout': ['SLOW', 'SLOW', 'FAST', 'SLOW', 'SLOW', 'SLOW'],
        'Comment (max. 45 chars)': ['', '', 'centering', '', '', 'sky background']})
    lpath = tmp_path / 'obslog.csv'
    log.to_csv(lpath, index=False)
    recs = load_observation_records(str(lpath))
    assert len(recs) == 5                                # diff image skipped
    assert recs[0]['utc_start'] == '2026-12-15T23:57:10'  # rolled back a day
    assert recs[1]['filename'] == 'LLAMAS_2026-12-16_00-01-30.2_SCI01_mef.fits'
    science, dropped = science_records(recs)
    assert sorted(r['object_name_raw'] for r in science) == [
        '171264332324667429', 'SN2026aa']
    res = record_night(D1, recs, load_candidate_table(str(cpath)),
                       TargetLedger.load(str(tmp_path / 'h.json')))
    got = {c['target']: c['minutes'] for c in res['charges']}
    assert got == {'SN2026aa': pytest.approx(200 / 60.0),
                   'rubin1': pytest.approx(10.0)}
