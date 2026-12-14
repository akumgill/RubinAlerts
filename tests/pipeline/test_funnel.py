"""Stage ledger (core.funnel): survey split, drop reasons, history flags."""

import json

import pandas as pd
import pytest

from core import funnel
from core.funnel import FunnelLedger, surveys_of


def test_surveys_of_reads_brokers_then_ids():
    df = pd.DataFrame({
        'brokers_detected': ['Fink', 'Fink-ZTF', 'Fink,Fink-ZTF', '', '', ''],
        'broker': ['', '', '', 'ALeRCE-ZTF', '', ''],
        'diaObjectId': ['1', 'x', 'y', 'z', '171193975370678326', 'ZTF26abc'],
    })
    assert list(surveys_of(df)) == ['rubin', 'ztf', 'both', 'ztf', 'rubin', 'ztf']


def test_fink_does_not_match_fink_ztf():
    df = pd.DataFrame({'brokers_detected': ['Fink-ZTF,ALeRCE-ZTF']})
    assert surveys_of(df).iloc[0] == 'ztf'


def test_record_chains_input_and_counts_drops():
    led = FunnelLedger({'sky_mode': 'wide'})
    led.record('source', 10, survey='rubin', chain='rubin')
    kept = pd.DataFrame({'broker': ['Fink'] * 4})
    gone = pd.DataFrame({'broker': ['Fink'] * 6})
    e = led.record('cut', kept, chain='rubin', drops={'too faint': gone})
    assert e['in']['rubin'] == 10
    assert e['out']['rubin'] == 4
    assert e['drops']['too faint']['rubin'] == 6
    # a stage on another chain does not inherit this one's output
    e2 = led.record('ztf source', 5, survey='ztf', chain='ztf')
    assert e2['in'] is None


def test_ids_resolve_to_surveys_after_register():
    led = FunnelLedger()
    led.register(pd.DataFrame({'diaObjectId': ['111', 'ZTF26a'],
                               'brokers_detected': ['Fink', 'Fink-ZTF']}))
    c = led.counts(['111', 'ZTF26a', 'never-seen'])
    assert (c['rubin'], c['ztf'], c['unknown'], c['total']) == (1, 1, 1, 3)


def test_module_record_is_a_noop_without_a_ledger():
    funnel.discard()
    assert funnel.record('anything', 3) is None


def test_finish_writes_json_appends_history_and_flags_a_shift(tmp_path):
    hist = tmp_path / 'hist.jsonl'
    # Three past runs where the z cut kept half the Rubin objects
    for k in range(3):
        led = FunnelLedger({'sky_mode': 'wide', 'run_utc': f'past{k}'})
        led.record('z cut', {'rubin': 50}, inp={'rubin': 100}, chain='rubin')
        led.append_history(str(hist))
    funnel.start({'sky_mode': 'wide', 'run_utc': 'now'})
    funnel.record('z cut', {'rubin': 0}, inp={'rubin': 100}, chain='rubin')
    night = tmp_path / 'night'
    path = funnel.finish(str(night), history_path=str(hist))
    data = json.loads(open(path).read())
    assert data['stages'][0]['out']['rubin'] == 0
    assert any('z cut' in f and 'rubin' in f for f in data['meta']['flags'])
    assert len(funnel.load_history(str(hist))) == 4
    assert funnel.active() is None


def test_history_ignores_other_sky_modes(tmp_path):
    hist = tmp_path / 'hist.jsonl'
    led = FunnelLedger({'sky_mode': 'ddf', 'run_utc': 'old'})
    led.record('z cut', {'rubin': 90}, inp={'rubin': 100}, chain='rubin')
    led.append_history(str(hist))
    now = FunnelLedger({'sky_mode': 'wide', 'run_utc': 'now'})
    now.record('z cut', {'rubin': 10}, inp={'rubin': 100}, chain='rubin')
    assert now.compare_to_history(str(hist)) == []


def test_format_table_has_one_line_per_stage_plus_notes():
    led = FunnelLedger()
    led.record('a', {'rubin': 3, 'ztf': 2}, inp={'rubin': 5, 'ztf': 2},
               drops={'why': {'rubin': 2}}, note='hello')
    lines = led.format_table()
    assert len(lines) == 3  # header, stage, note
    assert '5>3' in lines[1] and 'why: 2/0' in lines[1]


def test_wide_selection_records_its_stages(monkeypatch):
    """select_wide_candidates writes one stage per cut, with drop reasons."""
    import run_tonight as rt
    funnel.start({'sky_mode': 'wide'})
    df = pd.DataFrame({
        'diaObjectId': ['1', '2', '3'], 'broker': ['Fink'] * 3,
        'ra': [150.0, 150.1, 150.2], 'dec': [2.0, 2.1, 2.2],
        'last_mjd': [61388.0] * 3, 'brightest_mag': [21.0, 23.5, 20.0],
        'sn_score': [0.9, 0.8, 0.7], 'z_tns': [float('nan')] * 3,
        'z_phot': [0.2, 0.2, 0.9], 'z_phot_err': [0.05, 0.05, 0.05],
    })
    rt.select_wide_candidates(df, 61389.0, days_back=30)
    stages = {s['stage']: s for s in funnel.active().stages}
    funnel.discard()
    bright = next(s for n, s in stages.items() if n.startswith('wide brightest'))
    assert bright['drops']['fainter']['rubin'] == 1
    zst = next(s for n, s in stages.items() if n.startswith('wide z <='))
    assert zst['out']['rubin'] == 1
    assert sum(d['rubin'] for k, d in zst['drops'].items()
               if k.startswith('photo-z')) == 1
