#!/usr/bin/env python
"""Vetting sheet: one page per target to judge by eye before it goes on sky.

Each page shows the pipeline's light-curve plot, a Legacy Survey DR10
cutout (60" across, transient at the crosshair, the associated host circled
when the host lookup found one) and the numbers the ranking used: redshift
and its source, host match, peak and phase, fit and template verdicts, score.

    python scripts/vet_targets.py --night-dir nights/dec15_main/ut20261215
    python scripts/vet_targets.py --night-dir ... --all-surveys --top 30

By default it covers the Rubin targets in the LLAMAS timeline. Writes
vet_<night>.pdf into the night directory.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrator.finders import _latex_ok, _tex_escape, _get  # noqa: E402

STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'mplstyle.txt')
HOST_CACHE = os.path.expanduser('~/.cache/RubinAlerts/host_photoz.json')
FOV = 60.0  # arcsec


def _scheduled(night_dir):
    tl = glob.glob(os.path.join(night_dir, 'llamas', 'LLAMAS_*_timeline.txt'))
    if not tl:
        return []
    names = []
    for line in open(tl[0]):
        m = re.match(r'\s*\d+\s+(\S+)\s+(\d\d:\d\d)', line)
        if m:
            names.append((m.group(1), m.group(2)))
    return names


def _cutout(ra, dec):
    import io
    import urllib.parse
    from PIL import Image
    pix = 0.262
    q = urllib.parse.urlencode({'ra': f'{ra:.6f}', 'dec': f'{dec:.6f}',
                                'layer': 'ls-dr10', 'pixscale': pix,
                                'size': int(FOV / pix)})
    data = _get(f'https://www.legacysurvey.org/viewer/cutout.jpg?{q}')
    if not data:
        return None
    img = np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))
    return img if img.std() > 2.0 else None


def _is_rubin(b):
    return 'Fink' in str(b).split(',')


def _fmt(v, f='{:.2f}', none='-'):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return none if v in (None, '') or (isinstance(v, float) and np.isnan(v)) else str(v)
    return none if not np.isfinite(v) else f.format(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--night-dir', required=True)
    ap.add_argument('--all-surveys', action='store_true',
                    help='include ZTF targets, not only Rubin')
    ap.add_argument('--top', type=int, default=None,
                    help='rank-ordered top N of candidates.csv instead of the timeline')
    ap.add_argument('--names', default=None,
                    help='comma-separated target names in order (TNS name with '
                         'or without the space, ZTF id or Rubin diaObjectId), '
                         'e.g. the staged site plan; implies --all-surveys')
    ap.add_argument('--out', default=None, help='PDF path (default in night dir)')
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Circle

    cands = pd.read_csv(os.path.join(args.night_dir, 'candidates.csv'),
                        dtype={'diaObjectId': str, 'object_id': str})
    cands['object_id'] = cands['object_id'].astype(str).str.strip()
    if args.names:
        want = [n.strip() for n in args.names.split(',') if n.strip()]
        key = lambda v: str(v).replace(' ', '').upper()
        idx = {}
        for i, r in cands.iterrows():
            for col in ('tns_name', 'ztf_oid', 'diaObjectId', 'object_id'):
                v = r.get(col)
                if isinstance(v, str) and v.strip() and v.lower() != 'nan':
                    idx.setdefault(key(v), i)
        hit = [idx[key(n)] for n in want if key(n) in idx]
        missing = [n for n in want if key(n) not in idx]
        if missing:
            print('not in candidates.csv:', ', '.join(missing))
        rows = cands.loc[hit]
        slots = {n: '' for n in rows['object_id']}
        args.all_surveys = True
    elif args.top:
        sort_col = 'score_rate' if 'score_rate' in cands else 'merit_rate'
        rows = cands.sort_values(sort_col, ascending=False).head(args.top)
        slots = {n: '' for n in rows['object_id']}
    else:
        sched = _scheduled(args.night_dir)
        slots = dict(sched)
        rows = cands[cands['object_id'].isin(slots)].copy()
        order = {n: i for i, (n, _) in enumerate(sched)}
        rows = rows.sort_values('object_id', key=lambda s: s.map(order))
    if not args.all_surveys:
        rows = rows[rows['brokers_detected'].map(_is_rubin)]
    if rows.empty:
        print('No targets to vet.')
        return 1

    hosts = json.load(open(HOST_CACHE)) if os.path.exists(HOST_CACHE) else {}
    night = os.path.basename(os.path.normpath(args.night_dir))
    out = args.out or os.path.join(args.night_dir, f'vet_{night}.pdf')

    with plt.style.context(STYLE if os.path.exists(STYLE) else 'default'):
        if not _latex_ok():
            plt.rcParams['text.usetex'] = False
        esc = _tex_escape if plt.rcParams['text.usetex'] else (lambda s: s)
        with PdfPages(out) as pdf:
            for _, r in rows.iterrows():
                did = str(r['diaObjectId'])
                fig = plt.figure(figsize=(13, 5.2))
                ax_lc = fig.add_axes([0.02, 0.05, 0.52, 0.88])
                ax_im = fig.add_axes([0.55, 0.12, 0.2, 0.76])
                ax_tx = fig.add_axes([0.77, 0.05, 0.22, 0.9])
                for a in (ax_lc, ax_tx):
                    a.axis('off')

                png = os.path.join(args.night_dir, 'lightcurves', f'{did[-12:]}.png')
                if os.path.exists(png):
                    ax_lc.imshow(plt.imread(png))
                else:
                    ax_lc.text(0.5, 0.5, 'no light-curve plot', ha='center')

                ra, dec = float(r['ra']), float(r['dec'])
                img = _cutout(ra, dec)
                h = FOV / 2
                if img is not None:
                    ax_im.imshow(img, extent=[h, -h, -h, h], origin='upper')
                    for x0, x1, y0, y1 in ((2, 6, 0, 0), (-2, -6, 0, 0),
                                           (0, 0, 2, 6), (0, 0, -2, -6)):
                        ax_im.plot([x0, x1], [y0, y1], color='red', lw=1.2)
                    host = hosts.get(f'{ra:.5f},{dec:+.5f}', {})
                    if 'host_ra' in host:
                        dx = (host['host_ra'] - ra) * 3600 * np.cos(np.radians(dec))
                        dy = (host['host_dec'] - dec) * 3600
                        ax_im.add_patch(Circle((dx, dy), 2.5, fill=False,
                                               ec='cyan', lw=1.2))
                    ax_im.set_xlim(h, -h)
                    ax_im.set_ylim(-h, h)
                else:
                    ax_im.text(0, 0, 'no LS DR10 image', ha='center', color='k')
                ax_im.set_title(esc('LS DR10, 60" (N up, E left)'), fontsize=8)
                ax_im.tick_params(labelsize=7)

                hst = hosts.get(f'{ra:.5f},{dec:+.5f}', {})
                lines = [
                    ('object', r.get('object_id')),
                    ('survey', 'Rubin' if _is_rubin(r['brokers_detected']) else 'ZTF'),
                    ('slot (UT)', slots.get(r['object_id'], '') or '-'),
                    ('score rank', _fmt(r.get('score_rank'), '{:.0f}')),
                    ('redshift', f"{_fmt(r.get('redshift'), '{:.3f}')} ({r.get('z_source', '')})"),
                    ('host', f"{hst.get('status', '-')} {hst.get('host_type', '')} "
                             f"sep {_fmt(hst.get('host_sep_arcsec'), '{:.1f}')}\""),
                    ('host photo-z', f"{_fmt(hst.get('z_phot'), '{:.3f}')} +- "
                                     f"{_fmt(hst.get('z_phot_err'), '{:.3f}')}"),
                    ('peak', f"{_fmt(r.get('peak_mag'))} {r.get('peak_band', '')}, "
                             f"dt {_fmt(r.get('delta_t'), '{:+.1f}')} d"),
                    ('fit', f"{r.get('fit_method', '')}"),
                    ('SALT x1, c', f"{_fmt(r.get('salt_x1'))}, {_fmt(r.get('salt_c'))}"),
                    ('SALT chi2/dof', _fmt(r.get('salt_chi2_dof'), '{:.1f}')),
                    ('template', f"{r.get('template_best', '-')} "
                                 f"(margin {_fmt(r.get('template_margin'), '{:.1f}')})"),
                    ('SN score', _fmt(r.get('sn_score'))),
                    ('TNS', f"{r.get('tns_name', '') if pd.notna(r.get('tns_name')) else '-'} "
                            f"{r.get('tns_type', '') if pd.notna(r.get('tns_type')) else ''}"),
                    ('V(z), U, P', f"{_fmt(r.get('v_z'))}, {_fmt(r.get('u_urgency'))}, "
                                   f"{_fmt(r.get('p_usable'))}"),
                ]
                y = 0.98
                for k, v in lines:
                    ax_tx.text(0.0, y, esc(k), fontsize=8, va='top', weight='bold')
                    ax_tx.text(0.42, y, esc(str(v)), fontsize=8, va='top')
                    y -= 0.058
                ax_tx.text(0.0, y - 0.03, esc('verdict:  keep / drop / unsure'),
                           fontsize=9, va='top')
                pdf.savefig(fig)
                plt.close(fig)
    print(f'{len(rows)} targets -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
