#!/usr/bin/env python
"""Print the selection funnel across pipeline runs.

Each run of run_tonight.py appends its stage ledger to
nights/funnel_history.jsonl (see core/funnel.py). This prints one row per run
and one column per stage, so a stage whose output drifts is easy to spot.

    python scripts/funnel_history.py                 # Rubin out-counts, wide mode
    python scripts/funnel_history.py --survey ztf
    python scripts/funnel_history.py --stage "wide z" --last 20
    python scripts/funnel_history.py --run -1         # full table of the latest run
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.funnel import DEFAULT_HISTORY, FunnelLedger, load_history  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--history', default=DEFAULT_HISTORY)
    ap.add_argument('--sky-mode', default='wide')
    ap.add_argument('--survey', default='rubin',
                    choices=['rubin', 'ztf', 'both', 'total'])
    ap.add_argument('--stage', default=None,
                    help='only stages whose name contains this text')
    ap.add_argument('--last', type=int, default=15, help='number of runs')
    ap.add_argument('--run', type=int, default=None,
                    help='print the full funnel table of one run (index, -1 = latest)')
    args = ap.parse_args(argv)

    runs = [r for r in load_history(args.history)
            if r.get('meta', {}).get('sky_mode') == args.sky_mode]
    if not runs:
        print(f"No {args.sky_mode} runs in {args.history}")
        return 1

    if args.run is not None:
        r = runs[args.run]
        led = FunnelLedger(r['meta'])
        led.stages = r['stages']
        m = r['meta']
        print(f"run {m.get('run_utc')}  night {m.get('obs_date')}  "
              f"commit {m.get('commit')}  {m.get('argv', '')}")
        print('\n'.join(led.format_table()))
        for f in m.get('flags', []):
            print(f"FLAG: {f}")
        return 0

    runs = runs[-args.last:]
    stages = []
    for r in runs:
        for s in r['stages']:
            if s['stage'] not in stages and (
                    args.stage is None or args.stage in s['stage']):
                stages.append(s['stage'])
    width = 9
    print(f"{args.survey} objects out of each stage (last {len(runs)} "
          f"{args.sky_mode} runs)\n")
    for k, name in enumerate(stages):
        print(f"  [{k:2d}] {name}")
    print()
    print(f"{'run (UTC)':20s} {'night':10s} " +
          ' '.join(f"{'[' + str(k) + ']':>{width}s}" for k in range(len(stages))))
    for r in runs:
        by = {s['stage']: s for s in r['stages']}
        cells = []
        for name in stages:
            s = by.get(name)
            cells.append(f"{s['out'][args.survey]:>{width}d}" if s else f"{'-':>{width}s}")
        m = r['meta']
        flag = '  *' if m.get('flags') else ''
        print(f"{str(m.get('run_utc', ''))[:19]:20s} {str(m.get('obs_date', ''))[:10]:10s} "
              + ' '.join(cells) + flag)
    print("\n* = the run flagged a stage shift (see --run)")
    return 0


if __name__ == '__main__':
    sys.exit(main())
