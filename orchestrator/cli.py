"""Command-line interface for the LLAMAS observing plan generator.

Subcommands:
    plan          — Generate observing plan from target CSV (original behavior)
    run-nightly   — Full nightly run with time accounting and prioritization
    reconcile     — Post-night time reconciliation
    record-night  — Write a night's observed time into the cross-night ledger
    reconcile-target, ledger, fields
"""

import argparse
import logging
import math
import sys
from pathlib import Path

from astropy.time import Time

from .config import LLAMAS_CONFIG
from .normalize import (
    load_targets_csv, load_from_rubinalerts, estimate_llamas_exposure,
)
from .planner import calculate_twilight, compute_observability, create_schedule
from .output import (write_timeline, write_catalog, write_gui_catalog,
                     write_summary)

logger = logging.getLogger(__name__)


def _default_state_path(output_dir: str) -> str:
    """Canonical location of the time-accounting state file.

    Single convention shared by ``run-nightly`` and ``reconcile``: the state
    JSON always lives at ``<output_dir>/time_accounting.json``. (W11 places its
    per-target ledger beside it using ``_default_ledger_path``.)
    """
    return str(Path(output_dir) / 'time_accounting.json')


def _default_ledger_path(output_dir: str) -> str:
    """Canonical location of the per-target integration ledger (W11).

    Lives beside the time-accounting state file at
    ``<output_dir>/target_ledger.json`` so a night's per-target cumulative
    integration persists alongside the per-program budgets.
    """
    return str(Path(output_dir) / 'target_ledger.json')


def _history_ledger_path(arg) -> str:
    """The cross-night ledger of observed time: ``arg``, else the configured
    default (nights/target_ledger.json, RUBINALERTS_TARGET_LEDGER overrides).
    'none' -> '' (no history)."""
    if arg is not None and str(arg).strip().lower() in ('', 'none'):
        return ''
    if arg:
        return str(arg)
    from config import default_target_ledger_path
    return default_target_ledger_path()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s %(name)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )


def _print_plan(plan, date, moon_phase, out_dir):
    """Print plan summary to stdout."""
    print(f"\n{'=' * 60}")
    print(f"LLAMAS Observing Plan: {date} ({moon_phase} moon)")
    print(f"{'=' * 60}")
    print(f"Twilight: {plan.evening_twilight.iso[11:16]} - "
          f"{plan.morning_twilight.iso[11:16]} UT "
          f"({plan.night_duration_hours:.1f} hrs)")
    print(f"Scheduled: {len(plan.scheduled)} targets, "
          f"{plan.scheduled_minutes:.0f} min, "
          f"{plan.efficiency * 100:.0f}% efficiency")
    if plan.backup:
        print(f"Backup: {len(plan.backup)} targets")
    print()

    for i, entry in enumerate(plan.scheduled, 1):
        start_str = entry.start.datetime.strftime('%H:%M')
        end_str = entry.end.datetime.strftime('%H:%M')
        print(f"  {i:2d}. {start_str}-{end_str} {entry.target.name:<16} "
              f"P{entry.target.priority} {entry.exp_str:<10} AM={entry.airmass:.2f}")

    print(f"\nOutputs in: {Path(out_dir).resolve()}")


def cmd_plan(args):
    """Original plan command: generate observing plan from target CSV."""
    _setup_logging(args.verbose)

    # 1. Load targets
    if args.from_rubinalerts:
        targets = load_from_rubinalerts(args.targets)
    else:
        try:
            night_mjd = Time(args.date).mjd
        except Exception:
            night_mjd = float('nan')
        targets = load_targets_csv(args.targets, night_mjd=night_mjd)

    if not targets:
        logger.error("No targets loaded. Exiting.")
        sys.exit(1)

    # 2. Estimate exposures for targets missing them
    for t in targets:
        if not math.isfinite(t.exposure_minutes):
            exp_min, moon_c = estimate_llamas_exposure(
                t.redshift, t.mag, args.moon, delta_t=t.delta_t
            )
            t.exposure_minutes = exp_min
            if t.moon_constraint == 'any':
                t.moon_constraint = moon_c

    # 3. Calculate twilight
    evening, morning = calculate_twilight(args.date)

    # 4. Compute observability
    observable = compute_observability(targets, evening, morning)
    if not observable:
        logger.error("No targets observable. Exiting.")
        sys.exit(1)

    # 5. Create schedule
    plan = create_schedule(
        observable, evening, morning,
        moon_phase=args.moon,
        standards_path=args.standards,
    )

    # 6. Write outputs
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_tag = args.date.replace('-', '')
    write_timeline(plan, str(out_dir / f'LLAMAS_{date_tag}_timeline.txt'))
    write_catalog(plan, str(out_dir / f'LLAMAS_{date_tag}_catalog.txt'))
    write_gui_catalog(plan, str(out_dir / f'LLAMAS_{date_tag}_llamas.csv'))
    write_summary(plan, str(out_dir / f'LLAMAS_{date_tag}_summary.txt'))

    _print_plan(plan, args.date, args.moon, args.output_dir)


def cmd_run_nightly(args):
    """Full nightly run with time accounting and prioritization."""
    _setup_logging(args.verbose)

    from .run_nightly import run_nightly

    ledger_path = args.target_ledger or _default_ledger_path(args.output_dir)
    history_path = _history_ledger_path(args.history_ledger) or None

    plan = run_nightly(
        date=args.date,
        candidates_path=args.candidates,
        allocations_path=args.allocations,
        moon_phase=args.moon,
        output_dir=args.output_dir,
        standards_path=args.standards,
        from_rubinalerts=not args.csv_format,
        target_ledger_path=ledger_path,
        nights_path=args.nights,
        history_ledger_path=history_path,
    )

    if plan.completed:
        print(f"\nCompleted (excluded — sufficient integration): "
              f"{len(plan.completed)}")
        for t in plan.completed:
            print(f"  {t.name} ({t.completeness_fraction * 100:.0f}% done)")

    if plan.scheduled:
        _print_plan(plan, args.date, args.moon, args.output_dir)

        # Print budget summary
        from .accounting import TimeAccountant
        state_path = _default_state_path(args.output_dir)
        accountant = TimeAccountant.from_yaml(args.allocations, state_path=state_path)
        print("\nTime Budget:")
        for prog, info in accountant.summary().items():
            used = sum(info['used'].values())
            alloc = sum(info['allocated'].values())
            print(f"  {prog}: {used:.1f}h used / {alloc:.1f}h allocated "
                  f"({info['total_remaining']:.1f}h remaining)")
    else:
        print(f"No targets scheduled for {args.date}")


def cmd_reconcile(args):
    """Post-night time reconciliation."""
    _setup_logging(args.verbose)

    from .accounting import TimeAccountant

    # Resolve the state file. Default to the same location run-nightly wrote it
    # to (<output-dir>/time_accounting.json) so reconcile sees the night's
    # scheduled charges instead of a fresh/empty state (which would make
    # delta = actual - 0 and double-charge the program).
    state_path = args.state if args.state else _default_state_path(args.output_dir)
    logger.info("Reconciling against state file: %s", state_path)

    accountant = TimeAccountant.from_yaml(args.allocations, state_path=state_path)
    delta = accountant.reconcile(
        program=args.program,
        actual_hours=args.actual_hours,
        moon_phase=args.moon,
        date=args.date,
    )

    if abs(delta) < 0.001:
        print(f"No adjustment needed for {args.program} on {args.date}")
    else:
        direction = "added" if delta > 0 else "returned"
        print(f"Reconciled {args.program} on {args.date}: "
              f"{direction} {abs(delta):.2f}h ({args.moon})")

    remaining = accountant.get_remaining(args.program)
    print(f"  {args.program}: {remaining:.1f}h total remaining")


def cmd_reconcile_target(args):
    """Post-night per-target integration reconciliation (W11).

    Adjust a single target's cumulative integration so the night's total
    matches the actual minutes integrated. Target is identified by name (any
    alias) or by --ra/--dec coordinate.
    """
    _setup_logging(args.verbose)

    from .target_ledger import TargetLedger
    from .models import Target

    ledger_path = _history_ledger_path(args.target_ledger)
    if not ledger_path:
        print("Provide a ledger path (--target-ledger)")
        sys.exit(1)
    logger.info("Reconciling target ledger: %s", ledger_path)
    ledger = TargetLedger.load(ledger_path)

    # Resolve the target. Prefer explicit coordinates; else look up by name.
    if args.ra is not None and args.dec is not None:
        target = Target(name=args.name or '', ra_deg=args.ra, dec_deg=args.dec)
    elif args.name:
        match = None
        for ent in ledger.entries.values():
            if args.name == ent.canonical_name or args.name in ent.aliases:
                match = ent
                break
        if match is None:
            print(f"No ledger entry found for '{args.name}'")
            sys.exit(1)
        target = Target(name=match.canonical_name,
                        ra_deg=match.ra_deg, dec_deg=match.dec_deg)
    else:
        print("Provide --name or both --ra and --dec")
        sys.exit(1)

    delta = ledger.reconcile(target, actual_seconds=args.actual_minutes * 60.0,
                             date=args.date, phase=args.phase)
    if abs(delta) < 0.1:
        print(f"No adjustment needed for {target.name or 'target'} on {args.date}")
    else:
        direction = "added" if delta > 0 else "removed"
        print(f"Reconciled {target.name or 'target'} on {args.date}: "
              f"{direction} {abs(delta) / 60.0:.1f} min")
    print(f"  cumulative now {ledger.cumulative_seconds(target) / 60.0:.1f} min")


def cmd_record_night(args):
    """Write one observed night into the cross-night ledger.

    Associates the night's observation records (FITS dir, site export JSON
    or CSV log) to the candidates the night was planned from, and replaces
    that date's record in the ledger. Offline; never calls the site.
    """
    _setup_logging(args.verbose)

    from .night_history import (load_observation_records,
                                load_candidate_table, record_night)
    from .target_ledger import TargetLedger

    ledger_path = _history_ledger_path(args.history_ledger)
    if not ledger_path:
        print("record-night needs a ledger (--history-ledger)")
        sys.exit(1)
    records = load_observation_records(args.observations)
    cands = load_candidate_table(args.candidates)
    ledger = TargetLedger.load(ledger_path)
    res = record_night(args.date, records, cands, ledger,
                       program=args.program, radius_arcsec=args.radius,
                       dry_run=args.dry_run)

    print(f"\n{args.date}: {res['n_records']} records, "
          f"{res['n_science']} science, {len(res['dropped'])} dropped")
    for c in res['charges']:
        print(f"  {c['target']:<24} {c['phase']:<10} {c['minutes']:6.1f} min"
              f"  {c['program'] or ''}")
    if res['unassociated']:
        print(f"Unassociated (not charged): {len(res['unassociated'])}")
        for u in res['unassociated']:
            print(f"  {u['filename']:<28} {u['object']}")
    if args.dry_run:
        print(f"(dry run: {ledger_path} not written)")
    else:
        print(f"Ledger: {ledger_path}")


def cmd_fields(args):
    """Show which Rubin DDFs are well-placed at LCO on a given UT night."""
    _setup_logging(args.verbose)

    from core.ddf_fields import field_visibility

    airmass_limit = (args.airmass_limit if args.airmass_limit is not None
                     else LLAMAS_CONFIG.max_airmass)

    report = field_visibility(args.date, LLAMAS_CONFIG.location, airmass_limit)

    dark_hours = report[0]['dark_hours'] if report else 0.0
    print(f"\nDDF visibility for {args.date} at Las Campanas "
          f"(astro night: {dark_hours:.1f} hrs, airmass limit {airmass_limit:.2f})")
    if dark_hours <= 0:
        print("  No astronomical night for this date — nothing observable.")
        return

    print(f"  {'Field':<10} {'min airmass':>11} {'hours<limit':>11} "
          f"{'transit(UT)':>16} {'well-placed?':>12}")
    print("  " + "-" * 64)
    for f in report:
        am = f"{f['min_airmass']:.2f}" if math.isfinite(f['min_airmass']) else "--"
        transit = f['transit_ut'][11:16] if f['transit_ut'] else "--"
        mark = "*" if f['well_placed'] else ""
        print(f"  {f['name']:<10} {am:>11} {f['hours_below_limit']:>10.1f}h "
              f"{transit:>16} {mark:>12}")
    print("\n  * = well-placed (min airmass < 1.5 and observable below limit)")


def cmd_ledger(args):
    """Print the per-target integration ledger summary table (W11)."""
    _setup_logging(args.verbose)

    from .target_ledger import TargetLedger

    ledger_path = _history_ledger_path(args.target_ledger)
    if not ledger_path:
        print("Provide a ledger path (--target-ledger)")
        sys.exit(1)
    ledger = TargetLedger.load(ledger_path)

    summary = ledger.summary()
    if not summary:
        print(f"Empty target ledger ({ledger_path})")
        return

    print(f"\nTarget integration ledger: {ledger_path}")
    print(f"{'Target':<20} {'Cumul':>8} {'Required':>9} {'Done%':>6} "
          f"{'Status':>10}")
    print("-" * 56)
    for name, info in sorted(summary.items()):
        if info['status'] == 'satisfied' and not args.show_satisfied:
            continue
        req = (f"{info['required_min']:.0f}m"
               if info['required_min'] == info['required_min'] else "?")
        frac = (f"{info['fraction'] * 100:.0f}%"
                if info['fraction'] == info['fraction'] else "?")
        print(f"{name:<20} {info['cumulative_min']:>7.0f}m {req:>9} "
              f"{frac:>6} {info['status']:>10}")
        # Per-phase breakdown (W12) and the programs that charged this target.
        by_phase = info.get('cumulative_min_by_phase', {})
        if by_phase:
            phase_str = ' '.join(f"{ph}={m:.0f}m"
                                 for ph, m in sorted(by_phase.items()) if m)
            print(f"  {'phases:':<18} {phase_str}")
        programs = info.get('programs', [])
        if programs:
            print(f"  {'programs:':<18} {', '.join(programs)}")


def _add_plan_args(parser):
    """Add common plan arguments."""
    parser.add_argument('--date', required=True, help='Observing date YYYY-MM-DD')
    parser.add_argument('--moon', choices=['dark', 'grey', 'bright'], default='grey',
                        help='Moon phase (default: grey)')
    parser.add_argument('--standards', default=None, help='Standards catalog file')
    parser.add_argument('--output-dir', default='output/', help='Output directory')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Enable debug logging')


def main():
    parser = argparse.ArgumentParser(
        description='LLAMAS observing plan generator for MAGNETS'
    )
    subparsers = parser.add_subparsers(dest='command')

    # plan subcommand
    plan_parser = subparsers.add_parser('plan', help='Generate plan from target CSV')
    _add_plan_args(plan_parser)
    plan_parser.add_argument('--targets', required=True, help='Target CSV file')
    plan_parser.add_argument('--from-rubinalerts', action='store_true',
                             help='Load from RubinAlerts candidates.csv format')

    # run-nightly subcommand
    nightly_parser = subparsers.add_parser('run-nightly',
                                           help='Full nightly run with time accounting')
    _add_plan_args(nightly_parser)
    nightly_parser.add_argument('--candidates', required=True,
                                help='Candidates CSV (from alert pipeline or manual)')
    nightly_parser.add_argument('--allocations', required=True,
                                help='Allocations YAML file')
    nightly_parser.add_argument('--csv-format', action='store_true',
                                help='Treat input as manual CSV (not RubinAlerts format)')
    nightly_parser.add_argument('--nights', default=None,
                                help='Observing-nights CSV (date,primary_program). '
                                     'Only the night primary\'s must-see (override) '
                                     'targets are guaranteed; everyone else uses '
                                     'normal prioritization. If omitted, all '
                                     'must-see targets are honored.')
    nightly_parser.add_argument('--target-ledger', default=None,
                                help='Where tonight\'s projected per-target '
                                     'charges are written. Defaults to '
                                     '<output-dir>/target_ledger.json.')
    nightly_parser.add_argument('--history-ledger', default=None,
                                help='Cross-night ledger of OBSERVED time, read '
                                     'but never charged by the plan (satisfied '
                                     'targets are excluded, partial ones get '
                                     'their remaining time). Default: '
                                     'nights/target_ledger.json '
                                     '(RUBINALERTS_TARGET_LEDGER overrides); '
                                     "'none' to plan without history.")

    # reconcile subcommand
    reconcile_parser = subparsers.add_parser('reconcile',
                                             help='Post-night time reconciliation')
    reconcile_parser.add_argument('--allocations', required=True,
                                  help='Allocations YAML file')
    reconcile_parser.add_argument('--output-dir', default='output/',
                                  help='Output directory holding the state file '
                                       '(default: output/). The state file lives at '
                                       '<output-dir>/time_accounting.json, matching '
                                       'run-nightly.')
    reconcile_parser.add_argument('--state', default=None,
                                  help='Explicit state file path. If omitted, '
                                       'resolves to <output-dir>/time_accounting.json '
                                       '(the same file run-nightly wrote). Always '
                                       'reconcile against the night\'s state, not a '
                                       'fresh file.')
    reconcile_parser.add_argument('--program', required=True,
                                  help='Program name to reconcile')
    reconcile_parser.add_argument('--actual-hours', type=float, required=True,
                                  help='Actual hours observed')
    reconcile_parser.add_argument('--moon', required=True,
                                  choices=['dark', 'grey', 'bright'],
                                  help='Moon phase for the night')
    reconcile_parser.add_argument('--date', required=True,
                                  help='Date to reconcile YYYY-MM-DD')
    reconcile_parser.add_argument('-v', '--verbose', action='store_true')

    # reconcile-target subcommand (W11): per-target integration true-up
    rt_parser = subparsers.add_parser(
        'reconcile-target',
        help='Post-night per-target integration reconciliation')
    rt_parser.add_argument('--name', default=None,
                           help='Target name or alias (or use --ra/--dec)')
    rt_parser.add_argument('--ra', type=float, default=None,
                           help='Target RA in degrees (with --dec)')
    rt_parser.add_argument('--dec', type=float, default=None,
                           help='Target Dec in degrees (with --ra)')
    rt_parser.add_argument('--actual-minutes', type=float, required=True,
                           help='Actual minutes integrated on this target')
    rt_parser.add_argument('--phase', default=None,
                           choices=['rising', 'peak', 'declining', 'all'],
                           help='Phase bucket to true up (default: the '
                                "undifferentiated 'all' pool)")
    rt_parser.add_argument('--date', required=True,
                           help='Date to reconcile YYYY-MM-DD')
    rt_parser.add_argument('--output-dir', default='output/',
                           help='Unused; kept for old command lines')
    rt_parser.add_argument('--target-ledger', default=None,
                           help='Ledger path (default: the cross-night '
                                'ledger, nights/target_ledger.json)')
    rt_parser.add_argument('-v', '--verbose', action='store_true')

    # ledger subcommand (W11): print the integration ledger summary
    ledger_parser = subparsers.add_parser(
        'ledger', help='Show the per-target integration ledger summary')
    ledger_parser.add_argument('--output-dir', default='output/',
                               help='Unused; kept for old command lines')
    ledger_parser.add_argument('--target-ledger', default=None,
                               help='Ledger path (default: the cross-night '
                                    'ledger, nights/target_ledger.json; a '
                                    'plan\'s projection is '
                                    '<output-dir>/target_ledger.json)')
    ledger_parser.add_argument('--show-satisfied', action='store_true',
                               help='Include already-satisfied targets')
    ledger_parser.add_argument('-v', '--verbose', action='store_true')

    # record-night subcommand: observed time -> the cross-night ledger
    rn_parser = subparsers.add_parser(
        'record-night',
        help="Write a night's observed time into the cross-night ledger")
    rn_parser.add_argument('--date', required=True,
                           help='Night (evening date) YYYY-MM-DD, as planned')
    rn_parser.add_argument('--observations', required=True,
                           help='FITS directory, site export JSON (GET '
                                '/v1/observations?night=... saved to a file), '
                                "the LLAMAS GUI's ObsLog CSV export, or a CSV "
                                'log (utc_start, mjd, ra, dec, '
                                'object_name_raw, exptime_s, filename)')
    rn_parser.add_argument('--candidates', required=True, nargs='+',
                           help='candidates.csv the night was planned from '
                                '(plus any manual target lists)')
    rn_parser.add_argument('--history-ledger', default=None,
                           help='Ledger to write (default: '
                                'nights/target_ledger.json)')
    rn_parser.add_argument('--program', default=None,
                           help='Program for records that carry none')
    rn_parser.add_argument('--radius', type=float, default=60.0,
                           help='Pointing association radius, arcsec '
                                '(default 60, the site\'s rule)')
    rn_parser.add_argument('--dry-run', action='store_true',
                           help='Show the association; write nothing')
    rn_parser.add_argument('-v', '--verbose', action='store_true')

    # fields subcommand: which DDFs are well-placed at LCO tonight
    fields_parser = subparsers.add_parser(
        'fields', help='Show which Rubin DDFs are well-placed at LCO tonight')
    fields_parser.add_argument('--date', required=True,
                               help='Observing date YYYY-MM-DD (UT)')
    fields_parser.add_argument('--airmass-limit', type=float, default=None,
                               help='Airmass ceiling for the hours-observable '
                                    'accumulator (default: config max_airmass)')
    fields_parser.add_argument('-v', '--verbose', action='store_true')

    # Backward compatibility: if first arg is not a subcommand, assume 'plan'
    known_commands = {'plan', 'run-nightly', 'reconcile',
                      'reconcile-target', 'ledger', 'fields', 'record-night'}
    if len(sys.argv) > 1 and sys.argv[1] not in known_commands and sys.argv[1] != '-h' and sys.argv[1] != '--help':
        sys.argv.insert(1, 'plan')

    args = parser.parse_args()

    if args.command == 'plan':
        cmd_plan(args)
    elif args.command == 'run-nightly':
        cmd_run_nightly(args)
    elif args.command == 'reconcile':
        cmd_reconcile(args)
    elif args.command == 'reconcile-target':
        cmd_reconcile_target(args)
    elif args.command == 'ledger':
        cmd_ledger(args)
    elif args.command == 'record-night':
        cmd_record_night(args)
    elif args.command == 'fields':
        cmd_fields(args)
    else:
        parser.print_help()
        sys.exit(1)
