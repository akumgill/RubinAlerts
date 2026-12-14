#!/bin/bash
# Daily wide-mode selection, for the stage funnel history (queue item 10).
#
# Runs run_tonight.py for tonight's MJD without the orchestrator step, into
# nights/nightly/ut{YYYYMMDD}/. Every run appends to nights/funnel_history.jsonl
# and logs FUNNEL SHIFT when a stage's pass rate moves by more than 25 points
# against the last 10 wide runs. Started daily by the Claude desktop app's
# scheduled task "rubinalerts-nightly-selection" (~/.claude/scheduled-tasks/).
# Not launchd: macOS privacy protection stops a launchd job from reading
# ~/Documents unless bash is given Full Disk Access.
#
#   scripts/nightly_selection.sh          # the run
#   scripts/nightly_selection.sh --check  # write a test file and exit
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${RUBINALERTS_PYTHON:-$HOME/anaconda3/envs/RubinAlerts/bin/python}"
OUT="nights/nightly"
cd "$REPO" || exit 1
mkdir -p "$OUT" || exit 1

if [ "${1:-}" = "--check" ]; then
    date -u +"%Y-%m-%dT%H:%M:%SZ check ok" > "$OUT/check.txt" && cat "$OUT/check.txt"
    exit $?
fi

# MJD of the current UT date (Unix day 0 = MJD 40587). At the 09:00 local
# start this is today's date, i.e. the coming night.
MJD=$("$PY" -c 'import time; print(int(time.time() / 86400 + 40587))') || exit 1
LOG="$OUT/run_$(date -u +%Y%m%d).log"
"$PY" run_tonight.py "$MJD" --sky-mode wide --no-orchestrate \
    --output-dir "$OUT" > "$LOG" 2>&1
status=$?
echo "$(date -u +%FT%TZ) MJD $MJD exit $status" >> "$OUT/runs.txt"
grep -h "FUNNEL SHIFT" "$LOG" >> "$OUT/runs.txt" 2>/dev/null

# Light-curve PNGs and the PDF report are ~90% of a night dir: drop them
# after 14 days, keep funnel.json, candidates.csv and pipeline.log.
find "$OUT" -mindepth 2 -maxdepth 2 -type d -name lightcurves -mtime +14 \
    -exec rm -rf {} + 2>/dev/null
find "$OUT" -mindepth 2 -maxdepth 2 -name 'report_*.pdf' -mtime +14 \
    -delete 2>/dev/null
exit $status
