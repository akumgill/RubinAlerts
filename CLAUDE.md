# CLAUDE.md — RubinAlerts

## Project Overview

Automated SN Ia candidate identification and spectroscopic follow-up system for Rubin LSST Deep Drilling Fields. Two subsystems:

1. **Alert Pipeline** (`run_tonight.py`): Aggregates alerts from 5 brokers (Fink, ANTARES, ALeRCE, ATLAS, TNS), fits light curves, computes merit scores, generates Magellan observing plans.
2. **LLAMAS Orchestrator** (`orchestrator/`): Spectroscopic scheduling for the MAGNETS collaboration — converts ranked candidates into LLAMAS observing plans with multi-program time accounting, composite prioritization, and standard star interleaving.

Full architecture doc: `docs/design/architecture.md`

## Environment

- **Conda env:** `RubinAlerts` (Python 3.12)
- **Activate:** `conda activate RubinAlerts`
- **Key dependencies:** astropy, pandas, numpy, sncosmo, antares-client, psycopg2-binary, requests, matplotlib, pyyaml

## Git Remotes

- `origin` — `stubbslab/RubinAlerts` (Chris's upstream, read-only for us)
- `fork` — `akumgill/RubinAlerts` (Akum's fork, push here)
- **Always push to `fork`**, not `origin`

## Running

```bash
# Alert pipeline — legacy DDF-centric mode
python run_tonight.py 61101 --min-prob 0.3 --days-back 30

# Alert pipeline — wide sky mode (payload-level selection: r<=22.5, z<=0.4,
# dec<=+22, fresh, variable/AGN-screened; Fink-only; ~3 min/night)
python run_tonight.py 61101 --sky-mode wide --output-dir nights/wide

# LLAMAS orchestrator — basic plan
python -m orchestrator plan --date 2026-10-15 --targets targets.csv --moon grey --output-dir output/

# LLAMAS orchestrator — full nightly with time accounting
python -m orchestrator run-nightly --date 2026-10-15 \
    --candidates candidates.csv --allocations ref/allocations_example.yaml \
    --moon grey --output-dir output/

# Post-night reconciliation
python -m orchestrator reconcile --allocations ref/allocations_example.yaml \
    --program MAGNETS-Stubbs --actual-hours 3.5 --moon grey --date 2026-10-15

# Backward compat (no subcommand = plan)
python -m orchestrator --date 2026-10-15 --targets ref/test_targets.csv --moon grey
```

## Code Conventions

- `@dataclass` for config and data models (not dicts)
- `logging.getLogger(__name__)` in every module
- `float('nan')` for optional numeric fields (check with `math.isfinite()`)
- Astropy `Time`, `SkyCoord`, `u.deg/u.hour` for all astronomical quantities
- Module-level default config instances (e.g., `LLAMAS_CONFIG = LLAMASConfig()`)
- Broker clients follow `BaseBrokerClient` interface with `query_alerts()`, `get_stamps()`

## Credentials

- RSP TAP: `~/.rsp_token`
- ATLAS: `~/.atlas_credentials` (INI format, `[atlas]` section)
- TNS: `~/.tns_credentials`
- ALeRCE DB: hardcoded in `broker_clients/alerce_db_client.py`

## Key Architecture Decisions

- **LLAMAS primary; LDSS3 output now required** — orchestrator scheduling logic
  is LLAMAS-first (IFU, 1-min overhead), but the 2026-07 MAGNETS meeting asked the
  scheduler to emit instrument-specific target lists for **both LLAMAS and LDSS3**
  (LDSS3 is slit, ~10-min overhead, different catalog format). This reverses the
  earlier "LDSS3 is reference only" stance. See `magnets-meeting-2026-07` memory.
- **Multi-program time accounting** — allocations.yaml defines per-PI budgets across dark/grey/bright moon phases. Charge-on-schedule with post-night reconciliation.
- **Composite priority scoring** — science weight × budget factor × phase weight + observability + keyword signals. Phase weight (`w_time`) from alert pipeline boosts near-peak targets.
- **Greedy scheduling** — `score = composite_priority - airmass × 10`. Falls back to `(5 - priority) × 100 - airmass × 10` without prioritizer.
- **Exposure estimation cascade**: redshift table (proposal Table 1) → magnitude scaling (mag 20 = 45 min, 2.5x/mag) → fallback (45 min).
- **1-minute IFU overhead** (not 10 min like slit instruments).
- **Multiplicative merit** — alert pipeline merit = w_time × w_mag × w_prob × w_host × w_ext × w_broker. Must score well on ALL factors.

## Output Locations

- Alert pipeline: `nights/ut{YYYYMMDD}/`
- Orchestrator: `--output-dir` flag, files named `LLAMAS_{date}_{timeline,catalog,summary}.txt`
- Time accounting: `time_accounting.json` in output dir

## Knowledge Base

Central knowledge repository for this project and related research:
`~/Documents/knowledge-base/research/wiki/`

Relevant entries:
- `projects/rubinalerts.md` — Project overview, goals, timeline, MAGNETS context
- `methods/spectroscopic-scheduling.md` — Scheduling algorithm details, LDSS3 reference, LLAMAS specifics
- `methods/alert-broker-aggregation.md` — Broker client details
- `methods/light-curve-fitting.md` — Parabola + Villar fitting
- `methods/merit-scoring.md` — Merit function components

When making significant changes to RubinAlerts architecture or methods, update the corresponding knowledge-base entries to keep them in sync.

## Roadmap / Next Steps

(Items 1–6 of the old roadmap were resolved by the June 2026 design-review
loop — R17 Baade docstring, R3 state path, R8 quartile docs, etc. See
`docs/design/review-loop-log.md`.)

### DONE (July 2026 sprint — see git log 8fd00e3..HEAD)
1. ~~**ALeRCE-ZTF wide-sky reuse**~~ — DONE: `query_fresh_sn_candidates`
   (time-filtered SQL, fixing the arbitrary-slice bug) feeds wide mode;
   class tags carried (`alerce_class`), Galactic-plane screen.
2. ~~**ANTARES proxy coalescing**~~ — DONE: `effective_prob` chain, now
   (2026-12-13) P(SN) for both surveys: sn_score → mean_ia_prob (only where
   no SN score) → proxy; a TNS SN type passes at any score, any other TNS
   type is dropped; P(Ia) is ranking-only (`w_iaspec`). `prob_source`,
   `needs_classification`.
3. ~~**Ia-specific probability**~~ — DONE: `w_iaspec` [0.8–1.2] from TNS
   spec-type / ALeRCE SNIa prob / earlySNIa; positive Ia evidence ≥ neutral.
   (CATS is broad taxonomy, carried but not Ia evidence.)
4. ~~**Rubin RSP/TAP**~~ — RESOLVED NO (audit 2026-07-13): token grants
   static DP1 only (ends 2024-12-12); no PPDB on community RSP; USDF is 401.
   Fink-independent Rubin selection impossible today; redundancy = brokers.
5. ~~**SALT2-driven phase/typing**~~ — DONE: survey-aware `fit_salt`
   (salt2-extended + F99 MW dust), `salt_z_policy` (spec-z fixed / photo-z
   bounded / free box), `choose_best_fit`, tiered rescue fits
   (`--salt-rescue-cap`). Default ON in wide mode, `--no-salt` to disable.
   Requires sncosmo + iminuit (iminuit absence was why --use-salt silently
   no-op'd historically).
6. ~~**Wide-mode multi-broker**~~ — DONE (aggregator phases 1+2):
   PASSTHROUGH_COLUMNS reducers carry payload columns through the merge;
   wide mode uses the real `merge_alerts` (2" tolerance) with cross-survey
   agreement stats; TNS xm first-non-null across alerts.

### POST-MEETING PRIORITIES (2026-07 MAGNETS meeting — see `magnets-meeting-2026-07` memory)
The collaboration adopted the shared alert-to-schedule pipeline concept. New
top-of-queue work, roughly in order:

1. **Target-submission API spec (Akum's deliverable — highest priority).**
   Draft + distribute an interface spec for pushing targets with attributes
   (anticipated magnitude, priority/token spent, requested exposure) that
   supports BOTH manual lists and automated pipeline ingestion. Our
   candidates.csv schema + manual-queue CSV + allocations.yaml + composite
   priority are the de-facto interface to formalize. Other groups implement
   clients against it; a sandbox tabletop exercise (fake night) validates it.
2. **Parity-queue prioritization (NOT tokens).** Akum rejected the meeting's
   token model (2026-07-14). Charging = actual observed time docked from the PI
   budget. Priority = (a) parity bucket (existing P1–P4) × (b) budget
   availability (% of original budget remaining or hours left — function TBD).
   This is essentially the current composite priority (parity × budget factor ×
   phase × observability) minus tokens. Open choice: reward-underspent vs.
   fair-share-convergence; %-remaining vs. absolute-hours. Fold into the API spec.
3. **LDSS3 output format** alongside LLAMAS — agreed but DEFERRED (Akum: "a little
   later"); LLAMAS output stays primary. Scheduler eventually emits both catalog
   formats.
4. **S/N-based exposure calculator** — calibration team posts an S/N-vs-mag chart
   on Slack (data point: R~18.5 → S/N~25/px in 10 min on LLAMAS). Replaces the
   magnitude-scaling model; resolves the TODO(S/N-feasibility) marker.
5. **ToO / high-priority interrupt tier** — extends the existing `mandatory`
   reservation flag.

Meeting-answered / de-scoped: in-night type-then-commit is NOT feasible yet
(only white-light quick-look exists; spectral typing is "months not weeks" away)
→ **plan statically**; engagement models (manual/intermediate/automated) validated
= our Pitch A/B; scheduling spreadsheet + observer training + authorship policy
are other people's action items.

### NEXT UP
- ~~**ALeRCE multi-classifier union**~~ — DONE (2026-07-14, 3ffd717):
  wide mode queries BHRF forced-phot + legacy lc_classifier pools
  (`query_fresh_sn_candidates_multi`, provenance in `alerce_classifier`);
  313 fresh SN objects vs 149 legacy-only. ATAT(beta) excluded pending
  probability-calibration check (531 objects at 64% TNS-reported).
- **TNS-fresh third source** — the youngest confirmed SNe (e.g. SN 2026rwh,
  Ia mag 17.9 at 6 d) predate ALL LC classifiers (stamp says 'bogus');
  source them from the nightly TNS dump directly (typed/reported SN, fresh,
  dec <= +22) with light curves pulled from ALeRCE detections, skipping
  classifier gates. ~half a day.
- **ANTARES**: parked (audit 2026-07-14) — ES wide queries work but the
  harvest is unwieldy (>4000 unfiltered young loci); its distinct catch
  (pre-classifier SNe) is mostly covered by the TNS-fresh source. Cheap
  option if wanted: per-finalist term-query enrichment (anomaly_score,
  desoto typing; ~0.2 s/object).
- ~~**Multi-type template tournament**~~ — DONE (2026-07-14, production):
  `fit_template` + `run_template_tournament` (core/peak_fitting) fit each
  finalist against SALT2 and nugent Ibc/IIP/IIn under the same z policy;
  `enrich_finalist_typing` (run_tonight Step 5b, `--no-tournament` to skip)
  writes template_best/template_best_chi2/template_margin/template_peak_mjd
  to candidates.csv. Ground truth 6/6 (4 Ia->Ia, TDE->IIn, SN II->IIP).
  REMAINING: feed verdict into merit/needs_classification; non-Ia rescue
  tier inside the fit loop (today's rescue is Ia-only); SLSN/TDE templates
  (wrapped community SEDs / magnetar) or ParSNIP as the all-types model.
- **Exotic top-of-funnel** — the selection funnel is Ia-shaped end-to-end
  (SN-classifier streams, Ia z/phase/freshness cuts, nuclear/long-baseline
  screens treat exotic signatures as contamination). The ranking/scheduling
  side is ready for a second program; the exotic group needs its own source
  streams + cuts (nuclear-allowed, baseline>150d allowed, hours-fresh,
  higher-z). Scenario runs 2026-07-13: exotic cohort = 12 past-peak leakage
  objects, 0 rising.
- ~~**Scheduler reconciliation (one authority per night)**~~ — DONE
  (2026-07-13): the pipeline RANKS, the orchestrator SCHEDULES.
  `run_tonight.py` now calls `orchestrator.run_nightly` at the end (Step 9;
  `--allocations`, `--moon-phase` auto-derived, `--no-orchestrate` to skip)
  and writes the executable plan to `nights/.../llamas/`. The pipeline's own
  observing_schedule.txt / magellan_plan.cat / optimized_sequence.csv are
  retired (generate_observing_schedule kept as deprecated dead code for one
  release cycle). NOTE: default allocations are the EXAMPLE file — replace
  with real MAGNETS budgets when agreed.
- ~~**TNS daily-dump cross-match**~~ — DONE (2026-07-13):
  `fetch_tns_public_objects` + `crossmatch_tns_local` (1 cached download,
  202k objects, internal-name-then-coordinate match); serial cone-search is
  the fallback. Needs bot_id/bot_name in ~/.tns_credentials.
- **ANTARES wide-sky query mode** — its client is a DDF-cone search; a
  dec-strip/all-sky query would let ANTARES join wide mode (~1 day).
- ~~**Pipeline-side cross-night memory**~~ — DONE (2026-12-13): one
  observed-time ledger, `nights/target_ledger.json` (`--target-ledger`,
  `none` = off), read by run_tonight (Step 6c annotates `ledger_*` /
  `observed_recently`; satisfied rows move last) and run_nightly. Fill it
  after a night with `python -m orchestrator record-night --date ...
  --observations <FITS dir | site export> --candidates <candidates.csv>`.
  Epoch cadence policy is still a science decision for the collaboration.
- **Absolute cross-night merit thresholds** once statistics accumulate.
- **S/N-based exposure + w_mag replacement** — now unblocked; see
  POST-MEETING PRIORITIES #4 (S/N-vs-mag chart coming from the calibration team).

### PLANNED FEATURES
7. **Manual target front end → superseded by the collaboration API** (POST-MEETING
   PRIORITIES #1). The meeting asked for a target-submission API supporting manual
   lists + automated ingestion + token priority; that generalizes the earlier
   Google-Sheet-only plan. A Google-Sheet / gspread client can still be one
   front end that talks to the API. Design spec:
   `docs/design/spectroscopic-orchestration-review.tex` §"Planned: Google-Sheet
   manual-request front end".
