# RubinAlerts Lab Notebook

## 2026-12-13 — Dec 15 remote night: dry run, Rubin funnel diagnosis, ADC cap

Plan + to-dos doc for Chris: https://claude.ai/artifact/4PZBoBWdKobsgC3cGNfaXm

- **Run 2S11J45F**, full night Dec 15/16: 23:37-09:38 UT = 20:37-06:38 CLST.
  NO support astronomer: we drive LLAMAS over FortiClient VPN + NoMachine,
  TO on Zoom. LCO forms (Setup + Observing Plan) wanted >= 2 weeks ahead:
  already late.
- **Rubin is flowing** (Fink stats: 1.16M alerts, 19 nights since Nov 5)
  but 0 reach candidates.csv. Cause: `sn_near_galaxy_candidate`, the only
  Fink tag carrying Legacy DR8 host photo-z, has had no alerts since MJD
  61233 (13 Jul); live tags have an empty photo-z column, so the
  z<=max_z|hostless<=20.5 step drops all of them. Also `n_fetch=500` per tag
  = newest 1-2 nights only (today: all COSMOS). 12 multi-night COSMOS objects
  survive everything but z (one rising, ...927931987). Fix = date-range tag
  query + own LS DR10 host photo-z lookup (Data Lab was down today).
- **Dry run** (nights/dec15_r215/ut20261215): 52 candidates, 22 SNe scheduled,
  379 min, all ZTF via Fink-ZTF. Defects: coordinate-key names in catalogue
  and timeline; catalogue has 15 fields, LCO's spec has 16 (epoch); 5 of 22
  are already spec-classified Ia (pool is thin); built-in bright standards,
  not the WDFS ladder; no finder charts.
- **ADC limit airmass 2.0 / elevation +30 deg** (LLAMAS cookbook): std
  ladder capped -- `std_spread_max_airmass` 2.6->2.0, `std_high_airmass`
  2.0->1.9, default bins 1.0-1.2,1.2-1.5,1.5-2.0.
- **Fixed later the same day** (all found by staging the real plan locally,
  `magnets-local` in the ROOT .claude/launch.json, port 8902, scratch DB,
  login CfA-Stubbs / seed password):
  - catalogue: 16 fields (epoch 2000.0 appended), names whitespace-free via
    `obsfiles.catalog_name` (strips `@am...`), repeated standards listed once.
  - finder charts: new `orchestrator/finders.py` (LS DR10 cutout -> DSS2
    fallback; 34.5" IFU box, N/E, 30" bar). Off-footprint LS returns a FLAT
    grey image, not an error -- test is pixel std, not mean.
  - moon avoidance: `moon_min_sep_deg` 30 / `moon_avoid_min_illum` 0.10 in
    the planner (topocentric AltAz separation; mixing ICRS and the GCRS moon
    gives nonsense). Dec 15 drops akli, akzy, akqn.
  - staging exposure: tabletop_night now uses the LLAMAS S/N ETC (10-min
    floor binds to r=21.5), not the LDSS3C 45-min model column.
  - mandatory standards take the free slot NEAREST the preferred start (old
    forward-only slide pushed WDFS0956-38's high leg off the night).
  - preview `exp_min` is now SHUTTER time (n_exp*exp_sec); it was the charged
    slot (exp + 7 min setup), so the sheet asked 3x340 s for a 10-min
    exposure and every export overstated time. `slot_min` carries the slot.
  - Result: 17 SNe + 4 WDFS legs, 6.0 h, 01:12-08:03 UT, 3x200 s each.
  Pushed to fork 0a52add (with 64ffa91 and the F(z) analysis note);
  Render redeploys from it.
- **Rubin fix (started Dec 13 evening)**:
  - Fink tags now read over the whole `--days-back` window
    (`startdate`/`stopdate`; the API 500s on MJD strings and on an ISO "T",
    use "YYYY-MM-DD HH:MM:SS"), cap 50k alerts/tag. Added `most_likely_sn`
    (SuperNNova+CATS) in wide mode. 30 d to Dec 13: extragalactic_new 5.8k
    alerts / 2.0k objects, most_likely_sn 8.2k / 3.8k, lt20mag 0.55k.
  - `core/host_photoz.py`: host = LS DR10 Tractor source (viewer
    `cat.fits`) with smallest sep / circularised r_e, <= 4; a PSF source
    within 1" counts unless Duncan's pstar > 0.5 (then `star_coincident`).
    Photo-z = Duncan 2022 LS DR8 (VizieR VII/292, the catalogue Fink used),
    CfA mirror first (CDS Strasbourg down Dec 13). Data Lab still refusing
    connections. Disk cache ~/.cache/RubinAlerts/host_photoz.json; failures
    are not cached. Reproduces Fink's own photo-z for 77/80 old
    sn_near_galaxy alerts (other 3 = star under the transient).
  - Photo-z cut is now 1-sigma tolerant (z - err <= max_z): in COSMOS one
    host came back 0.63 +- 0.19 vs COSMOS2020 0.20. `--no-host-photoz`
    turns the lookup off.
  - COSMOS: 11 of the 12 multi-night objects get a host z; the rising one
    (...927931987, r 21.05) is 1.2" from a SER host at z_phot 0.17 +- 0.04.
  Pushed to fork as 3247d7f.
- **r <= 22.5 + Milliquas** (Akum's call): `WIDE_MAX_MAG` 21.5 -> 22.5. The
  proposal's 21.5 is where the LDSS3C model hits its 180-min cap; on the
  LLAMAS ETC r 21.5 is ~5 min and z = 0.4 peaks at r 22.4. Fink's SIMBAD xm
  is 'Fail' for every LSST alert, so Milliquas (QABKNL letters) is the AGN
  screen: 163 Rubin objects. Run nights/dec15_r225: 116 Rubin + 356 ZTF fit,
  75 in candidates.csv (35 Rubin), 17 scheduled (10 Rubin). NOT staged.
- **Funnel scan + stage ledger** (`core/funnel.py`): every run writes
  `funnel.json` (per stage: in/out/drop reasons, rubin/ztf/both) into the
  night dir, appends to `nights/funnel_history.jsonl` (gitignored, per
  machine) and warns `FUNNEL SHIFT` when a stage's pass rate moves > 25
  points vs the median of the last 10 same-mode runs. Stages are recorded via
  module-level `funnel.record` (no-op without an active ledger), so broker
  clients and `orchestrator.normalize` add their own. `--funnel-history none`
  writes funnel.json only. `scripts/funnel_history.py` prints it across runs.
  Scan findings, Rubin 2,825 objects -> 10 scheduled:
  - Biggest Rubin cuts: brightest <= 22.5 (2,611 -> 550) and the z step
    (550 -> 116). 321 of the z drops are NO z, not a wrong z: 136 on a
    pstar > 0.5 point source, 129 no host (checked: 128 inside LS DR10,
    nearest source median 4"), 56 host without DR8 photo-z. ZTF never needs
    a z (all <= 20.5), so this rule is the structural Rubin/ZTF asymmetry.
  - Fixed: Fink-ZTF /latests newest-1000 per class reached back 6 d for
    'SN candidate' (463 objects vs 847 over 30 d) -> date window, n 50k,
    newest/brightest over all alerts. ALeRCE DB frozen at MJD 61229.5
    (Jul 8) -> `newest_object_mjd`, status says stale. Ranking exposure was
    the LDSS3C model (31/35 Rubin at 180 min -> value-density x0.5 vs ~x1.4
    for ZTF) -> `llamas_exposure_minutes` = the orchestrator's
    `estimate_llamas_exposure` (ETC). Empty Fink tag no longer "failed";
    empty LS box -> `no_coverage`, not `hostless`.
  - `_mag_weight` only feeds `merit`; the ranking is score_rate, so its
    21.0 plateau does not order anything.
  - Open (ranked in the plan doc's "Pipeline queue"): host morphology dead
    (CDS 404 for PS1/SkyMapper, CfA lacks both -> use LS DR10 type/shape);
    audit star/long-baseline drops; z for faint Rubin (needs a science
    call); ZTF cut on P(Ia) but Rubin on P(SN); thin ZTF light curves (135
    of 356 fail < 5 pts S/N > 5); cross-night memory; build funnel history.
  - Committed and pushed as df22eb5.
- **Pipeline queue, worked the same evening** (plan doc "Pipeline queue";
  items 3, 6-9 as forks in worktrees, merged one at a time; suite 528):
  - z_best (1f8ca07): every Rubin finalist had z_best NaN, so V(z) was the
    unknown-z median (0.085). The selection z now reaches z_best, and a
    photo-z with error > 0.3 (`WIDE_MAX_PHOTOZ_ERR`) counts as no z
    (0.88 +- 0.62 and 1.78 +- 1.41 were driving ranks).
  - Host morphology (item 3): Step 4 reads the LS DR10 Tractor host that
    the photo-z lookup picks (`host_galaxy/ls_morphology.py`; type, Sersic,
    dereddened colour, offset in half-light radii; props cached with the
    photo-z lookup). Unknown 49/75 -> 2/75 (both off-footprint). w_host only
    feeds merit, so the plan order is unchanged. Open: 1" nuclear cut flags
    22/35 Rubin (median offset 0.71" = 0.95 r_e); observed-frame colours make
    32/35 Rubin hosts "red".
  - Thin ZTF light curves (item 8): not a truncation; Fink's public ZTF
    stream has few alerts per object (all S/N > 5; ndethist counts
    non-public detections). The gap was ATLAS, built only from Rubin light
    curves. ZTF-only objects whose light curve fails the fit gate now get
    ATLAS forced photometry, brightest first, <= 100 (`ATLAS_MAX_EXTRA`;
    ATLAS runs ~15 s per task against a 30-min poll timeout). Sample of 25:
    0 -> 16 pass the gate. ZTF upper limits and IPAC forced photometry not
    used.
  - P(SN) cut (items 6+7, Akum's call): both surveys cut on P(SN); TNS SN
    type passes at any score, other TNS types (AGN, TDE, CV...) dropped;
    Fink-ZTF P(Ia) feeds w_iaspec only. Fink-ZTF dedup now takes the best
    snn_sn_vs_all over an object's alerts and its newest non-blank TNS type
    (the best-Ia alert's own SN score was ~0 for 51 objects). ALeRCE: the
    freshness check runs first (indexed max(firstmjd), 0.2 s) and skips the
    candidate query; the photometry fallback stays as archival (it supplies
    the 1,500-3,000 d baselines that flag AGN).
  - Cross-night memory (item 9): `nights/target_ledger.json` holds observed
    time only; run_tonight annotates `ledger_*` columns and moves satisfied
    rows last; after the night `python -m orchestrator record-night` fills
    it from FITS headers or the site's observations export (frames on
    ut20261216 for the night of Dec 15). Open: epoch cadence per phase.
  - Star / long-baseline audit (item 4): both right. 140 "on a star":
    93 Gaia parallax/proper motion, 34 M-dwarf colours (g-r 1.47, r-z 1.9:
    flares), ~10 Gaia stellar locus, 2 WISE AGN colours, 1 ambiguous. 14
    long-lived: 5 archival ZTF 1,500-3,000 d, the rest 100-1,000 Rubin
    detections over ~300 d; one borderline (155 d, 18 points).
  - SALT rescue cap 30 -> 300 (8b41fb7): the cap ran out in the Rubin part
    of the loop, so 130 of 152 "no acceptable fit" (mostly ZTF) got no SALT
    attempt; a SALT fit is ~0.2 s. Now warns when it binds.
  - `scripts/vet_targets.py`: one page per target (light curve, LS cutout
    with host, ranking inputs, verdict line) -> `vet_<night>.pdf`.
  - Baseline for the funnel history: nights/dec15_main (df22eb5): Rubin
    2,825 -> 116 fit -> 35 -> 17 of top 30 -> 12 of 18 scheduled.
  - Combined run nights/dec15_all (8b41fb7: merged forks + cap + z_best):
    ZTF fits 45 -> 118 (ATLAS on 100, SALT rescues 185, P(SN) 611 -> 728),
    but the top 30 is 28 Rubin + 2 ZTF and the schedule 16 Rubin + 0 ZTF.
    Not a bug: V(z) median 0.71 Rubin (photo-z ~0.35) vs 0.085 ZTF (TNS/NED
    z ~0.075, below the proposal's 0.1-0.4); ZTF also lower on P (0.37 vs
    0.66) and LC quality (0.40 vs 0.78). Before tonight every Rubin object
    had V = 0.085 (the z_best bug), which is what kept ZTF in the plan.
    FUNNEL SHIFT fired on the orchestrator stages, as it should.
- **Hostless / photo-z test** (Akum asked if hostless faint objects are
  worth keeping): our host lookup on 262 TNS SNe Ia (z 0.05-0.5, LS DR10
  area): 14 (5%) come out hostless, ~6 of them with a galaxy 5-8" away that
  the 4-DLR rule misses; the rest near r 22.6-24.4 dwarfs or nothing. So
  hostless faint objects stay dropped. The same test showed DR8 photo-z
  fails for faint hosts: r <= 21 hosts NMAD 0.03 (2/146 wrongly cut at
  z <= 0.4); r > 21 NMAD 0.26, 31/35 off by > 0.1, nearly all high, 11 cut
  wrongly. Script: scratchpad audit/tns_ia_hostless.py (not in repo).
- **Faint-host photo-z + free-z SALT** (dc1e9f0, Akum: "do both"):
  `WIDE_HOST_PHOTOZ_MAX_MAG = 21`: a DR8 photo-z of a host fainter than r 21
  (or undetected in r) is not used (`host_faint_photoz`); cached lookups
  without host magnitudes are refetched once. A transient r > 20.5 on a host
  with no usable z (no DR8 photo-z, faint host, error > 0.3) goes to the fit
  as `z_source = salt_free` (SALT z free in [0.02, 0.8]) and is kept only if
  SALT is the trusted fit with z <= 0.45, |x1| <= 3, -0.3 <= c <= 0.5; its
  SALT z feeds V(z), no absolute magnitude from it. Fit cap 150 -> 300.
  Fink-supplied photo-z (fink_xm) has no host magnitude and is unchanged.
- **Caching** (Akum: OK to cache along the way): ATLAS batch results kept
  12 h in ~/.cache/RubinAlerts/atlas (fd06d50). Every run writes
  `snapshot.pkl` (candidates after selection + TNS xm, broker status, all
  light curves); `--replay <night dir>` reruns fit -> rank -> schedule on it
  with no queries, funnel not added to the history (84bcca0). Broker queries
  are deliberately not cached: the history exists to catch broker outages.
- **Daily selection** (item 10): `scripts/nightly_selection.sh` (no
  orchestrator, nights/nightly/, FUNNEL SHIFT lines to runs.txt) run by the
  Claude desktop scheduled task `rubinalerts-nightly-selection` at 09:30. Not
  launchd: TCC blocks a launchd bash from ~/Documents ("Operation not
  permitted") unless bash gets Full Disk Access.
- **Daily selection: why nights/nightly was empty, first run (Dec 14).** The
  task had not failed. It was created Dec 13 19:35 EST, after that day's
  09:30, so its first due run is Dec 14 09:30 (0 runs, no lastRunAt). One
  real risk: it is the only scheduled task saved without a permission mode
  (the other three are pinned to auto), so it starts in whatever mode was last
  used in ~/Documents/GitHub. In default mode `bash scripts/nightly_selection.sh`
  matches no allow rule and the unattended run would wait for an approval.
  Only Akum can pin it (task page, Edit). It also needs the Mac awake with
  the app open at 09:30. Hand run 08:01-08:58 UT, 57 min (the prompt says
  25-45), MJD 61388, exit 0: nights/nightly/ut20261214 (194 candidates, 68
  Rubin + 126 ZTF), runs.txt, 4th line of funnel_history.jsonl. Code was
  b3f826a-dirty (w_hostpos, before w_cuts). Rubin 4,944 objects -> 1,569 at
  r <= 22.5 (550 in the Dec 13 runs) -> 1,013 after z -> 300 at the fit cap
  -> 68 fit; ZTF 980 -> 868 -> 728 P(SN) -> 126 fit. FUNNEL SHIFT on the
  fit cap (kept 30% of Rubin vs 100%): 713 Rubin objects got no fit. Today's
  09:30 run is the same UT night, so it overwrites ut20261214 and the log and
  adds a second history line for 2026-12-14 (with the complete Dec 13/14
  Rubin night; the hand run started before it ended).
- **Plan model after reading the LLAMAS cookbook** (1c1c492, 904b59f):
  - Readout: SLOW 60 s / 2.6 e- is the science mode, FAST 10 s / 12 e- is
    for centering. `LLAMASConfig.sub_exposures = 3`, `readout_seconds = 60`;
    every visit is charged `visit_overhead_minutes` = 7 + 2 x 60 s = 9 min,
    and every split goes through `split_visit` (>= 3 frames, <= 900 s each,
    10-s rounding). Planner, obsfiles, app ETC, plan export and the LDSS3
    bridge config (readout 0) all use it, so a 30-min visit is 3x600 s
    everywhere (was 3x200 / 6x300 depending on the path). May double count if
    the 7-min calibration already held one readout (Yize's plans: unclear).
  - NED host z sanity: a NED z is refused if peak_mag - distmod(z) < -21.0
    (`NED_HOST_MAX_LUMINOSITY`). Dec 15: 4 refused (z 0.95, 2.69, 3.05,
    0.244), all from a background galaxy or QSO near the SN.
  - Mandatory reservation order: warm-ups first (by window start), then least
    slack (window minutes - (exposure + visit overhead)), transit breaking
    ties. Found by staging: AT2026akwg at P0 took WDFS0956-38's only
    airmass 1.0-1.2 slot. `test_least_slack_mandatory_is_reserved_first`.
  - Warm-ups (daefdc9): bright TNS-classified SNe Ia staged as P0 with notes
    "warm-up (bright TNS SN Ia)"; the bridge tags them `mandatory; warmup`.
    `tabletop_night.py --no-warmups` to drop.
  - V(z) prior amplitude 30 -> 5 (Akum, Dec 13). 30 was provisional since
    August and never fitted or reviewed. V at z 0.075/0.175/0.275/0.375:
    amp 30 0.08/0.25/0.55/0.85; amp 5 0.34/0.65/0.87/0.97. Sweep on
    dec15_all top 18 (Rubin/ZTF): 30, 10, 5 -> 18/0; 3 -> 16/2; 1 -> 13/5;
    off -> 10/8. ZTF loses mostly on P(SN) (0.37 vs 0.65) and LC quality
    (0.40 vs 0.77), not V(z). Chris to confirm.
  - No ZTF floor (Akum: "we shouldn't impose an artificial ZTF floor").
    `tabletop_night.py --min-ztf N` exists (P0 "ZTF slot (hedge)", only picks
    with >= 10 min + overhead inside airmass/moon limits), default 0.
    Warm-ups and ZTF slots are different things; a hybrid (first warm-up a
    classified Ia, then bright unclassified ZTF r <= 19.5) is an option for
    Chris, not built.
  - `scripts/plan_options.py`: the same queue through run_nightly under 9
    option rows (readout, split, WDFS 5 min, no LTT1020, warm-ups 0/2/3,
    combined) -> Markdown table. Greedy path dependence moves results by
    +-1 SN, so options within 1 SN are ties.
  - `scripts/vet_targets.py --names a,b,c` vets named targets (any survey).
  - Site: every object name links out (AT/SN -> TNS, ZTF id -> Fink ZTF,
    Rubin diaObjectId -> lsst.fink-portal.org) plus a Legacy Survey viewer
    link; the old fink-portal.org host no longer resolves.
  - Night checklist from the cookbook: `docs/design/llamas-night-checklist.md`.
- **Staged plan, Dec 13 late** (replay nights/dec15_replay of the
  dec15_final snapshot; V(z) 5, no ZTF floor): 189 candidates (70 Rubin /
  119 ZTF); top 18 all Rubin, top 30 23/7; 6 NED z refused. Rubin by field:
  COSMOS 24, ECDFS 14, XMM-LSS 9, EDFS 13, ELAIS-S1 7. Staged on the local
  site (`tabletop_night.py ... --standards WDFS0238-36,WDFS0956-38 --top 25`):
  3 warm-ups (SN 2026ajdq, alag, ajya) + 12 Rubin + all 4 WDFS legs, 6.19 h
  science, nights/dec15_stage/preview.json. The ZTF objects in the top 25
  don't fit (alsq, amam never inside airmass 1.6; amro below the line).
  Options (nights/dec15_stage/options.md): slow 3x200 12 SNe; fast readout,
  1x600 or no warm-ups 14; everything else 13. Package with 17 finders:
  nights/dec15_package_final. Doc rev 58.
- **Vetting the staged list** (nights/dec15_stage/vet_dec15_staged.pdf, 15
  staged + 5 backups): 171141216560218128 (PSF host, photo-z 2.5, flat
  ~22.2 for 40 d, SALT chi2/dof 37) and 171198427698823285 (flat for 30 d on
  the nucleus, photo-z 0.465) look like AGN; 171264332324667429 flat and
  nuclear over 10 d. None of the screens catches "flat for > 30 d at the
  nucleus" (the long-baseline cut is > 150 d). COSMOS objects have 3 nights
  each; only AT 2026ameh is clearly rising. Keep/drop is Chris/Akum's call.
- **Restage without the two AGN-like objects** (Akum: drop them).
  `tabletop_night.py --exclude a,b` and `plan_options.py --exclude a,b`
  (matches TNS name, ZTF oid or diaObjectId; spaces/case ignored; the
  next-ranked rows fill `--top`). Result: 3 warm-ups + 12 Rubin SNe + 4 WDFS
  legs, 6.32 h, no warnings. In: AT 2026ajis (ECDFS, r 23.0, 20.5 min, rising, SER
  host 1.7", Ia margin 4.5) and AT 2026amdy (COSMOS, rank 4, 17 min).
  **amdy is doubtful**: 0.05" from a PSF Tractor source, NED z 0.226 from
  SDSS J095723.12+011818.1, flat over 3 nights; flagged, not dropped.
  Options: slow 3x200 12 Rubin; fast/1x600/no warm-ups 14; rest 13. AT
  2026amjw (ZTF) is first in the overflow and enters several option rows.
- **Read the LLAMAS user's manual v1.1.0** (Furesz, 2026-03-08; Google Doc
  1eHn43QGttmaBwVdgFrhRu3N4m3Muiy5p73dxZpJVmCQ). Not read before Dec 13 late;
  the cookbook was. What it changed:
  - Catalogue: the GUI loads a CSV `Object,RA,Dec,Epoch,PM RA ("/yr),PM Dec
    ("/yr),Rot. angle,Rot. mode`, copied to
    `/home/llamas-admin/images/catalogs` (not LCO's web form), rotator EQU
    (or OFF). Our TCS catalogue's -62.5 HRZ was the LDSS3 habit.
    `obsfiles.llamas_gui_catalog` writes it; the request package now has
    `ObsPlan/<stem>_llamas.csv`.
  - "PM RA" in the GUI is seconds of TIME per year, no cos(dec): the manual's
    EG 21 row (0.007248) is Gaia pmra* 39.7 mas/yr / cos(-68.6) / 15
    exactly. PM Dec is arcsec/yr. Standards' Gaia DR3 PMs in
    `ref/standard_proper_motions.csv`, positions carried back to 2000.0.
    LTT1020 moves 0.39"/yr (16" off the LDSS3 list position by 2026); the
    manual: without PM "it's unlikely we center correctly".
  - FITS: no EXPTIME in the primary (REXPTIME/SEXPTIME/DEXPTIME), DATE-OBS
    date only + UTC, RA-TARG/DEC-TARG, PRODCATG SCI.R-*/CAL.R-*, plus
    `*_mef_white.fits` / `*_diff.fits` quick-look files. `record_from_header`
    read none of that (would have counted 0-s exposures and the quick-look
    copies as observations); fixed, `test_fits_adapter_reads_llamas_header_dialect`.
  - ADC compensates only down to 35 deg elevation (airmass ~1.74); our
    standards' top bin is 1.5-2.0. GUI readout estimate 67 s (we charge 60).
    Neither changed yet.
  - Night checklist rewritten from the manual: PI_COI/OBSERVER/OBS_PROG/
    OBS_PID, calibrations 15:00 to sunset-30 min with darks at the science
    length, Apply calibration, sky-flat procedure, centre once on a
    standard, difference images for faint targets, ObsLog export, data via
    box.com.
  548 tests pass.
- **Applied the manual** (Akum: "everything we need to change ... apply").
  - Plan model: `readout_seconds` 60 -> 67 (the GUI's t_read); visit
    overhead 9.23 min. Standards' top bin 1.5-2.0 -> 1.5-1.74 (enqueue,
    tabletop, plan_options defaults); `std_spread_max_airmass` 2.0 -> 1.74,
    `std_high_airmass` 1.9 -> 1.7.
  - TCS catalogue: LLAMAS rotator `0.0 EQU` (was LDSS3's -62.5 HRZ) and Gaia
    PMs for standards in LCO's own units (RA s/yr, Dec "/yr). The GUI CSV
    is now written everywhere the TCS one is: site export (fmt=catalog,
    LLAMAS -> `.llamas.csv`), `/v1/obsplan` (`llamas_csv`), run-nightly/plan
    CLI (`LLAMAS_<date>_llamas.csv`), the request package.
  - The planner's bright standards (start/mid/end) now ride in the site
    plan as `standards` and go into both catalogues, the timeline file and
    the PDF timeline (they held time in the plan but no document told the
    observer to take them). 1x60s each, as in the Sep timelines; the CLI
    timeline said 2x30s, now 1x60s too. Timeline tables show tonight's
    position (LTT1020 is 20" from its standards.txt position); catalogues
    carry epoch 2000 + PM. `ref/standard_proper_motions.csv` now covers 55
    stars (LDSS3 V 8.5-12.5, dec < +30, plus Boyd), LTT4364 by hand (2.7"/yr
    needed a 2' cone).
  - `llamas_macro` is a readable summary only: LLAMAS has no macro
    language, targets go in through the Catalog tab.
  - record-night reads the ObsLog CSV export (`llamas_obslog_records`;
    FAST rows = acquisition, `_diff` skipped, date from the filename).
    `load_candidate_table` reads ID columns as str: 18-digit Rubin IDs were
    losing precision as floats.
  - Planner bug found by the 67-s change: `_free` compared
    (win_end - dur) + dur > win_end, which float error made true by a few ps,
    so a mandatory target's window-end slot was always refused. 1-s
    tolerance; `test_mandatory_fits_exactly_at_its_window_end`.
  - Request package yaml: Single/SLOW/EQU, catalogue path, cal sequence
    15:00 to sunset-30, sky flats last 15 min before sunset with the ADC in,
    data via /DATA_BAADE/LLAMAS/ + box.com. Dropped "one arc and one flat
    after each spectroscopic sequence" (Akum): the manual does not ask for
    it and the plan did not budget it.
  - Restaged (scratch DB, --exclude the two AGN): 19 visits, 12 Rubin SNe,
    6.39 h science, 19.2-min slots, no warnings; standards CD-34d241,
    LTT1020 (04:42, airmass 1.51), HILT600. Package rebuilt in
    nights/dec15_package_final, options table refreshed. 553 tests pass.
- **Self-driven night: run sheet + mid-night re-plan** (Akum asked whether the
  package assumed an observer and whether the night can run itself). It
  cannot: every slew is the TO's, and LLAMAS has no science scripting. The
  CfA package is a hand-off document; for us the catalogue CSV, finders and
  timeline are what get used. Built:
  - `/v1/plan/preview?from_ut=HH:MM|now&done=a,b`: `run_nightly(start_after,
    done_names)` starts the schedule at from_ut and drops done targets;
    bright standards are the FULL night's picks minus start and past/done
    mids (`create_schedule(standards_override=...)`), so LTT1020 does not move
    and no twilight standard appears mid-night. `match_done` ignores case,
    spaces and an SN/AT prefix; a bare WDFS name with several legs is
    ambiguous server-side. Timeline and backup rows now carry `window` and
    `latest_start` (window end at the airmass limit minus the visit). The
    ladder warning counts legs already taken.
  - `scripts/run_sheet.py`: one-page PDF + Markdown, visits in order with
    the GUI name, Observe setting, acquisition difficulty, latest start,
    vetting note (`--notes`); backups with windows; rules; the re-plan
    command. `--from`/`--done`/`--obslog`/`--redo` re-plan (two API calls:
    the full plan resolves a bare WDFS name to a leg, by logged airmass or
    else the earliest leg). Refuses a server that ignores from_ut.
  - Dec 15: both WDFS0956-38 legs have zero slack (the high leg must start
    04:49); AT2026allh 24 min, AT2026ajis 13 min. Run sheet in the package.
    560 tests pass.
- **Staged on prod** (Dec 13, 23:15 EST; Akum ran it from their own shell with the
  Stubbs key, after Render had 55ee8bc): 28 science + 4 WDFS legs enqueued,
  prod plan identical line for line to the local dry run (19 visits, 6.39 h,
  no warnings). Run sheet regenerated from prod, package re-zipped.
- **Site shows the planner's bright standards** (0e8b0e2, pushed): the plan
  table, print sheet and CSV now list CD-34d241 (evening twilight), LTT1020
  (~04:42) and HILT600 (morning twilight) in time order, from `plan.standards`
  (`api/plan_export.plan_rows`; `stdRow` in web/app.js). Visit numbers unchanged.
  The deploy emptied the prod queue, which settles the Render disk question: it
  is NOT attached, and every push wipes the queue. Akum restaged (28/28 science,
  4/4 WDFS legs); the run sheet rebuilt from prod is identical to the package's.
  Restage after any further push.
- **Plan doc reorganised for Chris** (Dec 13, late): main tab is now the case
  for the night (bottom line, why this night, the night with UT / Chile / Boston
  times, the plan, targets, decisions (a)-(f) with the options table, running
  it, to-dos). Engineering history, the remote-observing procedure and the LCO
  questions moved to a second tab, "Operations and pipeline notes".
- **10-min floor kept for Dec 15; reserve made usable** (8896a08, pushed with
  4acb951; Akum restaged 28/28 + 4/4, prod run sheet identical to the package). Scenario runs: floor 10 -> 12 SNe, 7 -> 13,
  5 -> 15 (+amjw, amro (not vetted), ambc), 3 or 1 -> still 15, time sits idle.
  The floor adds ~83 min over the ETC's asks. Akum's reasons to keep it on a
  first self-driven night: pace (new target every ~19 min vs ~14 at 5 min),
  margin on an optimistic ETC (no host light, r>21 extrapolated, S/N 10 is a
  guess), and slack for slower remote acquisitions than with Yuri. The run
  sheet now has a "Shorten to" column (2x ETC, >= 3 min, three frames) on
  bright targets only, ~50 min of reserve; rule 4 and the checklist use it
  before re-planning. Measure the real per-switch overhead from the Dec 15
  ObsLog and revisit the floor. LLAMAS manual gives NO standard-star exposure;
  the bright 1x60 s is the collaboration's, and a V~10.5 star may saturate,
  so take one FAST look on CD-34d241 first (aim 40-50k ADU peak).
- **WDFS legs only inside their bin on the site** (9b8f8c1): Right now and the
  plan window used the 1.6 site limit for legs too, so both WDFS0238-36 legs
  showed P0 at 04:42 (airmass 1.26, in neither bin). A leg's window is now its
  START times (mid-visit in the bin, the planner's test; `_leg_window`). The
  site's 10-min grid can differ from the run sheet's latest start by a few min.
- **Catalogues in observing order; package PDF backups fixed** (Dec 14): the
  LLAMAS GUI catalogue and the TCS catalogue now put CD-34d241 first, LTT1020
  before WDFS0956-38, HILT600 last (was: all three appended). Rebuilding the
  package from the local server also fixed its PDF: the 10 backups read
  "Spectrum: 3x0s" with no magnitude (the Dec 13 build could not read the
  queue); now real exposures and mags. Previous zip at
  scratchpad/Stubbs_Magellan_1215_2026.prev2.zip. /healthz now reports
  commit + process start: stage only once it shows the pushed commit.
- **P0 means an interrupt; "reserved" is its own setting** (Dec 14, Akum: P0
  should be "something just happened, look at this", not airmass bookkeeping).
  Queue targets have a `reserved` field (API, PATCH, site form; P0 always
  implies it); the planner bridge maps reserved -> mandatory. Standards' legs
  and warm-ups are staged P1 + reserved; science keeps P1/P2. Site shows a
  "standard" / "warm-up" / "reserved" tag beside the tier. P0 and P1 were the
  same integer priority to the planner, so the plan is IDENTICAL: checked by
  restaging locally (32 targets: 7 P1 reserved, 6 P1, 19 P2) and diffing the
  preview JSON (minus tier labels), the run sheet and the whole request
  package against the pre-change baseline. One catch: an empty tier printed
  "(3rd Priority)" in the TeX; `_priority_phrase` now blanks it.
- **One warm-up, not three** (Dec 14, Akum: two of the three were +16 and +18 d,
  and do the standards not check the same things?). They mostly do:
  throughput, the S/N calculator at G ~ 18, extinction and the GUI sequence.
  Only a supernova on a galaxy tests extraction against host light, the
  quicklook on a known answer and the two-image acquisition where the result
  can be checked; one visit covers that. Scheduled: 3 warm-ups 12 SNe, 2 -> 13,
  1 -> 13 (the freed 19 min is idle before the 04:49 WDFS leg; same at top 35),
  0 -> 14. `tabletop_night.py --max-warmups N` (default 1) keeps the N nearest
  peak: SN 2026alag (+5 d). Plan now 18 visits, 6.1 h: alag, 12 Rubin + AT
  2026amjw (ZTF, r 20.2, 3x240 s at airmass 1.56), 4 WDFS legs at the same
  times; ~34 min of slack before 04:49 (holds LTT1020); reserve 44 min.
  plan_options' baseline is now 1 warm-up: fast readout or 1x600 -> 15, 2x300,
  WDFS 5 min, no LTT1020 or no warm-ups -> 14 (WDFS 5 min gained nothing with
  3 warm-ups); floor 7 or 5 -> 15. Package rebuilt (26 files, 16 finders);
  3-warm-up zip at scratchpad/Stubbs_Magellan_1215_2026.prev3_3warmups.zip.
  run_tonight still tags 3 candidates (WARMUP_N); staging picks from them.
- **Correction: the 10-min floor binds to r ~ 22.3, not 21.5** (entry above,
  "floor binds to r=21.5", and the plan doc said the same). 21.4 is where
  Chris's per-pixel S/N 5 curve crosses 10 min; our target, S/N 10 per
  10-px bin, is 0.4x that curve. Calculator: r 18.9 0.3 min, 20.3 1.2,
  21.4 4.2, 22.2 8.7, 22.6 12.9, 23.0 20.5. The plan's exposures were right;
  only prose was wrong (doc, a comment in tabletop_night.py).
- **"Shorten to" on the site, not just the run sheet.** Akum looked for it on
  the site (the plan doc implied it was there). The rule moved from
  run_sheet.py to `core.snr_etc.shorten_exposure` (run_sheet re-imports it);
  `/v1/plan/preview` timeline entries carry `shorten_to` (LLAMAS science and
  warm-ups; None for WDFS legs and LDSS3); the plan table has a "Shorten to"
  column after Exp; the CSV export gains a `shorten_to` column and the print
  sheet "(late: 3x60s)". Local check: all 18 visits match the package run
  sheet, and the regenerated run sheet is byte-identical to it.
- **Selection page: empty, no Rubin light curves, unexplained flags.** Empty
  because nothing had uploaded the Dec 15 run (nights/dec15_replay/ut20261215,
  the night the queue is staged from); prod's store is wiped by every deploy,
  like the queue, so re-run `upload_selection_night.py` after each push.
  The upload fetched light curves only for ZTF objects, so all 70 Rubin
  candidates (every one of the top 18) showed "no photometry". Now Rubin
  objects get Fink-LSST forced photometry averaged to one point per night and
  band (inverse-variance flux mean, S/N >= 3); per-visit points hit the
  150-point cap after one COSMOS night. Flags now explain themselves on hover
  and on click (popover). Web files are served `Cache-Control: no-cache`: the
  browser was running a stale selection.js after a restart.
- **The nuclear flag says little as defined** (offset < 1" from the Legacy
  Survey host centre): 47% of the 43 spectroscopic SNe Ia get it, 48% of the
  unclassified, 73% of Rubin objects (median offset 0.34"; hosts at z ~ 0.25
  are about 1" across). Normalized offset (`host_norm_offset`, offset over the
  host's light radius) < 0.1 flags 1/43 SNe Ia and, in the top 25, exactly
  three of the four objects vetting called doubtful or AGN-like (amdy,
  171264332324667429, 171198427698823285); the fourth (171141216560218128) has
  a point-source (PSF) host 0.07" away. One night, four objects: a candidate
  rule, not a calibrated one. Akum chose it: the selection page now shows
  "nuclear" for host_norm_offset < 0.1 and "point-source host" for a PSF host
  within 0.3" (the upload carries host_norm_offset and host_tractor_type;
  nights uploaded earlier show neither). Display only: the pipeline's
  offset_class and its log warning still use 1". SN 2026alag (the warm-up,
  spec Ia) and SN 2026aldg get "point-source host", 2 of the 43 SNe Ia.
- Plan doc rev 329: "Why these targets" (rank -> staged -> scheduled table)
  after the target list.
- **Host position is now in the score** (Akum: "if it's something we want
  to exclude in a filter, that should be factored into the score"). P =
  w_prob x w_iaspec x w_lcq x w_hostpos; w_hostpos = 0.5 for nuclear
  (host_norm_offset < 0.1), x 0.5 for a point-source host within 0.3",
  spectroscopic SNe exempt (ScoreConfig.host_*; the 0.5s are a guess).
  Replay of the Dec 15 snapshot (nights/dec15_hostpos): 15 docked; amdy 4 ->
  36, 171264332324667429 7 -> 19, the two AGN-like objects 14/15 -> 30/31 (no
  manual exclude needed). Top 25: amdy out, AT 2026akfw in. Staged locally
  (--top 25, no --exclude): 19 visits, 14 SNe (+akfw at 03:12; amdy's COSMOS
  slot goes to 171303963715960857), 6.34 h, no warnings. Not on prod; the
  package and doc still describe the dec15_replay plan. Two low-ranked SALT
  fits (amyx, alyf) differ between replays (fit noise).
- **P barely measures "is it a Ia".** For Rubin, w_prob is Fink's SN-vs-other
  score: 0.77-0.85 for 90% of untyped Rubin candidates; w_iaspec is 1.00 for
  most of them and can only move P by +-20% by design. Among the 133 untyped
  candidates, w_prob + w_iaspec explain ~6% of log score_rate variance; U
  48%, V(z) 23%, w_lcq 13%, exposure 9%. The template tournament calls 41/43
  spec Ia "Ia" but also 4/6 spec non-Ia (3 SN II, 1 Ic), so it does not
  separate yet. SALT x1/c inside |x1| < 3, |c| < 0.3: 35/43 spec Ia; several
  top-25 fits sit at the bounds. Proposed P = P(SN) x P(Ia|SN) x P(cuts|Ia)
  x w_hostpos, calibrated on TNS-typed objects from the nightly runs.
- **Calibration attempt -> no usable Ia proxy, and no Rubin labels.**
  nights/nightly is EMPTY: the scheduled nightly selection never produced a
  run. Archive used instead: 13 wide-mode nights (Jul 13, 15; Aug 10, 13-19;
  Nov 11, 16; Dec 15 hostpos), 938 rows, 473 objects, labelled with the TNS
  dump of Dec 13: 179 SN Ia, 42 other SNe, 2 TDE, all ZTF but ONE Rubin
  object. Ia vs other SNe, objects typed only after their run (40 Ia / 20
  non-Ia, no spectral info in the features), AUC: Fink SN-vs-others 0.46,
  ALeRCE mean_ia_prob 0.49, template margin 0.53, w_iaspec 0.64, SALT
  chi2/dof 0.69. Inside |x1| < 3, |c| < 0.3: 62% of Ia vs 25% of other SNe
  (75% vs 21% on all labelled). Scripts: scratchpad calib_probe.py /
  calib_auc.py (not in the repo).
  Rubin brokers today: Fink LSST gives snnSnVsOthers (0.78 on 85 of amap's
  112 alerts, 0.72 on most others: near-constant), CATS broad class 11
  ("SN-like") only, earlySNIa on young objects only; ALeRCE no classes for
  any of our 70 Rubin candidates; ANTARES has Rubin loci (lantern_xgboost,
  SN_candies tags) but no Superphot+ typing on them. Akum: prefer a broker
  P(Ia) to building our own. Fink trained SuperNNova/early-Ia models on
  ELAsTiCC (Apr 2025 news); ask Fink whether an Ia-vs-non-Ia SuperNNova runs
  on Rubin and ALeRCE when its LSST light-curve classifier goes live.
- **SALT fit quality is now in the score (w_cuts).** P = w_prob x w_iaspec x
  w_lcq x w_hostpos x w_cuts. From the calibration set (P(Ia) among labelled
  SNe, objects typed after their run / all labelled): fit inside |x1| < 3,
  |c| < 0.3: 0.83 (n=30) / 0.94 (n=144); outside but not on a fit bound:
  0.67 (n=15) / 0.73 (n=45); railed on a bound (|x1| = 5 or |c| = 0.5): 0.33
  (n=15) / 0.34 (n=32). Median n_points is 16 inside and outside, so railing
  is not just thin data. w_cuts = 1.0 / 0.8 / 0.4 (ratios to the inside
  group); no fit = 1.0 (ScoreConfig.cuts_*). Replay nights/dec15_cuts (both
  w_hostpos and w_cuts): 0.4 on 63 candidates, 0.8 on 33, 1.0 on 93; 8 of 43
  spec Ia docked. Top 25 vs the staged dec15_replay list: out go five railed
  fits (amnv, 171202835379126344, amat, amam, 171303965909581826; now 39-53);
  in come akwg, akfw, akmk, akgi, akzy. amdy 21, 171264332324667429 12; the
  two AGN-like objects fall to 67/68. akzd (19) and allh (24) stay in despite
  x1 = 5. Selection page shows w_host and w_cuts in the P breakdown. Suite:
  577 passed.
- **Dec 14 batch shipped (d97a4a2, pushed; Render up 08:18 UT).** Akum's go-ahead.
  Local site restaged from nights/dec15_cuts (--top 25, WDFS0238-36/0956-38):
  19 visits, 15 SNe incl. the alag warm-up, 6.31 h, no warnings. Versus the
  package plan: amdy and amjw out; akfw (03:12), akgi (04:09, fills the old
  gap) and 171303963715960857 (07:18, amdy's slot) in; amnp moves to 05:09.
  Railed fits akzd and allh stay scheduled. Restaging does not remove entries
  that fell out of the top 25 (local: withdrew the five by hand; prod is
  wiped by the push, so no issue there). New package with 17 finders and run
  sheet (notes: nights/dec15_cuts_stage/notes.yaml; akfw, akgi and
  171303963715960857 noted from candidates.csv, not visually vetted):
  nights/dec15_package_cuts. Selection page uploaded locally from
  dec15_cuts (189 candidates). Prod needs Akum's restage + selection upload.
  Plan doc still describes the package_final plan. Fink note drafted for Akum
  to send.
- **Prod plan preview was a 500 since b3f826a (fixed).** Akum restaged prod
  from dec15_cuts (26/26 science, 4/4 WDFS legs, selection page 189), then
  run_sheet.py got HTTP 500 from /v1/plan/preview. Cause: the Shorten-to
  lookup did `from core.snr_etc import ...` unguarded, and core/__init__.py
  eagerly imported alert_aggregator, which needs utils/ (not in the Docker
  image). Every other core import on prod was already failing silently into
  a fallback. Fix: core/__init__.py loads its package-level names lazily
  (nothing imports them); the Shorten-to call is guarded too.
  tests/orchestrator/test_container_imports.py rebuilds the image's folders
  from the Dockerfile COPY lines and imports core.snr_etc and api.app there
  (fails on the old code with the prod error). Replica check (py3.12 venv
  with only requirements-api.txt + the copied folders, fresh DB, same
  staging): plan identical to local line for line (19 visits, 6.31 h,
  shorten_to, standards); backups same set, amdy's order differs only by
  queue id. Side effect: on prod the ETC endpoint and RANKING_PROFILES now
  import (they used to fall back); the Dec 15 plan is unchanged by it.
  Also: `conda run` prints the expanded command on failure, so a failing
  prod command shows the API key in the terminal. Use `conda activate` +
  python for key-bearing commands.
- **Plan doc rev 351 matches the new plan** (Akum asked). Bottom line (14
  Rubin SNe, 6.3 h), night table (Block A 01:52-04:29 with eight SNe, 14 min
  slack, amnp at 05:09), exposures (171303963715960857 3x300 s; 5-min floor
  would fit 16 instead of 14, plan_options with MIN_EXPOSURE_MINUTES=5;
  Shorten-to reserve ~35 min), budget, target table (akfw, akgi,
  171303963715960857 in; amdy, amjw out), "Why these targets" now explains
  w_hostpos/w_cuts with the P(Ia) fractions, rank table, backups (prod order:
  amjw, akmk, amau, ambd, ambc, amro, akwg, amdy), (d) and (e) reworded, new
  decision (g) "the score change", options table recomputed
  (nights/dec15_cuts_stage/options.md). Ops tab: two Dec 13 vetting lines
  got a "since Dec 14 the score does this" sentence.
- **Prod has a persistent disk now (Dec 14, ~15:33 UT).** Akum added a 1 GB
  Render disk; attaching it restarted the service (started 15:33:29) on an
  empty disk, so the queue staged at ~15:29 is gone and needs one more
  restage. Akum's 15:29 restage had checked out: prod run sheet identical to
  the package except amdy's backup row (queue-id tie-break). Mount path must
  be /app/data (DB_PATH ./data/queue.db under WORKDIR /app). /healthz now
  reports `db_on_disk` (os.path.ismount of the DB folder) so a deploy shows
  whether the mount is right without logging in. With a disk, deploys take
  the site down ~1 min (no zero-downtime deploys).
- **tabletop_night.py --replace.** With the queue surviving deploys, a
  restage from a new ranking would leave the targets that fell out of the top
  N queued (the queue upserts by position). The script now tags what it
  stages (requested_by = "tabletop_night", standards included) and --replace
  withdraws the program's queued, tagged LLAMAS targets this run did not
  post. Hand-added targets and other programs are never touched; a rejected
  item blocks all withdrawals; untagged entries from before the tag are left
  (and listed) until a tagged run adopts them. Standards are now built
  in-process (enqueue_standards functions) instead of a subprocess that took
  the key on its command line. tests/orchestrator/test_tabletop_replace.py
  (6 tests, real API via TestClient). Local check on a copy of the local DB
  (port 8903): top 25 -> 20 withdrew amdy, allh, akmk, akgi, akzy; back to 25
  re-queued them; run sheet identical to the package except amdy's backup
  row, as on prod. Suite 586 passed, 4 skipped.
- **e07ef9a deployed: db_on_disk false.** /healthz at 15:38 UT says the DB
  folder is not a mount point, so the disk is mounted somewhere other than
  /app/data (or the check is wrong there). Fix in the Render dashboard: Disks
  mount path /app/data, or DB_PATH=<mount>/queue.db. Until then every deploy
  still empties the queue. The LDSS3 targets Akum saw on prod are the demo
  seed (api/seed.py: Villar/Dong 26B LDSS3 list, loaded on any empty DB when
  SEED_DEMO=1), back after every wipe. Advised: SEED_DEMO=0, saved with the
  mount fix (one restart), then one restage. The landing view is fine: the
  page snaps to the next calendar night (Dec 15 LLAMAS today), but at 00:00
  UT Dec 16, mid-night, it moves to Jan 12; send the pinned link
  /?date=2026-12-15&instrument=LLAMAS.
- **One-command restage: scripts/restage_prod.py** (Akum asked to be out of
  the loop). `python scripts/restage_prod.py nights/dec15_cuts_stage` runs
  tabletop_night --replace, upload_selection_night and run_sheet with the
  settings in <stage-dir>/stage.yaml (night_dir, date, top, standards,
  exclude, compare_to; notes.yaml and prod_check/ by convention), checks
  /healthz first (warns if db_on_disk is false), then says whether the run
  sheet changed since the last restage and whether it matches compare_to.
  Key: $MAGNETS_API_KEY, else $STUBBS_KEY, else the *Stubbs* group in
  ~/.magnets_credentials (GROUPS_JSON object or shell lines). It reaches the
  scripts through MAGNETS_API_KEY in their environment; all four scripts
  (tabletop_night, upload_selection_night, run_sheet, enqueue_standards) now
  default --key to that variable, so no key on a command line and nothing for
  conda run to echo. Claude does not run it against prod (live key); Akum
  runs it. nights/dec15_cuts_stage/stage.yaml written (git-ignored).
  tests/orchestrator/test_restage_prod.py (10). Unattended (launchd after
  the 09:30 selection) was discussed and not set up: it needs Full Disk
  Access and would restage the observing queue without anyone choosing.
- **Why db_on_disk stayed false: prod is not the Docker image.** Akum's
  Render page (Dec 14, ~16:00 UT) shows service MAGNETS-collab as a native
  **Python 3** runtime on Starter, disk 1 GB at /app/data. So the Dockerfile
  and render.yaml are not what prod runs: the app runs from Render's repo
  checkout (/opt/render/project/src), and the default DB_PATH ./data/queue.db
  resolved there, beside the disk, not on it. Fix: DB_PATH=/app/data/queue.db
  in the Environment tab. (The b3f826a 500 still came from core/__init__'s
  eager imports; tests/orchestrator/test_container_imports.py models the
  Dockerfile layout, which is stricter than the real checkout.) Akum's
  restage at ~15:54 straddled the SEED_DEMO redeploy: queue went to the old
  instance, run sheet came from the new empty one (0 visits).
  restage_prod.py now fails with a reason when the site restarted during the
  run or the plan has 0 visits.
- **Prod queue now survives deploys (verified Dec 14, 16:05 UT).** With
  DB_PATH=/app/data/queue.db set, /healthz reports db_on_disk true (15:58).
  Akum restaged with restage_prod.py (prod run sheet = package except amdy's
  backup row), then 0c3dcab was pushed (live 16:04:24); run_sheet from prod
  at 16:05 was identical to the pre-push sheet (19 visits, 6.31 h). So: no
  restage after a push any more; restage only to stage a new ranking. A
  deploy takes the site down ~1 min. SEED_DEMO=0 on Render, so no Villar
  LDSS3 seed. Follow-up: render.yaml and the Dockerfile describe a Docker
  service that prod is not (native Python 3; build/start commands live in
  the dashboard); worth correcting so nobody trusts them.
- **Selection rerun + compare (Dec 14): scripts/rerun_compare.py.**
  `rerun_compare.py nights/dec15_cuts_stage --run` reruns the wide selection
  for the staged night (fit cap 2000, no orchestrate, no funnel history) and
  writes compare.md: the plan's targets then vs now (rank, predicted r,
  phase, TNS type), why a dropped one fell out, newcomers to the top 25, and
  a verdict (CHANGE / look / keep). It writes a stage folder for the rerun
  and prints the restage and package commands. Test run 16:39-17:34 UT
  (55 min): 993 Rubin objects reached the fits, so the default cap of 300
  WOULD bind tomorrow (it dropped ~690); the rerun's 2000 covers it.
  Verdict "no clear reason to change": 171303963715960857 (scheduled P1) now
  cut before its light curve is fetched, AMNP 0.7 mag fainter, AKZD rank 34;
  newcomers AMDX #6, ALQZ #10, AMDO #12 (Ibc template), 171303970888745122
  #24. make_request_package.py --key now defaults to $MAGNETS_API_KEY.
- **Group sheet -> queue (Dec 14): scripts/import_sheet.py reworked.** The
  collaboration's "MAGNETS Targets" workbook gets a tab per night (" LLAMAS
  15th Dec - full night", leading space); the group adds suggestions there.
  The importer reads the tab straight from the sheet's link (shared by
  link, xlsx export, no download), finds the tab by a unique part of its
  name, and reads the real rows: "3×1200 s (4×1200 s preferred)",
  "~21.5 mag/as^2" (surface brightness), blank degree columns (falls back
  to sexagesimal), Additional Note/Order, Best Observed and Phot? into the
  notes. Notes start "group sheet:"; --replace withdraws earlier imports no
  longer on the sheet. A row at the position of one of our queued targets is
  skipped (the queue merges same-position targets in a program, so it would
  overwrite and demote ours).
  - Policy (Akum): our targets take priority; fit the group's in depending
    on how many come. So rows go in under the CfA-Stubbs key with
    --tiers backup (default): sheet 1-3 -> P4, 4-5 -> P5; --promote NAME
    restores a row's sheet priority. Not P3: the planner doubles a setting
    target's value, which lifts a P3 level with a P1 (a setting P3 took the
    last hour from four of our P1s in the test).
  - Local test (magnets-sheettest, port 8903, scratch DB, demo keys), Dec 8
    rows as stand-ins (the Dec 15 tab was empty at 17:35 UT): no rows ->
    run sheet identical to prod; 8 rows as backups -> our 22 visits
    identical, theirs listed under Backups; 2026amin promoted (3x1200 s,
    ~70 min) -> in at 02:14, costs 171264332324667429, AMAS, AMEH,
    171303963715960857. Restaging on top leaves sheet rows alone.
  - FOUND: under another program's key the planner's night balance shares
    our night by season allocation (CfA-Villar 25 dark h vs our 10), so
    another group's LLAMAS targets get in whatever their tier (8 Dec 8 rows
    as CfA-Villar cost 6 of our 14 science targets). The planner never asks
    whose night it is. Not changed the day before the night; file sheet rows
    under our key. Needs an owner's-night rule before shared nights matter.
  - Plan fixes (api/scheduler_bridge.py, run_sheet.py,
    make_request_package.py): a target that names a requester other than
    our ranking (or carries the sheet mark) keeps its frame count (the 900 s
    cap had turned 3 x 1200 s into 4 x 900 s; a gap-filled visit keeps the
    count with longer frames), never gets "Shorten to", and the run sheet
    says "science P4, for Conor", its band, and its note.
  - Morning order: rerun_compare --run (~08:30 Boston) -> restage if told
    -> sheet cutoff -> import --dry-run with the key (checks positions) ->
    import --replace [--promote ...] -> run_sheet + make_request_package.
- **render.yaml and the docs now say what prod runs (Dec 14).** Dashboard
  values from Akum: build `pip install -r requirements-api.txt`, start
  `uvicorn api.app:app --host 0.0.0.0 --port $PORT`, health check /healthz,
  env DB_PATH, GROUPS_JSON, SEED_DEMO, SESSION_SECRET and nothing else.
  render.yaml is now that native Python service (MAGNETS-collab, starter, 1
  instance, 1 GB disk at /app/data, DB_PATH=/app/data/queue.db,
  SEED_DEMO=0), headed by a note that the dashboard is the source of truth
  and Render does not read the file (the service was not made from it; the
  old file was always Docker, magnets-queue-api). Dockerfile marked unused
  and untested. docs/design/deployment-plan.md has a new §0 "What prod
  runs"; stale prod comments fixed in api/app.py, core/__init__.py and
  requirements-api.txt (comments only). test_container_imports.py is now
  tests/orchestrator/test_prod_imports.py: it copies the git checkout
  (tracked + untracked-not-ignored, so utils/ and config.py are there, as on
  prod) and blocks every top-level import outside the stdlib, the checkout
  and the installed dependency closure of render.yaml's buildCommand.
  Checked in a scratch worktree: with the pre-3d253fa core/__init__ it fails
  on matplotlib (alert_aggregator -> utils/plotting), as prod did; an API
  module importing core.peak_fitting fails on scipy, which the old folder
  model passed. Two dashboard settings left for Akum (a restart each): prod
  has no SECURE_COOKIES, so the session cookie is not https-only; and the
  start command has no --workers 1, so uvicorn takes WEB_CONCURRENCY if
  Render sets it.
- **LLAMAS training recording vs today (Dec 14, evening).** Akum watched the
  support astronomer's Zoom walk-through (Wispr: "YAMAS Control GUI Observer
  Training"). It shows GUI v1.0.x with 22 cameras, so Sep 2025 to Feb 2026;
  the change log says all 24 cameras are back since 2026-09-23. Two
  catalogue changes came out of it (pushed; the package is built locally,
  and the site's llamas_csv export also goes to one-decimal Dec, no backups):
  - `llamas_gui_catalog` writes Dec with ONE decimal on the seconds
    (`dec_dms(places=1)`): the training showed the GUI parser taking only
    SS.S for Dec, and LLAMAS headers write DD:MM:SS.S. RA keeps two. The TCS
    catalogue is unchanged.
  - The GUI catalogue now lists the backups after the night's pointings
    (`backups=`), and `make_request_package` makes finder charts for them;
    `plan_to_backup` carries the overflow's ra/dec. Checked on the local
    replica (port 8903, demo key): 36 lines, backups after HILT600, every
    Dec SS.S; a backup finder renders. Tests 617 passed, 4 skipped.
  - The package in nights/dec15_package_cuts predates this: rebuild it in
    the morning in any case (doc to-do suggested).
  - docs/design/llamas-night-checklist.md updated: recording as a source and
    what in it is stale, CCD-yellow expectations, don't sort the catalogue,
    open every arc and flat, FAST test-exposure estimates (from the S/N
    curve, unverified), stale stage paths fixed.
  - Akum's rebuild in a new tab (f8ce856 code): 28 GUI lines, 20 pointings
    then 8 backups, 25 finders (the three bright standards get none by
    design). It first failed with "give --plan-json, or --api and --key"
    because $STUBBS_KEY was empty in that tab. make_request_package now
    finds the key like restage_prod (`find_key`: $MAGNETS_API_KEY, else
    $STUBBS_KEY, else the Stubbs entry in ~/.magnets_credentials) and logs
    only where it came from. Two tests in test_restage_prod; 619 passed.
  - The package folder held a run sheet from 03:16, older than the request
    PDF (backup order differed). make_request_package now writes the run
    sheet itself (`run_sheet.write_run_sheet`, split out of run_sheet.main)
    from a copy of the same plan answer, with `--notes` for the Note column.
    Akum: the request PDF is housekeeping only (Chris confirmed we observe
    ourselves, so nobody at LCO works from it); the run sheet is the night's
    document. Test in test_request_package_finders; 620 passed.
  - "Shorten to" now DROPS FRAMES and keeps the frame time (Akum's call):
    3 x 200 s goes to 1 x 200 s, not 3 x 60 s. Each SLOW readout is ~1 min
    (SLOW_READOUT_SEC = 60), so 3 x 60 s spent as long reading out as
    exposing. The floor is the fewest frames giving max(3 min, 2 x ETC), at
    least one. Dec 15: alag, amom, akzd, amnp to 1 x 200 s (8.7 min each),
    amas and ameh to 2 x 200 s (4.3 min each), allh still "no"; reserve 43
    min (was 36, which counted no readouts). Same function feeds the site's
    plan table (core.snr_etc.shorten_exposure). 620 passed.
  - The 60 s was a second readout figure next to the planner's
    `LLAMASConfig.readout_seconds` (67 s, the GUI's). Now one figure:
    `core.snr_etc.SLOW_READOUT_SEC = 67.0`, and the config's default is that
    constant (it lives in the light module because orchestrator.config
    imports astropy, which the prod import test can't load from core).
    Dec 15: 8.9 and 4.5 min per target, reserve about 45 min.
- **Wenkai's 2025amlc on the Dec 15 tab (Dec 15 morning).** "Unusually Blue
  Rubin TDE Candidate in AGN, recently fast-fading", g 22.8, 4 x 1200 s (5
  preferred), sheet priority 1; transits ~03:00 UT at airmass ~1.07. Local
  copy of the queue (magnets-amlc, port 8904, scratch DB, demo keys; staged
  with restage_prod --api localhost, run sheet identical to the package's
  but for the 45-min reserve):
  - As a backup (P4), and even promoted to P1, the planner leaves it the top
    backup: one 89-min visit loses to our 19-min ones.
  - Held a slot (reserved): in at 02:15-03:44; our science 14 -> 10, losing
    AT2026amas, AT2026ameh, 171303963715960857 (P1) and AT2026akfw,
    171264332324667429 (P2), all kept as backups; reserve 45 -> 36 min.
    60 min instead of 80 costs 4 (keeps akfw).
  - New: `import_sheet.py --reserve NAME` holds a row a fixed slot at the
    sheet's own priority (implies --promote). Every row is now posted with
    its reserved state, so a later import without --reserve releases it.
- **Airmass chart in the run sheet (Akum, after Conor's Dec 8 chart).**
  scripts/airmass_chart.py draws each visit's airmass in its slot (thick)
  and the same target all night (thin), WDFS legs grey, another group's
  target red, LTT1020 a dot, the planner's 1.6 limit dotted. write_run_sheet
  writes Airmass_<date>.png beside the sheet whenever it builds the PDF, and
  the PDF gets it as its last page. Style: scripts/mplstyle.txt (Akum's).
  Tested that the chart's airmass is the planner's. 625 passed.
  - In the request PDF too (Akum): make_request_package draws the chart once
    and puts it under the night's Observing Timeline (before Data Transfer),
    and hands the same PNG to the run sheet. A night given no chart leaves the
    request as it was. 630 passed. Committed, not pushed: these scripts run on
    the laptop, so a rebuild picks it up without a deploy.
- **FOUND: the greedy order takes setting targets late.** AT2026akfw,
  171264332324667429 and AT2026allh are best at twilight (airmass 1.08-1.11,
  transit ~01:12-01:24 UT) but are planned 03:12-04:09 at 1.41-1.52, after
  akwc, ameg, amom and akzd, which transit ~03:15 and would be as good
  later. The greedy step takes the lowest airmass NOW and never asks who gets
  worse by waiting. Reordering the same visits within the same gaps (fixed
  items kept): those three to 1.17-1.20, the four to 1.06-1.07, nothing
  worse. AT2026ajis (r 23, our faintest) sits at 1.42 at 05:51 against 1.00
  at 02:39; moving it needs a move across gaps. Not changed yet.
  - Built (Akum's go): `planner.reorder_for_airmass`, run after the greedy
    fill. Same visits and lengths; reserved blocks (warm-up, WDFS legs,
    reserved targets, LTT1020) stay put; visits move within and across the
    gaps between them. Cost: effective exposure lost to airmass,
    sum(exp x (1 - mean X^-1.2)) (time at fixed S/N ~ seeing^2 ~ X^1.2).
    Local search from the greedy order. Rules, each added after a local run
    showed why: a move must save >= 0.05 min and the whole reorder >= 1 min
    (else the greedy order stands; with 2025amlc an unguarded run reshuffled
    for 0.1 min); gaps run block to block (the greedy left 15 min idle before
    LTT1020 that a swap could use); each gap packs early or late, whichever
    costs less (packing early pulled the rising RA-10h batch to worse
    airmass); no visit worse than the greedy plan's worst (unguarded,
    171303963715960857 went 1.29 -> 1.53); and a visit never ends up behind a
    lower-priority one it led (unguarded, AT2026akwc P1 went 01:52 -> 05:51;
    three planner tests pin "P1 first" and failed). Off when slews change
    visit lengths. Config: reorder_for_airmass, airmass_time_exponent,
    reorder_min_gain_minutes, reorder_keeps_priority.
  - Dec 15 (local copy): without 2025amlc 38.2 -> 32.6 min lost (akfw 1.41
    -> 1.21, 171264332324667429 1.51 -> 1.27, allh 1.41 -> 1.21, amnp 1.24 ->
    1.02; akwc keeps 01:52); with 2025amlc held in 34.4 -> 31.1 (ajis 1.42 ->
    1.08, akgi 1.06 -> 1.38, allh stays 1.38 behind akwc). Without the
    priority rule: 26.6 and 28.3. No overlaps, nothing past its latest start
    or outside its window, same hours. Tests on tonight's trap; 628 passed.
- **The site names who a sheet target is for (Akum: "Wenkai's proposal
  should also show up on the website").** It did show, but as CfA-Stubbs
  only, the program whose key imported the sheet; Wenkai appeared nowhere.
  The plan rows already carried requested_by; the dashboard's queue and
  target rows now do too (request_fields, so our ranking's own targets name
  nobody), and the plan table, the queue and the Right-now cards print "for
  Wenkai" under the program, the sheet's note as the plan row's tooltip.
- **Diagnostics on the selection page (Akum's ask, Dec 15).** Four panels
  between the summary and the ranked table, drawn in the browser from the
  upload's own fields (prod has no matplotlib): redshift by source (spec-z
  from TNS or a NED host, Legacy host photo-z, or only the SALT2 free-z);
  peak magnitude, the top 20 by rank against the rest; the sky, shaded where
  a target reaches airmass 1.6 in tonight's dark time at Las Campanas; and
  peak magnitude against measured z with a SN Ia at peak (M = -19.3, flat
  LCDM 70/0.3, no K-correction). Light-curve z is left off the last panel:
  it is fitted as a Ia, so it sits on the line by construction. Dec 15: 95
  of 189 have a measured z (73 spec, 22 host photo-z). Checked against
  astropy: distance modulus exact at z 0.1 and 0.3, altitudes within 0.1
  deg, dark window within 2 min of the planner's 01:12-08:03. The z-source
  hues passed the dataviz palette check in both themes. Local only; push
  after Akum's meeting with Chris, on their word.
- **nights/ cleaned (Akum).** Kept dec15_package_cuts, dec15_cuts (the
  ranking; its candidates.csv fills the ledger), dec15_cuts_stage (stage.yaml,
  notes.yaml), nightly and funnel_history.jsonl (the daily selection). The
  other 34 entries (446 MB, not in git) are in the Trash as
  RubinAlerts_nights_20261215.
- **Re-plan after the Dec 15 meeting with Chris (14:01 UT) and his email
  "stuff for Llamas".** What he asked for: our own white dwarfs, not LCO's
  bright standards; one featureless white dwarf walked across the night 4-5
  times for extinction ("completely common mode in the spectrum of that
  star"); "the flux calibrator close to zenith and over at two airmasses";
  faint targets, 2025amlc above all, after moonset; exposure that follows
  the moon; a 10 deg zenith cone (Baade is alt-az). The group meeting at
  15:02 said the same: HST-calibrated (Boyd) white dwarfs for flux,
  featureless blackbody white dwarfs for the atmosphere. Code:
  - orchestrator/sky.py: the time a visit needs, relative to dark sky at the
    zenith, T/T0 = (s a + b) / ((s + 1) a^2): source s = 10^(-0.4 (m - 20.4))
    over the sky in the aperture, transmission a (0.12 mag/airmass), sky b
    = dark sky plus Krisciunas & Schaefer moonlight, times X^1.2 for
    seeing. Dec 15, 38% moon: 2025amlc (g 22.8) 1.8 at 02:12, 1.2 just after
    moonset; WDFS0238 (G 18.2) 1.09 vs 1.07. A shape, not a calibration (V
    band, LLAMAS is 350-970 nm).
  - config.exposure_sky_model (on): the airmass reorder costs visits by 1/T
    instead of X^-1.2, and a reserved science visit goes to the minute
    where its mean T is least (every minute of its window scanned, checked
    minute by minute for band, moon, cone and UT tag; the old nearest-free
    rule is the fallback). A target with its own airmass band (a standard's
    leg, an extinction visit) is placed by airmass as before: it is there
    for its airmass. Lengths are unchanged; only placement moves.
  - config.zenith_avoid_deg = 10: refused in the reserved pass, the greedy
    fill, gap fill, the end-of-night stretch and the reorder.
  - "[UT hh:mm-hh:mm]" in a target's notes pins it to that stretch
    (_find_window masks it; compute_observability drops it, with the reason,
    if its band is never met there).
  - config.facility_standards = False: no CD-34d241 / LTT1020 / HILT600.
    That also ends the LTT1020 timing question (and its 9-20 min of idle).
  - tabletop_night: --standards takes "NAME:minutes"; --extra CSV posts
    reserved calibration visits (restage_prod passes both from stage.yaml).
    Warm-ups opening together go in the order their windows close.
  - Run sheet: the visits of a non-Boyd airmass-binned star say "extinction
    star"; the plan carries each target's band (g for the Cooke star).
  Staging (nights/dec15_cuts_stage): extinction star BB060432-365105 (Cooke
  2026, g 17.43; Chris's pick), 5 visits of 3x30 s (his 90 s, half moon), each
  with its own band (the queue dedups by position and band) and UT tag:
  01:12 (X 1.51, the first warm-up), 02:38 (1.17), 03:50 (1.05, done by
  moonset), 06:30 (1.06), 07:49 (1.23). It transits 8 deg from the zenith at
  05:08, inside the cone 04:39-05:39. Its PM (Dec -0.112"/yr) is in
  ref/standard_proper_motions.csv. One flux standard, WDFS0238-36, at
  3x140 s (Chris's 420 s for a half moon): 02:17 at X 1.02 (just out of the
  cone) and 05:32 at 1.55. Akum's catch: I first kept WDFS0956-38 too, but
  "one star many times" was about the extinction star, and for flux Chris
  said "the flux calibrator", singular. WDFS0956's high leg was in any case
  only possible 04:35-05:09, inside 2025amlc's slot.
  Local plan (port 8904, demo key): 18 visits, 6.19 h of science as before
  the meeting; 2025amlc 04:01-05:30 at X 1.09-1.23 (was 02:15-03:44, moon
  up); AT 2026amap kept; ajis, allh and the P1 risers amas, ameh are
  backups. Calibration is 86 min (5 x 10.7 + 2 x 16.2). The planner warns
  the extinction span is only 0.46 (1.05-1.51); a twilight visit at 00:50
  UT (X 1.70, inside the ADC's 1.74) would help, noted on the sheet.
  Darks are needed at 30, 140, 200, 220, 250, 300 and 1200 s.
  639 passed, 4 skipped.
- **Exposure that follows the moon, calibrated to Chris's ETC (Dec 15,
  after d1eafbe).** Our staged targets' exposures now stretch with the moon
  over the visit (`moon_scaled_exposures`, cap x2): the visit's mean of
  (sky with moon / sky without) at the same airmass, from
  `orchestrator/sky.moon_ratio_grid`. Reserved visits, standards and now
  anything a person asked for (`asked_exposure`, below) keep their
  exposure. The run sheet says "exposure x1.27 for the moon".
  - Chris's tarball (llamas-etc, observe.py: K&S 1991 moon plus ESO
    SkyCalc colour, measured throughput) was read, not run. Against it on
    30 red-limited WDs my first model had the moon about 2x too strong for
    faint targets. Fit: M_EQ 17.75, MOON_WEIGHT 0.35, 12% rms. Half moon
    now costs x1.29 at r 19 and x1.35 at r 22-23 (was x1.29 to x1.95).
    Blue-limited stars feel the moon more in his ETC; ours is red-limited.
  - Tonight: akzd x1.16, akfw x1.27, aidn x1.17, the rest ~1. 2025amlc
    still 04:01-05:30, after moonset.
- **Phase mix (Chris and Akum, Dec 15).** `tabletop_night --phase-mix 3`:
  at least 3 staged SNe each early (<= +3 d), mid (<= +15 d), late; P1 is
  the best 2 of each. Staged 10 early, 12 mid, 3 late. Planned: early ameg,
  amnp, amom; mid alag, akzd, akfw, amap; late aidn, akgi. akwc (mid) fell
  to P2 and a backup.
- **Conor's two rows on the Dec 15 tab.** 2026anie ("new rising Shadow
  transient", r 19, 3x900 s) and 2026adpo (r 21.5, 3x1200 s; the note says
  a Virgo galaxy, but RA 56.3 Dec -35.6 is Fornax). Local copy, each case
  re-imported with --reserve 2025amlc:
  - As backups (the default) or promoted to P1: plan unchanged. A 54 or
    69 min visit loses to our 20 min ones.
  - Reserved, 2026anie alone: it takes 04:01-04:55 and 2025amlc drops out.
    2026anie transits 6 deg from the zenith; the 10 deg cone blocks it
    01:54-03:08, so its only room was 2025amlc's.
  - Both: possible if extinction visit 3's tag widens to 03:30-04:38 and
    the WDFS0238 high leg is tagged 05:43-06:15. Then 2026anie 03:09-04:03,
    BB 04:03, 2025amlc 04:14-05:43, WDFS high at X 1.63 (closer to Chris's
    "over at two airmasses"). Lost: akfw, amnp, amom (two of three early).
  - 2026adpo: no room without dropping four more. Backup.
- **Fixed: a crowded-out reserved target was reported "not observable".**
  The bridge used one reason for both planner failures. Now: "reserved,
  observable 01:12-07:11, but no free slot that long: the other reserved
  visits fill its window".
- **Fixed: the moon stretched other people's requests.** Conor's 3x1200 s
  came out 3x1440 s. The bridge tags a requested row `asked_exposure`
  (zero-weight keyword, like `warmup`) and the planner leaves it alone.
  A ledger test's 30-min bound now scales with the moon factor. 641
  passed, 4 skipped.
- **The moon steers a request instead of stretching it (Akum).** In the
  greedy score a request's airmass becomes the airmass at which the visit
  would cost what the moon costs it, X * f**(1/1.2). A faint request under
  a bright moon scores as if low in the sky; a bright one barely moves. Same
  weight as airmass, so it orders within a tier and never jumps one. The
  reserved pass (cheapest-sky slot) and the reorder (never into moonlight
  for f = 1) already did this for requests. Test: two P2 requests side by
  side 47 deg from the moon, the faint one a hair higher; airmass alone
  takes it first, the moon takes the bright one first; neither exposure
  changes. Tonight's local plan identical. 642 passed, 4 skipped.
- **A request runs as given or not at all (Akum).** No shortening for
  room, no moon stretch, and now no padding: the gap fill and the
  end-of-night stretch left a request's frames alone only by accident (the
  test's last request came out 3x500 s for 3x400 s asked). Both skip
  `asked_exposure` targets; the gap stays idle. So no 3x300 s for 2026anie:
  it is a backup at 3x900 s, or a held slot at 3x900 s at the costs above.
  Tonight's plan identical (2025amlc 4x1200 s). 642 passed, 4 skipped.
- **Our rows for the group sheet** (Chris: so people see we have a plan):
  nights/dec15_cuts_stage/sheet_rows_ours.tsv, tab-separated in the tab's
  column order, for Akum to paste. No Sheets editor connector here.
  Superseded by sheet_rows_ranked.tsv: all 24 staged SNe that are up
  tonight (2026alsq and 2026amjx never reach airmass 1.6), Plan A's 9 first
  at sheet priority 1/2, then 15 backups at 4; note column "Stubbs rank N
  of 24". The importer skips them (already queued), so no duplicates.
- **Packets name each calibration star's role (5f9b65a, local).**
  BB060432-365105 is the extinction star (5 visits); WDFS0238-36 is the
  flux standard (zenith and high airmass). The packet and run sheet had
  "bright flux standard" and "WDFS leg". Same commit: a held request whose
  window is shorter than its visit is left out, not cut (Plan B had
  2026anie at 3x890 s). 643 passed, 4 skipped.
- **Transcript check on "overkill" (meeting 35:13).** Chris said it of the
  flux calibrator ("close to zenith and over at two airmasses also"); the
  extinction star is the "hit it four or five times" at 21:14. So the WDFS
  high leg is his. Dropping it frees 16 min; Akum to decide.
- **Plan B (Conor's two as real targets), nights/dec15_planB_stage/.**
  2026anie 03:08 (3x900 s), 2026adpo 04:14 (3x1200 s), 2025amlc 05:41-07:11
  (4x1200 s, airmass to 1.65), each pinned by a [UT] tag
  (pin_requests.py); calibrators re-timed around them. Two traps: a new
  airmass_max posts a NEW queue entry (the queue keys on position and
  airmass range), so the pin script now withdraws the old one; and extinction
  visit 4 at 07:08 sat on the end of 2025amlc's slot (the reserved pass
  places least-slack first, lowest airmass), so its tag opens at 07:12.
  Science 5.97 h, but only 3 of our SNe (alag, akzd, amap). Packets:
  nights/dec15_package_planA/ (rebuilt with the labels) and
  nights/dec15_package_planB/, both from saved previews, 29 finders each.
- **Exposures to Chris's S/N, not a typing floor (Dec 15, afternoon).** Chris
  on the sheet rows: "the scalings with magnitude ... don't make much sense.
  We're not going to get much of use at 22.4 in 750 sec"; "SNR of 10 amounts
  to a 10% fractional flux uncertainty. Let's make sure we get really good
  (>30) SNR on the bright ones"; S/N is per spectral resolution element.
  Cause: the staging target was S/N 10 per 10-px bin (~3 per pixel, the
  August typing placeholder never answered), under a 10-min floor, so
  everything brighter than r ~22.3 got the floor and only the moon told
  them apart (r 18.9 at 3x230 s, r 22.4 at 3x250 s). Fix, staging only (no
  site change): `tabletop_night --snr-element 30 --max-exposure 45`
  (stage.yaml snr_element/max_exposure). Time = chart x (S/(5 sqrt 2.6))^2,
  2.6 px per element in green, scaled by 20/26.2 to Chris's llamas-etc run
  (r 22.4, 1200 s, X 1.2, 0.8", dark: S/N ~5 per pixel; our chart said 26 min).
  SNe needing more than 45 min dark are left out (119 of 189 reachable): r
  <= ~20.6. Bright TNS-typed SNe ranked low before (the merit favours
  higher z) are now in reach, so the phase mix survives (late: aklf +16,
  akll +18, akxa +19). Plan A: alag, amom, akuu, akzd, alri, aklf, akwg + 2025amlc,
  5.95 h. Plan B: alag, amom, amvl + the three requests, 6.02 h.
  The LCO page Chris sent (LLAMAS Observing Cookbook): green R 1290-2270
  (median 1790, so ~3 px per element; 2.6 is conservative), slow readout
  60 s, ADC to airmass 2.0, elevation limit 30 or 32 deg (both on the page).
  So the WDFS high leg went to 1.70-1.89 (bins in stage.yaml): 06:01 at X
  1.78 in Plan A (was 1.55). Plan B keeps 1.51 (boxed in by 2025amlc).
- **Twilight extinction visit (Akum, Dec 15).** The planner's night starts
  at 18 deg, so `run_sheet.py`/`make_request_package.py --pre-dark YAML`
  put timeline rows first (restage_prod passes stage.yaml pre_dark):
  BB060432 at 00:35 UT, X 1.83 -> 1.73, sun -11.5 deg. Extinction span is now
  1.03-1.83 (the planner's warning does not see the pre-dark row).
  BB042731-070802 (Cooke list, g 16.9) would be high at both ends (1.5 at
  00:30, 1.74 at 07:05, 2.0 at 07:30); asked Chris, BB060432 kept for now.
- **Our rows on the group sheet come back as requests.** Akum pasted our
  ranked rows; the importer skips rows at positions we stage, but the faint
  ones dropped by the S/N cut (akfw, aidn, akgi, ameg, amap) came in as P4
  requests at 3x200-250 s, and ameg got a Plan B slot. Locally withdrawn;
  the sheet needs the new rows (sheet_rows_ranked.tsv regenerated).
  Akum: "Anything on the spreadsheet that's marked as stubs, you can ignore
  all the time." `import_sheet.py` now skips rows whose Requested By names
  Stubbs (58884f8).
- **Run sheet: S/N column in, "Shorten to" out (Akum, Dec 15).** Each visit
  shows its estimated S/N per resolution element, dark sky:
  `core.snr_etc.element_snr` for SNe (the staging ETC, moon stretch divided
  out), `star_element_snr` for the calibration stars (Chris's S/N 30 table,
  log-interpolated). Plan A: our SNe ~29-37, WDFS ~40, BB060432 ~27 at
  3x30 s, 2025amlc ~13 (an SN Ia r-band estimate on a g 22.8 TDE: rough).
  "Shorten to" was dropped: every visit is planned to its S/N and requests
  run as asked, so cutting frames only loses S/N. The running-late rule now
  skips the lowest-tier science target ahead instead. The site's plan table
  still shows "Shorten to" (old typing rule); prod untouched.
  Also: the packet printed the extinction star's g 17.43 as "Gaia G"; each
  standard now keeps its own band (BB: SDSS g, WDFS: Gaia G), and the span
  warning says how far the twilight leg widens it (1.05-1.78 in Plan A).
- **Standard frame times, SLOW only (Chris, Dec 15).** "consolidate to 3-4
  standard exposure times" (LCO wants a dark stack per time) and "just do
  slow readouts for all images". The planner splits a visit into equal
  frames of any length (Plan A had 30/140/200/230/290/490/500/510/1200 s).
  `run_sheet.snap_frames` (packet and run sheet, client side, no push) snaps
  our visits and backups to 30/200/500/1200 s, least shutter+readout, >= 3
  frames, keeping 97% of the planner's split's S/N with read noise counted;
  requests keep their frames; the timeline is re-timed (Plan A still ends
  08:00, BB leg 3 starts 3 min late). First try was Akum's 150 s set; Akum
  was surprised at many short frames, rightly: in Chris's llamas-etc one
  frame's read noise (2.46 e- over 3 px, 18.2 e-^2 per fibre per element)
  equals ~2 min of dark sky (0.146 e-/s), so 6x150 s gave less S/N than the
  planner's 3x290 s; holding S/N, 150 s cost +24 min, 200 s +7 min.
  Also found: llamas-etc's noise is sqrt(N (sky + detector)), with no
  source photon noise. With it (3-fibre optimal aperture at 0.8"), its S/N
  30 is really ~18 at r 19, ~20 at r 20, ~23 at r 21; our SNe are ~18-23
  per element, not 30. Raised with Chris; exposures not changed.
- **Darks taken at 30, 200, 500, 1200 s (Akum, Dec 15 afternoon): every
  frame tonight must be one of those.** snap_frames already holds our
  visits to them; a request at another time (2026anie, 3x900 s) is dropped
  from the backups (as asked or not at all) and flagged if a re-plan
  schedules one. Re-plan path dry-run on the local server (from 03:30): all
  frames standard, anie out. The catalogue went up through LCO's portal;
  the GUI reads /home/llamas-admin/images/catalogs on llamas1, so check it
  in the Catalog tab at the start of the night.
- **Agreed with Chris: S/N > 30 for r < 20, ~10 fainter; requests as asked.**
  The S/N column now counts every frame's read noise (ETC model). Plan A:
  alag 32, akzd 32, aklf 30, akwg 30, alri 27 -> 31 (snap_frames tops up an
  r < 20 SN of ours when nothing later starts late and no calibration leg
  moves: alri took a 4th 200 s frame in the gap before the 06:01 WDFS leg).
  amom 26 and akuu 28 stay: a frame more would push extinction legs 12-17
  min out of their bins. Extinction star 3x30 s reads ~18 per element (read
  noise dominates 30 s frames). Sheet rows regenerated (alri 4x200s). The header lists the frame times for the
  darks; 900 s only for backup 2026anie. Acquisition column and rule 1: no
  FAST frames, check the target in the first SLOW frame. The site's plan
  table still shows the planner's split.
- **2025amlc slot checked (Akum: far enough from moonset?).** Yes: the moon
  is at -1.7 deg by 04:10 and 78 deg away; amlc is at its best airmass
  (1.09-1.22 over 04:01-05:30). Later only costs airmass (1.54 by 07:00).
- **Plans 1 and 2 replace plans A and B (Akum: "can we fit the P1s?").**
  Plan A had 3 P2s in (akuu, akzd, alri) and 3 P1s as backups: amnp and amjw
  (r 20.2-20.3) were staged at S/N 30, 3x580-610 s. Two staging options,
  both client side (tabletop_night, restage_prod, stage.yaml):
  `snr_faint: 10` (S/N 10 for r >= 20; which SNe are staged is still
  decided at S/N 30 for all: at S/N 10 for selection too, flat r 21-22
  objects crowded out the typed bright SNe and aklf) and `reserve_p1: true`
  (the 6 P1s placed before the greedy pass; snr_faint alone only swapped
  P1s for P1s). Plan 1 (nights/dec15_plan1_stage): alag, akll 5x200, amom
  6x200, amnp 3x200, amlc 04:01-05:30, aklf 3x500, amjw 3x200, akwg 3x500,
  every calibration leg; all 6 P1s, 5.68 h, 19 min idle before akwg (its
  window opens 07:15). Plan 2 (nights/dec15_plan2_stage, + Conor's 2026adpo
  3x1200 s): adpo is in the 10 deg zenith cone 02:13-03:27, so it goes
  after amlc, 05:31-06:40, on the WDFS high leg's only slot (X 1.70-1.89 =
  06:01-06:21); that leg is dropped (Chris: "overkill"); aklf is a backup.
  Needs pin_plan2.py after the restage: the reserved pass orders by slack
  over the whole window, so the P1s took 04:00-05:30 and amlc fell out; a
  [UT] tag narrows the window, and amlc's must be >= 90 min (visit 89.2).
  Both replay exactly from the plan A queue on the local server. Catalogue:
  both use plan A's 27 names and positions, so the one on llamas1 stands.
  Packets nights/dec15_package_plan{1,2}; sheet rows
  nights/dec15_plan{1,2}_stage/sheet_rows_plan{1,2}.tsv (same 22 SNe).
  Trap: swapping the local server's DB file under the running server mixed
  two states (it holds its own view); stop it, copy, start.
- **Plan 1 is on prod (Akum's restage, Dec 15 afternoon).** Timeline
  identical to the local replay. Prod's backup list has no adpo/eqf and no
  anie warning: on prod the group sheet import only ever brought in
  2025amlc; Conor's and Yize's rows were imported on the local copy only.
  Plan 2 on prod needs adpo imported first (pin_plan2.py stops if it is
  not queued). A plan 3 (all three requests) was tried and dropped (Akum).
- **Diagnostics for the night: scripts/tonight_diagnostics.py** (standalone,
  not the site). From a saved plan + candidates.csv: SkyMap (every visit at
  its RA/Dec, coloured by start UT, the night's order as a path, backups,
  the moon until it sets) and ZMag (our SNe: catalogue z vs r tonight, a
  "no z" strip, the ranked pool in grey, an SN Ia peak line). Plan 1: 3 of
  7 of ours have a catalogue z (alag TNS 0.070, aklf 0.075, akwg 0.118 NED
  host); amom, amnp, amjw, akll have none (SALT z exists but akll and amjw
  are railed). Written to nights/dec15_plan{1,2}_stage/diagnostics/.
- **Run sheet S/N now has the moon and airmass in it; akll 7 x 200 s.**
  Found: reserved visits get moon_factor 1.0 (the planner moon-scales only
  the greedy pass), so the sheet's S/N for every Plan 1 visit was dark sky
  at airmass 1.2. run_sheet.add_sky_factors (end of snap_frames) gives
  each science visit `sky_moon` and `sky_airmass` over its actual UT from
  orchestrator/sky.py, against the ETC's dark sky at X 1.2, averaged as
  S/N^2 adds. Display only: frames and top-ups unchanged. Plan 1 S/N
  (before -> after): alag 32->33 (moon x1.23, X 1.03 x0.76), akll 27->22
  at 5 frames (moon 31 deg, x1.44), amom 31->33, amnp 15->16, amlc 12->13,
  aklf 30->27 (X 1.3), amjw 15->12 (X 1.46), akwg 30->24 (X 1.4-1.6).
  Caveat: Chris's ETC itself only applies extinction for airmass (a few %);
  sky brightening with X (KS91) and seeing ~X^0.6 are our model, and real
  seeing will swing S/N more than either. New `--frames "NAME=NxT"` in
  run_sheet.py and make_request_package.py (FRAME_TIMES only; a request is
  refused): Plan 1 packet rebuilt with akll 7 x 200 s (S/N ~26), WDFS
  02:18-02:38, BB #6 at its latest start 02:38. Old files in
  nights/dec15_plan1_stage/packet_before_akll7x200/. The queue still says
  akll 3 x 290 s (the planner's split); the sheet and catalog say 7 x 200.
- **akll is 3 x 500 s, in the queue too (supersedes 7 x 200).** Akum asked
  for the queue to match the sheet. For our targets the queue holds only a
  total and the planner always splits it into 3 frames, so 7 x 200 cannot be
  queued; 3 x 500 can (25 min) and is better anyway: S/N ~30 vs ~26 (4 fewer
  reads; 200 s frames are ~40% read noise in the ETC model), ends 02:16 so
  WDFS and BB #6 do not move. New `--frames NAME=NxT` in tabletop_night.py
  (refused unless split_visit gives back exactly N x T) and `frames:` in
  stage.yaml for restage_prod.py; both plan stage files carry akll 3x500.
  Tried and rejected: also queueing aklf, akwg (3 x 500 on the sheet from
  22/21.5 min) and amom (6 x 200 on the sheet, which the queue cannot hold;
  3 x 500 is the nearest): even aklf+akwg's +3 min each re-plans the night,
  amom/amnp move after moonset and 2025amlc (no UT tag in plan 1, it only
  had the gap) drops to backup. So only akll changes. Replayed on the plan 1
  queue: sheet differs from the packet in akll's row and WDFS back at 02:17;
  plan 2 (restage + pin) likewise only akll. Both packets rebuilt (old in
  nights/dec15_plan{1,2}_stage/packet_*); RunSheet_plan{1,2}_local.md and
  plan{1,2}_preview.json updated. Extinction star 3 x 30 s reads S/N ~18
  per element; Chris sized 90 s as one exposure (~27); 1 x 200 s would read
  ~40 in less wall time (one read) but no CR triplet. Asked Akum, not changed.
- **Prod restaged with akll 3 x 500 s (Akum, ~20:40 UT). FROZEN for the
  night.** Prod's run sheet visit table is identical to the plan 1 packet's;
  against RunSheet_plan1_local.md only the 3 known lines differ (no
  adpo/eqf backup rows, no anie warning: never imported on prod).

## 2026-09-08 — Yize's real plans as ground truth: overhead, half nights, blocks, urgency, sheet schema

Yize circulated his LLAMAS plans for Sep 6/7 (first-half nights) plus the
collaboration's target workbook. Both are the first REAL artifacts we've had to
calibrate and backtest against instead of guessing. Four commits
(5128731..cbeb7a5); suite 421 → **435**. All pushed; Render deployed.

### THE FRAMING (Akum, and it holds up)

Two related projects, and conflating them is what made the exposure discussion
muddy for two sessions:

- **Project A — the orchestrator. Ia-AGNOSTIC.** Everyone submits sources, we
  schedule, we account. Group organisation.
- **Project B — our own SN Ia selection.** Brokers, SALT2, score = P×V(z)×G×U×E,
  the selection page.

Confirmed hard by the workbook: **19 targets, ZERO Ia.** Type II, IIn, IIb,
SLSN, a TDE host, an LBV/impostor, anomaly-detection objects, from five people
across three programs. Project A's real input is a pool where our Ia targets
would be a minority contributed by one program.

The clean test of the boundary is exposure time: it is an **input** to A (Villar
submits 3x900 because Yize decided; the scheduler only needs the number, so
**the orchestrator never needs an ETC**) and an **output** of B. The bug that
follows: a Project-A operational constant (the 10-min floor, set for
overhead efficiency) was silently setting a Project-B science policy (delivered
binned S/N 91 at r=18 down to 15 at r=21.5 — nobody chose that).

### Program attribution was wrong (accounting bug)

Both allocations files put Ransome's six nights under **UA** (LLAMAS Aug 4 /
Nov 2 / Dec 8; LDSS3 Aug 7 / Sep 12 / Oct 5); `observing_nights_2026B.yaml`
tagged every one `CfA-Villar`, so UA had a 45 h budget and zero nights. Those
nights billed Villar and UA never drew down, which skews the %-remaining P-tier
tie-break in UA's favour. Confirmed by Akum, all six reassigned.

### Overhead is FLAT ~7 min, and we had the shape wrong too

Regressed his inter-target gaps against real slew angle (n=11):

    gap = 7.49 min - 0.023 min/deg    (Pearson r = -0.50)

A 96-deg slew cost 6 min; a 7-deg slew cost 7. **No slew dependence at all**
across a 14x range in angle. Old model was 1 IFU + 2 acquisition + slew/60
≈ 3.7 min: half the real cost AND slew-shaped. Now flat 7.0 with the slew term
disabled (rate 0, guarded against the division). Costs one target per half
night, which is the over-promising the old number was hiding.
CAVEAT: PLANNED start times, so this may be the allowance he budgets rather
than a measured cost. Re-derive from FITS DATE-OBS deltas when headers land.

### Half nights (were not modelled AT ALL)

3 of the next 4 MAGNETS LLAMAS nights are halves, and we were building every
plan over full twilight — promising ~2x the time the program owns.
`planner.night_window()` splits at the twilight midpoint (full / first-half /
second-half); `run_nightly` takes `night_length`; the API reads it per
date+instrument from the calendar. A bare legacy `half` reads as first-half
WITH a warning. Sep 6/7 set to first-half (evidenced: his plans run twilight to
~04:30 against 23:49-09:31). **Oct 3 is still a bare `half` — ASK YIZE.**

### Multi-night block planning

Backtest found our scheduler picking his Sep-7 targets on BOTH nights: 24 h
apart the sky barely moves, so two independent greedy plans are nearly
identical, while a human spreads the pool. `preview_block()` schedules
calendar-adjacent same-instrument nights in order through ONE work dir, so the
ledger and budget carry forward. `GET /v1/plan/block`.

    before:  Sep 6 1/5, Sep 7 3/4, same 3 targets planned twice
    after:   Sep 6 3/5, Sep 7 2/4, ZERO repeats (5/8 same-night matches)

### At-risk urgency — HONEST MIXED RESULT

He opened Sep 6 with 2026ejy (P2): a 56-min window needing 37 min of it, **19
min of slack against 224** for everything else. We took the lowest-airmass P1
and lost it. A closing window is a LOSS, not a preference, and no bounded bonus
can express that — the codebase convention caps nudges below one priority tier,
and this needs to cross one. Implemented as a MULTIPLIER on the value term
(at-risk P2 300→600 beats comfortable P1 400; at-risk P5 value 0 preempts
nothing). Penalties stay additive so urgent targets aren't punished for being
low in the west.

Horizon is NOT a sensitive knob: slack at twilight is bimodal (0/19/26 min for
three targets, 110+ for the other thirteen), so anything in ~27-109 picks the
same set.

**But block agreement went 5/8 → 4/8.** It also grabs 2024afyu and 2026kyv,
urgent targets he chose to LOSE rather than spend 60 min on at airmass 1.4.
Deliberately not tuned further: n=8 slots against one observer's judgement is
not a benchmark worth fitting. The real question it surfaces — should urgency
scale with COST, so a cheap urgent target is grabbed and an expensive one let
go — is for Chris and Yize, not for us to guess from two nights.

### Output format now matches what the collaboration circulates

`obsfiles.night_plan()` renders his table shape (name/ra/dec/mag/exposure/
nexp/exptime + ABSOLUTE start), added as a fourth bundle output with sequential
starts from twilight using the calibrated overhead. `plan_sheet` deliberately
left alone: it follows the 12-column LDSS_ObsPlan_Generator convention and
feeds a tool, while this is what a human reads at the telescope.

### Submission schema + sheet importer (POST-MEETING PRIORITY #1)

The July deliverable was blocked on not knowing what the real interface looked
like. The workbook IS that interface, so it's now formalised against something
real. `mag` was a bare float; the sheet quotes mixed bands AND surface
brightnesses (2 of 19, for host/TDE-host targets). Target gains `mag_kind`
(point|surface_brightness) beside `band`, plus `requested_by` (the PERSON —
programs hold budget, but an observer needs to know who to ask) and `link`.
`/v1/etc` now takes band/mag_kind and **422s** on a non-r band or a surface
brightness rather than returning a confident wrong number.

`scripts/import_sheet.py` reads the workbook and POSTs it: **19/19 accepted**.
Adoption is the point — nobody retypes 19 targets into our form while the sheet
works. Doubles as a drift detector: when the sheet changes, its warnings say
how the real interface moved.

### Still open

1. **Oct 3**: which half? (Yize)
2. **Target binned S/N** (Chris) — now askable with zero Project-A
   contamination: "our floor gives 91 at r=18 and 15 at r=21.5; what should
   typing get, flat?" Table of where the calc starts to bind is in the
   2026-09-08 session.
3. **Cost-scaled urgency** — Chris/Yize design question, see above.
4. **Lifecycle fields** — the sheet's `Spec Dates`, `Phot? (bands)`,
   `Best Observed (UTC)`, `Reduction Status`, `Reduced By`, `Uploaded to
   YSE-PZ?`, `Uploaded to TNS?`. Pure Project A, never modelled; our ingestion
   stops at "observed, time charged". Needs a conversation with Yize about the
   real reduction workflow before it's worth building.
5. **Standards exposure model** — still queued; needs a LLAMAS full-well /
   saturation number before it can be anything but a guess.
6. Two stale reference files worth a look: `observing_nights_example.csv` still
   uses the OLD program names (`MAGNETS-Villar` vs `CfA-Villar`) and is what
   `load_primary_program` reads, while the live calendar is the YAML; and the
   LDSS3 allocations comment claims Villar's 15 h covers "Aug 10 full, Oct 3
   half" though the nights file has both as LLAMAS.


## 2026-08-24 — Standards path was broken; fixed, prod loaded, demo scoped

Chris's 08-18 homework (enqueue spectrophotometric standards, observe each at
several airmasses) **had never actually run**. `scripts/enqueue_standards.py`
crashed on `ref/boyd2025_wdfs_standards.csv` — the file's five `#` provenance
lines went straight into `csv.DictReader`, so the first comment became the
header (`KeyError: 'name'`). The 08-19 test only exercised the clean synthetic
fixture, so 415-green hid it. `--names`, documented in the 08-19 handoff, had
never been implemented either. Both fixed (2d76a4a); suite 415 → **420**.

### Standards are LIVE in prod (first real ones)

Computed all 35 Boyd standards against the 2026-09-06 LCO night (23:49–09:31
UT): **23 reachable, 11 hit all three airmass bins**. Enqueued two chosen to
cover the night from opposite directions:

- **WDFS1930-52** (mag 17.7, transits 01:14 UT) — caught *setting*, airmass
  1.12 → 1.33 → 1.76
- **WDFS0122-30** (mag 18.7, transits 07:02 UT) — caught *rising*, airmass
  2.18 → 1.64 → 1.27

6/6 scheduled, every visit inside its requested bin, 1.1h of the Stubbs LLAMAS
budget. This is the first non-mock content in the prod queue beyond the Villar
seed. GD71 — the obvious first pick by name recognition — is the *wrong* star
for September: it never reaches the low bins from LCO.

### Silent drops fixed (7fb60b1)

`compute_observability` dropped unobservable targets on a debug log, and the
API's `overflow` only carried `plan.backup` + unschedulable P0s. Six submitted,
four planned, nothing explaining the gap — the same silent-failure class Chris
caught live on 08-18. Now an optional `dropped` out-param → `plan.not_observable`
→ `overflow` + `write_summary`. The two reasons read distinctly ("never inside
airmass 1.0-1.3" vs "only 3 min inside 1.3-1.7; needs 11"), which turns the
behaviour into a feature: the tool tells you your standard is wrong for the
month. A test now asserts `scheduled | overflow == everything submitted`.

Plan sheet also stamps the window into the **notes** column ("observe
01:59-02:48 UT (airmass 1.7-2.3)") — three bins of one standard are three
identical pointings otherwise. Notes, not a new column: the 12-column
LDSS_ObsPlan_Generator convention stays byte-compatible (pinned by test).
Found in passing: `/v1/obsplan` built its Targets *without* airmass_min/max, so
its batch ordering ignored the bins entirely. Fixed.

### OPEN: exposure sizing for standards (the next real decision)

`--exposure-minutes 10` is the ETC's number but NOT a calculation: at mag 11.7
–22 the `MIN_EXPOSURE_MINUTES = 10.0` operational floor dominates every single
target, so "auto-populate from magnitude" is currently a constant in the whole
range we observe. Two consequences: the mag-13 CALSPEC primaries (G191B2B,
GD153, GD71) would likely **saturate** at 10 min, and the ETC curve is an SN Ia
*peak* calc being applied to DA white dwarfs. Design discussion pending — see
the 2026-08-24 exposure-sizing thread.

### Operational gotcha

A uvicorn from **Aug 18 19:28** was still listening on `localhost:8901` with
pre-airmass-feature code in memory, and its DB file had been replaced under it
on Aug 19 (serving from an orphaned inode). It silently drops airmass_min/max
and dedupes the three bins into one — i.e. it reproduces exactly the broken
behaviour Chris saw. Killed. Check for stale servers before demoing on
localhost.

### Demo video plan (agreed with Akum)

Record against **prod** for beats 1–5; beat 6 (FITS ingest) needs a throwaway
local instance — mocks must never touch prod. No seeded local environment
needed. Seven beats, ~5 min: (1) the standards command that failed, now working;
(2) the airmass ladder across one night + GD71 rejected; (3) name resolution +
ETC prefill + triplets (his other catches); (4) one-click enqueue and **AT
2026ydy now #1 over AT 2026xle** — his east-rising input changing the answer;
(5) plan bundle for a 4–6 target batch; (6) FITS → association → burndown
(labelled mock); (7) the asks: Simcoe macro dialect, where FITS land,
service-observer triplet conventions, target binned S/N, standards exposure.
Label every stand-in on screen.


## 2026-08-19 — Stamped batch SHIPPED (items 1–8 all done; dry-run ready)

Eight commits (7abc565..07d0ccc), suite 389 → **415 passed** (+26). Pushed;
Render deployed. Everything from the 08-18 Chris 1:1 except the two
truly-external unknowns (LLAMAS macro dialect — Rob Simcoe; FITS delivery
location) is now live:

- **#3 G downweight**: typed-but-no-z 0.7 → 0.15 (host z via MOS later).
- **#4 East-rising factor E**: score = P×V×G×U×E; HA at evening twilight,
  east=1.0, meridian 0.9, half-cosine to 0.3 floor by HA+6h; feeds the
  score-chain display. Constants provisional in ScoreConfig.
- **#2 ETC pre-fill**: GET /v1/etc?mag= → 3×N triplet suggestion; add-target
  form fills only-if-empty, editable.
- **#1 One-click enqueue** from the selection detail panel: tier from rank
  (top5→P1, 6-15→P2, rest→P3), mag faded to tonight, ETC triplet, explicit
  ra/dec (no resolver dependency), dedupe-safe.
- **#5 Airmass ranges**: airmass_min/max end-to-end (hard window in planner;
  min-only + max-only both work; overrides max_airmass);
  scripts/enqueue_standards.py → per-bin pseudo-targets (GD71@am1.0-1.3),
  default bins 1.0-1.3/1.3-1.7/1.7-2.3.
- **#8 Standards ingested**: ref/boyd2025_wdfs_standards.csv — Boyd et al.
  2025 (MNRAS 540,385), 35 WDs from the Zenodo machine-readable table,
  Gaia-DR3-verified (faint 32 match <1"; the 3 CALSPEC primaries were
  1.6-3.6" off = older-epoch coords on high-PM WDs → re-anchored to Gaia,
  pm noted). Gaia G 11.7-20.0; 27/35 LCO-reachable. NOT enqueued to prod —
  pick 1-2 RA-appropriate per night (Chris), one command when wanted.
- **#6 Observation ingestion (mocked source)**: POST /v1/observations,
  pointing association ≤1' (standards disambiguated by airmass-at-obs-time),
  even split across programs sharing coords, idempotent by filename;
  burndown folds observed time into 'used'; "Observed" dashboard section +
  queue/selection observed-badges. FITS adapter isolated in
  scripts/ingest_fits_night.py (the ONLY swap point);
  scripts/mock_observations.py generates synthetic nights. Mocks seeded
  LOCAL DB only — deliberately NOT production (fake observed-markers on real
  targets would mislead the dry run).
- **#7 Observing-plan bundle**: POST /v1/obsplan (1-6 targets, triplets) +
  queue checkboxes → TCS catalog (column-exact vs real
  ref/march_obs_run/catalog.cat), LDSS3-convention plan sheet, LLAMAS macro
  PROVISIONAL pending Simcoe.

### SESSION END STATE (2026-08-19) — handoff for next session

**Everything committed & pushed** (fork/main = 07d0ccc + notebook commits);
Render deployed and healthy; working tree clean; no background jobs.

**Site data (magnets-collab.onrender.com):** 7 nights live under the FINAL
scoring (ut20260813–18 backfilled, ut20260819 = live night; 59–74 candidates
each; 69 persistent objects). Result of the meeting's changes: **AT 2026ydy
(the pre-peak object the old merit under-ranked) is now #1** — E=1.0 (eastern,
2 months of LC ahead), G=1.0 (untyped); AT 2026xle (+10d, ballooning exposure
25→36 min over the week) slipped to #2. Good demo narrative.

**Dry run: possible TODAY end-to-end** with two labeled stand-ins:
(a) LLAMAS macro file provisional (TCS catalog + plan sheet are REAL formats);
(b) mock FITS for the post-night half (scripts/mock_observations.py). Mocks
are LOCAL-ONLY by design — never ingest mocks into prod (fake observed-marks
on real targets would mislead).

**Open external asks (each = one-function swap when answered):**
1. LLAMAS macro dialect — ask Rob Simcoe / LCO docs → orchestrator/obsfiles.py
   llamas_macro().
2. Where FITS files land → scripts/ingest_fits_night.py header mapping.
3. Service-observer chat (triplet conventions; he's "the #1 user").

**Operational facts:**
- Credentials: ~/.magnets_credentials (GROUPS_JSON copy; Stubbs key inside).
- Nightly cycle (manual; cron parked): `python run_tonight.py <MJD> --sky-mode
  wide --output-dir nights/wide` then `python scripts/upload_selection_night.py
  nights/wide/ut<date> --api https://magnets-collab.onrender.com --key <key>`
  (--backfilled for retrospectives; MJD 61271 = 2026-08-19).
- Standards enqueue (pick 1-2 RA-appropriate per night, NOT all):
  `python scripts/enqueue_standards.py ref/boyd2025_wdfs_standards.csv
  --names GD71,... --api ... --key ...`
- Rubin stream still dark (newest Fink-LSST alert 2026-07-14); all sources ZTF.

**Backlog (non-blocking):** nightly cron automation; ScoreConfig constants
review with Chris (V(z) prior, G values, E shape, target binned S/N — the
last scales EVERY exposure); w_prob youth-tempering (pending program-intent
answer); optional continuous %-remaining budget factor; knowledge-base wiki
merit-scoring entry still describes old merit; LDSS3 long-slit deprioritized
for our targets (Villar-only).

## 2026-08-18 (later) — Chris 1:1 outcomes (dry run tomorrow) + enqueue-bug fix

### Meeting decisions (Flow notes; "YAMAS" = LLAMAS)

- **Program clarity:** spectrum = TYPE (perishable, the purity product); host
  redshifts DEFERRED to a later MOS campaign → downweight the z-component of
  the G info-gain ladder (typed-but-no-z drops ~0.7 → ~0.2; G ≈ "is the type
  unknown?"). Kills the salt_z-into-V(z) idea (precise z isn't the product).
- **East-rising preference:** prefer targets rising in the east at night start
  so post-peak PHOTOMETRY stays gettable ~2 months (a setting target's LC gets
  truncated by the sun → spectrum unusable for cosmology). This is the
  "forecast final LC sampling" factor from the 08-18 audit, now PI-endorsed.
  NOTE: the naive opposite reading ("observe setting ones before they're
  gone") is wrong for this program — a spectrum without a finishable LC is
  a wasted slot.
- **Accounting:** post-hoc NIGHTLY (not real-time) from FITS headers (object,
  exposure), associated to targets by pointing within ~1 arcmin, not name.
  Ledger is already coord-keyed. BLOCKED on: where FITS files land.
- **Observing files:** instrument-specific; triplets (e.g. 3x30) canonical for
  CR rejection; operator works in batches of 4–6 targets, not full nights.
  BLOCKED on format — Akum to ask Rob Simcoe / read LCO docs.
- **P-tier ties broken by % TIME REMAINING, not raw hours** — replaces the
  absolute-hours budget-factor tiers (1.0/0.5/0.1). Not yet implemented.
- **Pool LLAMAS/LDSS3 time in practice; skip long-slit LDSS3 for our own
  targets** (Villar keeps LDSS3). Affects accounting design.
- Standards: spectrophotometric standards need repeats across airmass ranges —
  model as separate fake objects per range; add per-target airmass-range
  option (default: minimize). Chris sending the standards list + paper.

### Transcript corrections & additions (vs the Flow summary)

- **Setting/rising CAUTION:** Chris's guidance is prefer RISING/EASTERN targets
  ("weight it in the direction of objects that are rising", "Look to the
  east"). Akum's end-of-meeting recap said it BACKWARDS ("prioritize things
  that are setting") and Chris's "precisely so" didn't catch it — trust the
  earlier verbatim, not the recap.
- **%-remaining tie-break is ALREADY IMPLEMENTED** (get_budget_factor is
  fraction-of-phase-allocation tiers, not absolute hours). Optional refinement:
  continuous factor instead of 3 tiers.
- NEW from transcript: exposure should AUTO-POPULATE from anticipated mag
  (tonight, not peak) on add-target; selection page needs one-click ENQUEUE
  (the copy-paste flow is where the demo stumbled); duplicate target across
  groups → split time evenly (manual for now); talk to the service observer
  ("30 min = 3×10?") — he is "the number one user of this tool"; follow-up
  demo with Chris after this iteration.

### STAMPED TO-DO LIST (2026-08-18, priority order)

1. Selection-page enqueue button (name/coords/mag-tonight/ETC-triplet/tier
   prefill) — ~2-3h  [IMPLEMENTING]
2. ETC pre-fill on manual add-target (resolved mag → editable suggestion)
   — ~1h  [IMPLEMENTING]
3. G downweight: typed-but-no-z 0.7 → 0.15 — minutes  [IMPLEMENTING]
4. East-rising factor (hour angle at evening twilight) — ~1-2h  [IMPLEMENTING]
5. Per-target airmass range + standards as fake objects per airmass bin
   — ~half day  [IMPLEMENTING]
6. Observation ingestion + accounting + observed-repository — UNBLOCKED via
   mock: canonical record + POST /v1/observations + pointing association
   (1 arcmin; standards disambiguated by airmass-at-obs-time) + budget
   deduction (split evenly on cross-program dupes) + "Observed" dashboard
   section + observed-badges informing later ranking (cross-night memory).
   Only the FITS-header adapter waits on the real delivery location/dialect.
   ~1 day  [IMPLEMENTING as item F, after 1-5]
7. "Generate observing plan" button (batches 4-6, 3×N triplets) — UNBLOCKED:
   2 of 3 output layers have REAL in-repo formats (ref/march_obs_run/
   catalog.cat = genuine Magellan TCS catalog; ref/LDSS_ObsPlan_Generator/
   example_targets.txt = plan-sheet convention with "3x900s" triplets); only
   the LLAMAS instrument-macro dialect waits on Rob Simcoe, isolated behind a
   provisional serializer. ~1 day  [IMPLEMENTING as item G, after F]
8. Standards list ingestion — small — BLOCKED: paper/electronic table incoming
9. Optional: continuous %-remaining budget factor — trivial
10. Human: Rob Simcoe, service-observer chat, Villar-night trip, time card

### Enqueue bug FIXED (dry-run blocker)

Root cause: `api/app.py` built TargetQueueService with **resolver=None** —
EVERY name-only submission failed (not just long ZTF names); only tests had a
(fake) resolver. Second layer: Fink's TNS resolver matches only the exact full
name ("AT 2026ydy"; bare "2026ydy" returns []). New `api/resolver.py`
(public Fink API, no credentials): ZTF ids via /api/v1/objects (latest-alert
ra/dec+mag), TNS names via /api/v1/resolver with AT/SN-variant expansion.
Verified end-to-end: ZTF26abmiytv and 2026ydy both enqueue; coord-dedup
recognized them as the same target (the ~1-arcmin association working).
Suite 389 passed. Commit cb7a888.

---

## Project Overview

Automated SN Ia candidate identification pipeline for Rubin LSST Deep Drilling Fields. Aggregates alerts from multiple brokers (Fink, ANTARES, ALeRCE), fits light curves, computes spectroscopic follow-up merit scores, and generates Magellan observing plans.

---

## 2026-08-18 — Nightly run, Rubin-stream status, sampling-in-merit audit, Stubbs selection tab

### Nightly run (MJD 61270 → `nights/wide/ut20260818/`)

56 ranked candidates, all SALT2-fit (49 with chi2/dof < 2); 55/56 already on TNS,
29 spec-classified (26 Ia); median z = 0.07; 4 nuclear flags. LLAMAS plan +
accounting written (Stubbs 23.0h / Villar 16.0h remaining).

### Rubin alert stream is DARK — all sources are ZTF

All 56 finalists came via Fink-ZTF. Fink-LSST returned 3584 alerts but **0 pass
the 30d freshness cut**: newest alert across all three tags is **MJD 61235 ≈
2026-07-14** — the stream went quiet ~2 weeks *before* the "early–end Aug"
downtime window in `ref/observing_nights_2026B.yaml`. Can't disambiguate Fink
ingestion vs Rubin itself (no Fink-independent access per 2026-07-13 audit).
ASK CHRIS: expected return date; December (prime DDF season, his Dec 15 night)
is the run that really needs it.

### Light-curve sampling is NOT in the merit — and w_salt anti-selects for it

No merit factor measures sampling; only gate is >=5 pts SNR>5, >=2 bands.
Tonight's #1/#2/#3 have 6/5/8 points and all take max w_salt=1.2 (SALT2 through
~5 pts is near-interpolation, chi2/dof 0.14–0.33). Spearman(merit, n_points) =
**−0.25**. Matches the Aug 7 review P-item. Nuance: sparse-now ≠ sparse-forever
(young SNe accrete points), so don't naively reward n_points — it fights w_time.
Proposed: persist `x1_err`/`c_err` (computed in `fit_salt` peak_fitting.py:588-93
but dropped; only `salt_t0_err` saved), gate on t0_err ≲ 2d ("rise constrained"),
make the chi2 bonus conditional on points/dof.

### Meeting prep pointers

Exposure-time state: `docs/design/program-questions-for-chris.md` (open knobs:
target binned S/N, n_bin/R~200 sufficiency, max per-target exposure). DDF
rationale: distances come from the photometric SALT2 fit — spectrum is only
type+z, so spectra spent on poorly-sampled LCs are wasted for cosmology; ZTF
covers this adequately only at z ≲ 0.15–0.2 and can't see southern DDFs.
Dates (`ref/observing_nights_2026B.yaml`): next Sep 6/7 (LLAMAS halves, Yize);
Chris: Dec 15 + Jan 12.

### NEW RANKING (PI-approved): score = P × V(z) × G × U, ordered by score_rate

Replaces merit_rate as the primary ordering (merit columns retained). P =
w_prob × w_iaspec × w_lcq (new LC-quality from salt_c_err — x1/c errors now
persisted); V(z) = inverse sample density per Δz=0.05 bin (ledger + community-
saturation prior; supersedes orchestrator z_preference, now default-OFF); G =
info gain (0.05 when spec-typed AND spec-z'd → "free sample"); U = deadline-
shaped urgency in REST-frame days (fixes (1+z) bias; feeds orchestrator
phase_weight). ÷T_exp via the July α=0.5 density decision. All constants in
`ScoreConfig` (config.py), provisional pending Chris. Decision log:
`docs/design/review-loop-log.md` 2026-08-18. Suite: 375 passed.

**Effect (Aug 17 night):** 31/60 candidates are free-sample — half the ZTF-era
queue was re-confirming community knowledge; top-8 now all unclassified ATs.
Score~n_points Spearman −0.14 (merit was −0.19); sparse young objects pay the
w_lcq 0.4 floor instead of collecting the w_salt bonus. v_z uniformly 0.08–0.15
(low-z saturated per prior) — quantifies "the value starts when Rubin returns."

### Backfill: 6 consistent nights (Aug 13–18) in the selection tab

Reran MJD 61265–61270 under the new code (61265–69 flagged `backfilled` — fits
use photometry/classifications as of TODAY, not the night; labeled in UI).
65 persistent objects; stable top cohort all week (AT 2026xle rank 1 all six
nights; AT 2026xcr 4–5; AT 2026wyf exactly 7 nightly). Caveat: shared
present-day photometry makes backfilled persistence read more stable than live.

### NEW: Stubbs-only "SN Ia target selection" web tab (uncommitted)

Per-night ranked-candidate view + cross-night persistence (rank trails), gated
to `SELECTION_PROGRAMS` (default CfA-Stubbs) at the API; nightly results
uploaded via `scripts/upload_selection_night.py` (Render never sees `nights/`).
Files: `api/selection.py`, endpoints in `api/app.py`, `web/selection.{html,js}`,
tests in `tests/orchestrator/test_selection_api.py`. Suite: 361 passed, 4
skipped. Seeded ut20260713/0813/0818 locally. Deploy: no migration; optionally
set `SELECTION_PROGRAMS`; upload nightly with a real bearer key from GROUPS_JSON.
Gotcha found: CSV `merit_rank` orders by merit_rate (merit/exposure), not merit.

---

## 2026-04-18 — Phases 2-4: Time Accounting, Prioritizer, Integration

### Phase 2: Time Accounting & Prioritizer

Built multi-program time accounting for the MAGNETS queue:

- **`accounting.py`** — `TimeAccountant` class: loads allocations from YAML, charges time per program per moon phase (D/G/B), supports post-night reconciliation. Persists state to `time_accounting.json` with full charge log for audit.
- **`prioritizer.py`** — Composite scoring: `science_weight × budget_factor × phase_weight + observability + keyword_adj`. Phase weight uses `w_time` from alert pipeline (Gaussian decay from peak) — near-peak targets automatically prioritized.
- **`allocations_example.yaml`** — Stubbs 30h (5D+20G+5B), Villar 16h (4D+8G+4B).

Budget factor tiers: 1.0 if >5h remaining, 0.5 if 0-5h, 0.1 if exhausted.

### Phase 3: RubinAlerts Integration

- **`run_nightly.py`** — End-to-end: `candidates.csv` → estimate exposures → calculate twilight → rank targets → schedule → charge time → write outputs.
- **CLI subcommands**: `plan` (original), `run-nightly` (with time accounting), `reconcile` (post-night adjustment). Backward compatible — no subcommand falls through to `plan`.
- `normalize.py` now propagates `default_program` and `phase_weight` (w_time) from candidates.csv.

### Phase 4: Reporting

- **`reporting.py`** — Nightly time report (per-program charges, budget status) and season progress report (cumulative usage, burn rate, projected exhaustion).
- `write_summary()` now includes Time Budget section when accountant provided.

### Validation

Tested full pipeline on Yize's targets:
- `run-nightly`: 2 targets scheduled, 4.7h charged to MAGNETS-Stubbs grey budget
- `reconcile`: Weather lost 1.2h → returned to budget (26.5h remaining)
- Backward compat: `--date --targets` without subcommand still works
- Season report shows burn rate (3.5h/night) and projected nights remaining

### Architecture Document

Created `docs/design/architecture.md` — comprehensive system architecture covering both the alert pipeline and LLAMAS orchestrator, suitable for design review.

### Files Added/Changed

```
orchestrator/accounting.py       — NEW: Multi-program time accounting
orchestrator/prioritizer.py      — NEW: Composite priority scoring
orchestrator/run_nightly.py      — NEW: End-to-end nightly orchestration
orchestrator/reporting.py        — NEW: Time and season reports
ref/allocations_example.yaml     — NEW: Example MAGNETS allocations
docs/design/architecture.md      — NEW: Full system architecture doc
orchestrator/models.py           — CHANGED: program, phase_weight, ProgramAllocation
orchestrator/planner.py          — CHANGED: prioritizer_scores + accountant integration
orchestrator/cli.py              — CHANGED: Subcommands (plan, run-nightly, reconcile)
orchestrator/normalize.py        — CHANGED: default_program, w_time propagation
orchestrator/output.py           — CHANGED: Budget section in summary
CLAUDE.md                        — CHANGED: Updated with full command reference
```

---

## 2026-04-17 — Orchestrator Phase 1 Complete & Broker Audit

### Phase 1 Implementation

Built the full LLAMAS orchestrator package (`orchestrator/`) with three parallel agents (architect, engineer, reviewer). Modules:

| Module | Purpose |
|--------|---------|
| `models.py` | Target, ScheduledEntry, ObsPlan dataclasses |
| `normalize.py` | CSV/RubinAlerts loader, exposure estimation (redshift table → mag scaling → fallback) |
| `planner.py` | Twilight, airmass, observability, greedy scheduler, WD standard selection |
| `output.py` | Timeline, Magellan TCS catalog, human-readable summary |
| `config.py` | LLAMASConfig (LCO site, 1-min IFU overhead, exposure table from proposal) |
| `cli.py` | `python -m orchestrator --date --targets --moon --output-dir` |

**Scheduling algorithm:** Greedy scorer: `score = (5 - priority) * 100 - airmass * 10`. Adapted from Alex's LDSS3 script but with LLAMAS-specific overhead (1 min vs 10 min slit setup).

**Critical bugs caught by reviewer:**
- Standards parser broke on multi-word names like "NGC 7293" — fixed with regex delimiter
- Post-processing gap-fill cascade could push entries past morning twilight — simplified to extend-last-only
- `n_exp` formula was mathematically wrong at edge cases — replaced with `ceil(total_sec / 900)`

### Orchestrator Validation

**DDF test (8 targets):** 7 scheduled at 99% efficiency, 1 backup. Working correctly.

**Yize's targets test (12 from `ref/test_targets.csv`):** 2/12 observable on Oct 15 from LCO (most are northern, not visible). The 2 southern targets scheduled correctly at 55% efficiency with proper standard star bookends. Low yield expected — targets were for a March run.

### Broker Status Audit

Tested all 5 broker clients live:

| Broker | Status | Fix Applied |
|--------|--------|-------------|
| Fink LSST | Working | — |
| ALeRCE (ZTF+LSST) | Working | — |
| ANTARES | Working | Was missing conda env activation (package installed in RubinAlerts env) |
| ATLAS | Working | Added retry/backoff to auth + token expiry re-auth on 401/403 |
| TNS | Working | Credentials fine, was skipped in `--fink-only` mode |

**ATLAS changes (`broker_clients/atlas_client.py`):**
- `_ensure_token()` now retries 3× with exponential backoff (5s, 10s, 20s)
- New `_request_with_reauth()` transparently re-authenticates on expired tokens
- All request methods use it (submit, poll, download, cleanup, batch)
- Added 30s/60s timeouts to prevent hanging

### Files Added/Changed

```
orchestrator/                    — NEW: Full LLAMAS scheduling package (7 files)
ref/test_targets.csv             — NEW: 12 targets from Yize's Google Sheet
docs/design/orchestration-summary.tex/.pdf — NEW: 1-page summary for advisor
broker_clients/atlas_client.py   — CHANGED: retry/backoff, token re-auth
LAB_NOTEBOOK.md                  — CHANGED: this entry
```

---

## 2026-04-14 — Spectroscopic Orchestration Design

### Meeting with Yize Dong (Ashley's group)

Discussed their current spectroscopic follow-up workflow:

**Current process:**
1. **Target requests**: Google Form → Google Sheet (Requester, Instrument, Target, RA/Dec, Brightness, YSE-PZ link, etc.)
2. **Obs plan generation**: Yize manually runs a notebook, ad-hoc ranking by visibility + brightness
3. **Output**: Raw data → Google Drive → processed → SkyPortal

**Existing tooling:**
- Alex has an LDSS3 script (`generate_obsplan.py`) that does greedy scheduling with priority support
- Yize doesn't currently use it due to input format mismatch
- Script is good reference for scheduling algorithm

**Key quote from Chris:** "Needs to be much more automated including some kind of time accounting."

### MAGNETS Collaboration Context

Read the Stubbs 2026B proposal (propid 2835). Key points:

**MAGNETS** = Magellan partner institutions pooling time for Rubin transient follow-up:
> "Our collaboration's plan is to pool our awarded observing time and develop an internal queue schedule to address a wide range of science goals... We will apportion the queue observing time and target prioritization in proportion to the time awarded by the respective TACs."

**My role (from proposal addendum):**
> "Graduate students Akum Gil and Jonah Medoff... will contribute to the collaborative infrastructure needed to execute this blended program and to distribute the data."

**Stubbs 2026B allocation:**
- Instrument: **LLAMAS** (integral field spectrograph on Magellan/Baade)
- 3 nights: 0.5D + 2.0G + 0.5B = 30 hours total
- Targets: SNe Ia in DDFs, z=0.1-0.4, r=18-21.5 mag
- Queued observing: Yes
- Science goal: Test DESI evolving dark energy hypothesis

**LLAMAS advantages over slit spectroscopy:**
- ~1 min overhead (vs ~10 min for slit setup)
- No slit losses (IFU)
- Host galaxy spectrum "for free" in FOV

### Design Doc Created

Wrote `docs/design/spectroscopic-orchestration.md` covering:

| Component | Purpose |
|-----------|---------|
| Ingester | Pull from RubinAlerts candidates + manual requests |
| Normalizer | Convert to common schema, estimate exposures by redshift |
| Prioritizer | Merit × observability × moon phase compatibility |
| Time Accountant | Track 30-hour allocation across moon phases |
| LLAMAS Planner | Greedy scheduling with WD standard interleaving |

**Moon phase scheduling** (from proposal Table 1):

| Redshift | Moon | Peak r | Exposure |
|----------|------|--------|----------|
| 0.10-0.20 | Bright | 19.3 | 35 min |
| 0.20-0.30 | Grey | 20.6 | 95 min |
| 0.30-0.35 | Grey/Dark | 21.3 | 45-160 min |
| 0.35-0.40 | Dark | 21.9 | 180 min |

**Note:** LDSS3 materials are reference only — this program uses LLAMAS exclusively.

### Files Added/Updated

```
docs/design/spectroscopic-orchestration.md  — NEW: Full design doc
ref/LDSS_ObsPlan_Generator/                 — Reference LDSS3 scheduling script
ref/march_obs_run/                          — Example obs plan from Yize
ref/cstubbs2026B (2) (1).pdf               — Stubbs 2026B proposal
memory/project_ashley_group_workflow.md     — MAGNETS context
```

### Next Steps

- [ ] Phase 1: Normalizer module, LLAMAS Planner, basic CLI
- [ ] Phase 2: Time accounting, prioritizer
- [ ] Phase 3: RubinAlerts integration
- [ ] Phase 4: Reporting, WD standards

---

## 2026-03-27 - Stubbs group meeting

- Still in a holding pattern with Magellan LLAMAS followups work, but I should read more about that and get familiar with the instrument and the integral field unit (?) spectrograph
- Chris says Rubin has started generating alerts? I should check the pipeline again and see if we're picking them up. If not, it might be some auth thing? IDK

## 2026-03-25 - Meeting w/ Chris Notes

Motivation:

- LLAMAS in Magellan. 1/2 arc minute range so much better obs efficiency
- Pooling magellan time/data so we get high cadence on Rubin things
- Most folks interested in TypeII SNe
- SNe Ia -
  - spectra gives us the redshift. Can get redshift after the fact as well
  - diff classes of SNe differentiate in spectra more than photo
  - host galaxy in FOV- get the galaxy spectra for free. Can correlate residuals against host galaxy properties (incl extinction). We know which are ellipticals

Implementation:

- proposal deadline in a few weeks
- toolkit pieces we need are:

  - (working) some way for us to give a rank ordered list of preferred candidates
  - merge and rank requests from all participants and turn that into an observing plan
    - diff PIs met in the past few days
    - [done] message the group saying that I can do the coordination
    - [todo] Chris/Akum to chat with Ashley about what to do
  - Stubbs/Villar to meet up and do a joint proposal. TBD on time allocation. Each institution will bring its list and time allocated to institutional night. Weights in proportion to time contributed.
  - Carve out and protect individual science projects for ind. grad students
    - Science goal for me: effect of galaxy morphology on SNe Ia

- Next steps: Chris kicks off slack channel

## 2026-03-15 — Rise Time Constraints Filter

### Session Summary

Added rise time filter to reject slow-rising transients that are unlikely to be SNe Ia.

### Implementation

**Science basis:** SNe Ia rise from explosion to peak in ~17-20 days. Slower transients (Type IIP SNe, some TDEs) take longer.

**Rise time calculation:**

- For Villar fits: `rise_time = peak_mjd - shared_t0` (explosion epoch from fit)
- For parabola fits: `rise_time = peak_mjd - first_detection_mjd` (approximate)

**Filter criteria:**

- Reject if `rise_time > 30 days` (configurable via `--max-rise-time`)
- Reject if `rise_time < 5 days` (unphysical, bad fit)

**Output:** `rise_time` column added to `candidates.csv`

**CLI:**

```bash
python run_tonight.py 61100 --max-rise-time 25  # stricter filter
```

**Files changed:**

```
run_tonight.py  — Added rise time computation, filter, CLI argument, CSV output
```

---

## 2026-03-13 — ZTF Batch Photometry Optimization

### Session Summary

Optimized ZTF photometry fetching from per-candidate REST API calls to batch database queries.

### Changes

**Problem:** Per-candidate ZTF queries via ALeRCE REST API were slow (~1-2 sec each), creating significant overhead for large candidate lists.

**Solution:** Added batch fetching via direct PostgreSQL access:

1. `AlerceDBClient.crossmatch_positions()` — spatial cross-match of candidate positions to ZTF OIDs using box query with spherical distance filter
2. `fetch_ztf_photometry_batch()` — batch fetch all ZTF detections in single DB query, convert to nJy flux format

**Performance:** 3 candidates × 85 detections fetched in ~1 second (vs ~6 seconds with REST API).

**Files changed:**

```
broker_clients/alerce_db_client.py  — Added crossmatch_positions() method
run_tonight.py                      — Added fetch_ztf_photometry_batch(), updated Pass 2 to use batch
```

**Note:** Most Rubin transients won't have ZTF counterparts (fainter, newer, or in southern DDFs). The batch optimization helps when there ARE matches.

---

## 2026-03-13 — False Positive Rejection Pipeline

### Session Summary

Added three major features for reducing false positives and avoiding duplicate discoveries: ATLAS credential verification, TNS cross-matching, and nuclear offset filtering.

### 1. ATLAS Forced Photometry (Credential Verification)

**Status:** Integration complete, awaiting valid credentials.

The ATLAS forced photometry integration was already implemented, but silently failing due to credential issues. Added:

- `verify_credentials()` method to AtlasClient
- Startup verification before pipeline runs
- Clear error messages for troubleshooting

ATLAS provides ~2 years of pre-discovery baseline photometry in cyan (c) and orange (o) filters.

### 2. TNS Cross-Match

**New file:** `broker_clients/tns_client.py`

Cross-matches candidates against IAU Transient Name Server to:

- **Avoid duplicating known discoveries** — objects already reported to TNS
- **Validate classifications** — compare our P(Ia) with spectroscopic confirmations
- **Get redshifts** — additional source beyond NED for SALT fitting

**Columns added:** `tns_name`, `tns_type`, `tns_redshift`, `tns_match`

**Usage:**

```bash
python run_tonight.py 61100           # TNS enabled by default
python run_tonight.py 61100 --no-tns  # Skip TNS
```

### 3. Nuclear Offset Filter

**Purpose:** Distinguish SNe from nuclear transients (AGN, TDE)

Uses host galaxy positions from GLADE+, SDSS, PS1, SkyMapper to compute the angular separation between transient and host nucleus.

**Classifications:**
| Offset | Classification | Interpretation |
|--------|---------------|----------------|
| < 1" | `nuclear` | Likely AGN or TDE (flagged with warning) |
| 1-30" | `offset` | Consistent with SN in host galaxy |
| > 30" | `distant` | May not be associated with detected host |

**Columns added:** `nuclear_offset_arcsec`, `offset_class`

**Example output:**

```
Nuclear offset: 2 NUCLEAR (likely AGN/TDE), 45 offset (SN-like), 3 distant
  *** 2 candidates are NUCLEAR (potential AGN/TDE) ***
    Nuclear candidates: obj_12345, obj_67890
```

### Files Changed

```
broker_clients/atlas_client.py   — Added verify_credentials()
broker_clients/tns_client.py     — NEW: TNS cross-match client
broker_clients/__init__.py       — Export TNSClient
host_galaxy/morphology_filter.py — Nuclear offset calculation
run_tonight.py                   — TNS + offset integration, --no-tns flag
```

---

## 2026-03-13 — Data Population Analysis & Fixes

### Session Summary

Diagnosed why merit function weights were defaulting to 1.0. Found critical bugs in E(B-V) propagation and host morphology classification. Added GLADE+ galaxy catalog.

### Data Population Audit

Analyzed 64 final candidates to identify where default values were being used:

| Parameter      | Default Rate | Root Cause                     | Fix Applied |
| -------------- | ------------ | ------------------------------ | ----------- |
| `w_ext` = 1.0  | 100%         | E_BV column never computed     | ✓ Fixed     |
| `w_host` = 0.7 | 98%          | Catalog queries returning NULL | ✓ Fixed     |
| `n_ztf` = 0    | 100%         | ALeRCE photometry not fetched  | Planned     |
| `n_atlas` = 0  | 100%         | ATLAS forced phot disabled     | Planned     |

### Bug Fixes

#### 1. Extinction E(B-V) Not Propagating

**Problem:** `get_extinction_batch()` returned `A_u`, `A_g`, `A_r`, `A_i`, `A_z` columns, but `run_tonight.py` looked for `E_BV` which didn't exist.

**Diagnosis:** Cache showed 506/507 positions had `extinction_json` stored, but `w_ext` was 1.0 for all candidates.

**Fix:** Compute E(B-V) from A_g using Schlafly & Finkbeiner (2011) coefficients:

```python
E_BV = A_g / R_g   # R_g = 3.303
```

#### 2. Host Morphology 98% Unknown

**Problem:** SDSS, Pan-STARRS, SkyMapper queries returning NULL for faint DDF galaxies.

**Diagnosis:** Cache showed 506/507 records with `morphology = NULL` and `catalog = NULL`. Only 1 galaxy found (SDSS elliptical at z~0.04).

**Fixes:**

- Increased search radius: 1 → 2 arcmin (SNe can be offset from host centers)
- Added Pan-STARRS fallback for all dec > -30 (deeper than SDSS)
- Added GLADE+ galaxy catalog as final fallback (22M galaxies with redshifts)
- Return 'uncertain' instead of 'unknown' when galaxy found but no optical colors

### New Catalog: GLADE+

Added `CatalogQuery.query_glade()` for GLADE+ (Galaxy List for Advanced Detector Era):

- VizieR catalog VII/291
- 22 million galaxies optimized for GW follow-up
- Provides spectroscopic/photometric redshifts
- All-sky coverage, good for southern DDFs

**Limitation:** Most GLADE+ entries lack B-band photometry (only WISE W1/W2), so morphology classification returns 'uncertain'. But we still get:

- Confirmation of host galaxy presence
- Redshift for distance modulus calculation
- Galaxy position for offset measurements

### Files Changed

```
utils/extinction.py              — Added E_BV computation, SFD_R_COEFFICIENTS
utils/catalog_query.py           — Added query_glade(), improved classify_morphology()
host_galaxy/morphology_filter.py — 2 arcmin search, PS1 fallback, GLADE+ fallback
core/magellan_planning.py        — Added w_salt, w_absmag to merit function
run_tonight.py                   — SALT fitting hooks, NED redshift support
```

---

## 2026-03-13 — Major Pipeline Enhancements

### Session Summary

Comprehensive code review and refactoring session. Added merit breakdown visualization, optimized observing sequence scheduler, Fink enrichment for ANTARES candidates, and centralized configuration.

### New Features Implemented

#### 1. Merit Function Breakdown

**Problem:** Reports showed only final merit score with no insight into what was driving rankings.

**Solution:** Added `compute_merit_breakdown()` function and report visualization.

- Individual weight columns: $W_{\rm time}$, $W_{\rm mag}$, $W_{\rm prob}$, $W_{\rm host}$, $W_{\rm ext}$, $W_{\rm broker}$
- Merit breakdown table in PDF reports
- Reference page explaining each parameter

**Merit Function:**

```
Merit = W_time × W_mag × W_prob × W_host × W_ext × W_broker

W_time   = exp(-Δt²/2τ²)           τ = 10 days, Gaussian decay from peak
W_mag    = Gaussian(m_opt=20.5)    Optimal for Magellan spectroscopy
W_prob   = P(Ia) ∈ [0.1, 1.0]      ML classifier probability
W_host   = {1.0, 0.6, 0.7}         Elliptical, Spiral, Unknown
W_ext    = exp(-E(B-V)/0.15)       Galactic extinction penalty
W_broker = 1.0 + 0.1×(N-1)         Multi-broker agreement bonus
```

#### 2. Fink Enrichment for ANTARES Candidates

**Problem:** ANTARES-only candidates had proxy P(Ia) = 0.30 (heuristic) instead of real ML scores.

**Solution:** Added `FinkLSSTClient.get_classifications()` for coordinate cross-match.

- Cross-matches ANTARES candidates against Fink by position (2" radius)
- Retrieves `f:clf_snnSnVsOthers_score` from Fink's SN classifier
- Results: 23/39 candidates got real scores, 10 false positives removed

#### 3. Optimized Observing Sequence

**Problem:** Targets sorted by merit/RA caused excessive telescope slewing between DDFs.

**Solution:** Added `optimize_observing_sequence()` in `core/magellan_planning.py`.

- Greedy nearest-neighbor TSP weighted by merit (0.6) and slew distance (0.4)
- Respects visibility windows (observes targets at optimal times)
- Generates scheduled UT times for each target

**Example (15 targets, 2026-03-12):**

- Total slew: 91° (vs ~400°+ with naive merit sort)
- Clusters observations by DDF field
- Sky map visualization with color gradient (start→end of night)

#### 4. Code Architecture Refactor

**New Modules:**
| File | Purpose |
|------|---------|
| `config.py` | Centralized configuration dataclasses |
| `core/report.py` | `ReportGenerator` class for PDF generation |
| `utils/rubin.mplstyle` | Custom matplotlib style for LaTeX rendering |

**Configuration Classes:**

- `MeritConfig` — tau, mag_optimal, host weights, extinction scale
- `ObservatoryConfig` — Las Campanas location, airmass limits
- `BrokerConfig` — timeouts, tolerances, circuit breaker settings
- `PipelineConfig` — quality thresholds, exposure times
- `PathConfig` — cache, output, log directories

**Broker Client Standardization:**

- `FinkLSSTClient` now inherits from `BaseBrokerClient`
- Implemented abstract methods `query_alerts()`, `get_stamps()`
- Exported `AtlasClient` and `Alert` dataclass from `broker_clients`

### Report Improvements

- LaTeX formatting for scientific notation ($W_{\rm time}$, etc.)
- Fixed text overlapping in tables
- Consistent merit-based sorting throughout all pages
- Observing sequence sky map with slew path arrows

### Files Changed

```
+config.py                    — NEW: Centralized configuration
+core/report.py               — NEW: ReportGenerator class
+utils/rubin.mplstyle         — NEW: LaTeX matplotlib style
 core/magellan_planning.py    — optimize_observing_sequence(), compute_merit_breakdown()
 core/__init__.py             — Export ReportGenerator
 broker_clients/fink_client.py — Inherits BaseBrokerClient, get_classifications()
 broker_clients/__init__.py   — Export AtlasClient, Alert
 run_tonight.py               — Merit breakdown columns, sequence optimization
```

---

## 2026-03-12 — Environment Setup & Initial Pipeline Run

### Completed

- Fixed conda environment: Python 3.12 (3.14 broke dependencies)
- Installed `antares-client`, `psycopg2-binary`, configured RSP TAP token
- First successful end-to-end pipeline run on MJD 61111

### Initial Results

| Stage                   | Count |
| ----------------------- | ----- |
| Fink candidates         | 167   |
| ANTARES candidates      | 196   |
| ALeRCE-ZTF              | 4     |
| After merge/dedup       | 334   |
| With Rubin diaObjectIds | 85    |
| Final (successful fits) | 6     |

**Main bottleneck:** 56 candidates rejected for "too few high-SNR points" — Rubin DP1 has sparse early cadence.

### ANTARES Optimizations Added

- Parallel DDF field searches (ThreadPoolExecutor, 3 workers)
- 60-day date pre-filter (skips loci without recent activity)
- Persistent locus cache (`antares_locus_cache.json`)
- Wall-clock time reduced from ~30 min to ~7 min

### ANTARES Performance by Field

| Field    | Checked | Accepted | Notes                        |
| -------- | ------- | -------- | ---------------------------- |
| XMM-LSS  | 2000    | 0        | 95% rejected as old_activity |
| M49      | ~500    | ~2       | ZTF-heavy, old objects       |
| COSMOS   | 324     | 28       | Good                         |
| ECDFS    | 597     | 28       | Good                         |
| ELAIS-S1 | 121     | 28       | Southern, mostly Rubin       |
| EDFS_a/b | 34 each | 28 each  | Southern, mostly Rubin       |

---

## Code Architecture

```
run_tonight.py              — Main CLI, orchestrates alert pipeline
supernova_monitor.py        — Broker query coordination
config.py                   — Centralized configuration

core/
  alert_aggregator.py       — Merge/dedup across brokers
  peak_fitting.py           — Light curve fitting (parabola, Villar)
  magellan_planning.py      — Merit function, observability, scheduling
  report.py                 — PDF report generation

broker_clients/
  base_client.py            — Abstract base class
  fink_client.py            — Fink LSST API (inherits BaseBrokerClient)
  antares_client.py         — ANTARES cone search (parallel)
  alerce_client.py          — ALeRCE API + direct DB
  atlas_client.py           — ATLAS forced photometry (retry/backoff)
  tns_client.py             — TNS cross-match for duplicate detection

orchestrator/               — LLAMAS spectroscopic scheduling (MAGNETS)
  models.py                 — Target, ScheduledEntry, ObsPlan dataclasses
  normalize.py              — CSV/RubinAlerts loader, exposure estimation
  planner.py                — Greedy scheduler, twilight, airmass, standards
  output.py                 — Timeline, TCS catalog, summary writers
  config.py                 — LLAMASConfig (site, overhead, exposure table)
  cli.py                    — python -m orchestrator CLI

host_galaxy/
  morphology_filter.py      — Galaxy classification

utils/
  catalog_query.py          — SDSS/PS1/SkyMapper queries
  extinction.py             — Galactic E(B-V) from SFD
  rubin.mplstyle            — LaTeX matplotlib style

cache/
  alert_cache.py            — SQLite caching system
```

---

## Quick Reference

**Run pipeline:**

```bash
python run_tonight.py 61101 --min-prob 0.3 --days-back 30
```

**Output location:** `nights/ut{YYYYMMDD}/`

- `candidates.csv` — ranked candidate list with merit breakdown
- `report_ut{date}.pdf` — summary with light curves and sky map
- `magellan_plan.cat` — Magellan TCS format catalog
- `observing_schedule.txt` — human-readable schedule with merit breakdown
- `optimized_sequence.csv` — slew-minimized observing order
- `pipeline.log` — detailed execution log

**Key credentials:**

- RSP TAP: `~/.rsp_token`
- ATLAS: `~/.atlas_credentials` (register at https://fallingstar-data.com/forcedphot/)
- TNS: `~/.tns_credentials` (register at https://www.wis-tns.org/user)
- ALeRCE DB: hardcoded in `alerce_db_client.py`

---

## Status & Next Steps

### Completed — Alert Pipeline

- [x] Merit breakdown in reports
- [x] Fink enrichment for ANTARES candidates
- [x] Optimized observing sequence (slew-minimized)
- [x] Code architecture refactor (config.py, report.py)
- [x] LaTeX-formatted output
- [x] ANTARES parallel search & date pre-filter
- [x] Host morphology catalog queries (SDSS/PS1/SkyMapper)
- [x] E(B-V) extinction propagation fix
- [x] GLADE+ galaxy catalog integration
- [x] Increased morphology search radius (2 arcmin)
- [x] TNS cross-matching for duplicate detection
- [x] Nuclear offset filter for AGN/TDE rejection
- [x] ATLAS credential verification (integration complete)
- [x] ATLAS forced photometry (credentials working)
- [x] NED redshift queries with caching
- [x] SALT2/SALT3 template fitting (sncosmo)
- [x] ZTF photometry via ALeRCE (batch DB queries, 2" position cross-match)
- [x] Rise time constraints filter (rejects slow risers > 30 days)

### Completed — Spectroscopic Orchestration

- [x] Meeting with Yize (Ashley's group) on current workflow
- [x] Read Stubbs 2026B proposal — MAGNETS context, LLAMAS specs
- [x] Design doc for orchestration layer (`docs/design/spectroscopic-orchestration.md`)
- [x] Knowledge wiki updates
- [x] Phase 1: Normalizer, LLAMAS Planner, CLI (`orchestrator/` package)
- [x] Validated on DDF targets (99% efficiency) and Yize's real targets
- [x] All 5 broker clients verified working (Fink, ANTARES, ALeRCE, ATLAS, TNS)
- [x] ATLAS retry/backoff and token re-auth
- [x] Phase 2: Multi-program time accounting + composite prioritizer
- [x] Phase 3: RubinAlerts integration (candidates.csv → LLAMAS plan with budgets)
- [x] Phase 4: Nightly time reports + season progress reporting
- [x] Architecture document for design review (`docs/design/architecture.md`)

### Remaining — Alert Pipeline

- [ ] Historical validation on archived DP1 data (MJD 60630-60650)
- [ ] Unit tests with pytest coverage
- [ ] Direct RSP DiaObject photometry queries
- [ ] AGN/QSO catalog cross-match (Million Quasar Catalog)

### Remaining — Spectroscopic Orchestration (MAGNETS)

- [ ] Integration test with real alert pipeline candidates.csv
- [ ] Boyd et al. 2026 WD standard catalog (if available)
- [ ] Google Sheet ingester for manual target requests
- [ ] Multi-night look-ahead optimization

### Known Issues

1. **GLADE+ optical photometry sparse** — most entries have only WISE, morphology returns 'uncertain'
2. **Rubin cadence** — DP1 has sparse early data, limiting light curve quality
3. **TNS cross-match skipped in --fink-only mode** — need to enable in full multi-broker runs
