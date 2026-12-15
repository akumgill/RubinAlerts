# LLAMAS night checklist (remote)

Written for run 2S11J45F, Baade/LLAMAS, night of 2026-12-15/16,
23:37-09:38 UT = 20:37-06:38 CLST. We drive LLAMAS ourselves over VPN +
screen sharing; the telescope operator (TO) is on Zoom. A support
astronomer, Matthias, is with us 15:00-01:00 CLST (18:00-04:00 UT; Chris's
notes); after that it is the TO.

Sources (read 2026-12-13):
- Chris Stubbs's LLAMAS notes (LlamasNotes.docx, his email 2026-12-15):
  support astronomer, calibration file, darks, arc counts. Where they and
  the manual differ, his notes are newer.
- "Operating LLAMAS" user's manual v1.1.0 (G. Furesz, 2026-03-08), Google Doc
  1eHn43QGttmaBwVdgFrhRu3N4m3Muiy5p73dxZpJVmCQ. The main source below.
- LCO Confluence: LLAMAS page and LLAMAS Observing Cookbook
  (carnegiescience.atlassian.net/wiki/spaces/lcodocs/pages/2416738531 and
  .../2585821237).
- LLAMAS "Instrument Change Log" (G. Furesz, last entry 2026-09-26).
- The support astronomer's Zoom training (observer walk-through: setup, sky
  flats, catalogue, Observe tab), watched 2026-12-14. It shows the OLD GUI
  (v1.0.x, 22 cameras), so between Sep 2025 and Feb 2026. Still right: the
  workflow, ObsLog, 65k saturation, talking to the TO. Out of date: the
  missing blue cameras and the 4A/4B offset, the manual quick-look
  extraction, the orientation rule, the "don't sort" bug. Where it and the
  manual differ, the manual and the change log win.

Not read: the manual's companion docs ("Connecting, Starting up", "LLAMAS
Instrument Description", "Emergency shutdown", data distribution). Items
marked **ASK** are open questions for LCO (maginst@lco.cl, llamas@lco.cl).

## Numbers to keep in mind

| | |
|---|---|
| Readout SLOW | ~1 min (GUI estimate 67 s), read noise < 3 e- (2.6). Science mode. |
| Readout FAST | ~10 s, read noise ~12 e-. Centering and quick looks only. |
| Saturation | 65k ADU; gain 1.05 e-/ADU |
| Operating limit | airmass 2.0 (+30 deg elevation) |
| ADC | compensates down to 35 deg elevation (airmass ~1.74) |
| ALS (bay levelling) | yellow below ~32-33 deg elevation; OK to finish an exposure, don't start one there |
| IFU field | 34" x 34" (full), spaxel 0.75"; white-light images use 0.5" pixels |
| Dither | in the manual (Mar 2026); LCO page says "unavailable" since 2026-05-02. Plan assumes Single mode. **ASK** |
| Hand-paddle offset | <= 60" per move |
| Disk | ~200 MB per raw frame; calibrations ~12 GB; need >= 25 GB at the start |
| GUI cost of one 120-s frame | 2:42 setup + 120 s + 67 s readout = 5:49 (single field, slow) |
| Plan overhead per visit | 7 min acquisition + 2 x 67 s extra readouts = 9.2 min (3 sub-exposures); the plan charges the GUI's 67 s per read |

## Afternoon (Chile time)

- [ ] VPN up (LCO IPSec/FortiClient), screen sharing to the Baade
      workstation, VNC to `llamas1`. Zoom with the TO. Workspace
      "1: LLAMAS CTRL GUI"; raw ds9 (DS9_LLAMAS) left, quick-look ds9
      (DS9_LLAMAS_we) right, Edit/Region + Region/Shape/Projection set in
      DS9_LLAMAS (needed for sky flats).
- [ ] GUI in **Observing** mode. If it is in Engineering mode, click Logout
      (health monitoring is off in Engineering mode).
- [ ] Status lights: hover each. CCD yellow can be fine (one CCD warm); CCD
      red = no data, call support. TCS red in daytime is fine. Expect CCD
      yellow: per the change log 1.B.Blue, 3.A.Red and 4.B.Red run warm, and
      1.A.Green's cooling cycles, so dark current varies in extensions 1-3.
      All 24 cameras have worked since 2026-09-23 (the training recording
      still shows two blue ones missing).
- [ ] Setup tab, FITS header editor: **PI_COI**, **OBSERVER**, **OBS_PROG**,
      **OBS_PID** (the LCO program string from the email). The GUI will not
      take data until these are filled.
- [ ] Setup tab: IFU mask Open (full field), IFU optics **ADC**, ADC tracking
      on, Auto display on.
- [ ] Disk on llamas1 >= 25 GB (Setup tab, Systems). Write to the local disk
      (default); network disk only in a pinch.
- [ ] Data-transfer credentials arrive by email at noon (to the PI; ask Chris
      to forward). Never put them in the repo.
- [ ] Catalogue: copy `ObsPlan/Stubbs_Magellan_1215_llamas.csv` from the
      request package to `/home/llamas-admin/images/catalogs` on llamas1
      (scp or a cloud drive; do NOT upload through LCO's web form). Load it
      in the Catalog tab and check every line parses. Format:
      `Object,RA,Dec,Epoch,PM RA,PM Dec,Rot. angle,Rot. mode`, rotator
      **EQU**. Standards carry Gaia proper motions (PM RA in seconds of time
      per year, as the GUI's own example uses). The file holds every
      pointing of the night in observing order: the science targets, the
      WDFS legs and the planner's three bright standards (CD-34d241 at
      evening twilight, LTT1020 near 04:42 UT, HILT600 in morning twilight).
      The **backups follow HILT600** (the run sheet's backup table, same
      order), and each has a finder chart. Dec is written with **one
      decimal** on the seconds: the training showed the GUI's parser taking
      only SS.S for Dec. RA keeps two. **Do not sort** the Catalog tab: the
      old GUI sent the wrong target after a column sort, and the file is
      already in order.
- [ ] The catalogue can change during the night: Add new, edit a cell or
      remove a line, then Save (allowed even while a calibration runs). Or
      copy a new file into the catalogs folder and Load it (unsaved edits
      prompt first). A re-staged plan means a rebuilt package and a new file.
- [ ] Afternoon calibrations: **not before 15:00 local, finished >= 30 min
      before sunset**; check in with LCO staff first. Calibrate tab, Load
      configuration file from `~/images/cal_config_files/`: Chris says the
      **alternative standard calibration sequence** (his notes:
      "alternative-standard-calibration-seq"; check the exact name there),
      not `std_llamas_cal_sequence.csv`. **Darks: a stack at every frame
      length the night uses** (Chris), not one length: 30, 140, 200, 220,
      230, 250, 300 and 1200 s (the Dec 15 plan; 410 s or 900 s only if a
      backup needing them runs). Three of each is ~128 min of exposure plus
      24 SLOW readouts (~27 min), ~2.6 h; with the ~73 min sequence, from
      15:00 it ends ~18:50, before the 20:07 deadline. Add the DARK lines,
      then **Save As** a new name (never overwrite the standard script).
      Select all, Execute selected. The cals are internal, so they can
      share the daytime with other instruments. Check every frame ran and
      looks right; re-run failures. **Arcs should reach 20-40K counts**
      (ObsLog QA column: Pass is good; Fail or Warning, look; "bad image"
      means a camera failed). Open each arc and flat, not just the count: in the
      training recording the arcs and flats came out wrong on a day the
      same script had worked the day before, and only looking showed it.
- [ ] After the calibrations: **Apply calibration** (Calibrate tab) so the
      night's quick-look extractions use today's bias/flats.
- [ ] Sky flats, the last ~15 min before sunset (be ready ~20 min before).
      Matthias (support astronomer) coordinates with the TO. Telescope
      at zenith, not tracking, azimuth away from the sun; ask the TO to
      confirm the tertiary points to LLAMAS. Use the ADC (as for science).
      Add two SKYFLAT lines: FAST x1 (test) and SLOW x2-3. Order BLUE
      (extensions 3, 6, 9...), then GREEN (2, 5, 8...), then RED (1, 4, 7...).
      Draw the ds9 projection halfway down the detector at an angle along
      constant wavelength; aim peaks ~40-50k ADU (30k-60k). Test once in FAST
      for blue only, then scale; the sky fades during each 1-min readout.
      For scale only: in the training, started late, SLOW frames came out
      right at about 7-9 s in blue and 9 s in red (~40k ADU). On time the
      sky is brighter, so start at 1 s as the manual says. Dec 15 is a
      Tuesday, shift change: the TO may arrive late, so ask ahead.

## Each target

1. Catalog tab: right-click the target, "Airmass plot": above the limit now
   and for the whole exposure (keep airmass < 1.74 if you can, for the ADC).
2. "Send to TCS" > "Both to Observe and TCS". The telescope does not move until
   the TO approves. ("To Observe Only" just loads the target into the Observe
   tab.) Check the Observe tab's current target matches before exposing; it
   goes into the header.
3. TO puts GCAM2 in the beam and sets up guiding and focus ("a couple of
   minutes").
4. **Centre once, at the start of the night**, on the first standard or a
   bright warm-up: one short FAST exposure, ObsLog tab, right-click, Quick
   extract (~1 min), find the star on the white-light image (WCS is on it;
   N/E orientation changes with EQU mode, check the navigation panel), then
   offset with the hand paddle (tell the TO first). The manual: pointing is
   very good, so after this blind pointing usually suffices. Centre the
   star in the middle of the field: the training's 4.3" west offset (to
   keep a standard off spectrograph 4A, whose blue camera was missing) no
   longer applies. Read N/E off the WCS compass, not the training's "north
   right, east down" rule.
5. Faint targets (r 21-22.5): the SN may not show in one quick look. Take the
   difference of two white-light images with a small offset between them
   (select two lines in ObsLog with CTRL+click, right-click) to see faint
   sources; compare with the finder chart (`Finders/`). Cheaper for r > 21:
   no separate test frame; start the SLOW science frames and quick-extract
   the first one while the second exposes.
6. TCS and ADC lights GREEN (TCS green = guiding). **Never take science with
   the TCS light not green.**
7. Observe tab: Single, **SLOW**, the sub-exposures from the timeline (e.g.
   3 x 200 s), Start, confirm. On bright targets (warm-ups, standards) check
   the first frame's peak: saturation is 65k ADU.
8. ObsLog tab: Load observation log (it does not refresh by itself), add a
   comment (<= 45 characters) and **Save to FITS**.
9. If acquisition runs long, drop frames from the bright targets still ahead,
   one at a time, down to their "Shorten to" count on the run sheet. Keep the
   frame time as planned: each dropped frame saves its exposure plus a ~1 min
   SLOW readout. The count is the fewest frames that still give twice what
   the S/N calculator asks, at least 3 min (about 45 min of reserve on Dec 15).
   Never shorten a faint target (marked "no") or a WDFS leg.

**Test (FAST) exposures.** Neither the manual nor the training gives
acquisition times. These are estimates: the S/N curve in `core/snr_etc.py`
scaled to a white-light sum over one channel with FAST read noise (12 e-).
Check them on the first targets and correct them here.

| Target | FAST test exposure |
|---|---|
| Bright standards (V 10-12) | 2-5 s (a 60 s frame of V 10.4 is near saturation) |
| WDFS legs (G 18), SNe r <= 19.5 | ~30 s |
| SNe r 19.5-21 | 60-120 s |
| SNe r > 21 | none: quick-extract the first SLOW science frame |

Standards: the WDFS legs are in the timeline at fixed airmass bins
(1.0-1.2, 1.5-1.74). They are mandatory; take them even if a science target
runs late. The top bin stops at 1.74 because the ADC compensates only down to
35 deg elevation; the bright standards (1 x 60 s each) are in the timeline
too. The planner's high-airmass bright standard aims at 1.7 for the same
reason.

Pause/Stop: "Pause expo" closes the shutter; Resume completes the requested
time; Stop reads out (headers then carry REXPTIME requested, SEXPTIME shutter,
DEXPTIME dark time).

## Run sheet and re-plan

Nothing here runs by itself: every slew goes through the TO, and LLAMAS has
no scripting for science (only the afternoon calibration sequence runs from
a file). One of us drives the GUI all night; the rest join view-only.

Print the run sheet once the plan is staged on prod: every visit in order,
the name as the Catalog tab shows it, the Observe-tab setting, how hard the
acquisition is, and the LATEST start (after it the target sets below its
airmass limit before the visit can finish). Backups are listed with their
windows.

```bash
python scripts/run_sheet.py --date 2026-12-15 \
    --api https://magnets-collab.onrender.com --key "$STUBBS_KEY" \
    --notes nights/dec15_cuts_stage/notes.yaml \
    --out-dir nights/dec15_cuts_stage/prod_check
```

The package build writes the same run sheet into the package folder, from
the plan it builds the catalogue from, so the sheet, the GUI catalogue and
the finders always match. Pass the notes so the Note column is filled:

```bash
python scripts/make_request_package.py --date 2026-12-15 \
    --api https://magnets-collab.onrender.com \
    --notes nights/dec15_cuts_stage/notes.yaml \
    --out-dir nights/dec15_package_cuts
```

The request PDF in that folder (LLAMAS_<date>_Stubbs.pdf) is for our own
records: we observe the night ourselves, so nobody at LCO works from it.
On the night, work from the run sheet.

Still more than ~10 min behind after using that reserve, or a target lost:
re-plan the rest of the night. Names as the GUI shows them are fine; a
bare WDFS name means its earliest leg not yet done.

```bash
python scripts/run_sheet.py --date 2026-12-15 \
    --api https://magnets-collab.onrender.com --key "$STUBBS_KEY" \
    --from now --done "SN2026ajdq,SN2026alag,SN2026ajya,WDFS0238-36,AT2026akwc"
```

Or from the ObsLog CSV export (SLOW frames count; FAST centring frames do
not; a WDFS leg is picked from the logged airmass; a partial visit is
reported, `--redo <name>` keeps it in the plan):

```bash
python scripts/run_sheet.py --date 2026-12-15 \
    --api https://magnets-collab.onrender.com --key "$STUBBS_KEY" \
    --from now --obslog <ObsLog export .csv>
```

The re-plan keeps the full night's bright standards (LTT1020 at its time,
HILT600 at the end) and never adds a twilight start standard mid-night.
`--from` takes UT (HH:MM) or `now`.

## Never

- Science with the TCS light not green.
- Any exposure with the CCD light RED: stop and call support.
- Shut down LLAMAS, not even at the end of the night. Emergency shutdown only
  with the TO (and SA).
- Start dithers or nod-and-shuffle without talking to the TO (guide stars).

If the GUI warns of an **impending shutdown**: tell the TO at once, Pause and
Stop the current exposure so it is saved, abort any calibration sequence. The
GUI shuts the affected benches down within 3 min if it cannot recover; the
rest of the IFU may still be usable.

## End of night

- [ ] ObsLog tab: Load observation log, then **Export to CSV...** into the
      night's data directory (not automatic; only files in that directory get
      distributed).
- [ ] Save the observer Notes (ObsLog tab, lower half) into the same
      directory.
- [ ] Data: local `/home/llamas-admin/images/20261215_16/` (noon-to-noon
      directory), copied to `/DATA_BAADE/LLAMAS/ut20261215_16/` within 12 h;
      MIT distributes via box.com within a few days. To copy it ourselves:
      `rsync` from `baade.observer@baade-obs.lco.cl` with the day's
      credentials. Each frame has a `*_mef_white.fits` quick-look copy.
- [ ] Fill the target ledger so tomorrow's ranking knows what was observed.
      Either the frames (reads the LLAMAS headers: SEXPTIME, MJD-OBS,
      RA-TARG, PRODCATG; skips `*_white`/`*_diff` files) or, if the frames
      have not arrived yet, the ObsLog CSV export (Filename, Object,
      Req.expo.time, UTC, Readout; FAST rows count as acquisition, not
      science):

```bash
python -m orchestrator record-night --date 2026-12-15 \
    --observations <dir of *_mef.fits | the ObsLog .csv> \
    --candidates nights/dec15_cuts/ut20261215/candidates.csv
```

- [ ] **Night Report before disconnecting** (linked from
      http://observer.lco.cl, on the VPN): time lost to weather and to
      technical problems, anything that broke, and our remote setup (OS,
      screen size and resolution, bandwidth; LCO asks for this). On the last
      night of the run, also the **Run-Report** (same page). If another
      night follows, put tomorrow's afternoon connect time in the report.
      (LCO remote observing guidelines 2.0, lco.cl.)

## Open questions for LCO

- Is dither available? The manual (Mar 2026) and the training describe it;
  the LLAMAS page says "unavailable" since May 2. The plan uses Single.
- Settled (Chris's notes): the support astronomer, Matthias, until 01:00
  CLST, coordinates sky flats with the TO.
- Guide-star requirements for faint targets (manual: discuss with the TO).
- Settled: the catalogue's Dec now has 1 decimal on the seconds (the
  training showed the parser taking only SS.S); RA keeps 2. Still load
  the file in the afternoon and check every line.
