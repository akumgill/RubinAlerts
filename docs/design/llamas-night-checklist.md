# LLAMAS night checklist (remote, no support astronomer)

Written for run 2S11J45F, Baade/LLAMAS, night of 2026-12-15/16,
23:37-09:38 UT = 20:37-06:38 CLST. We drive LLAMAS ourselves over VPN +
screen sharing; the telescope operator (TO) is on Zoom.

Source: the LCO LLAMAS page and LLAMAS Observing Cookbook on the Carnegie
Confluence (read 2026-12-13):
- https://carnegiescience.atlassian.net/wiki/spaces/lcodocs/pages/2416738531/LLAMAS
- https://carnegiescience.atlassian.net/wiki/spaces/lcodocs/pages/2585821237/LLAMAS+Observing+Cookbook

Not read: the LLAMAS User Manual (Google Doc), "Catalog preparation", the
external ETC. Items marked **ASK** are open questions for LCO
(maginst@lco.cl, llamas@lco.cl).

## Numbers to keep in mind

| | |
|---|---|
| Readout SLOW | 60 s, read noise 2.6 e-. Science mode. |
| Readout FAST | 10 s, read noise 12 e-. Centering and quick looks only. |
| Saturation | 65k ADU; gain 1.05 e-/ADU |
| ADC limit | airmass 2.0 |
| Elevation limit | +30 deg (specs table) / +32 deg (observing cycle) |
| IFU field | 34.5" x 34.5" (full), spaxel 0.75" |
| Dither | "unavailable" since 2026-05-02: observe in Single mode |
| Plan overhead per visit | 7 min acquisition + 2 x 60 s extra readouts = 9 min (3 sub-exposures) |

## Afternoon (Chile time)

- [ ] VPN up (LCO IPSec/FortiClient), screen sharing to the Baade
      workstation, VNC to `llamas1`. Zoom with the TO.
- [ ] Data-transfer credentials arrive by email at noon (to the PI; ask Chris
      to forward). Never put them in the repo.
- [ ] Disk on llamas1 has > 25 GB free.
- [ ] Copy the night's catalogue to `/home/llamas-admin/images/catalogs` on
      llamas1 and load it in the GUI's Catalog tab. **ASK**: column format
      ("Catalog preparation" not read). Ours is 16 fields, epoch 2000.0,
      whitespace-free names (`orchestrator/obsfiles.py`).
- [ ] Header keywords set: PI, OBSERVER, OBS_PROG, OBS_PID. Mode = "Observing".
- [ ] Afternoon calibrations, telescope at zenith, ADC not used: Calibrate
      tab, load `std_llamas_cal_sequence.csv`, Select all, Execute selected
      (flats, arcs, bias, darks). Re-run any that fail.
- [ ] Sky flats about 15 min before sunset. Normally coordinated by the
      support astronomer; **ASK** the TO who does it tonight. Mirror covers
      open, tertiary at the LLAMAS port, ADC on if used for science. Type
      SKYFLAT, FAST readout, 1 s to start, peak 30k-60k ADU (aim 50k). Blue
      first; the cookbook then lists SLOW readout for blue, green, red.

## Each target

1. In the GUI, right-click the target, "Airmass plot": above the limit now and
   for the whole exposure (keep airmass < 2.0 for the ADC).
2. "Send to TCS" > "Both to Observe and TCS". The telescope does not move until
   the TO approves.
3. TO puts GCAM2 in the beam. Find the target in the orange LLAMAS box using
   the finder chart (package `finders/`). For r 21-22.5 targets the SN is
   often invisible on the guider: centre on the host or offset from a nearby
   star, and ask the TO for the offset.
4. TO sets guiding and focus ("a couple of minutes").
5. TCS and ADC lights GREEN. **Never take science exposures if the TCS light is
   not green.** ADC tracking on for science.
6. SLOW readout, Single mode, the sub-exposures from the timeline (e.g.
   3 x 600 s). Check the first frame's peak counts on bright targets (warm-ups,
   standards): saturation is 65k ADU.
7. Log it. If acquisition runs long, drop from the bottom of the plan or use
   the backup list rather than shortening every exposure.

Standards: the WDFS legs are in the timeline at fixed airmass bins
(1.0-1.2, 1.2-1.5, 1.5-2.0). They are mandatory; take them even if a science
target runs late.

## Never

- Science with the TCS light not green.
- Any exposure with the CCD light RED (detectors warm): stop and call support.
- Shut down LLAMAS. Emergency shutdown only with the TO and SA.
- Dither or nod-and-shuffle without talking to the TO first (guide-star
  choice changes); dither is unavailable anyway.

## End of night

- [ ] ObsLog tab: "Export to CSV..." (not automatic).
- [ ] Copy data: `rsync` from
      `baade.observer@baade-obs.lco.cl:/DATA_BAADE/LLAMAS/utYYYYMMDD_DD`
      with the day's credentials (frames for the night of Dec 15 are under
      ut20261216).
- [ ] Fill the target ledger so tomorrow's ranking knows what was observed:

```bash
python -m orchestrator record-night --date 2026-12-15 \
    --observations <FITS dir or ObsLog export> \
    --candidates nights/dec15_replay/ut20261215/candidates.csv
```

## Open questions for LCO

- Catalogue column format and naming rules ("Catalog preparation").
- Who takes sky flats on a night with no support astronomer.
- Is dither really unavailable (May notice) given the cookbook describes it.
- Guide-star requirements and blind-offset procedure for r ~ 22 targets.
- Maximum single exposure and binning options (not stated).
