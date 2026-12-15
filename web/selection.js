"use strict";

// ===================================================================
// SN Ia target selection — nightly ranked candidates from the alert
// pipeline. Same-origin SPA, no dependencies (matches app.js).
// Endpoints consumed:
//   GET  /v1/selection?limit_nights=10  -> {nights:[...], persistence:[...]}
//   POST /login  (form-urlencoded; same session cookie as the dashboard)
// 401 -> login form; 403 -> friendly "Stubbs-group only" notice.
// ===================================================================

let DATA = null;        // {nights, persistence}
let NIGHT_IX = 0;       // index into DATA.nights (0 = newest)
let SHOW_ALL = false;
let OPEN_IXS = new Set();  // indices (into the night's candidates) of expanded rows
                           // (multiple allowed, so two sources can be compared)
const TOP_N = 20;

// Photometry band -> CSS color variable (defined in selection.html for both
// themes): ZTF g/r, Rubin/LSST ugrizy, ATLAS c/o; anything else neutral.
const BAND_COLORS = { u: "var(--band-u)", g: "var(--band-g)", r: "var(--band-r)",
                      i: "var(--band-i)", z: "var(--band-z)", y: "var(--band-y)",
                      c: "var(--band-c)", o: "var(--band-o)" };
const bandColor = (b) => BAND_COLORS[String(b || "").toLowerCase()] || "var(--slate)";

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s == null ? "" : s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const fmt = (v, dp = 2) => (v == null || !isFinite(v)) ? "—" : Number(v).toFixed(dp);

// ut20260818 -> "Aug 18 2026"
const monthAbbr = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function prettyStamp(stamp) {
  const m = /^ut(\d{4})(\d{2})(\d{2})$/.exec(stamp || "");
  if (!m) return stamp || "";
  return monthAbbr[+m[2] - 1] + " " + (+m[3]) + " " + m[1];
}

// ---- sexagesimal coordinates ------------------------------------------
function toHMS(raDeg) {
  let h = raDeg / 15;
  const H = Math.floor(h); h = (h - H) * 60;
  const M = Math.floor(h); const S = (h - M) * 60;
  const p2 = (n) => String(n).padStart(2, "0");
  return `${p2(H)}:${p2(M)}:${p2(Math.floor(S))}${(S % 1).toFixed(1).slice(1)}`;
}
function toDMS(decDeg) {
  const sign = decDeg < 0 ? "−" : "+";
  let d = Math.abs(decDeg);
  const D = Math.floor(d); d = (d - D) * 60;
  const M = Math.floor(d); const S = Math.round((d - M) * 60);
  const p2 = (n) => String(n).padStart(2, "0");
  return `${sign}${p2(D)}:${p2(M)}:${p2(S)}`;
}

// ---- object naming / linking ------------------------------------------
function objectCell(c) {
  const tns = c.tns_name;
  if (tns) {
    const bare = String(tns).replace(/^(SN|AT)\s+/i, "");
    const sub = c.ztf_oid || c.diaObjectId || "";
    return `<a class="objlink" href="https://www.wis-tns.org/object/${encodeURIComponent(bare)}"
      target="_blank" rel="noopener">${esc(tns)}</a>` +
      (sub ? `<span class="subid">${esc(sub)}</span>` : "");
  }
  const name = c.ztf_oid || c.diaObjectId || "?";
  const sub = (c.ztf_oid && c.diaObjectId && c.ztf_oid !== c.diaObjectId) ? c.diaObjectId : "";
  const url = /^ZTF\d{2}[a-z]{7}$/i.test(name) ? `https://ztf.fink-portal.org/${encodeURIComponent(name)}`
    : /^\d{15,20}$/.test(String(name)) ? `https://lsst.fink-portal.org/${encodeURIComponent(name)}` : null;
  const label = url
    ? `<a class="objlink" href="${url}" target="_blank" rel="noopener">${esc(name)}</a>`
    : `<span class="tname">${esc(name)}</span>`;
  return label + (sub ? `<span class="subid">${esc(sub)}</span>` : "");
}

// ---- observed badge (item F): pointings already ingested on-sky --------
let OBS_COORDS = [];   // [{ra, dec, night_stamp}] from GET /v1/observations

function sepArcsec(ra1, dec1, ra2, dec2) {
  const d2r = Math.PI / 180;
  const dd = (dec2 - dec1) * d2r, dr = (ra2 - ra1) * d2r;
  const a = Math.sin(dd / 2) ** 2 +
    Math.cos(dec1 * d2r) * Math.cos(dec2 * d2r) * Math.sin(dr / 2) ** 2;
  return 2 * Math.asin(Math.min(1, Math.sqrt(a))) / d2r * 3600;
}

function observedMatch(c) {
  if (c.ra == null || c.dec == null) return null;
  for (const o of OBS_COORDS) {
    if (o.ra != null && sepArcsec(c.ra, c.dec, o.ra, o.dec) <= 60) return o;
  }
  return null;
}

async function loadObservedCoords() {
  try {
    const r = await fetch("/v1/observations", { credentials: "include" });
    if (!r.ok) return;
    OBS_COORDS = (await r.json()).observed_coords || [];
    if (OBS_COORDS.length && DATA) renderCandidates();  // add badges
  } catch (e) { /* offline: no badges */ }
}

const NUCLEAR_NORM_OFFSET = 0.1;     // offset / host light radius
const PSF_HOST_MAX_ARCSEC = 0.3;     // a point-source host this close
const isNuclear = (c) => c.host_norm_offset != null && c.host_norm_offset < NUCLEAR_NORM_OFFSET;
const isPsfHost = (c) => c.host_tractor_type === "PSF" &&
  c.nuclear_offset_arcsec != null && c.nuclear_offset_arcsec < PSF_HOST_MAX_ARCSEC;

// What each flag means. The same words show on hover (title) and in the
// popover a click opens (touch screens have no hover).
function flagHelp(kind, c) {
  switch (kind) {
    case "specia":
      return "Spectroscopically classified as a SN Ia on TNS: a confirmed Ia, not a candidate.";
    case "spectype":
      return `Spectroscopically classified on TNS as ${c.tns_type}.`;
    case "freesample":
      return "Already spectroscopically typed and with a spectroscopic redshift, so it enters the cosmology sample without a follow-up slot (the score's G factor is 0.1 or less).";
    case "nuclear":
      return `At the centre of its host: ${fmt(c.nuclear_offset_arcsec, 2)}″ from the host's centre, ` +
        `${fmt(c.host_norm_offset, 2)} of the host's light radius in that direction ` +
        `(flagged below ${NUCLEAR_NORM_OFFSET}). A transient there can be an AGN flare or a ` +
        "tidal disruption event rather than a supernova, so check that the light curve looks " +
        "like a SN. Host from Legacy Survey DR10. A warning only: the score does not use it.";
    case "psfhost":
      return `The host is a point source in Legacy Survey DR10 and the transient is ` +
        `${fmt(c.nuclear_offset_arcsec, 2)}″ from it. A point-like "host" is often a quasar, ` +
        "an AGN or a star, so the variability may not be a supernova. A warning only: the " +
        "score does not use it.";
    case "sparse":
      return `Only ${c.n_points} light-curve points (8 or fewer), so the fitted phase, peak and redshift are less certain.`;
    default:
      return "";
  }
}

function badge(kind, label, c, help) {
  const text = help || flagHelp(kind, c);
  return `<span class="badge ${kind}" data-help="${esc(text)}" title="${esc(text)}">${esc(label)}</span>`;
}

function badges(c) {
  const out = [];
  const t = c.tns_type;
  if (t === "SN Ia") out.push(badge("specia", "spec Ia", c));
  else if (t) out.push(badge("spectype", `spec ${t}`, c));
  // g_info <= 0.1: already spec-typed AND spec-z'd -> the score's info-gain
  // factor marks it a "free" cosmology-sample entry (no follow-up slot needed)
  if (c.g_info != null && c.g_info <= 0.1) out.push(badge("freesample", "free sample", c));
  // Host-geometry flags (2026-12-14). The old "nuclear" (offset < 1″ from the
  // host centre) fired on 47% of spectroscopic SNe Ia and 73% of Rubin
  // objects: hosts at z ~ 0.25 are about 1″ across. Offset over the host's
  // size < 0.1 fired on 1 of 43 SNe Ia on Dec 15; a point-source host is a
  // separate warning. Nights uploaded before 2026-12-14 lack the fields.
  if (isNuclear(c)) out.push(badge("nuclear", "nuclear", c));
  if (isPsfHost(c)) out.push(badge("psfhost", "point-source host", c));
  if (c.n_points != null && c.n_points <= 8) out.push(badge("sparse", "sparse", c));
  const obs = observedMatch(c);
  if (obs) out.push(badge("observed", "observed", c,
    `An ingested observation points within 1 arcmin (latest ${obs.night_stamp}).`));
  return out.join("");
}

// Click a flag: a small popover with its meaning; click it again, click
// elsewhere or press Escape to close.
let FLAG_POP = null;
function closeFlagPop() {
  if (FLAG_POP) { FLAG_POP.pop.remove(); FLAG_POP = null; }
}
function toggleFlagPop(el) {
  const same = FLAG_POP && FLAG_POP.el === el;
  closeFlagPop();
  if (same) return;
  const pop = document.createElement("div");
  pop.className = "flagpop";
  pop.setAttribute("role", "tooltip");
  pop.innerHTML = `<b>${esc(el.textContent)}</b> ${esc(el.dataset.help)}`;
  document.body.appendChild(pop);
  const r = el.getBoundingClientRect();
  const w = pop.offsetWidth;
  const left = Math.max(8, Math.min(r.left + window.scrollX,
    window.scrollX + document.documentElement.clientWidth - w - 8));
  pop.style.left = `${left}px`;
  pop.style.top = `${r.bottom + window.scrollY + 6}px`;
  FLAG_POP = { el, pop };
}
document.addEventListener("click", (e) => {
  if (!e.target.closest(".badge[data-help]") && !e.target.closest(".flagpop")) closeFlagPop();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeFlagPop(); });

// ===================================================================
// Boot / auth flow (mirrors app.js)
// ===================================================================
async function boot() {
  let res;
  try {
    res = await fetch("/v1/selection?limit_nights=10", { credentials: "include" });
  } catch (e) {
    $("loading").textContent = "Could not reach the server.";
    return;
  }
  if (res.status === 401) { showLogin(); return; }
  if (res.status === 403) {
    let detail = "";
    try { detail = (await res.json()).detail || ""; } catch (e) { /* non-json */ }
    showDenied(detail);
    return;
  }
  if (!res.ok) {
    $("loading").textContent = "Selection error (" + res.status + ").";
    return;
  }
  try {
    DATA = await res.json();
  } catch (e) {
    $("loading").textContent = "Could not parse selection response.";
    return;
  }
  NIGHT_IX = 0;
  SHOW_ALL = false;
  renderAll();
  loadObservedCoords();   // non-blocking: adds "observed" badges when it lands
}

function showDenied(detail) {
  $("loading").hidden = true;
  $("selview").hidden = true;
  $("loginview").hidden = true;
  $("deniedview").hidden = false;
  $("deniedmsg").innerHTML =
    "<b>This view is limited to the Stubbs group.</b><br>" +
    "The nightly SN Ia selection is the CfA-Stubbs pipeline's working list; " +
    "other programs see the shared queue instead." +
    (detail ? `<br><span style="font-size:.78rem;color:var(--faint)">(${esc(detail)})</span>` : "");
}

async function showLogin() {
  $("loading").hidden = true;
  $("selview").hidden = true;
  $("deniedview").hidden = true;
  $("loginview").hidden = false;
  let programs = ["CfA-Stubbs", "CfA-Villar", "UA"];
  try {
    const r = await fetch("/v1/programs", { credentials: "include" });
    if (r.ok) {
      const body = await r.json();
      if (Array.isArray(body.programs) && body.programs.length) programs = body.programs;
    }
  } catch (e) { /* keep fallback list */ }
  $("lg-prog").innerHTML = programs.map((p) => `<option>${esc(p)}</option>`).join("");
}

$("loginform").addEventListener("submit", async (e) => {
  e.preventDefault();
  const err = $("lg-err");
  err.textContent = "";
  try {
    const res = await fetch("/login", {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: "program=" + encodeURIComponent($("lg-prog").value) +
            "&password=" + encodeURIComponent($("lg-pass").value),
    });
    if (!res.ok) {
      err.textContent = res.status === 401 ? "Wrong program or password." : "Login failed (" + res.status + ").";
      return;
    }
    $("loginview").hidden = true;
    $("loading").hidden = false;
    $("loading").textContent = "Loading the nightly selection…";
    boot();
  } catch (ex) {
    err.textContent = "Could not reach the server.";
  }
});

// ===================================================================
// Rendering
// ===================================================================
function renderAll() {
  $("loading").hidden = true;
  $("loginview").hidden = true;
  $("deniedview").hidden = true;
  $("selview").hidden = false;
  renderHeader();
  renderNightPills();
  renderSummary();
  renderDiagnostics();
  renderCandidates();
  renderPersistence();
}

function night() { return (DATA.nights || [])[NIGHT_IX] || null; }

function renderHeader() {
  const nights = DATA.nights || [];
  const n = night();
  $("meta").textContent = n
    ? `${nights.length} night${nights.length === 1 ? "" : "s"} uploaded · viewing ${n.night_stamp}` +
      (n.mjd != null ? ` (MJD ${Math.round(n.mjd)})` : "") +
      (n.uploaded_at ? ` · uploaded ${n.uploaded_at}` : "")
    : "no nights uploaded yet";
  $("whoami-line").innerHTML = "pipeline output · <b>wide-sky mode</b>";
}

function selectNight(ix) {
  if (ix === NIGHT_IX) return;
  NIGHT_IX = ix;
  SHOW_ALL = false;
  OPEN_IXS.clear();
  renderNightPills();
  renderSummary();
  renderDiagnostics();
  renderCandidates();
  renderHeader();
}

function renderNightPills() {
  const nights = DATA.nights || [];
  $("nightpills").innerHTML = nights.map((n, i) => {
    const on = i === NIGHT_IX;
    const nc = (n.summary && n.summary.n_candidates) != null ? n.summary.n_candidates
      : (n.candidates || []).length;
    const bf = n.summary && n.summary.backfilled;
    return `<button type="button" class="night${on ? " on" : ""}" data-ix="${i}">
      <span class="nd">${esc(prettyStamp(n.night_stamp))}${bf ? ' <span title="Retrospective re-run: fits use photometry and classifications as of upload time, not the night itself" style="color:var(--faint);font-size:.75em">↺</span>' : ""}</span>
      <span class="no">${esc(nc)} candidate${nc === 1 ? "" : "s"}${bf ? " · backfilled" : ""}</span>
    </button>`;
  }).join("") || '<div style="color:var(--faint);font-size:.85rem">No selection nights uploaded yet — run scripts/upload_selection_night.py after a pipeline night.</div>';
  $("nightpills").onclick = (e) => {
    const b = e.target.closest("button.night");
    if (b) selectNight(+b.dataset.ix);
  };
}

function renderSummary() {
  const n = night();
  if (!n) { $("nightsummary").innerHTML = ""; return; }
  const s = n.summary || {};
  const cands = n.candidates || [];
  const surv = s.surveys || {};
  // ZTF vs Rubin appearance counts (a candidate can be in both, e.g. "ZTF+Rubin")
  let ztf = 0, rubin = 0;
  Object.entries(surv).forEach(([k, v]) => {
    if (/ZTF/i.test(k)) ztf += v;
    if (/Rubin/i.test(k)) rubin += v;
  });
  const spec = s.n_spec_classified != null ? s.n_spec_classified
    : cands.filter((c) => c.tns_type).length;
  const specIa = s.n_spec_ia != null ? s.n_spec_ia
    : cands.filter((c) => c.tns_type === "SN Ia").length;
  // time cost of the ranking's head: sum exposure over the top-10 ranked rows
  const expTop = cands.slice(0, 10)
    .map((c) => c.exposure_minutes).filter((e) => e != null && isFinite(e));
  const stats = [
    [s.n_candidates != null ? s.n_candidates : cands.length, "candidates"],
    [ztf, "seen by ZTF"],
    [rubin, "seen by Rubin"],
    [`${specIa} / ${spec}`, "spec-Ia / spec-classified"],
    [s.median_z != null ? fmt(s.median_z, 3) : "—", "median z"],
    [s.median_n_points != null ? s.median_n_points : "—", "median LC points"],
  ];
  if (expTop.length) {
    stats.push([`≈ ${(expTop.reduce((a, b) => a + b, 0) / 60).toFixed(1)} h`,
                "top-10 exposure"]);
  }
  $("nightsummary").innerHTML = stats
    .map(([v, l]) => `<div class="stat"><span class="v">${esc(v)}</span><span class="l">${esc(l)}</span></div>`).join("")
    + (s.backfilled ? '<div class="stat" title="Retrospective re-run: fits use photometry and classifications as of upload time, not the night itself"><span class="v">↺</span><span class="l">backfilled</span></div>' : "");
}

// ===================================================================
// Diagnostics: the night's candidates in redshift, brightness and sky.
// Dependency-free SVG; candidates arrive in rank order, so index + 1 is
// the rank the table shows, and the first TOP_N are the table's default.
// ===================================================================
const DIAG_AIRMASS = 1.6;    // the planner's LLAMAS limit (orchestrator/config.py max_airmass)
const LCO = { lat: -29.0146, lon: -70.6917 };
const D2R = Math.PI / 180;
const SN_IA_PEAK_M = -19.3;  // peak absolute mag of a SN Ia (H0 = 70), no K-correction
const ZSRC = [
  { key: "spec", label: "spec-z (TNS, NED host)", col: "var(--zs-spec)" },
  { key: "phot", label: "host photo-z (Legacy)", col: "var(--zs-phot)" },
  { key: "lc", label: "light-curve fit only (~z)", col: "var(--zs-lc)" },
];
const TOPCOL = "var(--copper)", RESTCOL = "var(--faint)";
const DFONT = "font:.6rem var(--mono);fill:var(--faint)";

// the redshift the table shows, and where it comes from
function zOf(c) {
  if (c.z != null && isFinite(c.z)) {
    return { z: c.z, key: /phot/i.test(String(c.z_source || "")) ? "phot" : "spec" };
  }
  if (c.salt_z != null && isFinite(c.salt_z)) return { z: c.salt_z, key: "lc" };
  return null;
}

// ---- sky: Las Campanas, low-precision but minutes-accurate ------------
const lstDeg = (jd) =>
  (((280.46061837 + 360.98564736629 * (jd - 2451545.0) + LCO.lon) % 360) + 360) % 360;
function altDeg(ra, dec, jd) {
  const ha = (lstDeg(jd) - ra) * D2R, d = dec * D2R, p = LCO.lat * D2R;
  return Math.asin(Math.sin(p) * Math.sin(d) + Math.cos(p) * Math.cos(d) * Math.cos(ha)) / D2R;
}
function sunAltDeg(jd) {
  const n = jd - 2451545.0;
  const g = (357.528 + 0.9856003 * n) * D2R;
  const lam = (280.460 + 0.9856474 * n + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * D2R;
  const eps = (23.439 - 4e-7 * n) * D2R;
  const ra = Math.atan2(Math.cos(eps) * Math.sin(lam), Math.cos(lam)) / D2R;
  return altDeg(ra, Math.asin(Math.sin(eps) * Math.sin(lam)) / D2R, jd);
}
// Dark time (sun 18 deg down) of the night that starts on the stamp's date:
// [jd0, jd1], or null. The night's mjd is 00:00 UT of that date.
function darkWindow(mjd) {
  const jd = mjd + 2400000.5;
  let a = null;
  for (let t = jd + 0.6; t <= jd + 1.5; t += 2 / 1440) {
    const dark = sunAltDeg(t) < -18;
    if (dark && a == null) a = t;
    if (!dark && a != null) return [a, t];
  }
  return null;
}
// Sky cells (3 deg Dec x 4 deg RA) that reach DIAG_AIRMASS in dark time, as
// RA runs per Dec row: [[dec0, ra0, ra1], ...].
function observableRuns(win) {
  const altMin = Math.asin(1 / DIAG_AIRMASS) / D2R;
  const times = [];
  for (let k = 0; k <= 24; k++) times.push(win[0] + (win[1] - win[0]) * k / 24);
  const runs = [];
  for (let dec = -90; dec < 30; dec += 3) {
    let start = null;
    for (let ra = 0; ra <= 360; ra += 4) {
      const ok = ra < 360 && times.some((t) => altDeg(ra + 2, dec + 1.5, t) >= altMin);
      if (ok && start == null) start = ra;
      if (!ok && start != null) { runs.push([dec, start, ra]); start = null; }
    }
  }
  return runs;
}
const utHM = (jd) => {
  const m = Math.round((((jd + 0.5) % 1) + 1) % 1 * 1440) % 1440;
  return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
};

// distance modulus, flat LCDM (H0 = 70, Om = 0.3), Simpson's rule
function distMod(z) {
  const N = 100, om = 0.3;
  let s = 0;
  for (let i = 0; i <= N; i++) {
    const zi = z * i / N;
    s += (i === 0 || i === N ? 1 : i % 2 ? 4 : 2) / Math.sqrt(om * (1 + zi) ** 3 + 1 - om);
  }
  const dlMpc = (1 + z) * (299792.458 / 70) * s * z / (3 * N);
  return 5 * Math.log10(dlMpc * 1e5);
}

const countStep = (m) => (m <= 8 ? 2 : m <= 20 ? 5 : m <= 50 ? 10 : 20);
// a column whose top end is rounded (4px), square at its base
function colPath(x, y, w, h, r) {
  r = Math.min(r, h, w / 2);
  return `M${x.toFixed(1)},${(y + h).toFixed(1)}V${(y + r).toFixed(1)}` +
    `Q${x.toFixed(1)},${y.toFixed(1)} ${(x + r).toFixed(1)},${y.toFixed(1)}` +
    `H${(x + w - r).toFixed(1)}Q${(x + w).toFixed(1)},${y.toFixed(1)} ` +
    `${(x + w).toFixed(1)},${(y + r).toFixed(1)}V${(y + h).toFixed(1)}Z`;
}

const DW = 460, DH = 236, DML = 36, DMR = 12, DMT = 10, DMB = 34;
const DPW = DW - DML - DMR, DPH = DH - DMT - DMB;
const svgOpen = (aria) => `<svg class="diag-svg" viewBox="0 0 ${DW} ${DH}"
  preserveAspectRatio="xMidYMid meet" role="img" aria-label="${esc(aria)}">`;
const axisLabels = (xlab, ylab) =>
  `<text x="${DML + DPW / 2}" y="${DH - 4}" text-anchor="middle" style="${DFONT}">${esc(xlab)}</text>` +
  `<text x="10" y="${DMT + DPH / 2}" text-anchor="middle" style="${DFONT}"
    transform="rotate(-90 10 ${DMT + DPH / 2})">${esc(ylab)}</text>`;

// Stacked columns. bins: [{x0, x1, label, parts: [{n, col, name}]}]; the
// first part sits on the baseline. 2px surface gap between segments.
function histSvg(bins, xticks, xlab, aria) {
  if (!bins.length) return '<div class="lc-note">nothing to plot</div>';
  const x0 = bins[0].x0, x1 = bins[bins.length - 1].x1;
  const tot = (b) => b.parts.reduce((a, p) => a + p.n, 0);
  const step = countStep(Math.max(1, ...bins.map(tot)));
  const ymax = Math.max(step, Math.ceil(Math.max(1, ...bins.map(tot)) / step) * step);
  const ax = (x) => DML + (x - x0) / (x1 - x0) * DPW;
  const ay = (n) => DMT + DPH - n / ymax * DPH;
  let s = svgOpen(aria);
  for (let v = 0; v <= ymax; v += step) {
    s += `<line x1="${DML}" y1="${ay(v).toFixed(1)}" x2="${DW - DMR}" y2="${ay(v).toFixed(1)}" stroke="var(--hair2)"/>` +
      `<text x="${DML - 5}" y="${(ay(v) + 2.5).toFixed(1)}" text-anchor="end" style="${DFONT}">${v}</text>`;
  }
  bins.forEach((b) => {
    const slot = ax(b.x1) - ax(b.x0);
    const w = Math.min(24, slot - 2), x = ax(b.x0) + (slot - w) / 2;
    const segs = b.parts.filter((p) => p.n > 0);
    let acc = 0;
    segs.forEach((p, k) => {
      const yTop = ay(acc + p.n), yBot = ay(acc) - (k > 0 ? 2 : 0);
      const h = Math.max(0.5, yBot - yTop);
      s += k === segs.length - 1
        ? `<path d="${colPath(x, yTop, w, h, 4)}" fill="${p.col}"/>`
        : `<rect x="${x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" fill="${p.col}"/>`;
      acc += p.n;
    });
    const tip = `${b.label}: ${tot(b)}` +
      (segs.length ? " (" + segs.map((p) => `${p.n} ${p.name}`).join(", ") + ")" : "");
    s += `<rect class="hit" x="${ax(b.x0).toFixed(1)}" y="${DMT}" width="${slot.toFixed(1)}" height="${DPH}"><title>${esc(tip)}</title></rect>`;
  });
  s += `<line x1="${DML}" y1="${DMT + DPH}" x2="${DW - DMR}" y2="${DMT + DPH}" stroke="var(--hair)"/>`;
  xticks.forEach(([v, lab]) => {
    s += `<text x="${ax(v).toFixed(1)}" y="${DMT + DPH + 13}" text-anchor="middle" style="${DFONT}">${esc(lab)}</text>`;
  });
  return s + axisLabels(xlab, "candidates") + "</svg>";
}

// a point with a 2px surface ring and a hover target bigger than the mark
const dot = (x, y, col, tip) =>
  `<circle class="hit" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="8"><title>${esc(tip)}</title></circle>` +
  `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="${col}" stroke="var(--panel)" stroke-width="2" pointer-events="none"/>`;
const candTip = (c, i, extra) =>
  `#${i + 1} ${c.tns_name || c.ztf_oid || c.diaObjectId || "?"} · ${extra}`;
const legend = (items) => `<div class="lc-legend">` + items.map(([kind, col, lab]) =>
  `<span><span class="${kind}"${col ? ` style="background:${col}"` : ""}></span>${esc(lab)}</span>`).join("") + "</div>";
const card = (title, sub, body, leg) =>
  `<div class="diagcard"><h4>${esc(title)}</h4><div class="dsub">${sub}</div>${body}${leg}</div>`;

function zPanel(cands) {
  const W = 0.025, ZMAX = 0.5;
  const bins = [];
  for (let z = 0; z < ZMAX - 1e-9; z += W) {
    bins.push({ x0: z, x1: z + W, label: `z ${z.toFixed(3)}-${(z + W).toFixed(3)}`, parts: ZSRC.map((s) => ({ n: 0, col: s.col, name: s.key === "lc" ? "light-curve fit" : s.key === "phot" ? "host photo-z" : "spec-z" })) });
  }
  bins.push({ x0: ZMAX, x1: ZMAX + W, label: `z ${ZMAX} and above`, parts: ZSRC.map((s, k) => ({ ...bins[0].parts[k], n: 0 })) });
  const counts = { spec: 0, phot: 0, lc: 0 };
  cands.forEach((c) => {
    const zz = zOf(c);
    if (!zz) return;
    counts[zz.key]++;
    const b = Math.min(bins.length - 1, Math.floor(Math.max(0, zz.z) / W));
    bins[b].parts[ZSRC.findIndex((s) => s.key === zz.key)].n++;
  });
  const ticks = [0, 0.1, 0.2, 0.3, 0.4, 0.5].map((v) => [v, v === 0.5 ? "0.5+" : v.toFixed(1)]);
  return card("Redshift by source",
    `${counts.spec + counts.phot} of ${cands.length} have a measured z. The rest show the SALT2 free-z estimate, the table's ~z.`,
    histSvg(bins, ticks, "z", "redshift histogram by source"),
    legend(ZSRC.map((s) => ["sq", s.col, `${s.label}: ${counts[s.key]}`])));
}

function magPanel(cands) {
  const mags = cands.map((c) => c.peak_mag).filter((m) => m != null && isFinite(m));
  if (!mags.length) return card("Peak magnitude", "no peak magnitudes on this night", "", "");
  const lo = Math.floor(Math.min(...mags) * 2) / 2, hi = Math.ceil(Math.max(...mags) * 2) / 2 + 0.5;
  const bins = [];
  for (let m = lo; m < hi - 1e-9; m += 0.5) {
    bins.push({ x0: m, x1: m + 0.5, label: `mag ${m.toFixed(1)}-${(m + 0.5).toFixed(1)}`,
      parts: [{ n: 0, col: TOPCOL, name: `in the top ${TOP_N}` }, { n: 0, col: RESTCOL, name: `outside the top ${TOP_N}` }] });
  }
  cands.forEach((c, i) => {
    if (c.peak_mag == null || !isFinite(c.peak_mag)) return;
    const b = Math.min(bins.length - 1, Math.floor((c.peak_mag - lo) / 0.5));
    bins[b].parts[i < TOP_N ? 0 : 1].n++;
  });
  const ticks = [];
  for (let m = Math.ceil(lo); m < hi; m += 1) ticks.push([m, String(m)]);
  const nTop = cands.slice(0, TOP_N).filter((c) => c.peak_mag != null).length;
  return card("Peak magnitude",
    `The fitted peak, in each light curve's own band. The top ${TOP_N} by rank sit on the baseline.`,
    histSvg(bins, ticks, "peak mag", "peak magnitude histogram"),
    legend([["sq", TOPCOL, `top ${TOP_N} by rank: ${nTop}`], ["sq", RESTCOL, `the rest: ${mags.length - nTop}`]]));
}

function skyPanel(cands, n) {
  const ax = (ra) => DML + (360 - ra) / 360 * DPW;      // RA grows to the left, as on the sky
  const ay = (dec) => DMT + (30 - dec) / 120 * DPH;
  const win = n && n.mjd != null ? darkWindow(n.mjd) : null;
  let s = svgOpen("candidates on the sky");
  if (win) {
    // one path, so the cells' overlaps fill once (no seams between rows)
    const d = observableRuns(win).map(([dec, r0, r1]) =>
      `M${ax(r1).toFixed(1)},${(ay(dec + 3) - 0.3).toFixed(1)}H${ax(r0).toFixed(1)}` +
      `V${(ay(dec) + 0.3).toFixed(1)}H${ax(r1).toFixed(1)}Z`).join("");
    s += `<path d="${d}" fill="var(--ink)" fill-opacity=".08" pointer-events="none"/>`;
  }
  for (let d = -90; d <= 30; d += 30) {
    s += `<line x1="${DML}" y1="${ay(d).toFixed(1)}" x2="${DW - DMR}" y2="${ay(d).toFixed(1)}" stroke="var(--hair2)"/>` +
      `<text x="${DML - 5}" y="${(ay(d) + 2.5).toFixed(1)}" text-anchor="end" style="${DFONT}">${d > 0 ? "+" : ""}${d}</text>`;
  }
  for (let h = 0; h <= 24; h += 3) {
    s += `<line x1="${ax(h * 15).toFixed(1)}" y1="${DMT}" x2="${ax(h * 15).toFixed(1)}" y2="${DMT + DPH}" stroke="var(--hair2)"/>` +
      `<text x="${ax(h * 15).toFixed(1)}" y="${DMT + DPH + 13}" text-anchor="middle" style="${DFONT}">${h}h</text>`;
  }
  const pts = cands.map((c, i) => ({ c, i })).filter(({ c }) => c.ra != null && c.dec != null);
  // the rest first, so the top of the ranking draws on top
  [...pts.filter((p) => p.i >= TOP_N), ...pts.filter((p) => p.i < TOP_N)].forEach(({ c, i }) => {
    s += dot(ax(c.ra), ay(c.dec), i < TOP_N ? TOPCOL : RESTCOL,
      candTip(c, i, `${toHMS(c.ra)} ${toDMS(c.dec)}`));
  });
  s += axisLabels("RA", "Dec") + "</svg>";
  const sub = win
    ? `Shaded: reaches airmass ${DIAG_AIRMASS} or better at Las Campanas in dark time, ${utHM(win[0])}-${utHM(win[1])} UT.`
    : "no dark window computed for this night";
  return card("Sky", sub, s, legend([
    ["sw", TOPCOL, `top ${TOP_N} by rank`], ["sw", RESTCOL, "the rest"],
    ...(win ? [["rg", null, `observable tonight (airmass ${DIAG_AIRMASS})`]] : [])]));
}

function magZPanel(cands) {
  const pts = cands.map((c, i) => ({ c, i, zz: zOf(c) }))
    .filter(({ c, zz }) => zz && zz.key !== "lc" && c.peak_mag != null && isFinite(c.peak_mag));
  if (!pts.length) return card("Peak magnitude vs redshift", "no candidate with a measured z", "", "");
  const zmax = Math.max(0.2, Math.ceil(Math.max(...pts.map((p) => p.zz.z)) * 10) / 10);
  const mags = pts.map((p) => p.c.peak_mag);
  const mlo = Math.floor(Math.min(...mags, SN_IA_PEAK_M + distMod(0.02))) - 0.5;
  const mhi = Math.ceil(Math.max(...mags)) + 0.5;
  const ax = (z) => DML + z / zmax * DPW;
  const ay = (m) => DMT + (m - mlo) / (mhi - mlo) * DPH;   // bright at the top
  let s = svgOpen("peak magnitude against redshift");
  for (let m = Math.ceil(mlo); m <= mhi; m += 1) {
    s += `<line x1="${DML}" y1="${ay(m).toFixed(1)}" x2="${DW - DMR}" y2="${ay(m).toFixed(1)}" stroke="var(--hair2)"/>` +
      `<text x="${DML - 5}" y="${(ay(m) + 2.5).toFixed(1)}" text-anchor="end" style="${DFONT}">${m}</text>`;
  }
  const zstep = zmax > 0.3 ? 0.1 : 0.05;
  for (let z = 0; z <= zmax + 1e-9; z += zstep) {
    s += `<text x="${ax(z).toFixed(1)}" y="${DMT + DPH + 13}" text-anchor="middle" style="${DFONT}">${z.toFixed(2)}</text>`;
  }
  s += `<line x1="${DML}" y1="${DMT + DPH}" x2="${DW - DMR}" y2="${DMT + DPH}" stroke="var(--hair)"/>`;
  // reference: a SN Ia at peak
  let d = "", last = null;
  for (let z = 0.01; z <= zmax + 1e-9; z += zmax / 80) {
    const m = SN_IA_PEAK_M + distMod(z);
    if (m < mlo || m > mhi) continue;
    d += `${d ? "L" : "M"}${ax(z).toFixed(1)},${ay(m).toFixed(1)}`;
    last = [ax(z), ay(m)];
  }
  if (d) s += `<path d="${d}" fill="none" stroke="var(--slate)" stroke-width="1.5" stroke-dasharray="6 4" pointer-events="none"/>`;
  [...pts.filter((p) => p.i >= TOP_N), ...pts.filter((p) => p.i < TOP_N)].forEach(({ c, i, zz }) => {
    const dm = c.peak_mag - (SN_IA_PEAK_M + distMod(zz.z));
    s += dot(ax(zz.z), ay(c.peak_mag), i < TOP_N ? TOPCOL : RESTCOL,
      candTip(c, i, `z ${zz.z.toFixed(3)} (${zz.key === "phot" ? "host photo-z" : "spec-z"}), peak ${c.peak_mag.toFixed(1)}, ${dm >= 0 ? "+" : ""}${dm.toFixed(1)} mag from a SN Ia at peak`));
  });
  s += axisLabels("z (measured)", "peak mag") + "</svg>";
  return card("Peak magnitude vs redshift",
    `The ${pts.length} with a measured z. A light-curve z is fitted as a SN Ia, so it would sit on the line by construction.`,
    s, legend([["sw", TOPCOL, `top ${TOP_N} by rank`], ["sw", RESTCOL, "the rest"],
      ["ln", null, `SN Ia at peak, M = ${SN_IA_PEAK_M} (no K-correction)`]]));
}

function renderDiagnostics() {
  const n = night();
  const cands = (n && n.candidates) || [];
  $("diaggrid").innerHTML = cands.length
    ? zPanel(cands) + magPanel(cands) + skyPanel(cands, n) + magZPanel(cands)
    : '<div class="lc-note">no candidates for this night</div>';
}

// ===================================================================
// Candidate detail panel (row click): light curve + why-ranked + facts
// ===================================================================

// ---- light curve SVG (dependency-free, both-theme-safe) ---------------
function lcSvg(c, n) {
  const lc = c.lc || [];
  if (!lc.length) {
    return '<div class="lc-note">no photometry uploaded for this night</div>';
  }
  const nightMjd = (n && n.mjd != null) ? n.mjd
    : Math.max(...lc.map((p) => p[0]));         // fallback: last point
  const xs = lc.map((p) => p[0] - nightMjd);
  const mags = lc.map((p) => p[1]);
  const peakX = c.peak_mjd != null ? c.peak_mjd - nightMjd : null;

  let xmin = Math.min(...xs, peakX != null ? peakX : 0, 0);
  let xmax = Math.max(...xs, 0);
  const xpad = Math.max(1.5, (xmax - xmin) * 0.04);
  xmin -= xpad; xmax += xpad;
  let magMin = Math.min(...mags);               // brightest
  let magMax = Math.max(...mags);               // faintest
  if (c.peak_mag != null) magMin = Math.min(magMin, c.peak_mag);
  lc.forEach((p) => { if (p[2] != null) {
    magMin = Math.min(magMin, p[1] - p[2]); magMax = Math.max(magMax, p[1] + p[2]); } });
  magMin -= 0.25; magMax += 0.25;

  const W = 640, H = 260, ML = 42, MR = 14, MT = 12, MB = 34;
  const PW = W - ML - MR, PH = H - MT - MB;
  const ax = (x) => ML + (x - xmin) / (xmax - xmin) * PW;
  // magnitude axis INVERTED: brighter (smaller mag) at the top
  const ay = (m) => MT + (m - magMin) / (magMax - magMin) * PH;

  const axisFont = 'font:.6rem var(--mono);fill:var(--faint)';
  let s = `<svg class="lc-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet"
    role="img" aria-label="light curve, magnitude vs days before the night">`;

  // y gridlines at ~4 round magnitudes
  const mstep = (magMax - magMin) > 3 ? 1.0 : 0.5;
  for (let m = Math.ceil(magMin / mstep) * mstep; m <= magMax; m += mstep) {
    s += `<line x1="${ML}" y1="${ay(m).toFixed(1)}" x2="${W - MR}" y2="${ay(m).toFixed(1)}"
      stroke="var(--hair2)"/>` +
      `<text x="${ML - 4}" y="${(ay(m) + 2.5).toFixed(1)}" text-anchor="end" style="${axisFont}">${m.toFixed(1)}</text>`;
  }
  // x ticks: round day steps, labeled as |days| under "days before night"
  const span = xmax - xmin;
  const dstep = span > 120 ? 30 : span > 60 ? 20 : span > 25 ? 10 : 5;
  for (let d = Math.ceil(xmin / dstep) * dstep; d <= xmax; d += dstep) {
    s += `<line x1="${ax(d).toFixed(1)}" y1="${MT + PH}" x2="${ax(d).toFixed(1)}" y2="${MT + PH + 4}"
      stroke="var(--faint)"/>` +
      `<text x="${ax(d).toFixed(1)}" y="${H - 18}" text-anchor="middle" style="${axisFont}">${Math.abs(d)}</text>`;
  }
  s += `<text x="${ML + PW / 2}" y="${H - 5}" text-anchor="middle" style="${axisFont}">days before night</text>`;
  s += `<text x="12" y="${MT + PH / 2}" text-anchor="middle" style="${axisFont}"
    transform="rotate(-90 12 ${MT + PH / 2})">mag</text>`;

  // overlays: night (x=0), peak epoch, peak magnitude
  s += `<line x1="${ax(0).toFixed(1)}" y1="${MT}" x2="${ax(0).toFixed(1)}" y2="${MT + PH}"
    stroke="var(--ink)" stroke-width="1.1" opacity=".55"/>` +
    `<text x="${(ax(0) + 3).toFixed(1)}" y="${MT + 10}" style="${axisFont}">night</text>`;
  if (peakX != null && peakX >= xmin && peakX <= xmax) {
    s += `<line x1="${ax(peakX).toFixed(1)}" y1="${MT}" x2="${ax(peakX).toFixed(1)}" y2="${MT + PH}"
      stroke="var(--copper)" stroke-dasharray="4 3" stroke-width="1.1"/>` +
      `<text x="${(ax(peakX) + 3).toFixed(1)}" y="${MT + 22}" style="font:.6rem var(--mono);fill:var(--copper)">peak</text>`;
  }
  if (c.peak_mag != null) {
    s += `<line x1="${ML}" y1="${ay(c.peak_mag).toFixed(1)}" x2="${W - MR}" y2="${ay(c.peak_mag).toFixed(1)}"
      stroke="var(--copper)" stroke-dasharray="2 4" opacity=".6"/>`;
  }

  // points + error bars, colored by band
  lc.forEach((p) => {
    const [mjd, mag, err, band] = p;
    const x = ax(mjd - nightMjd).toFixed(1), col = bandColor(band);
    if (err != null) {
      s += `<line x1="${x}" y1="${ay(mag - err).toFixed(1)}" x2="${x}" y2="${ay(mag + err).toFixed(1)}"
        stroke="${col}" stroke-width="1" opacity=".6"/>`;
    }
    s += `<circle cx="${x}" cy="${ay(mag).toFixed(1)}" r="3" fill="${col}" opacity=".85">
      <title>${esc(band)} ${mag.toFixed(2)}${err != null ? " ± " + err.toFixed(2) : ""} · MJD ${mjd.toFixed(2)}</title></circle>`;
  });
  s += "</svg>";

  // compact legend: only the bands present in THIS candidate's data
  const present = [...new Set(lc.map((p) => String(p[3])))];
  const order = ["u", "g", "r", "i", "z", "y", "c", "o"];
  present.sort((a, b) => (order.indexOf(a) + 99 * (order.indexOf(a) < 0)) -
                         (order.indexOf(b) + 99 * (order.indexOf(b) < 0)));
  const legend = `<div class="lc-legend">` + present.map((b) =>
    `<span><span class="sw" style="background:${bandColor(b)}"></span>${esc(b)}</span>`).join("") +
    `<span>${lc.length} points</span></div>`;
  return `<div class="lcwrap">${s}${legend}</div>`;
}

// ---- "why it's ranked here": the score chain as mini bars -------------
function scChainRow(sym, name, val, caption, sub) {
  const pct = val == null ? 0 : Math.max(1, Math.min(100, Math.round(val * 100)));
  return `<div class="sc-row">
    <span class="sym">${sym}</span>
    <span class="lbl">${name}</span>
    <span class="val">${fmt(val, 2)}</span>
    <span class="track"><span class="fill" style="width:${pct}%"></span></span>
    <span class="cap">${caption}</span></div>` +
    (sub ? `<div class="sc-sub">${sub}</div>` : "");
}

function gCaption(g) {
  if (g == null) return "";
  if (g <= 0.1) return "already spec-typed + spec-z'd — a spectrum adds little";
  // g_type_only = 0.15 (Chris 2026-08-18): typed objects without a spec-z are
  // barely worth a live slot — the host z arrives later in batch via MOS
  if (g <= 0.5) return "already typed — host z comes later via MOS; little gain";
  if (g <= 0.95) return "spec-z known but untyped — the type is the gain";
  return "no spectroscopic type or redshift yet — full information gain";
}

function uCaption(u) {
  if (u == null) return "";
  if (u >= 0.9) return "at/near peak — window open";
  if (u >= 0.3) return "past peak — window closing";
  return "well past peak — urgency nearly gone";
}

function eCaption(e) {
  if (e == null) return "";
  if (e >= 0.95) return "rising in the east — two months of light curve ahead";
  if (e >= 0.6) return "near the meridian at twilight — decent light-curve runway";
  return "setting in the west — light curve about to be cut off by the sun";
}

function scoreChain(c) {
  const hasScore = c.p_usable != null || c.v_z != null || c.score != null;
  if (!hasScore) {
    const rows = [
      scChainRow("w_time", "phase", c.w_time, "Gaussian phase weight (days from peak)"),
      scChainRow("w_mag", "brightness", c.w_mag, "followable-magnitude window"),
      scChainRow("w_prob", "P(Ia)", c.w_prob, "broker SN/Ia probability"),
      scChainRow("w_salt", "fit quality", c.w_salt, "SALT2 Ia-template fit quality"),
    ].join("");
    return `<div><h4>Why it's ranked here</h4>
      <div class="lc-note" style="margin-bottom:.35rem">legacy merit ranking — this night predates the score</div>
      <div class="scorechain">${rows}</div></div>`;
  }
  let pCap = "chance this is a cosmology-usable Ia";
  if (c.w_lcq != null && c.w_lcq < 0.7) pCap += " · light-curve shape still poorly constrained";
  if (c.w_hostpos != null && c.w_hostpos < 1) pCap += " · docked for a nuclear or point-source host (see the flags)";
  if (c.w_cuts != null && c.w_cuts < 1) pCap += c.w_cuts <= 0.5
    ? " · SALT fit stuck on a bound (often not a Ia)"
    : " · SALT fit outside the cosmology cuts (|x1| ≤ 3, |c| ≤ 0.3)";
  const pSub = `= w_prob ${fmt(c.w_prob, 2)} × w_iaspec ${fmt(c.w_iaspec, 2)} × w_lcq ${fmt(c.w_lcq, 2)}` +
    (c.w_hostpos != null ? ` × w_host ${fmt(c.w_hostpos, 2)}` : "") +
    (c.w_cuts != null ? ` × w_cuts ${fmt(c.w_cuts, 2)}` : "");
  const vCap = c.v_z == null ? "" : (c.v_z >= 0.5
    ? "under-sampled redshift bin — high Hubble-diagram value"
    : "well-populated redshift bin — lower marginal sample value");
  const exp = c.exposure_minutes;
  const expBar = exp == null ? null : Math.min(1, 45 / Math.max(exp, 5));
  const rows = [
    scChainRow("P", "usable Ia", c.p_usable, pCap, pSub),
    scChainRow("V(z)", "sample value", c.v_z, vCap),
    scChainRow("G", "info gain", c.g_info, gCaption(c.g_info)),
    scChainRow("U", "urgency", c.u_urgency, uCaption(c.u_urgency)),
    c.e_east != null ? scChainRow("E", "eastern sky", c.e_east, eCaption(c.e_east)) : "",
    exp != null ? scChainRow("÷", "exposure", expBar,
      `estimated ${Math.round(exp)} min on target — divides score into score/hr`) : "",
  ].join("");
  return `<div><h4>Why it's ranked here</h4><div class="scorechain">${rows}
    <div class="sc-sub" style="margin-left:0">score ${fmt(c.score, 3)} × (45 min / ${exp != null ? Math.round(exp) + " min" : "exp"})^0.5 → score/hr ${fmt(c.score_rate, 3)}</div>
  </div></div>`;
}

// ---- fact grid ---------------------------------------------------------
function factGrid(c) {
  const f = [];
  const add = (k, v) => { if (v != null && v !== "") f.push([k, v]); };
  add("z", c.z != null
    ? `${fmt(c.z, 3)}${c.z_source ? " (" + esc(c.z_source) + ")" : ""}`
    : (c.salt_z != null
      ? `~${fmt(c.salt_z, 2)} (SALT2 LC fit${c.salt_z_railed ? ", railed" : ""})`
      : null));
  if (c.delta_t != null) {
    const rest = c.z != null ? ` · ${fmt(c.delta_t / (1 + c.z), 1)} rest` : "";
    add("phase (d from peak)", `${fmt(c.delta_t, 1)}${rest}`);
  }
  add("peak mag", c.peak_mag != null ? fmt(c.peak_mag, 2) : null);
  add("latest mag", c.latest_mag != null ? fmt(c.latest_mag, 2) : null);
  const lcBands = c.lc ? [...new Set(c.lc.map((p) => p[3]))].join("") : null;
  add("points", c.n_points != null ? `${c.n_points}${lcBands ? " (" + esc(lcBands) + ")" : ""}` : null);
  add("rise time (d)", c.rise_time != null ? fmt(c.rise_time, 1) : null);
  add("template", c.template_best
    ? `${esc(c.template_best)}${c.template_margin != null ? " (margin " + fmt(c.template_margin, 2) + ")" : ""}` : null);
  add("host offset", c.nuclear_offset_arcsec != null
    ? `${fmt(c.nuclear_offset_arcsec, 2)}″` +
      (c.host_norm_offset != null ? ` · ${fmt(c.host_norm_offset, 2)} of the host's light radius` : "") +
      (c.host_tractor_type ? ` · host type ${esc(c.host_tractor_type)}` : "")
    : (c.offset_class ? esc(c.offset_class) : null));
  add("host morphology", c.host_morphology ? esc(c.host_morphology) : null);
  add("SALT x1", c.salt_x1 != null ? fmt(c.salt_x1, 2) : null);
  add("SALT c", c.salt_c != null
    ? `${fmt(c.salt_c, 3)}${c.salt_c_err != null ? " ± " + fmt(c.salt_c_err, 3) : ""}` : null);
  add("est. exposure", c.exposure_minutes != null ? `${Math.round(c.exposure_minutes)} min` : null);
  if (!f.length) return "";
  return `<div><h4>Details</h4><dl class="factgrid">` +
    f.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("") + "</dl></div>";
}

// ---- external links ------------------------------------------------------
function linkRow(c) {
  const links = [];
  if (c.tns_name) {
    const bare = String(c.tns_name).replace(/^(SN|AT)\s+/i, "");
    links.push(`<a href="https://www.wis-tns.org/object/${encodeURIComponent(bare)}" target="_blank" rel="noopener">TNS</a>`);
  }
  if (c.ztf_oid && /^ZTF/i.test(c.ztf_oid)) {
    links.push(`<a href="https://ztf.fink-portal.org/${encodeURIComponent(c.ztf_oid)}" target="_blank" rel="noopener">Fink (ZTF)</a>`);
    links.push(`<a href="https://alerce.online/object/${encodeURIComponent(c.ztf_oid)}" target="_blank" rel="noopener">ALeRCE</a>`);
  }
  if (c.diaObjectId && /^\d{15,20}$/.test(String(c.diaObjectId))) {
    links.push(`<a href="https://lsst.fink-portal.org/${encodeURIComponent(c.diaObjectId)}" target="_blank" rel="noopener">Fink (Rubin)</a>`);
  }
  if (isFinite(Number(c.ra)) && isFinite(Number(c.dec))) {
    const r = Number(c.ra).toFixed(5), d = Number(c.dec).toFixed(5);
    links.push(`<a href="https://www.legacysurvey.org/viewer?ra=${r}&dec=${d}&layer=ls-dr10&zoom=16&mark=${r},${d}" target="_blank" rel="noopener">Legacy Survey image</a>`);
  }
  return links.length ? `<div class="linkrow">${links.join("")}</div>` : "";
}

// ---- one-click enqueue (stamped #1) ------------------------------------
// Submits the candidate to the shared observing queue (POST /v1/targets) as
// the logged-in program. Values are PRE-FILLED but editable in an inline
// confirm popover: tier from tonight's rank (top 5 -> P1, 6-15 -> P2, rest
// -> P3), mag = peak_mag faded to TONIGHT with the same coarse rates the
// LLAMAS orchestrator uses (LLAMASConfig: rise 0.10 mag/d pre-peak, decline
// 0.05 mag/d post-peak, capped at 3.0 mag), exposure = /v1/etc triplet for
// that mag (fallback 3 x 900 s if the ETC is unavailable).
const ENQ_RATE_RISE = 0.10, ENQ_RATE_DECLINE = 0.05, ENQ_FADE_CAP = 3.0;
const ENQUEUED = new Map();   // candidate id -> "note text" (session-local)

const candId = (c) => String(c.ztf_oid || c.diaObjectId || c.tns_name || "?");
const candName = (c) => c.ztf_oid || c.tns_name || String(c.diaObjectId || "");

function anticipatedMag(c) {
  if (c.peak_mag == null) return null;
  if (c.delta_t == null || !isFinite(c.delta_t)) return c.peak_mag;
  const fade = c.delta_t < 0 ? Math.abs(c.delta_t) * ENQ_RATE_RISE
                             : c.delta_t * ENQ_RATE_DECLINE;
  return c.peak_mag + Math.min(ENQ_FADE_CAP, fade);
}

const tierForRank = (rank) => (rank <= 5 ? "P1" : rank <= 15 ? "P2" : "P3");

function enqueueBlock(c, i) {
  if (c.ra == null || c.dec == null) return "";   // nothing to point at
  const done = ENQUEUED.get(candId(c));
  if (done) {
    return `<div class="enqrow"><span class="enq-done">enqueued ✓ ${esc(done)}</span></div>`;
  }
  const tiers = ["P1", "P2", "P3", "P4", "P5"];
  const tier0 = tierForRank(i + 1);
  const opts = tiers.map((t) =>
    `<option${t === tier0 ? " selected" : ""}>${t}</option>`).join("");
  return `<div class="enqrow" data-ix="${i}">
    <button type="button" class="btn primary enq-btn" data-ix="${i}">Enqueue for LLAMAS…</button>
    <span class="enq-form" hidden>
      <b>${esc(candName(c))}</b>
      <span class="enq-mag"></span>
      · tier <select class="enq-tier" aria-label="priority tier">${opts}</select>
      · 3 × <input class="enq-sec" inputmode="numeric" size="4" aria-label="sub-exposure seconds"> s
      <button type="button" class="btn primary enq-go" data-ix="${i}">Add to queue</button>
      <button type="button" class="btn enq-cancel">Cancel</button>
    </span>
    <span class="enq-note"></span>
  </div>`;
}

async function openEnqueue(c, box) {
  const magEl = box.querySelector(".enq-mag");
  const secEl = box.querySelector(".enq-sec");
  const mag = anticipatedMag(c);
  magEl.textContent = mag != null
    ? `· mag tonight ≈ ${mag.toFixed(1)}` : "· no mag estimate";
  let sec = 900;                        // fallback: 3 x 900 s
  let src = "default";
  if (mag != null) {
    try {
      const r = await fetch("/v1/etc?mag=" + encodeURIComponent(mag.toFixed(2)),
                            { credentials: "include" });
      if (r.status === 401) { showLogin(); return; }
      if (r.ok) { sec = (await r.json()).exposure_seconds; src = "ETC"; }
    } catch (e) { /* keep fallback */ }
  }
  secEl.value = Math.round(sec);
  secEl.dataset.src = src;
  box.querySelector(".enq-btn").hidden = true;
  box.querySelector(".enq-form").hidden = false;
}

async function submitEnqueue(c, box) {
  const note = box.querySelector(".enq-note");
  const go = box.querySelector(".enq-go");
  const sec = Number(box.querySelector(".enq-sec").value);
  if (!isFinite(sec) || sec <= 0) {
    note.className = "enq-note err";
    note.textContent = "sub-exposure seconds must be a positive number";
    return;
  }
  const mag = anticipatedMag(c);
  const item = {
    name: candName(c), ra: c.ra, dec: c.dec,
    priority: box.querySelector(".enq-tier").value,
    instrument: "LLAMAS",
    mag: mag != null ? Number(mag.toFixed(2)) : null,
    n_exposures: 3, exposure_seconds: sec,
  };
  go.disabled = true;                    // double-click guard
  try {
    const res = await fetch("/v1/targets", {
      method: "POST", credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify([item]),
    });
    if (res.status === 401) { showLogin(); return; }
    let r0 = null;
    try { r0 = (await res.json())[0]; } catch (e) { /* non-json */ }
    if (res.ok && r0 && r0.status === "ok") {
      ENQUEUED.set(candId(c),
        `${item.priority} · 3×${Math.round(sec)}s${r0.updated ? " (updated existing entry)" : ""}`);
      renderCandidates();                // re-render shows the ✓ state
    } else {
      note.className = "enq-note err";
      note.textContent = "rejected: " + ((r0 && r0.error) || `HTTP ${res.status}`);
      go.disabled = false;
    }
  } catch (e) {
    note.className = "enq-note err";
    note.textContent = "network error — not submitted";
    go.disabled = false;
  }
}

function detailRow(c, n, colspan, i) {
  return `<tr class="detail-tr"><td colspan="${colspan}"><div class="detail">
    ${lcSvg(c, n)}
    ${scoreChain(c)}
    ${factGrid(c)}
    ${linkRow(c)}
    ${enqueueBlock(c, i)}
  </div></td></tr>`;
}

function renderCandidates() {
  const n = night();
  const cands = (n && n.candidates) || [];
  // Rank value: score_rate (PI-approved 2026-08-18 ordering) when this night
  // carries it, else the legacy merit — bars scale to the night's max.
  const useScore = cands.some((c) => c.score_rate != null);
  const valOf = (c) => (useScore ? c.score_rate : c.merit);
  $("rankval-th").textContent = useScore ? "score/hr" : "merit";
  const maxVal = Math.max(...cands.map((c) => valOf(c) || 0), 1e-9);
  const shown = SHOW_ALL ? cands : cands.slice(0, TOP_N);
  closeFlagPop();
  $("candbody").innerHTML = shown.map((c, i) => {
    const coords = (c.ra != null && c.dec != null)
      ? `${toHMS(c.ra)} ${toDMS(c.dec)}` : "—";
    const mag = c.latest_mag != null ? fmt(c.latest_mag, 1)
      : (c.peak_mag != null ? fmt(c.peak_mag, 1) + '<span class="am"> pk</span>' : "—");
    const zsrc = c.z_source ? ` title="z source: ${esc(c.z_source)}"` : "";
    const val = valOf(c);
    const pct = val != null ? Math.max(1, Math.round(100 * val / maxVal)) : 0;
    // factor breakdown tooltip on the score cell (P/V/G/U + w_lcq)
    const factors = useScore && (c.p_usable != null || c.v_z != null)
      ? ` title="score = P×V×G×U×E · P=${fmt(c.p_usable, 2)} V=${fmt(c.v_z, 2)} G=${fmt(c.g_info, 2)} U=${fmt(c.u_urgency, 2)}${c.e_east != null ? ` E=${fmt(c.e_east, 2)}` : ""}${c.w_lcq != null ? ` (w_lcq=${fmt(c.w_lcq, 2)}${c.w_hostpos != null && c.w_hostpos < 1 ? ` w_host=${fmt(c.w_hostpos, 2)}` : ""}${c.w_cuts != null && c.w_cuts < 1 ? ` w_cuts=${fmt(c.w_cuts, 2)}` : ""})` : ""}${c.score != null ? ` → score=${fmt(c.score, 2)}` : ""}"`
      : "";
    const meritCell = val != null
      ? `<div class="meritbar"${factors}><span class="mv">${fmt(val, 2)}</span>
         <span class="track"><span class="fill" style="width:${pct}%"></span></span></div>`
      : "—";
    const open = OPEN_IXS.has(i);
    return `<tr class="cand-row${open ? " open" : ""}" data-ix="${i}"
        title="click for the light curve and ranking breakdown">
      <td class="num">${i + 1}</td>
      <td>${objectCell(c)}</td>
      <td class="num">${coords}</td>
      <td class="num">${mag}</td>
      <td class="num">${fmt(c.delta_t, 1)}</td>
      <td class="num"${zsrc}>${c.z != null ? fmt(c.z, 3)
        : (c.salt_z != null
          ? `<span style="color:var(--faint)" title="no spec/host redshift — SALT2 light-curve fit estimate${c.salt_z_railed ? " (fit railed at the z bound — treat as a limit)" : ""}">~${fmt(c.salt_z, 2)}</span>`
          : "—")}</td>
      <td class="num">${c.n_points == null ? "—" : esc(c.n_points)}</td>
      <td class="meritcell">${meritCell}</td>
      <td>${badges(c)}</td></tr>` +
      (open ? detailRow(c, n, 9, i) : "");
  }).join("") ||
    `<tr><td colspan="9" style="color:var(--faint)">no candidates for this night</td></tr>`;

  // row click toggles the inline detail panel (several may stay open so
  // sources can be compared); clicks on links (TNS etc.) pass through untouched
  $("candbody").onclick = (e) => {
    if (e.target.closest("a")) return;
    // a flag explains itself and does not open the row
    const flag = e.target.closest(".badge[data-help]");
    if (flag) { toggleFlagPop(flag); return; }
    // enqueue controls live inside the detail row — handle and stop there
    const enqBox = e.target.closest(".enqrow");
    if (enqBox) {
      const c = cands[+enqBox.dataset.ix];
      if (e.target.closest(".enq-btn")) openEnqueue(c, enqBox);
      else if (e.target.closest(".enq-go")) submitEnqueue(c, enqBox);
      else if (e.target.closest(".enq-cancel")) {
        enqBox.querySelector(".enq-form").hidden = true;
        enqBox.querySelector(".enq-btn").hidden = false;
        enqBox.querySelector(".enq-note").textContent = "";
      }
      return;
    }
    if (e.target.closest("tr.detail-tr")) return;   // clicks in the panel are inert
    const tr = e.target.closest("tr.cand-row");
    if (!tr) return;
    const ix = +tr.dataset.ix;
    if (OPEN_IXS.has(ix)) OPEN_IXS.delete(ix); else OPEN_IXS.add(ix);
    renderCandidates();
  };

  const btn = $("showall");
  if (cands.length > TOP_N) {
    btn.hidden = false;
    btn.textContent = SHOW_ALL
      ? `Show top ${TOP_N} only`
      : `Show all ${cands.length} candidates`;
    btn.onclick = () => {
      SHOW_ALL = !SHOW_ALL;
      if (!SHOW_ALL) OPEN_IXS.forEach((v) => { if (v >= TOP_N) OPEN_IXS.delete(v); });
      renderCandidates();
    };
  } else {
    btn.hidden = true;
  }
}

function renderPersistence() {
  const nights = DATA.nights || [];
  const stampsOldest = nights.map((n) => n.night_stamp).slice().reverse();
  const rows = DATA.persistence || [];
  $("persistbody").innerHTML = rows.map((r) => {
    const byStamp = {};
    (r.appearances || []).forEach((a) => (byStamp[a.night_stamp] = a));
    const trail = stampsOldest.map((s) => {
      const a = byStamp[s];
      return a ? esc(a.rank) : '<span class="miss">·</span>';
    }).join(" → ");
    const label = r.tns_name
      ? `<a class="objlink" href="https://www.wis-tns.org/object/${encodeURIComponent(String(r.tns_name).replace(/^(SN|AT)\s+/i, ""))}"
          target="_blank" rel="noopener">${esc(r.tns_name)}</a>`
      : `<span class="tname">${esc(r.label)}</span>`;
    return `<tr><td>${label}${r.tns_name && r.label !== r.tns_name ? `<span class="subid">${esc(r.label)}</span>` : ""}</td>
      <td class="num">${(r.appearances || []).length}</td>
      <td class="ranktrail">${trail}</td>
      <td class="num">${fmt(r.latest_merit, 2)}</td></tr>`;
  }).join("") ||
    `<tr><td colspan="4" style="color:var(--faint)">no object has appeared in two or more of the recent nights yet</td></tr>`;
}

// footer
(function () {
  const f = $("foot");
  if (f) f.innerHTML =
    "Nightly ranked SN Ia candidates from the wide-sky alert pipeline " +
    "(<code>GET /v1/selection</code>, uploaded by <code>scripts/upload_selection_night.py</code>). " +
    "Rank = descending <code>score/hr</code> (score = P×V(z)×G×U, PI-approved 2026-08-18) " +
    "when a night carries it, else the legacy multiplicative merit; the persistence table " +
    "shows objects the pipeline kept re-selecting across nights.";
})();

boot();
