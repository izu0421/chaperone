// Spatial evidence for a chaperone hit, drawn from spatial.json.
// Deliberately NOT folded into the structural verdict: in this set the two disagree, and a
// reader who sees one number cannot tell that GPR4 + FLT1 is the closest pair in the corpus
// AND structurally rejected. One copy, used by the hits index and by every per-pair page.
var SPACORP = {}, spaIdx = 0, spaEpoch = 0;

// --- spatial evidence --------------------------------------------------------------------
// Second axis, rendered from `spatial.json`. Deliberately NOT folded into the structural
// verdict: in this set the two disagree, and a reader who sees one number cannot tell that
// GPR4 + FLT1 is the closest pair in the corpus AND structurally rejected.
const fmt = (x, d) => (x === null || x === undefined || !isFinite(x)) ? '\u2014'
  : Number(x).toFixed(d === undefined ? 2 : d);

// `unres` is the PRODUCER's per-panel call that the ratio is not resolved to either side of 1.0
// (result.check.straddles_one). On 26 of the 100 drawn sections the printed ratio sits within
// two standard errors of chance, 13 of them among the 64 that read as below their null, and
// colouring those like a 0.30x panel claims a side the measurement does not have. Callers with
// no standard error -- the corpus chips and strip, which come from spatial.json -- pass nothing
// and keep the old two-way colouring.
function ratioClass(r, unres){
  if (unres) return 'unres';
  return (r !== null && r !== undefined && r < 1) ? 'near' : 'far';
}

function chips(list, total, kind){
  if (!list || !list.length) return '\u2014';
  // `one` marks a row that rests on a single study: eight sections from one deposit are one
  // observation of that tissue, not eight.
  const body = list.map(x => kind === 'tissue'
    ? `<span class="chip${x.rep ? '' : ' one'}" title="${x.n} measurable section`
      + `${x.n === 1 ? '' : 's'}, ${x.s} stud${x.s === 1 ? 'y' : 'ies'}`
      // the fade used to be explained by a paragraph under the chips; it says the same thing
      // here, where a reader who wonders about it will look, instead of on every pair page
      + `${x.rep ? '' : ' — faded: one study, so a pseudoreplicate'}">`
      + `${x.t.replace(/_/g, ' ')} <u>\u00b7 ${x.n} \u00b7</u> `
      + `<span class="${ratioClass(x.r)}">${fmt(x.r)}</span></span>`
    : `<span class="chip">${x.s} <u>\u00b7 ${x.n} \u00b7</u> `
      + `<span class="${ratioClass(x.r)}">${fmt(x.r)}</span></span>`).join('');
  const more = total > list.length ? `<span class="chip" style="opacity:.6">`
    + `+${total - list.length} more</span>` : '';
  return body + more;
}

// `entry` and `corpus` are passed in: the index hands it the selected hit, a
// per-pair page hands it its only hit, and neither needs a global.
function spatialRender(entry, corpus, barEl, hostEl, idx, onPick){
  const bar = barEl, host = hostEl, e = entry;
  // host.innerHTML is replaced wholesale on every call, and a proxy button re-enters here, so
  // the points fetch below has to know it is still the current one. Same guard as the viewer's
  // `loading` token, one scope up.
  const epoch = ++spaEpoch;
  SPACORP = corpus || SPACORP; spaIdx = idx || 0;
  if (!e || !e.pairs || !e.pairs.length){
    bar.innerHTML = '';
    host.innerHTML = '<p class="scav" style="border-top:0">No cell-level Visium HD measurement '
      + 'for this pair: neither gene is on a panel the cell-level product covers.</p>';
    return;
  }
  // A metabolite hit has no transcript, so it is measured through each gene that makes or
  // releases the ligand. Those are different measurements and get their own button.
  if (e.pairs.length > 1){
    bar.innerHTML = '<span class="lbl">measured through</span>' + e.pairs.map((p, i) =>
      `<button data-i="${i}" aria-pressed="${i === spaIdx}" title="${p.proxy || 'partner'}">`
      + `${p.b}${p.proxy ? ' <span style="color:var(--mut)">' + p.proxy + '</span>' : ''}`
      + `</button>`).join('');
    bar.querySelectorAll('button').forEach(b => b.onclick = () => {
      onPick(Number(b.dataset.i));
    });
  } else {
    bar.innerHTML = '';
  }
  const p = e.pairs[Math.min(spaIdx, e.pairs.length - 1)];
  const cells = SPACORP.sections || 65, studies = SPACORP.studies || 36;

  let head = `<div class="shd"><b>spatial \u00b7 cell-level Visium HD</b>`;
  if (p.meas_sections){
    const via = p.proxy
      ? ` <span style="color:var(--mut)">(${p.ligand} ${p.proxy}, a marker of the source `
        + `cell\u2019s capacity and not of release)</span>` : '';
    head += `<span>${p.a} and ${p.b}${via} both measurable in <b style="color:var(--ink)">`
      + `${p.meas_sections}</b> of ${cells} sections \u00b7 ${p.meas_studies} of ${studies} `
      + `studies \u00b7 ${p.n_tissues} tissues, ${p.n_tissues_rep} of them with more than `
      + `one study</span>`;
  } else {
    // `p.floor` rests on the corpus entry's MEDIAN per-section counts, so it reads "never
    // detected" for NMS, a gene that reaches 12 positive cells on its best section. The
    // per-section best is in _skipped.json and overwrites this span once it lands.
    head += `<span class="floor spafloor">${p.b} is in the matrix and `
      + `${p.floor || 'was not measurable'} \u2014 the detection floor, not a distance</span>`;
  }
  head += '</div>';

  let body = '';
  if (p.meas_sections){
    body += `<div class="snum">
      <div><span>nearest ${p.b}+ cell</span><b>${fmt(p.obs_um, 0)} <small>\u00b5m</small></b></div>
      <div><span>in cell diameters</span><b>${fmt(p.obs_diam, 1)}</b></div>
      <div><span>vs depth-matched null</span>
           <b class="${ratioClass(p.ratio_depth)}">${fmt(p.ratio_depth)}\u00d7</b></div>
      <div><span>closer in</span><b>${p.closer}/${p.meas_sections}</b></div></div>`;
    if (p.ct){
      body += `<div class="srow"><i>cell types</i><div>`
        + `${p.a} in <b>${p.ct.a}</b> (${fmt(p.ct.a_enr, 1)}\u00d7 that section\u2019s own `
        + `share) \u00b7 ${p.b} in <b>${p.ct.b}</b> (${fmt(p.ct.b_enr, 1)}\u00d7)`
        + `${p.ct.link ? ' \u00b7 nearest pairing <b>' + p.ct.link + '</b> in '
            + Math.round(100 * (p.ct.link_frac || 0)) + '% of cases' : ''}`
        + ` <span style="color:var(--mut)">\u2014 ${p.ct.sections} section`
        + `${p.ct.sections === 1 ? '' : 's'} deep enough to type, ${p.ct.studies} stud`
        + `${p.ct.studies === 1 ? 'y' : 'ies'}</span></div></div>`;
    }
    if (p.xen){
      body += `<div class="srow"><i>labelled</i><div>On annotated Xenium: ${p.a} in `
        + `<b>${p.xen.a}</b> (${Math.round(100 * (p.xen.a_frac || 0))}% of positive cells), `
        + `${p.b} in <b>${p.xen.b}</b> (${Math.round(100 * (p.xen.b_frac || 0))}%) `
        + `\u2014 ${p.xen.sections} sections, ${p.xen.studies} studies</div></div>`;
    }
    body += `<div class="srow"><i>tissues</i><div>${chips(p.tissues, p.n_tissues, 'tissue')}`
      + `</div></div>`;
    body += `<div class="srow"><i>studies</i><div>${chips(p.studies, p.n_studies, 'study')}`
      + `</div></div>`;
    // The section the pair's ratio is LOWEST in, drawn -- not the section the corpus numbers
    // above came from: those are over every measurable section at once. Filled in after the
    // write-out below, because the points are a separate file fetched only on open.
    body += `<div class="spaplot" id="spaplot"></div>`;
  } else {
    body += `<p class="scav spaskip">Fewer than 20 positive cells on one side in every `
      + `section, so no distance exists to report. Both genes are in the matrix, so this is a `
      + `floor on detection and not an absence of the molecule.</p>`;
  }
  host.innerHTML = head + body;
  if (!p.meas_sections && p.a && p.b) spaSkipFill(host, p.a, p.b, epoch);
  const plotEl = host.querySelector('.spaplot');
  // The points file is named after the GENE PAIR, not the job key: a metabolite hit is
  // measured through several proxy genes, each proxy is its own pair and its own file, and
  // the proxy buttons above switch between them.
  // `p` goes down with it: the drawn section's ratio is only honest next to the pair's, and
  // the pair's lives here in the corpus entry, not in the per-pair points file.
  if (plotEl && p.a && p.b) spaPlot(plotEl, p.a + '+' + p.b, epoch, p);
  else if (plotEl) spaSay(plotEl, 'This pair is not named by gene, so its section cannot be '
                          + 'looked up.');
}


// ==========================================================================================
// The section itself.
//
// Everything above is a corpus summary: 46 of 65 sections, a ratio, a tissue chip. This draws
// the ONE section the summary was chosen to be looked at in, so a reader can see whether
// "closer than its null" is two populations sharing a compartment or a handful of cells on the
// edge of a fold. Points come from a per-pair JSON fetched ONLY when that pair is opened --
// 49 pairs x ~100 kB is not a page load.
//
// The panel carries its OWN measurement, on the same .snum tiles: the section's observed
// distance, its depth-matched null, its ratio with the pair's ratio beside it, and the
// same-cell Jaccard. A tissue map whose score is only in prose is a picture a reader cannot
// check, and an exemplar quoted without the pair's own figure is a cherry-pick.
//
// PATHS. One shared copy of this file is loaded from two depths, reports/hits/index.html and
// reports/hits/pair/*.html, and a relative fetch() resolves against the DOCUMENT, not against
// this file. A hard-coded '../spatial_points/x.json' is therefore right at one depth and wrong
// at the other -- and the mistake does not show up locally, because python -m http.server
// clamps an over-deep '../' back to its own root and serves the file anyway (the trap already
// documented on DEEPEN in 79_build_pair_pages.py). 79 rewrites href=/src= ATTRIBUTES only, so
// a URL written here gets none of that treatment. So anchor on this script's OWN already
// resolved URL, which the browser built from the src attribute 79 did rewrite: the result is
// absolute, with no '../' left for a server to clamp, so a wrong base fails loudly instead of
// quietly. document.currentScript is non-null only while the script is executing top-level,
// which is why this cannot move inside a function.
// ==========================================================================================
var SPA_PTS = (function(){
  const el = document.currentScript
    || document.querySelector('script[src$="spatial-evidence.js"]');
  return (el && el.src) ? new URL('../hits/spatial_points/', el.src) : null;
})();

// The producer's filename rule, which is the slug() in 79_build_pair_pages.py: runs of
// non-alphanumerics to '_', ends stripped. There are now THREE copies of this rule -- here,
// in 79, and in whatever writes spatial_points/ -- and they must not drift.
var spaSlug = s => String(s).replace(/[^A-Za-z0-9]+/g, '_').replace(/^_+|_+$/g, '');

var SPAPTS = {};        // pair label -> {d} | {err}, fetched at most once per page
var spaManifest = null; // Promise of spatial_points/index.json, or of null if there is none
var spaResized = false;

// Data out of a JSON file is data, not markup.
var spaEsc = s => String(s === null || s === undefined ? '' : s)
  .replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
var spaNum = n => isFinite(n) ? Number(n).toLocaleString('en-US') : '—';
// isFinite(null) is true, so every read of an optional producer field goes through this.
var spaOf = v => (v === null || v === undefined || !isFinite(v)) ? null : Number(v);

// --- what the DRAWN section scored -------------------------------------------------------
// A nearest-neighbour distance is partly a measure of co-detection: when the nearest B+ cell
// IS the A+ cell the distance is zero, which looks like perfect colocalisation and is one
// cell expressing both genes. So every panel states |A and B| / |A or B| on its own section.
// The producer writes result.jaccard_same_cell. The fallback recomputes it from counts
// already in the file, which are the section's true positive-cell totals and not the drawn
// points: a file written before the producer carried the field still states the one number
// that separates proximity from co-detection instead of going silent. Checked against the
// producer's own figure on all 100 files: equal to its 4 decimal places.
function spaJaccard(d){
  const j = spaOf((d.result || {}).jaccard_same_cell);
  if (j !== null) return j;
  const c = d.counts || {}, u = (c.n_a || 0) + (c.n_b || 0) - (c.n_both || 0);
  return u > 0 ? (c.n_both || 0) / u : null;
}
// Two decimals would print 0.008 and 0.001 as the same number and a true zero as "0.00", and
// the small values are exactly where the reading changes: 0.18 is partly one cell expressing
// both genes, 0.008 is two cells near each other. So resolution follows the magnitude.
var spaJacFmt = j => j === null ? '—' : j === 0 ? '0'
  : j >= 0.01 ? fmt(j, 2) : j >= 0.001 ? fmt(j, 3) : '<0.001';

// "partly same-cell" is the PRODUCER's call, and the cutoff it used is recorded in the file
// (result.jaccard_how: "labelled on the panel above 0.25"). The renderer honours that number
// instead of carrying one of its own, so the two cannot drift and nothing here invents a
// cutoff: a file with no cutoff in it gets no label, only the number.
function spaJacLabel(d, j){
  if (j === null) return '';
  const r = d.result || {};
  if (r.jaccard_partly_same_cell === true) return 'partly same-cell';
  if (r.jaccard_partly_same_cell === false) return '';
  const m = /above\s+([0-9]*\.?[0-9]+)/.exec(String(r.jaccard_how || ''));
  return (m && j > Number(m[1])) ? 'partly same-cell' : '';
}

// --- is the panel's ratio on a side of 1.0 at all? ---------------------------------------
// The printed ratio is the selection table's 10-draw median, so the noise that decides "is
// this below 1" is `check.ratio_depth_se_cached` (median 0.020 over the 100 panels), not this
// run's tighter 40-draw `ratio_depth_se`. The producer already decides the question and ships
// it as `check.straddles_one`; the arithmetic fallback is its own published formula, so a file
// written before the flag existed still gets the error bar instead of a confident colour.
function spaSE(d){
  const k = ((d.result || {}).check) || {};
  const a = spaOf(k.ratio_depth_se_cached);
  return a !== null ? a : spaOf(k.ratio_depth_se);
}
function spaUnres(d){
  const k = ((d.result || {}).check) || {};
  if (k.straddles_one === true) return true;
  if (k.straddles_one === false) return false;
  const se = spaSE(d), r = spaOf((d.result || {}).ratio_depth);
  return (se !== null && r !== null) ? Math.abs(r - 1) < 2 * se : false;
}
// "+-0.00" hides the only thing this is for, so a standard error under half a printed unit
// says it is under one instead of rounding itself away
// (the entity, not a bare '<': this string goes into innerHTML and into a title attribute)
var spaSeFmt = s => s === null ? '' : s < 0.005 ? '±&lt;0.01' : '±' + fmt(s, 2);
// An empirical p sits on a floor of 1/(draws+1), so three decimals would round the producer's
// stored 0.0025 up to 0.003 and make the tile disagree with its own tooltip. Below 0.01 the
// stored resolution is printed instead.
var spaPFmt = p => p === null ? '—' : p < 0.01 ? fmt(p, 4) : fmt(p, 3);
// Zero hits in k draws is the floor 1/(k+1), not a measurement: all three surviving panels are
// 0 of 400, so the published 0.0025 is a bound and the null cannot resolve past it in either
// direction. Printed with "<" so it is not read as a precision the 400 draws do not carry.
// The stored p is rounded to 4 places, so 1/401 arrives as 0.0025 and an exact test misses it.
// The 2% margin is far narrower than the gap to the next attainable value (2/401 = 0.0050).
var spaPSel = (p, k) => p === null ? '—'
  : (k && p <= 1.02 / (k + 1) ? '&lt; ' + spaPFmt(p) : spaPFmt(p));

// --- what a random pair's best of the same sections reaches -------------------------------
// The panel is the MINIMUM of N noisy section ratios, so "lowest of 59" is worth only as much
// as a random best-of-59 is not: the producer's own null medians run 0.81x at N~7 to 0.57x at
// N~59. `result.selection_null` carries it per panel (median, q05, p_emp, n_sections_ranged,
// verdict, verdict_text, pool_rule). Key names are read loosely, as spaRank does, so a rename
// on the producer side degrades to NO tile rather than to a wrong one -- the renderer never
// computes this null itself, so a file without it simply does not show one.
function spaSelNull(res){
  const s = res.selection_null;
  if (!s || typeof s !== 'object') return null;
  const pick = ks => { for (const k of ks){ const v = spaOf(s[k]); if (v !== null) return v; }
                       return null; };
  const med = pick(['median', 'median_min', 'sim_med', 'null_median', 'med', 'p50']);
  const p = pick(['p_emp', 'p', 'p_empirical', 'p_value', 'pval']);
  if (med === null && p === null) return null;
  return {med: med, p: p, q05: pick(['q05', 'p05', 'quantile_05']),
          n: pick(['n_sections_ranged', 'n_sections', 'n_draw', 'n_sections_used', 'n', 'of']),
          minN: pick(['min_sections_for_selection', 'min_sections']),
          alpha: pick(['alpha', 'p_cut', 'cut']),
          // the draw count decides whether a printed p is a measurement or the floor 1/(k+1):
          // every surviving panel is 0 of 400, so 0.0025 is a bound and prints as "p < 0.0025"
          draws: pick(['n_draws', 'n_sim', 'draws', 'nsim']),
          txt: String(s.verdict_text || s.text || ''),
          rule: String(s.pool_rule || s.how || s.note || '')};
}
// The badge line is the PRODUCER's, never one this file draws: `result.selection_verdict` is
// already the decided one-word form ("survives" / "fails" / "not_applicable"). An unrecognised
// word is still shown, uncoloured, so a new vocabulary degrades to a neutral label.
function spaSelVerdict(res){
  const raw = res.selection_verdict || ((res.selection_null || {}).verdict) || '';
  const v = String(raw);
  if (!v) return null;
  return {v: v, pass: /^surviv|^pass/i.test(v), na: /applicable|^na$|^none$/i.test(v)};
}

// section.rank is written by the producer when it picks the pair's strongest section:
// {rank, n_measurable, n_at_floor, floor, median_ratio_depth, how}. A file without it was
// written under the older rule, which picked the section with the MOST positive cells, so an
// absent rank prints nothing at all -- the panel must not claim a selection the producer did
// not make, and meas_sections would be a guess at N. Key names are read loosely so a rename
// on the producer side degrades to "no rank" instead of to a wrong one.
function spaRank(sec){
  const r = sec.rank;
  if (r === null || r === undefined) return null;
  if (typeof r !== 'object'){
    const i = spaOf(r);
    return i === null ? null : {i: i, n: null, med: null};
  }
  const pick = ks => { for (const k of ks){ const v = spaOf(r[k]); if (v !== null) return v; }
                       return null; };
  return {i: pick(['i', 'index', 'rank', 'position']),
          n: pick(['n', 'of', 'n_sections', 'n_measurable', 'total', 'measurable']),
          med: pick(['median', 'median_ratio', 'median_ratio_depth', 'pair_median',
                     'ratio_median'])};
}

// The stage above has already taught the reader --tm = our receptor and --lig = our partner,
// so gene A and gene B keep those. The double-positives are the group the eye must not lose,
// so they get the colour furthest from both and are drawn last. Checked, not eyeballed, with
// the dataviz validator against this page's #000 surface, all-pairs (the scatter pairlist):
// worst CVD dE 16.6 (protan), worst normal-vision dE 31.1, every mark over 3:1 on black. Gold
// and pink sit above the dark lightness band, which on a pure-black surface errs bright.
// At or below this many double-positive cells the panel is tagged with the count. Over the 100
// panels: 28 at zero, 16 at 1-5, then three at 6. The line is a judgement and three panels sit
// just the wrong side of it, so the tag prints the count rather than a word -- a reader who
// disagrees with the cutoff can still see the number, and the count is in the caption on every
// panel either way.
var SPA_THIN = 5;

var SPA_C = {bg: 'rgba(139,139,147,.34)', bgKey: '#4b4b53',
             a: '#2166AC', b: '#E8C547', both: '#F07AE8'};

// Cell types: a FIXED colour per class name, so a class is the same colour on every pair's
// panel -- colour follows the entity, never its rank in this section. Twelve simultaneous
// categories are past what colour alone can separate (the validator caps an all-pairs scatter
// at three slots; no 12 hues pass), so the ring below is even-spaced in OKLCH at L .62 / C .17
// -- which does pass the lightness, chroma and contrast gates -- and the separation the hues
// cannot give is carried by the named legend with counts and by click-to-isolate. Hues are
// dealt out at a stride of 5 so that classes next to each other in the vocabulary, which are
// the ones that tend to co-occur, land on opposite sides of the ring.
var SPA_CT_RING = ['#3186E9', '#7E72E7', '#AC61CB', '#CA549D', '#D85164', '#D55C13',
                   '#B37903', '#928A07', '#559B1B', '#029E72', '#009A9A', '#0994BA'];
var SPA_CT = {};
['epithelial', 'endothelial', 'fibroblast', 'myeloid', 'T/NK', 'B/plasma', 'smooth muscle',
 'neuron', 'glia', 'hepatocyte', 'erythroid', 'muscle']
  .forEach((n, i) => { SPA_CT[n] = SPA_CT_RING[(5 * i) % SPA_CT_RING.length]; });
var spaCtColour = (name, i) => SPA_CT[name] || SPA_CT_RING[(5 * i) % SPA_CT_RING.length];

// 1, 2 or 5 x a power of ten, at or below v: a scale bar reads as a round number or not at all
function spaNice(v){
  if (!(v > 0)) return 1;
  const e = Math.pow(10, Math.floor(Math.log10(v))), m = v / e;
  return (m >= 5 ? 5 : m >= 2 ? 2 : 1) * e;
}

const SPA_KEYS = ['bg', 'a', 'b', 'both'];

function spaExtent(d){
  if (d._ext) return d._ext;
  let xa = Infinity, xb = -Infinity, ya = Infinity, yb = -Infinity;
  SPA_KEYS.forEach(k => {
    const v = (d.points || {})[k] || [];
    for (let i = 0; i < v.length; i += 2){
      if (v[i] < xa) xa = v[i];
      if (v[i] > xb) xb = v[i];
      if (v[i + 1] < ya) ya = v[i + 1];
      if (v[i + 1] > yb) yb = v[i + 1];
    }
  });
  if (!isFinite(xa)) { xa = ya = 0; xb = yb = 1; }
  return (d._ext = {xa: xa, xb: xb, ya: ya, yb: yb});
}

// per-class totals across all four point lists, for the legend and for the draw order
function spaCtCounts(d){
  if (d._ctn) return d._ctn;
  const n = new Map();
  SPA_KEYS.forEach(k => ((d.celltypes || {})[k] || []).forEach(
    c => n.set(c, (n.get(c) || 0) + 1)));
  return (d._ctn = n);
}

// A cell-type panel is drawn only if the codes line up with the points. The two come from the
// same producer but in parallel arrays, and a half-length array would otherwise paint a
// plausible, wrong map: one code per point, so celltypes.<k> is half the length of points.<k>.
function spaCtRefusal(d){
  const ct = d.celltypes;
  if (!ct) return 'this section carries no cell-type call';
  if (ct.status === 'refused') return ct.reason || 'the cell-type call was refused';
  if (!Array.isArray(ct.classes) || !ct.classes.length) return 'no cell classes were named';
  for (const k of SPA_KEYS){
    const pts = ((d.points || {})[k] || []).length / 2, cod = (ct[k] || []).length;
    if (cod !== pts) return 'the cell-type codes do not line up with the points ('
      + cod + ' codes for ' + pts + ' ' + k + ' cells), so no map is drawn';
  }
  return null;
}

// mode 'genes' | 'ct'; `only` isolates one cell-type code, null draws all of them
function spaScatter(cv, d, mode, only){
  const w = cv.clientWidth;
  if (!w) return;
  const h = Math.max(150, Math.round(w * 0.92));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  cv.style.height = h + 'px';
  const g = cv.getContext('2d');
  if (!g) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);

  const e = spaExtent(d), pad = 7, foot = 18;
  const iw = w - 2 * pad, ih = h - 2 * pad - foot;
  // ONE isotropic scale for both axes. These are real microns, so a panel stretched to fit
  // its box would make the scale bar a lie and distort every distance the page quotes.
  const s = Math.min(iw / Math.max(1, e.xb - e.xa), ih / Math.max(1, e.yb - e.ya));
  const ox = pad + (iw - (e.xb - e.xa) * s) / 2, oy = pad + (ih - (e.yb - e.ya) * s) / 2;
  const X = q => ox + (q - e.xa) * s, Y = q => oy + (q - e.ya) * s;

  const dots = (k, col, r, want) => {
    const v = (d.points || {})[k] || [];
    if (!v.length) return;
    const cod = want === undefined ? null : ((d.celltypes || {})[k] || []);
    g.fillStyle = col;
    for (let i = 0, j = 0; i < v.length; i += 2, j++){
      if (cod && cod[j] !== want) continue;
      g.fillRect(X(v[i]) - r, Y(v[i + 1]) - r, 2 * r, 2 * r);
    }
  };

  if (mode === 'genes'){
    dots('bg', SPA_C.bg, 0.7);
    dots('a', SPA_C.a, 1.1);
    dots('b', SPA_C.b, 1.1);
    dots('both', SPA_C.both, 1.7);          // last, so the group that matters is never buried
  } else {
    const classes = (d.celltypes || {}).classes || [];
    const iso = (only === null || only === undefined) ? null : only;
    // isolating still shows the section: every other cell drops to background, so the reader
    // sees where the class sits rather than a handful of dots in an empty box
    if (iso !== null) SPA_KEYS.forEach(k => dots(k, SPA_C.bg, 0.7));
    const ctn = spaCtCounts(d);
    // rarest on top, or a 0.2% class disappears under a 26% one
    const order = [...ctn.keys()].sort((p, q) => ctn.get(q) - ctn.get(p));
    order.forEach(code => {
      if (iso !== null && code !== iso) return;
      const col = code < 0 ? SPA_C.bg : spaCtColour(classes[code], code);
      const r = code < 0 ? 0.7 : (iso === null ? 1.1 : 1.6);
      SPA_KEYS.forEach(k => dots(k, col, r, code));
    });
  }

  // The scale bar. x_um = x0 + q*k, so one quantised unit is k microns and the panel draws
  // s pixels per unit: pixels per micron is s/k. Without this the panel is an unlabelled
  // unitless box, and microns are the whole point of the pipeline that produced the points.
  const sc = d.scale || {}, k = Number(sc.k) || 1;
  const unit = (!sc.units || sc.units === 'um') ? 'µm' : spaEsc(sc.units);
  const pxum = s / k, um = spaNice(0.3 * iw / pxum), bl = um * pxum;
  const by = h - foot + 9, bx = pad + 1;
  g.strokeStyle = 'rgba(139,139,147,.85)'; g.lineWidth = 1;
  g.beginPath();
  g.moveTo(bx, by - 4); g.lineTo(bx, by); g.lineTo(bx + bl, by); g.lineTo(bx + bl, by - 4);
  g.stroke();
  g.fillStyle = '#8b8b93';
  g.font = '10px -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif';
  g.textBaseline = 'top';
  g.fillText(spaNum(um) + ' ' + unit, bx + bl + 6, by - 9);
}

function spaRenderPlot(el, d, only, pair){
  el._spa = {d: d, only: only, pair: pair};
  const sec = d.section || {}, c = d.counts || {};
  const res = d.result || {}, jac = spaJaccard(d), rk = spaRank(sec);
  // the drawn section's own ratio, and the pair's over all of its measurable sections
  const sr = spaOf(res.ratio_depth), pr = pair ? spaOf(pair.ratio_depth) : null;
  // the error bar on that ratio, the selection null for the pick, and whether a single cell on
  // this section carries both genes at all -- 28 of the 100 panels have none
  const se = spaSE(d), unres = spaUnres(d);
  const sel = spaSelNull(res), sv = spaSelVerdict(res);
  const zero = spaOf(c.n_both) === 0;
  const n = k => ((d.points || {})[k] || []).length / 2;
  const refusal = spaCtRefusal(d);
  const classes = (d.celltypes || {}).classes || [];
  const ctn = spaCtCounts(d);
  const sw = (col, label, count, extra) =>
    `<span><i style="background:${col}"></i>${label}<b>${count}</b>`
    + `${extra ? ' <span style="color:var(--mut)">' + extra + '</span>' : ''}</span>`;

  // the counts: points.a is gene A WITHOUT gene B, counts.n_a is every A-positive cell, so
  // the key names what is drawn and the caption reconciles it with the totals
  let gkey = '<div class="key">'
    + sw(SPA_C.a, spaEsc(d.gene_a) + '+ only', spaNum(n('a')))
    + sw(SPA_C.b, spaEsc(d.gene_b) + '+ only', spaNum(n('b')))
    + sw(SPA_C.both, 'both', spaNum(n('both')))
    + sw(SPA_C.bgKey, 'other cells', spaNum(n('bg')),
         'of ' + spaNum(c.n_cells) + ' sampled')
    + '</div>';

  let ckey = '';
  if (!refusal){
    const order = [...ctn.keys()].sort((p, q) => ctn.get(q) - ctn.get(p));
    ckey = '<div class="key">'
      + order.map(code => {
          const name = code < 0 ? 'unassigned' : (classes[code] || 'class ' + code);
          const col = code < 0 ? SPA_C.bgKey : spaCtColour(classes[code], code);
          const on = only === null || only === undefined || only === code;
          return `<button data-code="${code}" aria-pressed="${only === code}"`
            + ` class="${on ? '' : 'off'}" title="draw only ${spaEsc(name)}">`
            + `<i style="background:${col}"></i>${spaEsc(name)}`
            + `<b>${spaNum(ctn.get(code))}</b></button>`;
        }).join('')
      + '</div>';
  }

  // what is on the panel against what is on the section: points.a is gene A WITHOUT gene B
  // and counts.n_a is every A-positive cell, so these are not the same number twice
  const drawn = n('a') + n('b') + n('both');
  const positive = (c.n_a || 0) + (c.n_b || 0) - (c.n_both || 0);

  const ctqc = ((d.celltypes || {}).qc) || {};
  const assigned = isFinite(ctqc.assigned_frac)
    ? Math.round(100 * ctqc.assigned_frac) + '% of cells got a class'
      + (isFinite(ctqc.heldout_z) ? ', held-out marker z ' + fmt(ctqc.heldout_z, 2)
         + ' against ' + fmt(ctqc.heldout_shuffled, 2) + ' shuffled' : '')
    : '';

  // Which of the pair's sections this is. Only from section.rank: see spaRank.
  // A file carrying n_measurable but no rank used to print "strongest", a claim the producer
  // had not made; with no rank there is no position to state, only the size of the set.
  // "lowest ratio" and not "strongest": the pick is the minimum of N noisy ratios, and whether
  // that is strength is the selection null's question, answered in the tile below.
  const ofN = rk && rk.n !== null
    ? ' of ' + spaNum(rk.n) + ' measurable section' + (rk.n === 1 ? '' : 's')
    : ' of this pair’s measurable sections';
  const rankTxt = !rk ? ''
    : rk.i === null ? (rk.n === null ? '' : 'one' + ofN)
    : (rk.i === 1 ? 'lowest ratio' : '#' + fmt(rk.i, 0)) + ofN;
  // the producer owns the selection rule, so it also owns the sentence describing it
  const rankHow = (rk && typeof sec.rank === 'object' && sec.rank && sec.rank.how)
    ? String(sec.rank.how)
    : 'this pair’s lowest ratio to its own depth-matched null, among the sections with '
      + 'enough positive cells on the weaker side to draw';

  // The measurement, on the same .snum tiles the corpus strip above uses. The pair's own
  // ratio rides in the ratio tile so both are on screen at once and an exemplar cannot be
  // read as the pair's average. Six tiles now, wrapping: cell diameters came out of a tooltip
  // (a panel reading "closer than chance" at 58 diameters is not contact) and the selection
  // null came in beside the ratio, because on 36 of the 64 sub-1 panels it is the whole answer.
  let snum = '';
  if (sr !== null || spaOf(res.obs_um) !== null || jac !== null){
    const mut = ' <small style="color:var(--mut)">', end = '</small>';
    const sub = ' <small class="sub">';          // same, but on a line of its own
    const tObs = 'median distance from a ' + spaEsc(d.gene_a) + '+ cell to the nearest '
      + spaEsc(d.gene_b) + '+ cell, on this section';
    const tDia = 'the same distance in units of this section’s own implied cell diameter, '
      + fmt(sec.diam_um, 1) + ' µm: 1 is the nearest partner cell being a neighbour';
    const tNul = 'the same distance over cells drawn to match this section’s '
      + 'genes-per-cell deciles, so detection depth is not read as colocalisation';
    const tRat = 'the drawn section against its own depth-matched null, ± the standard error '
      + 'of the printed figure (check.ratio_depth_se_cached). The pair figure and `closer` are '
      + 'the same statistic across all of the pair’s measurable sections, as the strip above '
      + 'reports them; a median is shown only where it disagrees with the pair figure.'
      + (unres ? ' This panel is inside two standard errors of 1.0, so the measurement does '
                 + 'not resolve which side of chance it is on (check.straddles_one).' : '');
    const tJac = (res.jaccard_how ? spaEsc(res.jaccard_how) + '. '
                  : 'double-positive cells divided by cells positive for either gene, on '
                    + 'this section. ')
      + 'A nearest-neighbour distance scores a cell carrying both as zero, so this is how '
      + 'much of the measurement is co-detection inside one cell and not distance between '
      + 'separate ones.'
      + (zero ? ' Here it is none: no cell on this section carries both genes, so the panel '
                + 'maps where each gene is and every distance in it is between separate '
                + 'cells.' : '');
    // the line between "survives" and "fails" is the producer's own, and the tooltip says so
    const tSel = !sel ? '' : (sel.txt ? spaEsc(sel.txt) + '. ' : '')
      + (sel.rule ? spaEsc(sel.rule) + '. ' : '')
      + 'The verdict is the producer’s, not this page’s: result.selection_verdict, cut at '
      + 'p ≤ ' + (sel.alpha === null ? '0.05' : fmt(sel.alpha, 2))
      + ' (selection_null.alpha) and only where the pick ranged over '
      + (sel.minN === null ? 'enough' : spaNum(sel.minN) + '+') + ' sections.'
      // the two denominators, stated wherever they differ
      + (sel.n !== null && rk && rk.n !== null && rk.n !== sel.n
         ? ' This null ranges over ' + spaNum(sel.n) + ' of the ' + spaNum(rk.n)
           + ' sections the header names: it needs a matched pool of other pairs measured on '
           + 'the same section, which the remaining ' + spaNum(rk.n - sel.n) + ' do not have. '
           + 'The two Ns are different section sets, so the p tests a slightly narrower claim '
           + 'than the header states.' : '')
      + (sv && sv.na ? ' No p is printed here: over this few sections the statistic is not a '
         + 'selection p, and the one it would print is lower than the same null gives over '
         + 'the full set the header names.' : '');
    const jlab = spaJacLabel(d, jac);
    const tiles = [
      [`nearest ${spaEsc(d.gene_b)}+ cell here`, `${fmt(res.obs_um, 1)} <small>µm</small>`,
       tObs, '']];
    if (spaOf(res.obs_diam) !== null)
      tiles.push(['in cell diameters', fmt(res.obs_diam, 1), tDia, '']);
    tiles.push(['depth-matched null', `${fmt(res.null_depth_um, 1)} <small>µm</small>`,
                tNul, '']);
    tiles.push(['this section vs null',
      `${fmt(sr)}×${se === null ? '' : mut + spaSeFmt(se) + end}`
      + (unres ? mut + 'unresolved' + end : '')
      // The pair's own figure with `closer` in the same breath, on a line of its own: 41 of
      // the 100 panels draw a sub-1 section for a pair whose own ratio is >= 1, and this is
      // what says so in place. Together, so the denominator reads as the pair's 61 measurable
      // sections and not as the rank's 59; on its own line, because a tile this narrow breaks
      // the phrase and leaves "pair" above the number it belongs to.
      + (pr === null ? '' : sub + `pair ${fmt(pr)}×`
         + (pair.closer !== undefined && pair.meas_sections
            ? `, closer in ${spaNum(pair.closer)}/${spaNum(pair.meas_sections)}` : '') + end)
      // the pair's median over the sections the rank was computed on is the same statistic as
      // `pr` on a slightly different section set: equal to 0.004 on 92 of the 96 pairs that
      // carry both, so it is printed only where it genuinely disagrees
      + (rk && rk.med !== null && (pr === null || Math.abs(rk.med - pr) > 0.005)
         ? mut + `median ${fmt(rk.med)}×` + end : ''),
      tRat, ratioClass(sr, unres)]);
    if (sel) tiles.push([
      // Two different section sets were printed side by side before this: the header's N is
      // every measurable section the pick ranged over, while the null only ranges over those
      // where a matched pool of 3+ other pairs exists -- 48 of 59 on the flagship, and the two
      // differ on 90 of the 100 panels. Naming both in the label is what stops the tile from
      // testing one claim beside a header that states another.
      'chance best of ' + (sel.n === null ? 'N' : spaNum(sel.n))
      + (sel.n !== null && rk && rk.n !== null && rk.n !== sel.n
         ? ' of ' + spaNum(rk.n) : ''),
      (sel.med === null ? '—' : fmt(sel.med) + '×')
      // A p is printed ONLY where the verdict applies. Where it does not, the p is computed
      // over too few sections to be a selection p at all -- one panel ranged over a single
      // section and so carried "p 0.032", the lowest number anywhere on the page, next to
      // "no verdict". Over the 16 sections its header named that p is 0.950. A reader scanning
      // for small numbers landed exactly there, so the number is now withheld with the verdict.
      + (sv && sv.na
         ? mut + 'too few sections to test' + end
         : (sel.p === null ? '' : mut + 'p ' + spaPSel(sel.p, sel.draws) + end)),
      // deliberately uncoloured: the null's median is below 1 on every panel with sections to
      // choose from, and painting it blue would read as a second win rather than the correction
      tSel, '']);
    tiles.push(['both genes, same cell',
      zero ? `none${mut}0 of ${spaNum((c.n_a || 0) + (c.n_b || 0))} positive${end}`
           : `${spaJacFmt(jac)} <small>jaccard</small>`
             + (jlab ? mut + jlab + end : ''),
      tJac, zero ? 'floor' : '']);
    snum = '<div class="snum six">' + tiles.map(t =>
      `<div title="${t[2]}"><span>${t[0]}</span><b${t[3] ? ` class="${t[3]}"` : ''}>${t[1]}`
      + `</b></div>`).join('') + '</div>';
  }

  // Tags on the panel's own header, where a reader's eye lands before the numbers. Only states
  // the producer decided: a zero-co-expression panel is not an example of co-expression, an
  // unresolved ratio has no side, and the survivor badge is how the user finds the few panels
  // the selection null leaves standing.
  let tags = '';
  if (zero) tags += `<span class="stag floor" title="0 of the `
    + `${spaNum((c.n_a || 0) + (c.n_b || 0))} cells positive for either gene are positive for `
    + `both, so nothing here co-expresses them: a location map, not an example of `
    + `co-expression">no co-expression here</span>`;
  // Zero was tagged and 3 was not, which is the wrong place to put the line when the page's
  // purpose is examples of co-expression: 44 of the 100 panels have 5 or fewer double-positive
  // cells, and 16 of those carried no tag at all. A handful of cells is a handful whether or
  // not it is zero, so the count itself goes in the tag.
  else if (spaOf(c.n_both) !== null && c.n_both <= SPA_THIN)
    tags += `<span class="stag floor" title="only ${spaNum(c.n_both)} of the `
      + `${spaNum((c.n_a || 0) + (c.n_b || 0))} cells positive for either gene carry both, so `
      + `this panel is a location map with a handful of co-expressing cells in it rather than `
      + `an example of co-expression. Whatever the distance measurement says, there is very `
      + `little co-expression here to look at">only ${spaNum(c.n_both)} cell`
      + `${c.n_both === 1 ? '' : 's'} co-express</span>`;
  // the error bar itself is in the tile, so the tag states only the consequence
  if (unres) tags += `<span class="stag unres" title="check.straddles_one: the printed ratio `
    + `is within two standard errors (${spaSeFmt(se)}) of 1.0, so this measurement does not `
    + `resolve which side of chance the section is on">side of 1.0 not resolved</span>`;
  // The badge is the one high-salience element on the page, and it marks what the SELECTION
  // null leaves standing -- which is a statement about the ratio, not about co-expression. Two
  // of the three panels it marks have almost none (3 and 116 double-positives), and one of the
  // two belongs to a pair whose own corpus answer is not closer than chance. So the badge
  // carries its own cost: the co-expression count rides with it, and it is never the only
  // thing a reader sees.
  if (sv && sv.pass) tags += `<span class="stag pass" title="${spaEsc(sel && sel.txt || '')}`
    + ` — result.selection_verdict, the producer's own call. It says the section's low ratio `
    + `is not what a random pair's best of the same sections reaches. It does NOT say this `
    + `panel shows co-expression, nor that the pair is closer than chance overall: both of `
    + `those are the other tiles.">survives the selection null`
    + `${sel && sel.p !== null ? ' · p ' + spaPSel(sel.p, sel.draws) : ''}`
    + `${spaOf(c.n_both) === null ? '' : ' · ' + spaNum(c.n_both) + ' co-express'}</span>`;

  el.innerHTML =
    `<div class="shd"><b>the section it was looked at in</b>`
    + `<span title="${spaEsc(sec.title)}">${spaEsc(String(sec.tissue || '')
        .replace(/_/g, ' '))} · ${spaEsc(sec.study)}`
    + `${sec.disease ? ' · ' + spaEsc(sec.disease) : ''} · `
    + `${spaNum(sec.n_cells)} cells on tissue, median ${spaNum(sec.median_genes)} genes per `
    + `cell</span>`
    + (rankTxt ? `<span title="${spaEsc(rankHow)}">${rankTxt}</span>` : '')
    + tags
    + `</div>`
    + snum
    + `<div class="spagrid${refusal ? ' one' : ''}">`
    + `<div class="spapan"><div class="spalab">where each gene is detected</div>`
    + `<canvas data-mode="genes"></canvas>${gkey}</div>`
    + (refusal ? '' : `<div class="spapan"><div class="spalab">cell type</div>`
       + `<canvas data-mode="ct"></canvas>${ckey}</div>`)
    + `</div>`
    + (refusal ? `<p class="scav">No cell-type panel: ${spaEsc(refusal)}.</p>` : '')
    + `<p class="scav">${spaEsc(sec.why)}. On this section ${spaNum(c.n_a)} cells are `
    + `${spaEsc(d.gene_a)}-positive, ${spaNum(c.n_b)} are ${spaEsc(d.gene_b)}-positive and `
    + `${spaNum(c.n_both)} are both`
    // The number that decides whether this panel is proximity or co-detection, next to the
    // counts it comes from. At zero the tile says it and this clause would be vacuous; above
    // zero this is the only place the consequence is visible without hovering a tooltip.
    + (!jac ? '' : ` (Jaccard ${spaJacFmt(jac)}: a cell carrying both scores zero distance)`)
    + `; the key counts what is drawn, so its two single-gene `
    + `rows leave the double-positives out`
    // the producer decimates a crowded panel, so the key can fall short of the totals
    + (drawn < positive ? ` and ${spaNum(drawn)} of the ${spaNum(positive)} positive cells `
       + `are drawn` : '')
    + `. The grey cells are a sample of the rest of the section, not all of it. Both axes are `
    + `microns on the deposit’s own grid, at one scale.`
    + (refusal || !assigned ? '' : ` Cell types are marker calls, not the deposit’s own `
       + `labels: ${assigned}, and the rest are drawn as background. Click a class to draw it `
       + `alone.`)
    + `</p>`;

  el.querySelectorAll('canvas').forEach(
    cv => spaScatter(cv, d, cv.dataset.mode, only === undefined ? null : only));
  el.querySelectorAll('.key button').forEach(b => b.onclick = () => {
    const code = Number(b.dataset.code);
    spaRenderPlot(el, d, (only === code) ? null : code, pair);
  });
  spaBindResize();
}

// One listener for the page. The canvases are sized from clientWidth, so a window resize has
// to redraw them; the host is rebuilt on every selection, so the handler looks the live
// elements up each time instead of closing over one.
function spaBindResize(){
  if (spaResized) return;
  spaResized = true;
  let t = null;
  window.addEventListener('resize', () => {
    clearTimeout(t);
    t = setTimeout(() => document.querySelectorAll('.spaplot').forEach(
      el => { if (el._spa) spaRenderPlot(el, el._spa.d, el._spa.only, el._spa.pair); }), 180);
  }, {passive: true});
}

const spaSay = (el, msg) =>
  { el.innerHTML = `<p class="scav" style="border-top:0">${msg}</p>`; };

// index.json lists every pair that got a file. Read once, so a pair with no map says so
// instead of firing a 404 at the console, and so "not published" and "failed to load" are
// different messages. It is a manifest, not the data: the points themselves stay on demand.
function spaIndex(){
  if (!spaManifest) spaManifest = SPA_PTS
    ? fetch(new URL('index.json', SPA_PTS)).then(r => r.ok ? r.json() : null).catch(() => null)
    : Promise.resolve(null);
  return spaManifest;
}

// _skipped.json: the pairs the producer measured and could NOT draw, with how close each came.
// Read once, like index.json. Without it the floor paragraph falls back to the corpus entry's
// `n_b`, which is a MEDIAN across sections -- it reads 0 for NMS, a gene that reaches 12
// positive cells on its best section against GPR158's 4,474. The page also never said how many
// pairs have no panel at all; it is this file's length plus the manifest's.
var spaSkipMan = null;
function spaSkipped(){
  if (!spaSkipMan) spaSkipMan = SPA_PTS
    ? fetch(new URL('_skipped.json', SPA_PTS)).then(r => r.ok ? r.json() : null)
        .catch(() => null)
    : Promise.resolve(null);
  return spaSkipMan;
}

// Replaces the floor header and sentence once the numbers are in hand. A failure leaves what
// the renderer already wrote, which claims less than this and is true either way.
function spaSkipFill(host, a, b, epoch){
  Promise.all([spaSkipped(), spaIndex()]).then(([sk, man]) => {
    if (epoch !== spaEpoch || !document.body.contains(host)) return;
    const s = sk && sk[a + '+' + b];
    if (!s) return;
    const hd_ = host.querySelector('.spafloor'), pe = host.querySelector('.spaskip');
    // the floor itself is the producer's, lifted out of its own sentence rather than restated
    const m = /(\d+)\+?\s*positive cells/.exec(String(s.why || ''));
    const no = Object.keys(sk).length, tot = no + (man ? Object.keys(man).length : 0);
    if (hd_) hd_.innerHTML = `best single section: ${spaEsc(a)} ${spaNum(s.best_n_a)} positive `
      + `cells, ${spaEsc(b)} ${spaNum(s.best_n_b)} — the detection floor, not a distance`;
    if (pe) pe.innerHTML = `No section of ${spaNum(s.sections)} reaches `
      + `${m ? m[1] + '+' : 'enough'} positive cells on both sides, so no distance exists to `
      + `report. Both genes are in the matrix: a floor on detection, not an absence of the `
      + `molecule. ${spaNum(no)} of ${spaNum(tot)} pairs have no panel.`;
  });
}

function spaPlot(el, label, epoch, pair){
  const live = () => epoch === spaEpoch && document.body.contains(el);
  if (!SPA_PTS){
    spaSay(el, 'Cannot locate the point files from this page.');
    return;
  }
  const show = got => {
    if (!live()) return;                       // the reader has already clicked past this pair
    if (got.err) spaSay(el, got.err);
    else spaRenderPlot(el, got.d, null, pair);
  };
  if (SPAPTS[label]) { show(SPAPTS[label]); return; }
  spaSay(el, 'Loading the section…');
  const file = spaSlug(label) + '.json';
  const keep = got => { SPAPTS[label] = got; show(got); };
  spaIndex().then(man => {
    if (man && !man[label]){
      // this path does not fire today -- every pair without a file has meas_sections 0 and is
      // answered by the floor branch above -- but if it ever does, say how close the pair came
      // instead of only that it is missing
      spaSkipped().then(sk => {
        const s = sk && sk[label];
        const no = sk ? Object.keys(sk).length : 0;
        keep({err: 'No map of this pair: it is not one of the ' + Object.keys(man).length
              + ' with a point file'
              + (no ? ', and one of ' + no + ' without one' : '')
              + (s ? ' — ' + spaEsc(String(s.why || '')) : '')
              + '. A pair gets a panel only where a single section has enough positive cells '
              + 'on both sides to plot.'});
      });
      return;
    }
    const url = new URL((man && man[label] && man[label].file) || file, SPA_PTS);
    fetch(url)
      .then(r => r.ok ? r.json()
            : Promise.reject(new Error(r.status + ' ' + (r.statusText || 'error'))))
      .then(d => keep({d: d}))
      .catch(err => keep({err: 'The point file for this pair did not load (' + file + ': '
                          + spaEsc(err && err.message || 'failed') + ').'}));
  });
}
