// =========================================================================================
// The physiological assembly of the partner, turned into the hit model's OWN viewport.
//
// Every entry on this page was folded as one receptor chain and one partner chain, because
// that is what the screen folded. Where the partner is not a monomer in the body, that is
// not the molecule a receptor meets: a lone chain exposes every surface its real assembly
// buries, which is how a confident fold lands on a face that does not exist. This panel
// loads the assembly for a pair that has one, into the same viewport and the same frame, so
// a reader can turn it and see whether the receptor sits on a face the assembly leaves open.
//
// One pair has an assembly today. The sidecar is keyed by job id, so adding a second is a
// change to assembly.json and to nothing here.
//
// THIS PANEL NEVER ALIGNS ANYTHING. The structures are published already in the hit model's
// receptor frame by scripts/120_hits_assembly_sidecar.py; this file loads them and shows
// them. It does MEASURE, on the file in front of the reader -- which protomer the receptor
// touches, how much of that contact is the tail, and whether any of it is inside the face
// the two protomers bury in each other -- because the one claim the panel exists to carry
// should be checkable without leaving the page, and because a median over 15 models cannot
// tell a reader what is on their screen. Measuring is not aligning: nothing is moved.
//
// PATHS. One copy of this file is loaded from reports/hits/index.html and from
// reports/hits/pair/*.html, and a relative fetch() resolves against the DOCUMENT, not
// against this file. A hard-coded '../assembly.json' is therefore right at one depth and
// wrong at the other -- and the mistake does not show up locally, because python -m
// http.server clamps an over-deep '../' back to its own root and serves the file anyway.
// So every URL here is built from this script's OWN already-resolved src, which the browser
// built from the src attribute 79_build_pair_pages.py rewrote: the result is absolute, with
// no '../' left for a server to clamp, so a wrong base fails loudly instead of quietly.
// document.currentScript is non-null only while the script is executing top-level, which is
// why this cannot move inside a function. Same trick, same reason, as spatial-evidence.js.
// =========================================================================================
var ASM_BASE = (function(){
  const el = document.currentScript || document.querySelector('script[src$="assembly.js"]');
  return (el && el.src) ? new URL('../hits/', el.src) : null;
})();

var ASM = {};            // job id -> sidecar entry, once assembly.json has arrived
var ASM_SIDECAR = null;  // Promise of the sidecar's entries, or of {} when there is none
var asmEpoch = 0;        // a stale fetch must not paint over a newer selection
var asmJob = null;       // the pair the panel is currently showing
var asmIdx = null;       // index into entry.structures that is on screen, or null
var asmModel = null;     // the 3Dmol model on screen
var asmShape = null;     // what was measured on it: see asmInspect()
var asmLabels = true;    // name the chains in the viewport
var asmFoldWasOn = false;  // the solved-partner layer was switched off to make room

// Data out of a JSON file is data, not markup. `why` is the exception and is documented
// where it is used: the producer writes it as HTML, deliberately.
var asmEsc = s => String(s === null || s === undefined ? '' : s)
  .replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
var asmFmt = (x, d) => (x === null || x === undefined || !isFinite(x)) ? '—'
  : Number(x).toFixed(d === undefined ? 2 : d);
var asmInt = n => isFinite(n) ? Number(n).toLocaleString('en-US') : '—';

// `why` carries a link written relative to reports/hits/. One copy of this panel is read
// from two depths, so the link is resolved against the same absolute base the data came
// from: a '../' left in the markup is right at one depth and wrong at the other, and a local
// server clamps the mistake instead of showing it. A '#fragment' href stays as it is.
var asmFixHref = html => {
  const s = String(html === null || html === undefined ? '' : html);
  if (!ASM_BASE) return s;
  return s.replace(/(href=")([^"#][^"]*)(")/g, (whole, a, u, b) => {
    try { return a + new URL(u, ASM_BASE).href + b; } catch (e) { return whole; }
  });
};

// Colours. The stage above has already taught the reader --tm = our receptor and --lig =
// our partner, and the two overlay layers before this one own --prec and --fold. So the
// assembly takes one hue nothing else on the page uses, in two lightnesses: it is one object
// the reader turns on, and its two copies of the partner should read as two copies of one
// molecule. The brighter one is the sibling, because that is the chain the screen never
// folded and the whole reason the panel exists.
//
// The receptor is the ONE chain drawn as a dim trace, which on this page means a
// superposition check (precedentStyle() set that convention with chain Q): it is fitted onto
// the receptor already on screen, and the trace is what shows a reader that the fit holds.
// The partner copies are NOT drawn that way, because they are not checks -- `frame`
// publishes the assembly's engaged protomer as sitting 17.4 A from the one the 1:1 fold
// placed, on purpose, and a dim trace would invite a reader to read that as a broken
// overlay instead of as the result it is.
var ASM_C = {
  sibling:  '#9D8DF1',   // the protomer the screen never folded
  bound:    '#6E5FC0',   // the same molecule, the copy the receptor engages
  receptor: '#4A6B8C',   // dim --tm: the fit, and the check on it
  tail:     '#F5873A',   // the span that carries the interface, on every partner copy
  other:    '#49C5B1',   // a chain no rule below could classify
};
var ASM_CUT = 4.5;       // the contact definition this page uses everywhere else

// -----------------------------------------------------------------------------------------
// the sidecar
// -----------------------------------------------------------------------------------------
// Read once, on demand. assembly.json is OPTIONAL: 77 and 95 publish pages from the same
// shell and neither writes it, and 48 of 49 pairs here have no entry. So a missing or
// unreadable file is NOT reported in the panel -- it would put a failure notice on 48 pages
// that never had an assembly to show. It goes to the console instead. The refusals that ARE
// shown are per entry, where they name one pair and one cause: a structure file that does
// not load, an untested entry, a tail span that cannot be placed in the file's numbering.
function asmData(){
  if (!ASM_SIDECAR){
    ASM_SIDECAR = !ASM_BASE
      ? Promise.resolve({})
      : fetch(new URL('assembly.json', ASM_BASE))
          .then(r => r.ok ? r.json() : Promise.reject(new Error(r.status + ' ' + r.statusText)))
          .then(d => (d && d.entries) ? d.entries : (d || {}))
          .catch(err => {
            console.warn('assembly.json not read (' + (err && err.message) + '): no pair '
                         + 'can show a physiological assembly on this page.');
            return {};
          });
  }
  return ASM_SIDECAR;
}

// -----------------------------------------------------------------------------------------
// which chain is what, decided from the numbers and not from the prose
// -----------------------------------------------------------------------------------------
function asmChainRange(mdl, ch){
  const at = mdl.selectedAtoms({chain: ch, hetflag: false});
  if (!at.length) return null;
  let lo = Infinity, hi = -Infinity;
  const seen = new Set();
  for (const a of at){ if (a.resi < lo) lo = a.resi; if (a.resi > hi) hi = a.resi;
                       seen.add(a.resi); }
  return {lo: lo, hi: hi, n: seen.size, atoms: at.length};
}

// Residues of chA within ASM_CUT of chB, and the reverse, by a voxel hash: brute force is
// 2.4 million distance pairs per chain pair on this entry and the panel measures three of
// them. Heavy atoms only, protein only.
function asmContacts(mdl, chA, chB){
  const keep = q => q.elem !== 'H' && q.elem !== 'D';
  const A = mdl.selectedAtoms({chain: chA, hetflag: false}).filter(keep);
  const B = mdl.selectedAtoms({chain: chB, hetflag: false}).filter(keep);
  const out = {a: new Set(), b: new Set(), pairs: 0};
  if (!A.length || !B.length) return out;
  const c = ASM_CUT, c2 = c * c, grid = new Map();
  const key = (i, j, k) => i + '|' + j + '|' + k;
  for (const q of B){
    const k = key(Math.floor(q.x / c), Math.floor(q.y / c), Math.floor(q.z / c));
    let cell = grid.get(k);
    if (!cell) grid.set(k, cell = []);
    cell.push(q);
  }
  for (const p of A){
    const gi = Math.floor(p.x / c), gj = Math.floor(p.y / c), gk = Math.floor(p.z / c);
    for (let i = gi - 1; i <= gi + 1; i++)
      for (let j = gj - 1; j <= gj + 1; j++)
        for (let k = gk - 1; k <= gk + 1; k++){
          const cell = grid.get(key(i, j, k));
          if (!cell) continue;
          for (const q of cell){
            const dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
            if (dx * dx + dy * dy + dz * dz <= c2){
              out.a.add(p.resi); out.b.add(q.resi); out.pairs++;
            }
          }
        }
  }
  return out;
}

// A copy of the partner is a chain with the partner's residue count -- meta.json's own
// number for this entry, so the rule is the page's and not this file's. Without it, the
// most common chain length in the structure stands in: an assembly is copies of one
// molecule plus at most one receptor, so the copies are the mode. Never the `chains` prose.
function asmRoles(job, st, mdl){
  const res = Object.assign({}, st.residues || {});
  const ids = Object.keys(st.chains || res);
  for (const ch of ids){
    if (res[ch] === undefined){ const r = asmChainRange(mdl, ch); if (r) res[ch] = r.n; }
  }
  const want = ((typeof META !== 'undefined' && META[job]) || {}).partner_residues;
  let n = want;
  if (!n){
    const tally = new Map();     // residue count -> how many chains have it
    ids.forEach(ch => tally.set(res[ch], (tally.get(res[ch]) || 0) + 1));
    let best = null;
    tally.forEach((chains, len) => {
      if (!best || chains > best.chains || (chains === best.chains && len < best.len))
        best = {chains: chains, len: len};
    });
    n = best ? best.len : null;
  }
  const partner = ids.filter(ch => n && res[ch] === n);
  const receptor = ids.filter(ch => partner.indexOf(ch) < 0);
  // WHICH copy the receptor binds is measured, not read off a chain letter: the copy with
  // more residues in contact with the receptor. With no receptor in the structure the two
  // copies are interchangeable and the sidecar's own order is kept, so the same chain is
  // the same colour in the same place in both structures of the entry.
  let bound = partner[0] || null, touch = {};
  if (receptor.length && partner.length > 1){
    let best = -1;
    for (const ch of partner){
      const c = asmContacts(mdl, ch, receptor[0]);
      touch[ch] = c.a.size;
      if (c.a.size > best){ best = c.a.size; bound = ch; }
    }
  }
  return {ids: ids, res: res, receptor: receptor, partner: partner, bound: bound,
          sibling: partner.filter(ch => ch !== bound), touch: touch, partner_n: n,
          from_meta: !!want};
}

function asmRole(roles, ch){
  if (roles.receptor.indexOf(ch) >= 0) return 'receptor';
  if (ch === roles.bound) return 'bound';
  if (roles.partner.indexOf(ch) >= 0) return 'sibling';
  return 'other';
}

function asmColour(roles, ch){
  const r = asmRole(roles, ch);
  return r === 'receptor' ? ASM_C.receptor : r === 'bound' ? ASM_C.bound
       : r === 'sibling' ? ASM_C.sibling : ASM_C.other;
}

// -----------------------------------------------------------------------------------------
// the tail, placed in the file's own numbering
// -----------------------------------------------------------------------------------------
// The sidecar quotes the tail in the PROTEIN's numbering (216-227 of P49767) and the
// published structures number the construct from 1, so the span has to be moved before
// anything is coloured. The shift is DERIVED and then CHECKED, never assumed: the construct
// bounds come from the producer if it states them, else from the job id's trailing
// "_112-227", else from partner_state; the construct must be as long as the chain; and the
// shifted span must land inside the chain. If any check fails the tail is NOT coloured and
// the panel says why. A tail drawn on the wrong twelve residues is worse than no tail,
// because it is the one thing a reader is being asked to look at.
function asmConstruct(job, entry){
  if (Array.isArray(entry.construct) && entry.construct.length === 2)
    return [Number(entry.construct[0]), Number(entry.construct[1])];
  const k = String(job || '').match(/_(\d+)-(\d+)$/);
  if (k) return [Number(k[1]), Number(k[2])];
  const p = String(entry.partner_state || '').match(/(\d+)\s*-\s*(\d+)/);
  return p ? [Number(p[1]), Number(p[2])] : null;
}

function asmTailFor(mdl, ch, span, construct){
  const lim = asmChainRange(mdl, ch);
  if (!lim) return {err: 'the structure has no chain ' + asmEsc(ch)};
  if (!span || !isFinite(span[0]) || !isFinite(span[1]))
    return {err: 'the entry names no tail span'};
  const inside = (a, b) => a >= lim.lo && b <= lim.hi;
  let from = span[0], to = span[1], shift = 0;
  if (!inside(from, to)){
    if (!construct) return {err: 'the tail is quoted as ' + span[0] + '–' + span[1]
      + ' and chain ' + asmEsc(ch) + ' runs ' + lim.lo + '–' + lim.hi + ', and the '
      + 'entry states no construct bounds, so the span cannot be placed in this file’s '
      + 'numbering'};
    if ((construct[1] - construct[0]) !== (lim.hi - lim.lo))
      return {err: 'the construct is ' + (construct[1] - construct[0] + 1) + ' residues and '
        + 'chain ' + asmEsc(ch) + ' spans ' + (lim.hi - lim.lo + 1) + ', so the tail span '
        + 'cannot be placed in this file’s numbering'};
    shift = construct[0] - lim.lo;
    from = span[0] - shift; to = span[1] - shift;
    if (!inside(from, to)) return {err: 'shifted by ' + shift + ' the tail would be '
      + from + '–' + to + ', outside chain ' + asmEsc(ch) + '’s '
      + lim.lo + '–' + lim.hi};
  }
  const resi = [];
  for (let i = from; i <= to; i++) resi.push(i);
  // A style can be set on a selection that matches nothing and draw, silently, nothing.
  // So the atoms are counted here and the count is published in the legend.
  const atoms = mdl.selectedAtoms({chain: ch, resi: resi, hetflag: false}).length;
  if (!atoms) return {err: 'residues ' + from + '–' + to + ' of chain ' + asmEsc(ch)
    + ' hold no atom, so nothing would be drawn'};
  return {resi: resi, from: from, to: to, shift: shift, atoms: atoms};
}

// -----------------------------------------------------------------------------------------
// what the file in front of the reader actually says
// -----------------------------------------------------------------------------------------
function asmInspect(job, entry, st, mdl){
  const roles = asmRoles(job, st, mdl);
  const span = (entry.measured && entry.measured.receptor_footprint
                && entry.measured.receptor_footprint.tail_span)
             || entry.tail_span || null;
  const construct = asmConstruct(job, entry);
  const tails = {};
  roles.partner.forEach(ch => { tails[ch] = asmTailFor(mdl, ch, span, construct); });
  const R = roles.receptor[0] || null, B = roles.bound, S = roles.sibling[0] || null;
  const inter = (x, y) => { let n = 0; x.forEach(v => { if (y.has(v)) n++; }); return n; };
  const m = {roles: roles, tails: tails, span: span, construct: construct, R: R, B: B, S: S};
  if (R && B){
    const c = asmContacts(mdl, B, R);
    m.onBound = c.a;
    if (S) m.onSibling = asmContacts(mdl, S, R).a;
  }
  if (B && S){
    const d = asmContacts(mdl, B, S);
    m.face = d.a;                                   // the dimerisation face, on the bound copy
    if (m.onBound) m.overlap = inter(m.onBound, m.face);
  }
  const t = B && tails[B] && tails[B].resi ? new Set(tails[B].resi) : null;
  if (t){
    if (m.onBound) m.tailOnBound = inter(m.onBound, t);
    if (m.face) m.tailInFace = inter(m.face, t);
  }
  const ts = S && tails[S] && tails[S].resi ? new Set(tails[S].resi) : null;
  if (ts && m.onSibling) m.tailOnSibling = inter(m.onSibling, ts);
  return m;
}

// -----------------------------------------------------------------------------------------
// drawing
// -----------------------------------------------------------------------------------------
// paint() clears every style, surface, shape and label on every model in the viewer, so this
// re-applies the assembly's own after each repaint -- exactly as precedentStyle() and
// ligandFoldStyle() do. Every selection is scoped to THIS model: chain letters are not
// unique across the models in this viewer (a solved complex can hold a chain R, V or W).
function asmStyle(){
  if (typeof V === 'undefined' || !V || !asmModel) return;
  V.setStyle({model: asmModel}, {});
  if (typeof state !== 'undefined' && state.assembly === false) return;
  const sh = asmShape;
  if (!sh) return;
  for (const ch of sh.roles.ids){
    const role = asmRole(sh.roles, ch), col = asmColour(sh.roles, ch);
    V.setStyle({model: asmModel, chain: ch}, role === 'receptor'
      // the fitted chain, and the check on the fit: a dim trace under the receptor the
      // reader is already looking at, so a frame that did not hold would be visible
      ? {cartoon: {style: 'trace', color: col, thickness: 0.18, opacity: 0.6}}
      // the partner copies: full chains, because where they sit is the result
      : {cartoon: {color: col, thickness: role === 'sibling' ? 0.4 : 0.35, opacity: 0.95}});
  }
  // the span that carries the interface, on every copy of the partner, last so it is never
  // buried by the whole-chain style above
  for (const ch of sh.roles.partner){
    const t = sh.tails[ch];
    if (!t || !t.resi) continue;
    V.setStyle({model: asmModel, chain: ch, resi: t.resi},
               {cartoon: {color: ASM_C.tail, thickness: 0.55},
                stick: {radius: 0.11, color: ASM_C.tail}});
  }
  if (!asmLabels) return;
  for (const ch of sh.roles.ids){
    const at = asmModel.selectedAtoms({chain: ch, hetflag: false});
    if (!at.length) continue;
    const c = at.reduce((t, a) => ({x: t.x + a.x, y: t.y + a.y, z: t.z + a.z}),
                        {x: 0, y: 0, z: 0});
    // the chain's own colour as TEXT on the page's dark surface, the way the membrane-axis
    // labels are done: white on a light periwinkle fill does not clear 3:1 at this size
    V.addLabel(asmShort(sh.st && sh.st.chains ? sh.st.chains[ch] : null, ch),
      {position: {x: c.x / at.length, y: c.y / at.length, z: c.z / at.length},
       fontSize: 10, fontColor: asmColour(sh.roles, ch), backgroundColor: '#0c0c0c',
       backgroundOpacity: 0.85, borderThickness: 0, inFront: true, alignment: 'center'});
  }
  for (const ch of sh.roles.partner){
    const t = sh.tails[ch];
    if (!t || !t.resi) continue;
    const at = asmModel.selectedAtoms({chain: ch, resi: t.resi, hetflag: false});
    if (!at.length) continue;
    const c = at.reduce((q, a) => ({x: q.x + a.x, y: q.y + a.y, z: q.z + a.z}),
                        {x: 0, y: 0, z: 0});
    V.addLabel((sh.span ? sh.span[0] + '–' + sh.span[1] : t.from + '–' + t.to)
               + ', ' + ch,
      {position: {x: c.x / at.length, y: c.y / at.length, z: c.z / at.length},
       fontSize: 9, fontColor: '#1a1a1a', backgroundColor: ASM_C.tail,
       backgroundOpacity: 0.85, borderThickness: 0, inFront: true, alignment: 'center'});
  }
}

function asmShort(what, ch){
  const s = String(what || ('chain ' + ch)).replace(/\s+/g, ' ').trim();
  return (s.length > 36 ? s.slice(0, 35) + '…' : s) + ', ' + ch;
}

function asmFocus(){
  if (typeof V === 'undefined' || !V || !asmModel) return;
  V.zoomTo({model: asmModel}, 600);
  V.render();
}

// -----------------------------------------------------------------------------------------
// the panel
// -----------------------------------------------------------------------------------------
// Called from select(). A pair with no entry leaves both elements EMPTY, and the stylesheet
// hides an empty one, so such a pair renders exactly as it did before this panel existed:
// no bar, no note, no gap. The data may not have arrived yet, which is why nothing is
// written until it has -- an "is there one?" placeholder would flash on 48 pairs that have
// none. The epoch stops a late answer painting over a newer selection.
function asmRender(job){
  const bar = document.getElementById('asmbar'), note = document.getElementById('asmnote');
  if (!bar || !note) return;                 // a page built without the panel's markup
  const epoch = ++asmEpoch;
  asmJob = job;
  // This is a new pair, so the previous one's assembly goes now and not later. select()
  // will call V.removeAllModels() when its own structure arrives, but only on the path
  // where that fetch succeeds -- and a bar built while asmIdx still points into the pair
  // before it would show a button pressed with nothing behind it.
  asmDrop();
  asmRestoreFold();
  bar.innerHTML = ''; note.innerHTML = '';
  asmData().then(d => {
    if (epoch !== asmEpoch) return;
    ASM = d || {};
    const e = ASM[job];
    if (!e) return;
    asmBar(job, e);
    asmNote(job, e);
  });
}

function asmBar(job, e){
  const bar = document.getElementById('asmbar');
  if (!bar) return;
  const list = (e.structures || []);
  if (e.tested === false || !list.length){
    // the entry exists to say the assembly was NOT folded. There is nothing to turn, so
    // there are no buttons; the note carries the reason.
    bar.innerHTML = '<span class="lbl">physiological assembly</span>'
      + '<span class="lbl" style="color:var(--asm)">not folded</span>';
    return;
  }
  bar.innerHTML = '<span class="lbl">physiological assembly</span>'
    // no swatch on these buttons: on this page a swatch means "the colour this copy is
    // drawn in" (#foldbar), and both structures here are drawn from one palette, by chain
    + list.map((s, i) => {
        const n = Object.keys(s.chains || s.residues || {}).length;
        return `<button data-asm-i="${i}" aria-pressed="${i === asmIdx}"`
          + ` title="load this structure into the viewer; click it again to remove it">`
          + `${asmEsc(s.label || s.id)}`
          + (n ? ` <span style="color:var(--mut)">${n} chains</span>` : '') + '</button>';
      }).join('')
    + '<button class="act" data-asm="focus" title="centre the assembly in the viewport">'
    + 'focus</button>'
    + `<button data-asm="labels" aria-pressed="${asmLabels}" `
    + 'title="name every chain in the viewport">labels</button>';
  bar.querySelectorAll('button[data-asm-i]').forEach(b =>
    b.onclick = () => asmShow(job, Number(b.dataset.asmI)));
  const act = (k, fn) => { const b = bar.querySelector(`button[data-asm="${k}"]`);
                           if (b) b.onclick = fn; };
  act('focus', asmFocus);
  act('labels', () => {
    asmLabels = !asmLabels;
    const b = document.querySelector('#asmbar button[data-asm="labels"]');
    if (b) b.setAttribute('aria-pressed', String(asmLabels));
    if (typeof paint === 'function'){ paint(); if (V) V.render(); }
  });
}

function asmPress(){
  document.querySelectorAll('#asmbar button[data-asm-i]').forEach(b =>
    b.setAttribute('aria-pressed', String(Number(b.dataset.asmI) === asmIdx)));
}

// A quantile block out of the sidecar: {n, min, median, max}. The median is the number, the
// range is what it is a median of, and n is how many models it was taken over.
function asmQ(q, unit, d){
  if (!q) return '—';
  const u = unit ? ' ' + unit : '';
  return `<b style="color:var(--ink)">${asmFmt(q.median, d)}</b>${u}`
    + ` <span style="color:var(--mut)">(${asmFmt(q.min, d)}–${asmFmt(q.max, d)}`
    + (isFinite(q.n) ? `, ${asmInt(q.n)} model${q.n === 1 ? '' : 's'}` : '')
    + ')</span>';
}

function asmNote(job, e){
  const el = document.getElementById('asmnote');
  if (!el) return;
  const m = e.measured || {};
  const fp = m.receptor_footprint || {};
  const ov = m.dimerisation_face_overlap || {};
  // the group the claim rests on, with the pre-split shape as the fallback
  const bp = ov.bound_protomer || ov;
  const span = fp.tail_span || e.tail_span;
  const tail = span ? span[0] + '–' + span[1] : 'the tail';
  const list = e.structures || [];
  const on = (asmIdx !== null && asmIdx !== undefined) ? list[asmIdx] : null;

  let h = '<div class="ahd"><b>the assembly, not the chain</b>';
  if (e.partner_state) h += `<span>${asmEsc(e.partner_state)}`
    + (m.n_models ? `, ${asmInt(m.n_models)} models` : '') + '</span>';
  h += '</div>';

  // The numbers the result rests on, in the slot under the bar, so the panel is readable
  // without the prose underneath it.
  let num = '';
  if (fp.on_bound_protomer || bp.overlap_frac){
    num = '<div class="anum">'
      + `<div><span>receptor on the protomer it binds</span><b>`
      + `${asmFmt((fp.on_bound_protomer || {}).median, 0)}</b>`
      + `<u>of ${asmFmt((fp.on_bound_protomer || {}).min, 0)}–`
      + `${asmFmt((fp.on_bound_protomer || {}).max, 0)} residues</u></div>`
      + `<div><span>of those, in ${asmEsc(tail)}</span><b>`
      + `${asmFmt((fp.of_which_tail || {}).median, 0)}</b>`
      + `<u>${asmFmt((fp.of_which_tail || {}).min, 0)}–`
      + `${asmFmt((fp.of_which_tail || {}).max, 0)}</u></div>`
      + `<div><span>on the sibling protomer</span><b>`
      + `${asmFmt((fp.on_sibling || {}).median, 0)}</b>`
      + `<u>${asmFmt((fp.of_which_tail_on_sibling || {}).median, 0)} of them in the `
      + `tail</u></div>`
      // The claim is about the protomer the receptor BINDS, so the tile reads that group,
      // not a pool of it with the 11 sibling tests of a different question. `bound_protomer`
      // is where the producer moved it; the flat shape is the older file and still renders.
      + `<div><span>overlap with the dimerisation face</span>`
      + `<b class="${(((bp.overlap_frac || {}).median) > 0) ? 'warn' : 'nil'}">`
      + `${asmFmt((bp.overlap_frac || {}).median)}</b>`
      // NOT the median p. It is an upper-tail (enrichment) p, so an observed zero gives
      // p = 1.00, the strongest possible depletion, which on a tile reads as no evidence.
      // The count of tests that observed zero says the same thing the right way round.
      + `<u>${bp.n_zero !== undefined && bp.n_tests
               ? `${asmInt(bp.n_zero)} of ${asmInt(bp.n_tests)} tests see zero`
               : `empirical p ${asmFmt((bp.p_emp || {}).median)}`}</u></div>`
      + '</div>';
  }

  let rows = '';
  // how the dimer itself was built, which is what makes the rest worth reading
  const rk = Object.keys(m).filter(k => /^dimer_vs_.+_rmsd$/.test(k))[0];
  if (rk){
    const ref = rk.replace(/^dimer_vs_/, '').replace(/_rmsd$/, '');
    const ss = m.interchain_disulfides || {};
    // [[156,165],[165,156]] is ONE reciprocal pair stated both ways, not two bonds
    const pairs = [...new Set((ss.expected || []).map(p => [...p].sort((x, y) => x - y)
                                      .map(r => 'Cys' + r).join('–')))];
    rows += `<div class="arow"><i>built</i><div>Against the <b>${asmEsc(ref)}</b> dimer: `
      + `${asmQ((m[rk] || {}).in_assembly, 'Å')} with the receptor, `
      + `${asmQ((m[rk] || {}).alone, 'Å')} without it`
      + (pairs.length ? `. The reciprocal ${pairs.join(' and ')} bonds in `
          + `<b style="color:var(--ink)">${asmInt(ss.in_assembly_n_models_with_both)}</b> and `
          + `<b style="color:var(--ink)">${asmInt(ss.alone_n_models_with_both)}</b> models`
          : '')
      + '.</div></div>';
  }
  if (ov.null){
    rows += `<div class="arow"><i>null</i><div>${asmEsc(ov.null)}`
      + (ov.draws ? `, ${asmInt(ov.draws)} draws` : '') + '.</div></div>';
  }
  // What is on screen: the chains, named, the live measurement on this one file, and then
  // how the file was put into this frame -- which is worth reporting once something is in
  // it, and is noise before. Absent without comment when the sidecar states no frame.
  if (on && asmShape && asmShape.st === on) rows += asmLive(on) + asmFrameRows(e, on);
  else if (on) rows += '<div class="arow"><i>viewer</i><div>Loading '
    + asmEsc(on.label || on.id) + '…</div></div>';
  else if (list.length) rows += '<div class="arow"><i>viewer</i><div>'
    + '<span style="color:var(--ink)">Click <b>' + asmEsc(list[0].label || list[0].id)
    + '</b> above to turn it in the viewport.</span> It loads into the frame of the model '
    + 'already on screen, so nothing you are looking at moves.</div></div>';
  else rows += '<div class="arow"><i>viewer</i><div>No structure is published for this '
    + 'entry, so there is nothing to turn.</div></div>';

  // `why` is HTML the producer wrote, rendered as it was written. Only the base of its
  // links is rewritten, because one copy of this file is read from two depths.
  // A DIV, not a P: `why` is point form and a <ul> inside a <p> is invalid -- the browser
  // closes the paragraph before the list and .awhy stops applying to everything after it.
  const why = e.why ? `<div class="awhy">${asmFixHref(e.why)}</div>` : '';
  el.innerHTML = h + num + rows + why;
}

var asmRow = (label, html) => `<div class="arow"><i>${asmEsc(label)}</i>`
  + `<div>${html}</div></div>`;
var asmChip = (label, value, title) =>
  `<span class="achip"${title ? ' title="' + asmEsc(title) + '"' : ''}>`
  + `${asmEsc(label)} <b>${value}</b></span>`;

// How the structures were put into the frame of the model already on screen. The panel does
// not do this and could not check it, so it REPORTS it: the key is written by the pass that
// did the superposing, and a reader who wants to know whether the overlay means anything is
// owed the fit and the residues it was fitted on.
//
// The shape is the producer's and may grow. The keys below are rendered as prose; any other
// key is still shown -- a scalar as a chip, an object through whatever one of
// reading/in_words/what/note it carries -- so a key added later appears instead of being
// silently dropped. A frame that is absent prints nothing at all.
function asmFrameRows(e, st){
  const f = (st && st.frame) || e.frame;
  if (!f) return '';
  if (typeof f !== 'object' || Array.isArray(f))
    return asmRow('frame', Array.isArray(f) ? f.map(asmEsc).join(', ')
                                            : asmFixHref(f));
  const done = {reference: 1, files: 1, measured_from: 1};
  const bits = [];
  if (f.why_here){ done.why_here = 1; bits.push(asmEsc(f.why_here)); }
  const rf = f.receptor_fit;
  if (rf && typeof rf === 'object'){
    done.receptor_fit = 1;
    let s = asmEsc(rf.fitted || 'the receptor was fitted');
    if (rf.rmsd !== undefined) s += ` — <b style="color:var(--ink)">`
      + `${asmFmt(rf.rmsd, 3)} Å</b> over ${asmInt(rf.n_atoms)} atoms`;
    if (rf.selection) s += `, on ${asmEsc(rf.selection)}`;
    s += '.';
    const cc = rf.cross_check;
    if (cc && typeof cc === 'object') s += ` A second selection (${asmEsc(cc.selection)}) `
      + `puts it in the same frame: ${asmFmt(cc.rmsd, 2)} Å over ${asmInt(cc.n_atoms)}, `
      + `the two frames <b style="color:var(--ink)">`
      + `${asmFmt(cc.frame_disagreement_rmsd, 3)} Å</b> apart.`;
    // the number that looks bad is published too, with the reason it is not the one to read
    if (rf.rmsd_all_ca !== undefined) s += ' ' + asmChip(
      'all ' + asmInt(rf.n_all_ca) + ' CA', asmFmt(rf.rmsd_all_ca, 2) + ' Å',
      rf.why_not_all_ca || '');
    bits.push(s);
  }
  // the line for the file on screen: what was fitted, and what was only carried
  const mine = (f.files || []).filter(x => st && (x.id === st.id || x.file === st.file))[0];
  if (mine) bits.push(`<b style="color:var(--ink)">${asmEsc(st.label || st.id)}</b>: `
    + asmEsc(mine.in_words || mine.fitted || ''));
  let out = bits.length ? asmRow('frame', bits.join(' ')) : '';

  // The one thing a reader must be told before they decide the overlay is broken: the two
  // VEGF-C bodies are NOT meant to coincide, and the producer says so in its own words.
  const pp = f.partner_placement;
  if (pp && typeof pp === 'object'){
    done.partner_placement = 1;
    const tails = (a, b) => (Array.isArray(a) && Array.isArray(b))
      ? asmChip('tail residues on the receptor', a.length + ' → ' + b.length,
                'the 1:1 fold: ' + a.join(', ') + '; the assembly: ' + b.join(', '))
      : '';
    out += asmRow('expect', asmEsc(pp.reading || pp.what || '') + ' '
      + (pp.rmsd !== undefined ? asmChip('body against body', asmFmt(pp.rmsd, 1) + ' Å',
          pp.what || '') : '')
      + (pp.centroid_offset !== undefined
          ? asmChip('centroid', asmFmt(pp.centroid_offset, 1) + ' Å') : '')
      + (pp.protomer_fold_rmsd_self_fit !== undefined
          ? asmChip('the protomer’s own fold',
                    asmFmt(pp.protomer_fold_rmsd_self_fit, 1) + ' Å') : '')
      + tails(pp.tail_contacts_1to1, pp.tail_contacts_2to1));
  }
  const cs = f.carried_sibling_agreement;
  if (cs && typeof cs === 'object'){
    done.carried_sibling_agreement = 1;
    out += asmRow('carried', asmEsc(cs.reading || cs.what || '') + ' '
      + (cs.rmsd !== undefined ? asmChip('the two siblings',
          asmFmt(cs.rmsd, 2) + ' Å', [cs.what, cs.is].filter(Boolean).join(' — '))
          : ''));
  }
  // anything the producer added that this function does not know about
  const rest = Object.keys(f).filter(k => !done[k]);
  const chips = [], rows = [];
  for (const k of rest){
    const v = f[k];
    if (v === null || v === undefined) continue;
    if (typeof v !== 'object'){
      chips.push(asmChip(k.replace(/_/g, ' '),
                         typeof v === 'number' ? asmFmt(v, 2) : asmEsc(v)));
    } else {
      const t = v.reading || v.in_words || v.what || v.note;
      if (t) rows.push(asmRow(k.replace(/_/g, ' ').slice(0, 14), asmEsc(t)));
    }
  }
  if (chips.length) out += asmRow('also', chips.join(''));
  return out + rows.join('');
}

// The live row. These numbers are measured in the browser, on the one file on screen, and
// they are labelled as such: the block above is a median over every model, this is the model
// the reader is turning, and the two are not the same claim.
function asmLive(st){
  const sh = asmShape;
  if (!sh) return '';
  const r = sh.roles;
  const names = r.ids.map(ch => {
    const t = sh.tails[ch];
    return `<span class="achip"><i style="background:${asmColour(r, ch)}"></i>`
      + `${asmEsc((st.chains || {})[ch] || 'chain ' + ch)} `
      + `<b>${asmEsc(ch)}</b> <u>${asmInt(r.res[ch])} aa</u>`
      + (t && t.resi ? ` <u style="color:${ASM_C.tail}">${sh.span ? sh.span[0] + '–'
          + sh.span[1] : t.from + '–' + t.to}, ${asmInt(t.atoms)} atoms</u>` : '')
      + '</span>';
  }).join('');
  let out = `<div class="arow"><i>chains</i><div>${names}`
    + (r.from_meta ? '' : ' <span style="color:var(--mut)">(roles taken from the chain '
       + 'lengths: this entry carries no partner length)</span>') + '</div></div>';

  const bad = r.partner.map(ch => sh.tails[ch]).filter(t => t && t.err);
  if (bad.length) out += '<div class="arow"><i>no tail</i><div class="refused">The '
    + (sh.span ? sh.span[0] + '–' + sh.span[1] : 'tail') + ' span is NOT drawn: '
    + asmEsc(bad[0].err) + '.</div></div>';

  const bits = [];
  if (sh.onBound && sh.B){
    bits.push(`the receptor is within ${ASM_CUT} Å of `
      + `<b style="color:var(--ink)">${asmInt(sh.onBound.size)}</b> residues of `
      + `<b>${asmEsc(sh.B)}</b>`
      + (sh.tailOnBound !== undefined ? `, <b style="color:var(--ink)">`
          + `${asmInt(sh.tailOnBound)}</b> of them in the tail` : ''));
    if (sh.onSibling && sh.S) bits.push(`and of `
      + `<b style="color:var(--ink)">${asmInt(sh.onSibling.size)}</b> residues of `
      + `<b>${asmEsc(sh.S)}</b>`
      + (sh.tailOnSibling !== undefined ? ` (${asmInt(sh.tailOnSibling)} in the tail)` : ''));
  }
  if (sh.face && sh.B && sh.S) bits.push(`<b>${asmEsc(sh.B)}</b> buries `
    + `<b style="color:var(--ink)">${asmInt(sh.face.size)}</b> residues in `
    + `<b>${asmEsc(sh.S)}</b>`
    + (sh.tailInFace !== undefined ? `, ${asmInt(sh.tailInFace)} of them in the tail` : ''));
  if (sh.overlap !== undefined) bits.push(`<b class="${sh.overlap ? 'warn' : 'nil'}">`
    + `${asmInt(sh.overlap)}</b> residues are in both`);
  if (bits.length) out += '<div class="arow"><i>this model</i><div>'
    + `${asmEsc(st.model || st.id || '')}${st.model ? ', measured here in your browser' : ''}`
    + `: ${bits.join('; ')}. `
    + (sh.overlap === 0 ? 'The receptor’s footprint and the dimerisation face do not '
       + 'share a residue in this model.' : '')
    + '</div></div>';
  if (asmFoldWasOn) out += '<div class="arow"><i>turned off</i><div>The '
    + '<b>solved partner</b> layer was switched off to make room: it draws on the same '
    + 'partner this does. Turn it back on in the controls above to compare them.</div></div>';
  return out;
}

// -----------------------------------------------------------------------------------------
// loading a structure into the viewer
// -----------------------------------------------------------------------------------------
function asmDrop(){
  if (typeof V !== 'undefined' && V && asmModel) V.removeModel(asmModel);
  asmModel = null; asmShape = null; asmIdx = null;
}

// select() calls this: V.removeAllModels() has just thrown the assembly away with everything
// else, and a style set on a removed model is the kind of thing that fails silently.
function asmReset(){
  asmModel = null; asmShape = null; asmIdx = null;
  asmRestoreFold();
  asmPress();
}

function asmRestoreFold(){
  if (!asmFoldWasOn) return;
  asmFoldWasOn = false;
  if (typeof state === 'undefined') return;
  state.ligandfold = true;
  const c = document.querySelector('.ctrls button[data-act="ligandfold"]');
  if (c) c.setAttribute('aria-pressed', 'true');
}

// The two structures of an entry hold the same molecules in the same place, so they are
// EXCLUSIVE -- drawn one at a time, like the solved complexes in #precbar, and unlike the
// solved partner copies in #foldbar which are meant to be compared on top of each other.
// Clicking the one that is on takes it off, which is how a reader gets back to the model the
// screen actually scored.
function asmShow(job, idx){
  const e = ASM[job];
  if (!e) return;
  const st = (e.structures || [])[idx];
  if (!st) return;
  const off = (idx === asmIdx);
  asmDrop();
  if (off){
    asmRestoreFold();
    asmPress(); asmNote(job, e);
    if (typeof paint === 'function'){ paint(); if (V) V.render(); }
    return;
  }
  // The viewer is created by select()'s own fetch of the hit model, which can still be in
  // flight when the bar is already clickable. Pressing the button in that window would leave
  // it lit with nothing behind it, so the panel says what is missing instead.
  const why = (typeof V === 'undefined' || !V)
    ? 'The viewer is still loading the hit model, and the assembly is drawn into that '
      + 'model’s frame, so it needs the model first. Click again in a moment.'
    : !st.file ? 'The sidecar publishes no file for this structure, so there is nothing to '
      + 'load.'
    : !ASM_BASE ? 'This page cannot work out where its own structure files are, so nothing '
      + 'can be loaded.' : null;
  if (why){
    asmIdx = null; asmPress(); asmNote(job, e);
    const el0 = document.getElementById('asmnote');
    if (el0) el0.insertAdjacentHTML('beforeend',
      '<p class="awhy refused"><b>' + asmEsc(st.label || st.id) + ' was not loaded.</b> '
      + why + '</p>');
    return;
  }
  asmIdx = idx;
  asmPress();
  const token = (typeof loading !== 'undefined') ? loading : null;
  const url = new URL(st.file, ASM_BASE);
  fetch(url)
    .then(r => r.ok ? r.text()
          : Promise.reject(new Error(r.status + ' ' + (r.statusText || 'error'))))
    .then(txt => {
      if ((typeof loading !== 'undefined' && token !== loading) || asmIdx !== idx) return;
      const mdl = V.addModel(txt, 'pdb');
      const n = mdl.selectedAtoms({}).length;
      if (!n){
        V.removeModel(mdl);
        throw new Error('the file parsed to 0 atoms');
      }
      asmModel = mdl;
      asmShape = asmInspect(job, e, st, mdl);
      asmShape.st = st;
      asmShape.atoms = n;
      // both layers draw on the same partner; two cartoons through one molecule is mush
      if (typeof state !== 'undefined' && state.ligandfold
          && typeof foldModels !== 'undefined' && Object.keys(foldModels).length){
        state.ligandfold = false;
        asmFoldWasOn = true;
        const c = document.querySelector('.ctrls button[data-act="ligandfold"]');
        if (c) c.setAttribute('aria-pressed', 'false');
      }
      if (typeof state !== 'undefined' && state.assembly === false){
        state.assembly = true;            // asking for a structure turns the layer back on
        const c = document.querySelector('.ctrls button[data-act="assembly"]');
        if (c) c.setAttribute('aria-pressed', 'true');
      }
      if (typeof paint === 'function') paint(); else asmStyle();
      asmNote(job, e);
      V.zoomTo({model: mdl}, 600);
      V.render();
    })
    .catch(err => {
      if (asmIdx !== idx) return;
      asmIdx = null; asmPress();
      asmNote(job, e);
      const el = document.getElementById('asmnote');
      if (el) el.insertAdjacentHTML('beforeend',
        '<p class="awhy refused"><b>' + asmEsc(st.label || st.id) + ' did not load</b> ('
        + asmEsc(st.file) + ': ' + asmEsc((err && err.message) || 'failed') + '). The '
        + 'sidecar names the file, so either it was never published or it was deleted after '
        + 'it was: 78_build_verdict_viewer.py unlinks every reports/hits/s/*.pdb whose stem '
        + 'is not a key of meta.json, which is every overlay file on this page, so '
        + '120_hits_assembly_sidecar.py has to run after it and not before.</p>');
    });
}
