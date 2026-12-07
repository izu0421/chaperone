// Spatial evidence for a chaperone hit, drawn from spatial.json.
// Deliberately NOT folded into the structural verdict: in this set the two disagree, and a
// reader who sees one number cannot tell that GPR4 + FLT1 is the closest pair in the corpus
// AND structurally rejected. One copy, used by the hits index and by every per-pair page.
var SPACORP = {}, spaIdx = 0;

// --- spatial evidence --------------------------------------------------------------------
// Second axis, rendered from `spatial.json`. Deliberately NOT folded into the structural
// verdict: in this set the two disagree, and a reader who sees one number cannot tell that
// GPR4 + FLT1 is the closest pair in the corpus AND structurally rejected.
const fmt = (x, d) => (x === null || x === undefined || !isFinite(x)) ? '\u2014'
  : Number(x).toFixed(d === undefined ? 2 : d);

function ratioClass(r){ return (r !== null && r !== undefined && r < 1) ? 'near' : 'far'; }

function chips(list, total, kind){
  if (!list || !list.length) return '\u2014';
  // `one` marks a row that rests on a single study: eight sections from one deposit are one
  // observation of that tissue, not eight.
  const body = list.map(x => kind === 'tissue'
    ? `<span class="chip${x.rep ? '' : ' one'}" title="${x.n} measurable section`
      + `${x.n === 1 ? '' : 's'}, ${x.s} stud${x.s === 1 ? 'y' : 'ies'}">`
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
    head += `<span class="floor">${p.b} is in the matrix and `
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
    body += `<p class="scav">Each chip is <u>measurable sections</u> and the ratio within that `
      + `tissue or study; a faded chip rests on one study and is a pseudoreplicate. The null `
      + `is matched on genes per cell, because a gene is only detected in a cell deep enough `
      + `to detect it and deep cells are not spread evenly \u2014 against a uniform null this `
      + `pair reads ${fmt(p.ratio)}\u00d7. <b>Proximity is not evidence the interaction is `
      + `real:</b> across this corpus spatial co-expression separates canonical ligand\u2013`
      + `receptor pairs from decoys no better than abundance alone (AUROC 0.589 against `
      + `0.588), so this says where the pair could meet, not that it does.</p>`;
  } else {
    body += `<p class="scav">${p.n_b === 0 ? p.b + ' is detected in no cell of any of the '
      + cells + ' sections' : 'Fewer than 20 positive cells on one side in every section'}, `
      + `so no distance exists to report. The gene is present in the matrix, so this is a `
      + `floor on detection and not an absence of the molecule.</p>`;
  }
  host.innerHTML = head + body;
}
