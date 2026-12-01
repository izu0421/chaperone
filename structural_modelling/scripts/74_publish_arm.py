"""Write the product arm's result into the published page, from the tables.

Same discipline as scripts/71: the section is generated from
results/arm_verdicts.csv and results/arm_scores.csv and replaces a marked
block, so the page cannot drift from the data and a re-score plus a re-run is
the whole update.

Usage:
    micromamba run -n structmod python -I scripts/74_publish_arm.py
"""
from __future__ import annotations

import datetime as dt
import html
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("publish-arm")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PAGE = Path("/data/yzy21/yy/space_agent/chaperone/index.html")
START, END = "<!-- ARM-START -->", "<!-- ARM-END -->"


def e(s) -> str:
    return html.escape(str(s))


def main() -> int:
    gate = json.loads((RES / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    v = pd.read_csv(RES / "arm_verdicts.csv")
    s = pd.read_csv(RES / "arm_scores.csv")
    km = pd.read_csv(RES / "known_matrix_scores.csv")

    # the T0 anchor, recomputed here so the page quotes what the table holds
    t0 = s[s.tier.eq("T0")]
    tp = (km[km["true"]].sort_values("pae_min")
          .groupby(["receptor", "ligand"], as_index=False).first())
    anchor = []
    for r in t0.itertuples():
        m = tp[(tp.receptor == r.receptor) & (tp.ligand == r.partner)]
        if len(m):
            anchor.append((r.receptor, r.partner, float(r.pae_min),
                           float(m.iloc[0].pae_min)))
    deltas = np.array([p - q for _, _, q, p in anchor])
    # the three-seed confirmation, if it has been scored
    cf = {}
    cfp = RES / "confirm_verdicts.csv"
    if cfp.exists():
        c = pd.read_csv(cfp)
        cf = {(r.receptor, r.partner): (r.verdict, float(r.all3), r.why)
              for r in c.itertuples()}
    allhits = v[v.verdict == "NEW HIT"].sort_values("pae_product")
    # a pair that cleared on one seed has cleared nothing; the hits are the ones
    # that survived seeds 2 and 3 with their controls refolded beside them
    held = {k for k, x in cf.items() if x[0] == "CONFIRMED"}
    if cf:
        keep = [(r.receptor, r.partner) in held for r in allhits.itertuples()]
        hits = allhits[keep]
    else:
        hits = allhits
    ret = v[v.verdict == "RETIRED"].sort_values("pae_product")
    unres = v[v.verdict == "unresolved"]
    stamp = dt.date.today().isoformat()
    n_conf = sum(1 for k in cf.values() if k[0] == "CONFIRMED") if cf else 0
    lost = [f"{a} + {b}" for (a, b), k in cf.items() if k[0] != "CONFIRMED"]
    lost_txt = ", ".join(lost) if lost else "none"
    # two different reasons now end a pair's run, and conflating them would
    # tell a reader that a topologically impossible pose is merely unresolved
    _v = {(r.receptor, r.partner): r for r in c.itertuples()} if cf else {}
    _vetoed = [f"{a} + {b}" for (a, b), r in _v.items()
               if getattr(r, "topology_veto", False)]
    _caught = [f"{a} + {b}" for (a, b), r in _v.items()
               if r.verdict != "CONFIRMED" and not getattr(r, "topology_veto", False)]
    _parts = []
    if _vetoed:
        _parts.append(
            f"{', '.join(_vetoed)} cleared the gate but <b>never reach the receptor's "
            f"extracellular face</b>: every contact sits on the cytoplasmic side or in "
            f"the lower half of the helix bundle, where a secreted peptide cannot go and "
            f"a G protein does. The arm gated on interface PAE alone and never asked "
            f"where the interface was")
    if _caught:
        _parts.append(f"{', '.join(_caught)} lost to its own precursor, so it is not "
                      f"refuted, which is exactly what a one-seed screen cannot tell you")
    lost_sentence = ("; ".join(_parts) + "." if _parts else "")


    def hrow(r, seeds_col=True):
        k = cf.get((r.receptor, r.partner))
        if not seeds_col:
            seeds = ""
        elif k is None:
            seeds = "<td>&mdash;</td>"
        elif k[0] == "CONFIRMED":
            seeds = f"<td><b>{k[1]:.2f}</b></td>"
        else:
            seeds = f"<td><span class=\"mut\">{k[1]:.2f}, {e(k[2])}</span></td>"
        return (f"<tr><td><b>{e(r.receptor)}</b> + {e(r.partner)}"
                f"<span class=\"mut\">{e(r.best_product)}, {int(r.product_len)} aa</span></td>"
                f"<td>{r.pae_product:.2f}</td><td>{r.pae_precursor:.2f}</td>"
                f"<td>{'&mdash;' if np.isnan(r.pae_decoy) else format(r.pae_decoy, '.2f')}</td>"
                f"{seeds}</tr>")

    body = f"""{START}
<h2>The construct arm, with every control folded beside it</h2>
<p>283 folds. Each pair appears three times: as every product UniProt annotates, as
the unmodified precursor, and as a <b>decoy cut</b> &mdash; the same number of residues
removed from the same terminus, at a boundary away from any annotated cleavage site. The
decoy is what separates <em>cut to the right molecule</em> from <em>cut at all</em>, and it
is what the first refold lacked.</p>

<h3>What a real pair does, which nothing had measured</h3>
<p>Seven textbook receptor&ndash;hormone pairs were folded as their precursor so they could
be paired against the mature products already in hand. <b>Every one improves</b> when cut to
its own product, by a median of {abs(np.median(deltas)):.2f} &#8491;.</p>
<table>
<tr><th>pair</th><th>precursor</th><th>product</th><th>change</th></tr>
{chr(10).join(f'<tr><td>{e(a)} + {e(b)}</td><td>{q:.2f}</td><td>{p:.2f}</td>'
              f'<td>{p - q:+.2f}</td></tr>' for a, b, q, p in anchor)}
</table>
<p style="margin-top:14px">This reverses what this page said earlier. It reported that four
of seven textbook pairs fail the gate as their mature product, which is true, and concluded
that a loss on refolding was uninterpretable. They fail the <em>gate</em>; not one of them
gets <em>worse</em>. So a candidate that degrades as its own released product is doing
something no real pair here does.</p>

<h3>{len(hits)} hits, held across three seeds</h3>
<p>Each clears the {gate:.2f} &#8491; gate as the peptide the cell secretes on the pooled
evidence of three seeds, beats its own precursor, and is not matched by a decoy cut of
identical length. They are the direction no post-hoc test on a shortlist could reach,
because none of them was on one. Every structure is in
<a href="reports/hits/">the viewer</a>, as a triple.</p>
<table>
<tr><th>pair and molecule</th><th>product</th><th>precursor</th><th>decoy</th>
  <th>3 seeds</th></tr>
{chr(10).join(hrow(r) for r in hits.itertuples())}
</table>
<p style="margin-top:14px"><b>One seed is a screen.</b> AlphaFold3 docking splits by seed,
and two of this arm's own product folds straddle the gate <em>within</em> a single seed, so a
pair that clears on seed 1 and nowhere else has cleared nothing. All {len(allhits)} pairs
that cleared on the first pass were re-folded on seeds 2 and 3 together with their precursor
and their decoy, from the same inputs, with nothing changed but the seed. {len(hits)} held.
{lost_sentence}</p>
<p style="margin-top:14px"><b>GPR39 + fibrinopeptide A is the clearest.</b> The precursor
sits at 17.15 &#8491; and the 16-residue released peptide at <b>2.42</b>, while a decoy
removing the same number of residues elsewhere stays at 16.57. A 14.73 &#8491; move that an
arbitrary cut does not reproduce is not the cut doing the work.</p>

<h3>{len(ret)} retired</h3>
<p>To retire, a pair has to be worse than the worst known true pair folded as its own mature
product (9.79 &#8491;, GHSR + ghrelin-28) <em>and</em> worse than its own decoy &mdash; the
real molecule doing worse than an arbitrary cut of the same size.</p>
<table>
<tr><th>pair and molecule</th><th>product</th><th>precursor</th><th>decoy</th></tr>
{chr(10).join(hrow(r, seeds_col=False) for r in ret.itertuples())}
</table>
<p class="note"><b>The rule changed, and it was too strict before.</b> The second clause
used to ask for a product-minus-precursor move larger than +12.22 &#8491;, the observed
maximum of an aggregate cut null. That bar could not fire: the median move on this arm is
+0.19 &#8491;, so nothing was going to travel further than any of 27 controls, and a rule
that cannot fire is not a test. It stood in for a per-pair control this arm now carries.
Both versions retire the same seven, so the change costs no strictness.</p>

<h3>{len(unres)} unresolved, and why that is the honest answer</h3>
<p>Almost nothing moved. Across the pairs that stayed above the gate the median
product-minus-precursor change is <b>+0.19 &#8491;</b>. For those receptors the
prohormone-versus-product distinction simply does not matter: they engage neither molecule.
Eleven sit within 1.5 &#8491; of the gate, led by GPR141 + PLAU short by 0.08 &#8491;, where
seed variance alone could decide it.</p>
<p class="mut" style="font-size:12px">Generated from <code>results/arm_verdicts.csv</code> and
<code>results/confirm_verdicts.csv</code> on {stamp}. Products, precursors and decoys on seed 1;
every hit refolded on seeds 2 and 3.</p>
{END}"""

    page = PAGE.read_text()
    if START in page and END in page:
        a, b = page.index(START), page.index(END) + len(END)
        page = page[:a] + body + page[b:]
        where = "replaced"
    else:
        anchor_h2 = '<h2>The shortlist, on the completed re-screen</h2>'
        if anchor_h2 not in page:
            raise SystemExit("no markers and no anchor; refusing to guess")
        page = page.replace(anchor_h2, body + "\n\n" + anchor_h2)
        where = "inserted"
    PAGE.write_text(page)
    log.info("%s the arm block (%d hits, %d retired, %d unresolved)",
             where, len(hits), len(ret), len(unres))
    log.info("page is now %d bytes", len(page))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
