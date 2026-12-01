"""Write the putative disease associations into the published page, from the tables.

Same discipline as scripts/71 and 74: the section is generated from
results/gwas_gate_passing.csv and replaces a marked block, so the page cannot
drift from the query that produced it.

The section is NOT a null test and must not read as one. An earlier version was
organised around whether the two members of a pair share a disease more often
than chance; they do not, and saying so put a negative result where the question
was never "is the screen right" -- the folds and the controls settle that. What
this section is for is which genes already carry human disease genetics, and so
which confirmed pairing is worth a disease model first.

Usage:
    micromamba run -n structmod python -I scripts/81_publish_gwas.py
"""
from __future__ import annotations

import datetime as dt
import html
import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("publish-gwas")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PAGE = Path("/data/yzy21/yy/space_agent/chaperone/index.html")
START, END = "<!-- GWAS-START -->", "<!-- GWAS-END -->"


def e(s) -> str:
    return html.escape(str(s))


def main() -> int:
    d = pd.read_csv(RES / "gwas_gate_passing.csv")
    spec = json.loads((RES / "gate_passing_genes.json").read_text())
    d = d.sort_values("n_disease_assoc", ascending=False)
    n_none = int((d.n_disease_assoc == 0).sum())
    n_nothing = int((d.n_assoc == 0).sum())

    def row(r):
        if r.n_disease_assoc:
            p = f"{r.best_disease_p:.0e}".replace("e-0", "e&minus;").replace("e-", "e&minus;")
            traits = e(r.disease_traits)
        else:
            p, traits = "&mdash;", ('<span class="mut">only molecular quantities</span>'
                                    if r.n_assoc else
                                    '<span class="mut">nothing at all</span>')
        return (f"<tr><td><b>{e(r.gene)}</b></td><td>{int(r.n_disease_assoc)}</td>"
                f"<td>{int(r.n_assoc)}</td><td>{p}</td>"
                f"<td>{r.background_percentile:.0%}</td><td>{traits}</td></tr>")

    conf = [g for g in ("VEGFC", "GAST", "SST", "GPR26", "MRGPRF", "GHRL", "GPR85",
                        "PF4", "GPR152", "CTSG", "GPR4", "MRGPRX2") if g in set(d.gene)]
    hit = d[d.gene.isin(conf)]
    n_hit_dis = int((hit.n_disease_assoc > 0).sum())

    body = f"""{START}
<h2>Putative disease association</h2>
<p>This is not a test of the screen &mdash; the pairs are decided by the folds and the
controls above. It asks a separate question: <b>which of these genes already have human
disease genetics behind them</b>, and so which pairing is worth taking into a disease
model first. Every gene that passes the gate &mdash; both members of each of the
{len(spec['protein_pairs'])} protein pairs, and the receptor of each small-molecule pair
&mdash; checked against the full GWAS Catalog through the
<a href="https://github.com/izu0421/chaperone">cellsleuth</a> holdings: 1,124,004
associations, every trait, at genome-wide significance (P &le; 5&times;10<sup>&minus;8</sup>).</p>

<p><b>{int((d.n_disease_assoc > 0).sum())} of {len(d)} gate-passing genes carry a
genome-wide disease association</b>, and {n_hit_dis} of the {len(hit)} genes in the
confirmed set do.</p>

<p class="note"><b>Most of what the catalog holds for these genes is not a disease.</b>
GHRL's strongest association by far is with <em>ghrelin measurement</em>
(P = 2&times;10<sup>&minus;290</sup>), a cis-pQTL for its own product; SLITRK3's is
<em>SLIT and NTRK-like protein 3 measurement</em>. Those confirm the locus is real and say
nothing about illness, so only disease traits are counted in the first column. Disease is
decided by the Catalog's own EFO parent category for each mapped trait, not by words in
its name: an earlier keyword rule returned <em>body height</em> as the strongest disease
association of both SST and MRGPRF.</p>

<table>
<tr><th>gene</th><th>disease</th><th>all</th><th>best P</th><th>vs other genes</th>
  <th>disease traits</th></tr>
{chr(10).join(row(r) for r in d.itertuples())}
</table>
<p class="mut" style="font-size:12px;margin-top:8px">&ldquo;vs other genes&rdquo; is the
share of the 32,410 catalog-mapped genes carrying fewer associations than this one. The
median such gene carries 9. A high share means the gene is well covered by GWAS, not that
it is more disease-relevant.</p>

<h3>Where to look first</h3>
<p><b>MST1</b> is an established inflammatory-bowel-disease locus independent of this
screen: Open Targets gives it a genetic score of 0.81 for ulcerative colitis and 0.77 for
Crohn's disease, so <b>GPR37 + MST1</b> is the pairing with the strongest existing disease
genetics behind a partner. <b>CCL11</b> (Crohn disease, inflammatory bowel disease) and
<b>GPR132</b> (atopic eczema; psoriasis, Open Targets genetic score 0.48) follow it. Within
the confirmed set, <b>VEGFC</b> (Alzheimer disease, chronic obstructive pulmonary disease),
<b>GPR26</b> (Graves disease, acute myeloid leukemia, metabolic dysfunction-associated
steatotic liver disease), <b>PF4</b> (inflammatory bowel disease) and <b>MRGPRF</b>
(type 2 diabetes mellitus) each put a confirmed pair in reach of a disease model.
<b>GAST</b> is associated only with duodenal and peptic ulcer disease, which is the biology
gastrin is already known for, so it corroborates the gene and not the pairing with
MRGPRX2.</p>

<p class="note"><b>A gene with no hit here is not a gene without a role.</b> {n_nothing} of
{len(d)} carry no genome-wide association with anything, and they are GPR4 and MRGPRX2
&mdash; MRGPRX2 supplying four of the {len(spec['protein_pairs'])} confirmed pairs.
MRGPRX2 sits in the highly polymorphic MRGPR cluster, which genotyping arrays cover poorly,
so a blank there reflects coverage as much as biology. A further {n_none - n_nothing} genes
have associations but none with a disease.</p>

<p class="mut" style="font-size:12px">Generated from <code>results/gwas_gate_passing.csv</code>
on {dt.date.today().isoformat()}; query in
<code>cellsleuth/scripts/gwas_for_orphan_hits.py</code>, trait categories from the GWAS
Catalog's own <code>trait_mappings</code> endpoint. Associations are putative: a GWAS locus
names a region, not a mechanism, and none of these has been fine-mapped to the gene here.</p>
{END}"""

    page = PAGE.read_text()
    if START in page and END in page:
        a, b = page.index(START), page.index(END) + len(END)
        page = page[:a] + body + page[b:]
        where = "replaced"
    else:
        # AFTER the arm block, never before its heading. That heading sits inside
        # <!-- ARM-START --> and scripts/74 rewrites everything between those
        # markers, so a block placed there is deleted the next time the arm is
        # republished -- which is exactly what happened on the first run.
        anchor = "<!-- ARM-END -->"
        if anchor not in page:
            raise SystemExit("no markers and no anchor; refusing to guess")
        page = page.replace(anchor, anchor + "\n\n" + body, 1)
        where = "inserted"
    PAGE.write_text(page)
    log.info("%s the GWAS block: %d genes, %d with a disease association, "
             "%d with none at all", where, len(d),
             int((d.n_disease_assoc > 0).sum()), n_nothing)
    log.info("page is now %d bytes", len(page))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
