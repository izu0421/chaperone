"""Write the v2 shortlist into the published page, from the table and not by hand.

Every number on the chaperone page that I have had to correct was a number I
typed. The prohormone section said "472 of 1,369" for a day, which reproduced
under none of four definitions; the worst-offender examples named three
multi-product precursors. Both were hand-entered from a log.

So this generates the shortlist section from results/v2_shortlist.csv and
replaces the block between two markers. The page cannot drift from the table,
and re-running it after a re-score is the whole update.

Usage:
    micromamba run -n structmod python -I scripts/71_publish_shortlist.py
"""
from __future__ import annotations

import datetime as dt
import html
import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("publish")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PAGE = Path("/data/yzy21/yy/space_agent/chaperone/index.html")
START, END = "<!-- V2-SHORTLIST-START -->", "<!-- V2-SHORTLIST-END -->"


def e(s) -> str:
    return html.escape(str(s))


def main() -> int:
    gate = json.loads((RES / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    s = pd.read_csv(RES / "v2_shortlist.csv")
    v = pd.read_csv(RES / "v2_scores.csv")
    n_scored = len(v)
    counts = s.status.value_counts().to_dict()
    clean = s[s.status == "CLEAN"].sort_values("pae_min_AB")
    pend = s[s.status == "PENDING construct"].sort_values("pae_min_AB")
    rej = s[s.status == "REJECTED topology"]
    by_con = s.construct.value_counts().to_dict()
    stamp = dt.date.today().isoformat()

    def row(r):
        flag = ("<span class=\"mut\"> &middot; flagged substantially cytoplasmic</span>"
                if str(r.reachable).startswith("flag") else "")
        return (f"<tr><td><b>{e(r.receptor)}</b> + {e(r.partner)}{flag}</td>"
                f"<td>{r.pae_min_AB:.2f}</td><td>{e(r.construct)}</td></tr>")

    def prow(r):
        where = {"scored": "refold scored", "in the arm": "<b>folding now</b>",
                 "not built": "not built"}.get(str(r.refold), str(r.refold))
        return (f"<tr><td><b>{e(r.receptor)}</b> + {e(r.partner)}</td>"
                f"<td>{r.pae_min_AB:.2f}</td><td>{e(r.partner_construct)}</td>"
                f"<td>{where}</td></tr>")

    body = f"""{START}
<h2>The shortlist, on the completed re-screen</h2>
<p>All {n_scored:,} pairs are folded as the molecule that exists and scored.
<b>{len(s)} clear the {gate:.2f} &#8491; gate</b>, and they do not all mean the same thing,
so each carries the status of the thing most likely to be wrong with it.</p>
<table>
<tr><th>status</th><th>n</th><th>what it means</th></tr>
<tr><td><b>clean</b></td><td>{counts.get('CLEAN', 0)}</td>
  <td>the partner is folded as a molecule the cell makes, and the receptor interface is
  somewhere it could reach</td></tr>
<tr><td><b>pending construct</b></td><td>{counts.get('PENDING construct', 0)}</td>
  <td>the partner is a prohormone or an undecided precursor, so the hit is on a molecule
  the cell never releases until the product refold says otherwise</td></tr>
<tr><td><b>rejected on topology</b></td><td>{counts.get('REJECTED topology', 0)}</td>
  <td>the interface sits where a secreted partner has no route to</td></tr>
</table>
<p style="margin-top:14px">By construct: {', '.join(f'{k} {v}' for k, v in
    sorted(by_con.items(), key=lambda kv: -kv[1]))}.
<b>{by_con.get('ectodomain', 0)} are ectodomain folds</b> &mdash; a membrane partner cut to
the part that faces out. Those are the pairs the first screen could not have found, because
it folded the whole protein including the half that sits in the cytosol.</p>

<h3>Clean: {len(clean)} pairs</h3>
<table>
<tr><th>pair</th><th>interface PAE</th><th>construct</th></tr>
{chr(10).join(row(r) for r in clean.itertuples())}
</table>

<h3>Pending the construct: {len(pend)} pairs</h3>
<p>Every candidate this page has ever discussed is in here. Each has a partner folded as a
prohormone or an undecided precursor, which is the single largest source of false positives
found in this screen.</p>
<table>
<tr><th>pair</th><th>interface PAE</th><th>partner construct</th><th>refold</th></tr>
{chr(10).join(prow(r) for r in pend.itertuples())}
</table>

<p class="note"><b>What clearing this gate is worth.</b> Precision 0.73 and recall 0.50 on
293 assayed pairs, so about one admitted pair in four is wrong and half the real ones never
appear at all. And four of the seven textbook receptor&ndash;hormone pairs <em>fail</em> this
same gate when folded as their own mature product, which is why the
{counts.get('REJECTED topology', 0)} topology rejections are flagged and not buried: an
earlier version of that rule was measured to reject 61% of real binders. Nothing in this list
has experimental support of any kind.</p>
<p class="mut" style="font-size:12px">Generated from
<code>results/v2_shortlist.csv</code> on {stamp}; the page cannot drift from the table.</p>
{END}"""

    page = PAGE.read_text()
    if START in page and END in page:
        a, b = page.index(START), page.index(END) + len(END)
        page = page[:a] + body + page[b:]
        where = "replaced"
    else:
        anchor = '<h2>The screen re-run on molecules that exist</h2>'
        if anchor not in page:
            raise SystemExit("no anchor and no markers; refusing to guess where to put it")
        page = page.replace(anchor, body + "\n\n" + anchor)
        where = "inserted"
    PAGE.write_text(page)
    log.info("%s the shortlist block in %s", where, PAGE)
    log.info("  %d pairs: %s", len(s),
             ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    log.info("  page is now %d bytes", len(page))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
