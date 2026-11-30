"""The v2 shortlist, with every caveat attached to the pair it applies to.

A list of pairs under the gate is not a shortlist. Everything this project has
learned since the gate was set bears on whether a given pair can be believed,
and almost all of it is per-pair rather than global:

  CONSTRUCT      740 of 1,221 mature pairs fold a molecule the cell never
                 releases, so a hit on one of those is a hit on a prohormone
                 until the product refold says otherwise
                 ([[finding_mature_construct_is_prohormone]])
  REACHABILITY   only 34% of receptor interfaces sit where a secreted partner
                 could reach them; the gate does not select for it
  GATE MEANING   precision 0.73, recall 0.50 on 293 assayed pairs, and 4 of 7
                 textbook receptor-hormone pairs FAIL the gate as their own
                 mature product, so clearing it is weak evidence and failing it
                 is weaker still
  ASSEMBLY       cutting a partner at all moves interface PAE with sd 3.14 A,
                 so no single refold loss is attributable at this n

So each row carries its status rather than a rank, and the summary counts how
many pairs are actually clean. A pair whose construct is wrong is not demoted or
removed -- it is marked PENDING, because the fold that would decide it is in the
arm now running.

Usage:
    micromamba run -n structmod python -I scripts/70_shortlist.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("shortlist")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def span(s):
    try:
        a, b = str(s).split("-")
        return int(a), int(b)
    except Exception:                                       # noqa: BLE001
        return None


def main() -> int:
    gate = json.loads((RES / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    v = pd.read_csv(RES / "v2_scores.csv")
    log.info("v2: %d pairs scored, %d under the %.2f A gate",
             len(v), int((v.pae_min_AB <= gate).sum()), gate)

    hits = v[v.pae_min_AB <= gate].copy().sort_values("pae_min_AB")

    # ---- construct status of the partner ------------------------------------
    aud = pd.read_csv(RES / "mature_span_audit.csv")
    aud["cur"], aud["right"] = aud.cur_span.map(span), aud.right_span.map(span)

    def pstatus(r):
        if r.construct != "mature":
            return "n/a"
        a = aud[aud.partner == r.partner]
        if not len(a):
            return "unknown"
        a = a.iloc[0]
        if "ambiguous" in str(a.case):
            return "undecided"
        if a.right is None:
            return "no product"
        return "correct" if a.right == a.cur else "wrong molecule"
    hits["partner_construct"] = [pstatus(r) for r in hits.itertuples()]

    # ---- can a secreted partner reach the receptor interface at all? --------
    reach = {}
    tp = RES / "v2_receptor_topology.csv"
    if tp.exists():
        t = pd.read_csv(tp)
        reach = {(r.receptor, r.partner): r.verdict for r in t.itertuples()}
    hits["reachable"] = [reach.get((r.receptor, r.partner), "not measured")
                         for r in hits.itertuples()]

    # ---- is the deciding refold already built or folded? --------------------
    arm = set()
    am = ROOT / "work" / "arm_manifest.csv"
    if am.exists():
        a = pd.read_csv(am)
        arm = {(r.receptor, r.partner) for r in a.itertuples()}
    done = set()
    lp = RES / "ligand_product_scores.csv"
    if lp.exists():
        done = {(r.receptor, r.partner) for r in pd.read_csv(lp).itertuples()}
    hits["refold"] = ["scored" if (r.receptor, r.partner) in done
                      else "in the arm" if (r.receptor, r.partner) in arm
                      else "not built" for r in hits.itertuples()]

    def verdict(r):
        if r.partner_construct in ("wrong molecule", "undecided"):
            return "PENDING construct"
        if str(r.reachable).startswith("REJECT"):
            return "REJECTED topology"
        return "CLEAN"
    hits["status"] = [verdict(r) for r in hits.itertuples()]

    out = RES / "v2_shortlist.csv"
    cols = ["receptor", "partner", "construct", "pae_min_AB", "iptm",
            "partner_construct", "reachable", "refold", "status"]
    hits[cols].to_csv(out, index=False)

    log.info("\n%s", "=" * 78)
    log.info("THE SHORTLIST: %d pairs under %.2f A", len(hits), gate)
    log.info("%s", "=" * 78)
    for s, g in hits.groupby("status"):
        log.info("  %-20s %3d", s, len(g))
    log.info("\n  by construct class:")
    for c, g in hits.groupby("construct"):
        log.info("    %-18s %3d", c, len(g))

    clean = hits[hits.status == "CLEAN"].head(30)
    log.info("\n%s\nCLEAN: construct right, interface reachable\n%s", "-" * 78, "-" * 78)
    log.info("  %-11s %-13s %6s %-16s %s", "receptor", "partner", "PAE",
             "construct", "reachable")
    for r in clean.itertuples():
        log.info("  %-11s %-13s %6.2f %-16s %s", r.receptor, r.partner,
                 r.pae_min_AB, r.construct, str(r.reachable)[:30])

    pend = hits[hits.status == "PENDING construct"]
    log.info("\n%s\nPENDING: the partner is folded as the wrong or an undecided molecule\n%s",
             "-" * 78, "-" * 78)
    log.info("  %d pairs; %d are in the arm now folding, %d already scored, %d not built",
             len(pend), int((pend.refold == "in the arm").sum()),
             int((pend.refold == "scored").sum()), int((pend.refold == "not built").sum()))
    for r in pend.head(15).itertuples():
        log.info("  %-11s %-13s %6.2f  %-15s %s", r.receptor, r.partner,
                 r.pae_min_AB, r.partner_construct, r.refold)

    log.info("\nwrote %s", out)
    log.info("\nWhat the gate means here: precision 0.73 and recall 0.50 on 293 assayed "
             "pairs,\nand 4 of 7 textbook receptor-hormone pairs fail it as their own mature "
             "product.\nClearing it is weak evidence; failing it is weaker still.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
