"""Candidates for chaperone: every pair either engine calls positive.

AlphaFold3 and RoseTTAFold2-PPI disagree on this screen, and the disagreement
is the reason to take the union rather than the intersection. AF3 is the only
thing behind the existing shortlist -- the gate is fitted on its interface PAE,
the construct arm compares its folds with each other, the topology veto reads
its structures -- so a pair it misses is invisible to all of that. RF2-PPI
shares none of it: no structure, just an interaction probability from a paired
alignment.

Taking the union costs evidence review on pairs one engine dislikes, which is
cheap. Taking the intersection would discard precisely the pairs that test
whether either engine is right.

Thresholds, both calibrated and neither invented here:

  AF3        interface PAE <= results/protein_thresholds.json gate (3.76 A),
             fitted on the published benchmark at a 2.6% decoy rate
  RF2-PPI    probability above the 95th centile of arm D's 2,000 decoys,
             which is the same benchmark's negatives scored by this engine

Usage:
    micromamba run -n structmod python -I scripts/84_build_union_candidates.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("union")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "chaperone_union_candidates.csv"


def main() -> int:
    gate = json.loads((RES / "protein_thresholds.json").read_text())["gate"]["pae_min_AB_max"]
    lab = pd.read_csv(RES / "armD_scores_labelled.csv")
    cut = float(lab[lab.y == 0].prob.quantile(0.95))

    v = pd.read_csv(RES / "v2_scores.csv")
    rf = pd.read_csv(RES / "rf2ppi_screen.csv")[
        ["receptor", "partner", "prob"]].rename(columns={"prob": "rf2ppi_prob"})
    d = v.merge(rf, on=["receptor", "partner"], how="left")
    log.info("%d screen pairs, RF2-PPI scored for %d", len(d), int(d.rf2ppi_prob.notna().sum()))

    d["af3_pos"] = d.pae_min_AB <= gate
    d["rf2_pos"] = d.rf2ppi_prob > cut
    d["either"] = d.af3_pos | d.rf2_pos.fillna(False)
    d["called_by"] = [
        "both" if a and r else "AF3 only" if a else "RF2-PPI only" if r else ""
        for a, r in zip(d.af3_pos, d.rf2_pos.fillna(False))]

    log.info("\nAF3 gate (interface PAE <= %.2f A):        %d", gate, int(d.af3_pos.sum()))
    log.info("RF2-PPI above the decoy 95th (%.3f):       %d", cut, int(d.rf2_pos.sum()))
    log.info("  both:          %d", int((d.called_by == "both").sum()))
    log.info("  AF3 only:      %d", int((d.called_by == "AF3 only").sum()))
    log.info("  RF2-PPI only:  %d", int((d.called_by == "RF2-PPI only").sum()))
    log.info("  UNION:         %d", int(d.either.sum()))

    u = d[d.either].copy().sort_values("rf2ppi_prob", ascending=False)
    out = pd.DataFrame({
        "protein_a": u.partner, "protein_b": u.receptor,
        "iptm": u.iptm, "ptm": u.ptm, "pae_interaction": u.pae_min_AB,
        "kind": "protein",
        "rf2ppi_prob": u.rf2ppi_prob, "called_by": u.called_by,
        "construct": u.construct, "n_contact": u.n_contact,
        "min_sep_A": u.min_sep, "iface_plddt": u.iface_plddt,
        "source_shortlist": "af3_rf2ppi_union",
    })
    out.to_csv(OUT, index=False)
    log.info("\nwrote %s  (%d candidates)", OUT.name, len(out))
    log.info("\nthe RF2-PPI-only calls, which AF3's gate never saw:")
    r = u[u.called_by == "RF2-PPI only"].head(20)
    for x in r.itertuples():
        log.info("   %-9s %-10s  RF2-PPI %.3f   AF3 interface PAE %.2f A",
                 x.receptor, x.partner, x.rf2ppi_prob, x.pae_min_AB)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
