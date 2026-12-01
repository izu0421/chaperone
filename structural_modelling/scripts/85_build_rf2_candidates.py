"""Chaperone candidates for the pairs RF2-PPI calls and AlphaFold3 does not.

The screen's shortlist rests entirely on AF3: the gate is fitted on its
interface PAE, the construct arm compares its folds, the topology veto reads
its structures. A pair AF3 misses is invisible to all of it, so a second engine
earns its place only by contributing pairs the first never proposed.

RF2-PPI's raw probability cannot be thresholded directly here. Over the 4,769
screen pairs it correlates with PARTNER LENGTH at rho +0.511: the shortest
quintile has a median probability of 0.019 and the longest 0.195, so a flat cut
selects large proteins. The call is therefore the top 5% WITHIN each length
decile, which leaves length correlated at +0.003.

What this file is NOT: an enriched set. 5% per decile is 5% by construction,
so ~243 calls is exactly the chance expectation, and RF2-PPI shows no
concordance with AF3 on this screen to borrow credibility from -- the two
agree on 2 pairs where chance predicts 3.8. These go to the evidence layer
because evidence, not the engine, is what can separate them.

Columns follow data/candidates_protein_pae_new.csv so the agent sees the same
fields it saw for the AF3 arm, plus the RF2-PPI numbers that selected them.

Usage:
    micromamba run -n structmod python -I scripts/85_build_rf2_candidates.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("rf2-candidates")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
LR = Path("/data/yzy21/yy/space_agent/lr_atlas")
OUT = Path("/data/yzy21/yy/space_agent/chaperone/data/candidates_rf2ppi.csv")


def main() -> int:
    gate = json.loads((RES / "protein_thresholds.json").read_text())["gate"]["pae_min_AB_max"]
    d = pd.read_csv(RES / "rf2ppi_screen.csv")
    pose = pd.read_csv(RES / "orphan_pose.csv")[["receptor", "partner", "bsa", "buried_fraction"]]
    sheet = pd.read_csv(LR / "bench/af3_orphan_sheet_v2.csv")[
        ["receptor_gene", "partner_gene", "p_twoway"]].rename(
        columns={"receptor_gene": "receptor", "partner_gene": "partner"})

    v = pd.read_csv(RES / "v2_scores.csv")
    # the breadth control: a partner confident against many receptors is
    # promiscuous, and the agent is told how many it was tested against
    breadth = (v.assign(conf=v.pae_min_AB <= gate)
               .groupby("partner")
               .agg(tested=("receptor", "nunique"), confident=("conf", "sum"))
               .reset_index())

    sel = d[d.rf2_adj & ~d.under_gate].copy()
    log.info("%d length-adjusted RF2-PPI calls, %d of them NOT under the AF3 gate",
             int(d.rf2_adj.sum()), len(sel))

    # rf2ppi_screen.csv carries only what the RF2-PPI run needed; the geometry
    # the agent is shown comes from the AF3 scoring table
    sel = sel.merge(
        v[["receptor", "partner", "n_contact", "min_sep", "iface_plddt", "ptm"]]
        .drop_duplicates(["receptor", "partner"]), on=["receptor", "partner"], how="left")
    sel = (sel.merge(pose.drop_duplicates(["receptor", "partner"]),
                     on=["receptor", "partner"], how="left")
              .merge(sheet.drop_duplicates(["receptor", "partner"]),
                     on=["receptor", "partner"], how="left")
              .merge(breadth, on="partner", how="left"))
    sel["tokens"] = sel.partner_len.fillna(0) + 350      # receptor ~350 aa

    out = pd.DataFrame({
        "protein_a": sel.partner, "protein_b": sel.receptor, "kind": "protein",
        "iptm": sel.iptm.round(3), "pae_interaction": sel.pae_min_AB.round(2),
        "bsa_A2": sel.bsa.round(0), "n_contact": sel.n_contact,
        "min_sep_A": sel.min_sep.round(2), "iface_plddt": sel.iface_plddt.round(1),
        "complex_tokens": sel.tokens.astype(int), "p_twoway": sel.p_twoway,
        "partner_receptors_tested": sel.tested,
        "partner_receptors_confident": sel.confident,
        "partner_breadth_threshold": (
            f"RF2-PPI probability in the top 5% of its partner-length decile; "
            f"AlphaFold3 interface PAE is ABOVE the {gate} A gate for every pair here"),
        "source_shortlist": "rf2ppi_length_adjusted_2026-11-30",
        "rf2ppi_prob": sel.prob.round(3),
        "rf2ppi_decile_pct": (100 * sel.bin_pct).round(1),
        "partner_len": sel.partner_len,
    }).sort_values("rf2ppi_prob", ascending=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    log.info("wrote %s with %d candidates", OUT, len(out))
    log.info("\n  AF3 interface PAE over these: median %.1f A, best %.1f A (gate is %.2f)",
             sel.pae_min_AB.median(), sel.pae_min_AB.min(), gate)
    log.info("  RF2-PPI probability: median %.3f, max %.3f",
             sel.prob.median(), sel.prob.max())
    log.info("  distinct receptors %d, distinct partners %d",
             sel.receptor.nunique(), sel.partner.nunique())
    log.info("\n  top 6:")
    for x in out.head(6).itertuples():
        log.info("    %-9s + %-10s RF2-PPI %.3f   AF3 PAE %.1f A",
                 x.protein_b, x.protein_a, x.rf2ppi_prob, x.pae_interaction)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
