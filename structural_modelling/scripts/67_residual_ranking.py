"""Rank pairs by how much better they do than their receptor and ligand predict.

WHY. A known-answer matrix (scripts/65/66: 14 receptors x 5 peptides, one arm,
one pass) decomposed interface PAE into three parts:

    receptor identity   spans 5.4 A   (NMUR2 -0.89 ... NTRK2 +4.49)
    ligand identity     spans 6.7 A   (spexin-1 -0.74 ... NT-4 +6.00)
    BEING THE REAL PAIR       0.67 A   (p = 0.0061)

The binding signal is real and is an order of magnitude smaller than the two
nuisance effects. So a list ranked on raw PAE is ranked mostly on which receptor
and which ligand a pair contains. That is why an orphan appeared to beat a true
receptor across arms, and why a fixed gate is precise and insensitive.

THE FIX. Both nuisance effects are estimable from the screen's own data: every
receptor is folded against many partners and most partners against several
receptors. Median polish gives an additive receptor effect and partner effect;
what is left is the pairing.

WHAT THIS CANNOT DO. A partner folded against ONE receptor has no estimable
partner effect -- its residual would be forced to zero by construction, which
would read as "exactly average" rather than "unknown". Such pairs are reported
separately and never ranked against pairs that have support. Minimum support is
stated, not silently assumed.

Usage:
    micromamba run -n structmod python -I scripts/67_residual_ranking.py
"""
from __future__ import annotations

import argparse
import importlib.util as iu
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("resid")
ROOT = Path(__file__).resolve().parent.parent

_fr = iu.spec_from_file_location("fr", ROOT / "scripts" / "_freshness.py")
freshness = iu.module_from_spec(_fr)
_fr.loader.exec_module(freshness)


def median_polish(df, value, row, col, n_iter=25, min_row=10, min_col=3):
    """Additive row and column effects by median polish on a SPARSE table.

    Effects are estimated only from margins with enough support; a margin below
    threshold gets effect 0 and is flagged, because an effect fitted from one
    observation is that observation.
    """
    rc = df.groupby(row)[value].size()
    cc = df.groupby(col)[value].size()
    ok_r = set(rc[rc >= min_row].index)
    ok_c = set(cc[cc >= min_col].index)
    d = df.copy()
    grand = d[value].median()
    d["_r"] = d[value] - grand
    reff = {r: 0.0 for r in rc.index}
    ceff = {c: 0.0 for c in cc.index}
    for _ in range(n_iter):
        m = d[d[row].isin(ok_r)].groupby(row)["_r"].median()
        for r, v in m.items():
            reff[r] += v
        d["_r"] -= d[row].map(lambda x: m.get(x, 0.0))
        m2 = d[d[col].isin(ok_c)].groupby(col)["_r"].median()
        for c, v in m2.items():
            ceff[c] += v
        d["_r"] -= d[col].map(lambda x: m2.get(x, 0.0))
    d["resid"] = d["_r"]
    d["rec_eff"] = d[row].map(reff)
    d["par_eff"] = d[col].map(ceff)
    d["supported"] = d[row].isin(ok_r) & d[col].isin(ok_c)
    return d.drop(columns="_r"), grand, reff, ceff, ok_r, ok_c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-partners", type=int, default=10,
                    help="partners a receptor needs before its effect is fitted")
    ap.add_argument("--min-receptors", type=int, default=3,
                    help="receptors a partner needs before its effect is fitted")
    ap.add_argument("--allow-stale", action="store_true")
    a = ap.parse_args()
    sc = ROOT / "results" / "v2_scores.csv"
    freshness.require_current(sc, ROOT / "results" / "v2_out", allow_stale=a.allow_stale)
    s = pd.read_csv(sc)
    s = s[s.pae_min_AB.notna()].copy()
    gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]

    d, grand, reff, ceff, ok_r, ok_c = median_polish(
        s, "pae_min_AB", "receptor", "partner",
        min_row=a.min_partners, min_col=a.min_receptors)
    log.info("%d pairs, %d receptors, %d partners; grand median %.2f A",
             len(d), s.receptor.nunique(), s.partner.nunique(), grand)
    log.info("  receptor effects fitted for %d of %d (>= %d partners each)",
             len(ok_r), s.receptor.nunique(), a.min_partners)
    log.info("  partner effects fitted for %d of %d (>= %d receptors each)",
             len(ok_c), s.partner.nunique(), a.min_receptors)
    sup = d[d.supported]
    log.info("  %d of %d pairs have BOTH effects estimable (%.0f%%); the rest are "
             "reported but never ranked", len(sup), len(d), 100 * len(sup) / len(d))

    re_s = pd.Series(reff).reindex(sorted(ok_r))
    ce_s = pd.Series(ceff).reindex(sorted(ok_c))
    log.info("\nHOW BIG ARE THE NUISANCE EFFECTS IN THIS SCREEN?")
    log.info("  receptor effect: %.2f to %+.2f A  (span %.2f)",
             re_s.min(), re_s.max(), re_s.max() - re_s.min())
    log.info("  partner  effect: %.2f to %+.2f A  (span %.2f)",
             ce_s.min(), ce_s.max(), ce_s.max() - ce_s.min())
    log.info("  the known-answer matrix put the PAIRING effect at 0.67 A, so a raw")
    log.info("  ranking is dominated by identity unless these are removed.")
    log.info("\n  receptors that dock anything well (lowest effect):")
    for r, v in re_s.nsmallest(8).items():
        log.info("    %-12s %+6.2f A  over %d partners", r, v,
                 int((d.receptor == r).sum()))
    log.info("  receptors that dock nothing well:")
    for r, v in re_s.nlargest(4).items():
        log.info("    %-12s %+6.2f A  over %d partners", r, v,
                 int((d.receptor == r).sum()))

    log.info("\nTHE TWO RANKINGS, top 20")
    raw = set(d.nsmallest(20, "pae_min_AB").apply(
        lambda r: (r.receptor, r.partner), axis=1))
    res = set(sup.nsmallest(20, "resid").apply(
        lambda r: (r.receptor, r.partner), axis=1))
    log.info("  %d of 20 pairs appear in both; the residual ranking replaces %d",
             len(raw & res), len(raw - res))
    log.info("\n  %-22s %7s %9s %9s %8s", "pair", "PAE", "rec eff", "par eff", "resid")
    for r in sup.nsmallest(20, "resid").itertuples():
        mark = " <- also top-20 raw" if (r.receptor, r.partner) in raw else ""
        log.info("  %-22s %7.2f %+9.2f %+9.2f %+8.2f%s",
                 f"{r.receptor}+{r.partner}", r.pae_min_AB, r.rec_eff, r.par_eff,
                 r.resid, mark)
    log.info("\n  pairs the RAW ranking had that the residual drops:")
    for rec, par in sorted(raw - res):
        row = d[(d.receptor == rec) & (d.partner == par)]
        if not len(row):
            continue
        row = row.iloc[0]
        why = ("receptor docks anything" if row.rec_eff < -1 else
               "partner docks anywhere" if row.par_eff < -1 else "below support")
        log.info("    %-22s PAE %5.2f  rec %+5.2f  par %+5.2f  -> %s",
                 f"{rec}+{par}", row.pae_min_AB, row.rec_eff, row.par_eff, why)
    out = ROOT / "results" / "v2_residual_ranking.csv"
    d.to_csv(out, index=False)
    freshness.stamp(out, ROOT / "results" / "v2_out", n_pairs=len(d))
    log.info("\nwrote %s", out.name)


if __name__ == "__main__":
    main()
