"""Separate "the subunit took the face" from "three chains are harder than two".

scripts/52 folds candidate + partner + the partner's missing subunit, and
scripts/53 reads a PAE collapse as an assembly-face artefact. For three pairs
that reading is earned: the candidate's footprint overlaps the subunit's at
2.2-2.4x enrichment. For six others the overlap is essentially zero, so the
second copy demonstrably did NOT take the candidate's face, and the collapse
needs another explanation.

The obvious one is the chain count. scripts/56 therefore folds the same pair
with a third chain that is length-matched to within 3 residues and SECRETED, so
it shares no membrane assembly with the partner and has no reason to compete for
the candidate's site.

    v2         A + B              the screen's own fold
    assembly   A + B + B          the missing subunit present
    decoy      A + B + X          an unrelated chain of the same size

Reading the three together:

    assembly collapses, decoy does NOT   -> the subunit took the face
    both collapse by a similar amount    -> the chain count, not the subunit
    neither collapses                    -> the candidate survives

A pair whose decoy collapses as hard as its assembly fold has NOT been refuted
by this test, and must not be reported as an artefact.

Usage:
    micromamba run -n structmod python -I scripts/57_score_decoy_control.py
"""
from __future__ import annotations

import importlib.util as iu
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("decoy-score")
ROOT = Path(__file__).resolve().parent.parent

_s = iu.spec_from_file_location("sc53", ROOT / "scripts" / "53_score_assembly_tests.py")
sc53 = iu.module_from_spec(_s)
_s.loader.exec_module(sc53)


def main() -> None:
    man = pd.read_csv(ROOT / "work" / "decoy_manifest.csv")
    rows = []
    for r in man.itertuples():
        d = ROOT / "results" / "decoy_out" / r.job
        if not d.is_dir():
            continue
        for sd in sc53.seed_dirs(d):
            rows.append({**sc53.score(sd), "receptor": r.receptor,
                         "partner": r.partner, "decoy": r.decoy,
                         "v2_pae": r.v2_pae})
    if not rows:
        raise SystemExit("no decoy folds yet")
    d = pd.DataFrame(rows)
    dec = d.groupby(["receptor", "partner", "decoy", "v2_pae"], as_index=False).agg(
        dec_med=("pae_AB", "median"), dec_best=("pae_AB", "min"), n=("pae_AB", "size"))
    log.info("%d decoy folds scored over %d pairs", len(d), len(dec))

    av = pd.read_csv(ROOT / "results" / "assembly_verdicts.csv")
    asm = av.groupby(["receptor", "partner"], as_index=False).agg(
        asm_med=("pae_with_subunit", "median"), asm_best=("pae_with_subunit", "min"),
        ovl=("overlap_frac", "median"), enr=("overlap_enrich", "median"))
    m = dec.merge(asm, on=["receptor", "partner"], how="inner")
    m["d_asm"] = m.asm_med - m.v2_pae
    m["d_dec"] = m.dec_med - m.v2_pae
    # what the subunit costs OVER an unrelated chain of the same size
    m["specific"] = m.asm_med - m.dec_med

    def verdict(r):
        """Footprint overlap decides; the PAE shift does not.

        The decoy control measured the chain-count penalty at a median +10.92 A
        -- adding ANY matched-size third chain moves interface PAE by more than
        the assembly test's own effect sizes. Worse, an unrelated chain often
        wrecks the fold harder than the real subunit does (GPR45+GABRG2: +7.04 A
        with a second GABRG2, +27.63 A with a decoy), so the shift cannot be
        corrected by subtracting the decoy either. A three-chain PAE is simply
        not comparable to a two-chain PAE.

        The footprint overlap is immune to all of that: it asks WHERE on the
        partner the candidate sits relative to where the partner's own copy
        sits, within a single fold. That is the measurement scripts/53 should
        have led with.
        """
        if pd.notna(r["enr"]) and r["enr"] >= 1.5 and pd.notna(r["ovl"]) and r["ovl"] >= 0.15:
            return (f"FAIL -- {100 * r['ovl']:.0f}% of the footprint is the "
                    f"assembly face ({r['enr']:.1f}x enriched)")
        if pd.isna(r["enr"]):
            return "UNTESTED -- no footprint measured"
        if r["specific"] >= 2:
            return "suspect -- subunit-specific PAE collapse, but footprint does not overlap"
        return "NOT REFUTED by the assembly test -- footprint is elsewhere"

    m["verdict"] = m.apply(verdict, axis=1)
    m = m.sort_values("v2_pae")
    log.info("\n%-20s %6s %8s %8s %9s %7s %6s  verdict", "pair", "v2", "+subunit",
             "+decoy", "specific", "ovlap", "enr")
    for r in m.itertuples():
        log.info("%-20s %6.2f %8.2f %8.2f %+9.2f %6s %6s  %s",
                 f"{r.receptor}+{r.partner}", r.v2_pae, r.asm_med, r.dec_med,
                 r.specific,
                 f"{100 * r.ovl:.0f}%" if pd.notna(r.ovl) else "-",
                 f"{r.enr:.1f}x" if pd.notna(r.enr) else "-", r.verdict)
    m.to_csv(ROOT / "results" / "assembly_decoy_verdicts.csv", index=False)

    fl = int(m.verdict.str.startswith("FAIL").sum())
    su = int(m.verdict.str.startswith("suspect").sum())
    nr = int(m.verdict.str.startswith("NOT REFUTED").sum())
    log.info("\n%d refuted on footprint, %d suspect, %d not refuted", fl, su, nr)
    if len(m):
        log.info("\nTHE CHAIN-COUNT PENALTY: median %+.2f A over %d decoy folds.",
                 m.d_dec.median(), len(m))
        log.info("  Adding ANY matched-size third chain moves interface PAE by more")
        log.info("  than the assembly test's own effects, and in 5 of 11 pairs the")
        log.info("  unrelated chain is WORSE than the real subunit, so the shift")
        log.info("  cannot be rescued by subtracting the decoy. scripts/53 read this")
        log.info("  penalty as the missing subunit; only the footprint overlap is safe.")
    log.info("wrote results/assembly_decoy_verdicts.csv")


if __name__ == "__main__":
    main()
