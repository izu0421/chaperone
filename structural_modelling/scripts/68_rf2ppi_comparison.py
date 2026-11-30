"""How much does AF3 add over the RF2-PPI cascade this screen borrowed its MSAs from?

The orphan screen folds with AlphaFold3 but its alignments are RF2-PPI's own
omicMSAs (data/rf2ppi_raw/protein_omicMSAs). That deposit also ships the two
scores their cascade ran BEFORE any structure prediction:

    DCA_scores.gz   189M pairs   coevolution, computed from the same alignments
    AF_scores.gz    3.4M pairs   AF2 interaction probability, but only for what
                                 their DCA stage shortlisted plus database pairs

So the comparison is free and it is the right one to ask: a coevolution score
derived from the SAME alignments is available for 96% of this screen's pairs. If
interface PAE merely reproduces it, the folding added nothing; if they disagree,
each carries something the other does not.

TWO EVALUATIONS:

  1. ON FOSTER, where there are labels. AUROC of DCA and of AF2's published
     probability on the same 293 activating/non-activating pairs that gave AF3
     0.740 (full depth) and 0.758 (depth-matched). A head-to-head on identical
     data is the only honest way to say which is better.

  2. ON THE SCREEN, where there are none. Rank agreement between DCA and
     interface PAE over every pair with both, and whether the gate's hits are
     DCA outliers. Agreement would mean the screen could have been run without
     a GPU.

A caveat stated up front: Foster's ligands are PEPTIDES and the published scores
are keyed on whole precursor proteins, so a DCA score for receptor+precursor is
not a score for receptor+peptide. The comparison is therefore generous to the
baseline on coverage and conservative on resolution, and that is noted with the
numbers.

Usage:
    micromamba run -n structmod python -I scripts/68_rf2ppi_comparison.py
"""
from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("rf2")
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "rf2ppi_raw"


def auroc_ci(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) < 3 or len(neg) < 3:
        return (np.nan,) * 4
    r = stats.rankdata(np.concatenate([pos, neg]))
    a = (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    q1, q2 = a / (2 - a), 2 * a ** 2 / (1 + a)
    se = np.sqrt((a * (1 - a) + (len(pos) - 1) * (q1 - a ** 2)
                  + (len(neg) - 1) * (q2 - a ** 2)) / (len(pos) * len(neg)))
    return a, a - 1.96 * se, a + 1.96 * se, se


def load_pairs(path: Path, value_col: int, want: set) -> dict:
    """Only the wanted accession pairs, so 189M rows never enter memory."""
    out = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) <= value_col or "_" not in p[0]:
                continue
            a, _, b = p[0].partition("_")
            k = (a, b) if a < b else (b, a)
            if k in want:
                try:
                    out[k] = float(p[value_col])
                except ValueError:
                    continue
    return out


def main() -> None:
    gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]

    # ---------- 1. Foster, with labels ----------
    fo = pd.read_csv(ROOT / "bench" / "foster19" / "foster_pairs.csv")
    sheet = pd.read_csv("/data/yzy21/yy/space_agent/lr_atlas/bench/af3_orphan_sheet_v2.csv")
    racc = dict(zip(sheet.receptor_gene, sheet.receptor_uniprot))
    # receptor accession: prefer the screen's own map, else UniProt via the peptide file
    fo["rec_acc"] = fo.receptor.map(racc)
    fo = fo[fo.rec_acc.notna() & fo.pep_acc.notna()].copy()
    fo["key"] = [(a, b) if a < b else (b, a)
                 for a, b in zip(fo.rec_acc.astype(str), fo.pep_acc.astype(str))]
    want_f = set(fo.key)
    log.info("FOSTER: %d labelled rows with both accessions, %d distinct pairs",
             len(fo), len(want_f))

    af3 = pd.read_csv(ROOT / "results" / "foster90_scores.csv")
    af3f = pd.read_csv(ROOT / "results" / "foster_scores.csv")

    # ---------- 2. the orphan screen ----------
    s = pd.read_csv(ROOT / "results" / "v2_scores.csv")
    sh = sheet[sheet.partner_kind.eq("protein")]
    acc_of = {}
    for r in sh.itertuples():
        acc_of[(str(r.receptor_gene), str(r.partner_gene))] = (
            str(r.receptor_uniprot), str(r.partner_uniprot))
    s["key"] = [(lambda t: (t[0], t[1]) if t[0] < t[1] else (t[1], t[0]))(
        acc_of[(r.receptor, r.partner)]) if (r.receptor, r.partner) in acc_of else None
        for r in s.itertuples()]
    s = s[s.key.notna()]
    want_s = set(s.key)
    log.info("SCREEN: %d scored pairs mapped to accessions", len(s))

    want = want_f | want_s
    log.info("\nreading the deposit for %d pairs of interest ...", len(want))
    dca = load_pairs(RAW / "DCA_scores.gz", 1, want)
    af2 = load_pairs(RAW / "AF_scores.gz", 1, want)
    log.info("  DCA covers %d, published AF2 covers %d", len(dca), len(af2))

    log.info("\n" + "=" * 74)
    log.info("1. HEAD TO HEAD ON FOSTER (same labelled pairs AF3 was scored on)")
    log.info("=" * 74)
    fo["dca"] = fo.key.map(dca)
    fo["af2"] = fo.key.map(af2)
    for name, col, sign in (("DCA (coevolution)", "dca", 1),
                            ("AF2 published prob", "af2", 1)):
        g = fo[fo[col].notna()].drop_duplicates(["key", "label"])
        P, N = g[g.label.eq(1)], g[g.label.eq(0)]
        if len(P) < 3 or len(N) < 3:
            log.info("  %-22s only %d pos / %d neg covered -- cannot score",
                     name, len(P), len(N))
            continue
        a, lo, hi, _ = auroc_ci(sign * P[col], sign * N[col])
        log.info("  %-22s AUROC %.3f  (95%% CI %.3f-%.3f)  n=%d (%d pos, %d neg)",
                 name, a, lo, hi, len(g), len(P), len(N))
    for name, d_ in (("AF3 interface PAE, full depth", af3f),
                     ("AF3 interface PAE, depth-matched", af3)):
        P, N = d_[d_.label.eq(1)], d_[d_.label.eq(0)]
        a, lo, hi, _ = auroc_ci(-P.pae_min_AB, -N.pae_min_AB)
        log.info("  %-22s AUROC %.3f  (95%% CI %.3f-%.3f)  n=%d",
                 name[:22], a, lo, hi, len(d_))
    log.info("\n  NOTE: the published scores are keyed on whole precursor proteins while")
    log.info("  Foster's ligands are the processed peptides, so the baseline is being")
    log.info("  asked an easier question about a bigger molecule.")

    log.info("\n" + "=" * 74)
    log.info("2. ON THE SCREEN: does interface PAE just reproduce coevolution?")
    log.info("=" * 74)
    s["dca"] = s.key.map(dca)
    s["af2"] = s.key.map(af2)
    k = s[s.dca.notna()]
    log.info("  %d of %d scored pairs have a DCA score (%.0f%%)", len(k), len(s),
             100 * len(k) / len(s))
    if len(k) > 30:
        r, p = stats.spearmanr(k.dca, k.pae_min_AB)
        log.info("  DCA vs interface PAE: rho = %+.3f  (p = %.2g)", r, p)
        log.info("  %s", "they agree -- the fold adds little over the alignment"
                 if abs(r) > 0.3 else
                 "they are nearly independent -- the fold is measuring something else")
        hits = k[k.pae_min_AB <= gate]
        if len(hits) > 3:
            _, pu = stats.mannwhitneyu(hits.dca, k[k.pae_min_AB > gate].dca,
                                       alternative="greater")
            log.info("\n  the %d gate hits: median DCA %.1f vs %.1f for the rest "
                     "(Mann-Whitney p = %.3f)", len(hits), hits.dca.median(),
                     k[k.pae_min_AB > gate].dca.median(), pu)
            log.info("  top 10 gate hits by DCA:")
            for r_ in hits.nlargest(10, "dca").itertuples():
                log.info("    %-22s PAE %5.2f   DCA %9.1f   AF2 %s",
                         f"{r_.receptor}+{r_.partner}", r_.pae_min_AB, r_.dca,
                         f"{r_.af2:.3f}" if pd.notna(r_.af2) else "-")
    k2 = s[s.af2.notna()]
    log.info("\n  %d pairs also have a published AF2 probability", len(k2))
    if len(k2) > 30:
        r2, p2 = stats.spearmanr(k2.af2, k2.pae_min_AB)
        log.info("  AF2 prob vs interface PAE: rho = %+.3f (p = %.2g) over %d pairs",
                 r2, p2, len(k2))
    s.to_csv(ROOT / "results" / "rf2ppi_comparison.csv", index=False)
    log.info("\nwrote results/rf2ppi_comparison.csv")


if __name__ == "__main__":
    main()
