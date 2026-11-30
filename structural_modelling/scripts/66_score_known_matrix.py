"""Does interface PAE discriminate in the regime the screen actually runs in?

Every known peptide against every known receptor. The diagonal is 9 true pairs,
the rest are 28 negatives matched on construct, alignment convention, receptor
class and peptide.

TWO QUESTIONS, and the second is the one that matters:

  1. POOLED AUROC over the 37 cells, with the Hanley-McNeil interval and the
     detection floor this n supports. A pooled number mixes comparisons nobody
     makes, so it is reported first and trusted least.

  2. PER PEPTIDE, does its true receptor rank FIRST among seven? That is the
     deorphanisation task. The Foster calibration put this at 58% per receptor
     -- but on full-length constructs with alignments a median 7,905 rows deep,
     while this arm runs sliced products on 38-238 rows, which is the screen's
     own regime.

The gate's recall is reported too: a threshold that admits 3 of 8 textbook pairs
is not a threshold, whatever its precision on some other distribution.

Usage:
    micromamba run -n structmod python -I scripts/66_score_known_matrix.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("matrix-score")
ROOT = Path(__file__).resolve().parent.parent


def pae(d: Path):
    v = []
    for sd in sorted(d.glob("seed-*")):
        f = sorted(sd.glob("*_summary_confidences.json"))
        if not f:
            continue
        try:
            c = json.loads(f[0].read_text()).get("chain_pair_pae_min")
            if isinstance(c, list) and len(c) >= 2:
                v.append(c[0][1])
        except Exception:                                   # noqa: BLE001
            continue
    return v


def auroc_ci(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return (np.nan,) * 4
    r = stats.rankdata(np.concatenate([pos, neg]))
    a = (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    q1, q2 = a / (2 - a), 2 * a ** 2 / (1 + a)
    se = np.sqrt((a * (1 - a) + (len(pos) - 1) * (q1 - a ** 2)
                  + (len(neg) - 1) * (q2 - a ** 2)) / (len(pos) * len(neg)))
    return a, a - 1.96 * se, a + 1.96 * se, se


def main() -> None:
    gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    man = pd.read_csv(ROOT / "work" / "known_manifest.csv")
    rows = []
    for r in man.itertuples():
        v = pae(ROOT / "results" / "known_out" / r.job)
        if v:
            rows.append({"receptor": r.receptor, "ligand": r.ligand,
                         "product": r.product, "len": r.product_len,
                         "true": bool(r.is_true_pair), "pae": float(np.median(v)),
                         "pae_min": float(min(v)), "n": len(v)})
    if not rows:
        raise SystemExit("nothing folded yet")
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results" / "known_matrix_scores.csv", index=False)
    P, N = d[d.true], d[~d.true]
    log.info("%d of %d cells folded: %d true pairs, %d matched negatives",
             len(d), len(man), len(P), len(N))
    if len(d) < len(man):
        log.info("  (still folding -- numbers will move)")

    log.info("\n" + "=" * 74)
    log.info("THE MATRIX, interface PAE (median over samples); * = true pair")
    log.info("=" * 74)
    piv = d.pivot_table(index="product", columns="receptor", values="pae")
    tru = d.pivot_table(index="product", columns="receptor", values="true")
    hdr = "".join(f"{c[:9]:>10}" for c in piv.columns)
    log.info(f"{'peptide':<26}{hdr}")
    for p in piv.index:
        cells = ""
        for c in piv.columns:
            v = piv.loc[p, c]
            t = bool(tru.loc[p, c]) if pd.notna(tru.loc[p, c]) else False
            cells += f"{('*' if t else ' ')}{v:9.2f}" if pd.notna(v) else f"{'-':>10}"
        log.info(f"{str(p)[:26]:<26}{cells}")

    if len(P) >= 3 and len(N) >= 3:
        a, lo, hi, se = auroc_ci(-P.pae, -N.pae)
        floor = 0.5 + 1.96 * se
        log.info("\n1. POOLED AUROC %.3f  (95%% CI %.3f-%.3f), floor %.3f at this n",
                 a, lo, hi, floor)
        log.info("   %s", "above the floor" if a > floor else
                 "NOT distinguishable from chance at this n")

    log.info("\n2. PER PEPTIDE: does the true receptor rank first among %d?",
             d.receptor.nunique())
    k = tot = 0
    for prod, g in d.groupby("product"):
        if not g.true.any():
            continue
        g = g.sort_values("pae")
        rank = int(np.where(g.true.values)[0][0]) + 1
        best_true = g[g.true].pae.min()
        best_other = g[~g.true].pae.min() if (~g.true).any() else np.nan
        tot += 1
        k += rank == 1
        log.info("   %-28s true receptor ranks %d of %-2d  (best true %.2f, "
                 "best other %.2f  %s)", str(prod)[:28], rank, len(g), best_true,
                 best_other, g.sort_values('pae').receptor.iloc[0])
    if tot:
        chance = float(np.mean([g.true.sum() / len(g) for _, g in d.groupby("product")
                                if g.true.any()]))
        p = stats.binomtest(k, tot, chance, alternative="greater").pvalue
        log.info("\n   %d of %d peptides rank their true receptor first "
                 "(chance %.0f%%, binomial p = %.3f)", k, tot, 100 * chance, p)

    log.info("\n" + "=" * 74)
    log.info("3. IS IT THE PAIRING, OR JUST WHICH RECEPTOR AND WHICH PEPTIDE?")
    log.info("=" * 74)
    log.info("A receptor that docks anything well, or a peptide that docks nowhere,")
    log.info("gives a true pair a low PAE without the pairing mattering. Median polish")
    log.info("removes an additive receptor effect and peptide effect; the residual is")
    log.info("the pairing. Median, not mean, so one 20 A cell cannot set a row.")
    piv2 = d.pivot_table(index="product", columns="receptor", values="pae")
    M = piv2.values.astype(float)
    row = np.zeros(M.shape[0]); col = np.zeros(M.shape[1])
    grand = np.nanmedian(M)
    R = M - grand
    for _ in range(12):
        rm = np.nan_to_num(np.nanmedian(R, axis=1)); R -= rm[:, None]; row += rm
        cm = np.nan_to_num(np.nanmedian(R, axis=0)); R -= cm[None, :]; col += cm
    log.info("\n  receptor effect (negative = docks anything well):")
    for c, v in sorted(zip(piv2.columns, col), key=lambda x: x[1]):
        log.info("    %-12s %+7.2f A   (%d cells)", c, v, int(piv2[c].notna().sum()))
    log.info("\n  peptide effect (negative = docks well anywhere):")
    for r_, v in sorted(zip(piv2.index, row), key=lambda x: x[1]):
        log.info("    %-32s %+7.2f A", str(r_)[:32], v)
    res = pd.DataFrame(R, index=piv2.index, columns=piv2.columns)
    tr, ng = [], []
    for q in d.itertuples():
        try:
            v = res.loc[q.product, q.receptor]
        except KeyError:
            continue
        if pd.notna(v):
            (tr if q.true else ng).append(float(v))
    if tr and ng:
        log.info("\n  RESIDUAL after removing both effects:")
        log.info("    true pairs  median %+6.2f A  (n=%d)", float(np.median(tr)), len(tr))
        log.info("    negatives   median %+6.2f A  (n=%d)", float(np.median(ng)), len(ng))
        _, pu = stats.mannwhitneyu(tr, ng, alternative="less")
        log.info("    Mann-Whitney p = %.4f", pu)
        log.info("    -> %s", "being the real pair lowers PAE beyond receptor and peptide identity"
                 if pu < 0.05 else
                 "the pairing adds nothing once receptor and peptide identity are removed")

    log.info("\n3. THE GATE'S RECALL ON TEXTBOOK PAIRS")
    log.info("   %d of %d true pairs clear %.2f A", int((P.pae <= gate).sum()),
             len(P), gate)
    log.info("   %d of %d negatives also clear it", int((N.pae <= gate).sum()), len(N))
    log.info("   -> a threshold admitting a minority of true pairs is not a "
             "threshold, whatever its precision elsewhere")
    log.info("\nwrote results/known_matrix_scores.csv")


if __name__ == "__main__":
    main()
