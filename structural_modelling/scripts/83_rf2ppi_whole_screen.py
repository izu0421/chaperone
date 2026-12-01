"""RoseTTAFold2-PPI over the whole v2 screen, as a second opinion on all 4,769.

Running the engine on the hits alone cannot settle anything. If RF2-PPI scores
the six confirmed pairs low, that is only meaningful against what it does to
the other 4,763 -- and against whether its probability tracks anything about a
pair other than the interaction, partner length above all. A peptide of six
residues carries almost no coevolutionary signal, and the construct arm's hits
are peptide-heavy by construction, so the confound and the result have the same
shape.

So the whole screen goes through, scored by an engine that shares nothing with
AlphaFold3: no structure is predicted, only an interaction probability read off
a paired alignment. Calibration comes from arm D, which measured this same
engine on 500 true pairs and 2,000 decoys.

One replicate, not three. The authors report sd > 0.1 for about 5% of cases,
which matters for a single pair's verdict and averages out in a correlation
over thousands. The hits keep their triplicate (scripts/82).

Usage:
    micromamba run -n structmod python -I scripts/83_rf2ppi_whole_screen.py --build
    micromamba run -n structmod python -I scripts/83_rf2ppi_whole_screen.py --run
    micromamba run -n structmod python -I scripts/83_rf2ppi_whole_screen.py --score
"""
from __future__ import annotations

import argparse
import importlib.util as iu
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("rf2-screen")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
WORK = ROOT / "work" / "armD_screen"
LR = Path("/data/yzy21/yy/space_agent/lr_atlas")
LIST = "screen_all"

_s = iu.spec_from_file_location("b29", ROOT / "scripts" / "29_build_armD_msas.py")
b29 = iu.module_from_spec(_s)
_s.loader.exec_module(b29)


def table() -> pd.DataFrame:
    v = pd.read_csv(RES / "v2_scores.csv")
    sheet = pd.read_csv(LR / "bench/af3_orphan_sheet_v2.csv")
    acc, plen = {}, {}
    for r in sheet.itertuples():
        acc.setdefault(r.receptor_gene, r.receptor_uniprot)
        if isinstance(r.partner_uniprot, str):
            acc.setdefault(r.partner_gene, r.partner_uniprot)
        if isinstance(r.partner_seq, str):
            plen.setdefault(r.partner_gene, len(r.partner_seq))
    v["acc_a"] = v.receptor.map(acc)
    v["acc_b"] = v.partner.map(acc)
    v["partner_len"] = v.partner.map(plen)
    return v.dropna(subset=["acc_a", "acc_b"]).reset_index(drop=True)


def build() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    v = table()
    rows, fails = [], 0
    for i, r in enumerate(v.itertuples(), 1):
        stem = f"{r.acc_a}_{r.acc_b}"
        dest = WORK / f"{stem}.i90.a3m"
        try:
            if dest.exists():
                mA, _, _ = b29.b7.read_omic(r.acc_a)
                L1 = sum(1 for c in mA if c == "*")
            else:
                L1 = b29.build_one(r.acc_a, r.acc_b, WORK)
        except Exception as e:                                   # noqa: BLE001
            fails += 1
            if fails <= 5:
                log.warning("%s_%s: %s", r.receptor, r.partner, str(e)[:90])
            continue
        if L1:
            rows.append({"job": r.job, "receptor": r.receptor, "partner": r.partner,
                         "stem": stem, "L1": int(L1),
                         "pae_min_AB": r.pae_min_AB, "iptm": r.iptm,
                         "construct": r.construct, "partner_len": r.partner_len})
        if i % 500 == 0:
            log.info("%d/%d built (%d failed)", i, len(v), fails)
    m = pd.DataFrame(rows).drop_duplicates("stem")
    m.to_csv(RES / "rf2ppi_screen_manifest.csv", index=False)
    # one list; RF2-PPI's log buffer flushes about every 130 lines, so progress
    # is visible without sharding, and sharding would cost a 305 s model load each
    (WORK / LIST).write_text("".join(f"{r.stem}.i90.a3m\t{r.L1}\n" for r in m.itertuples()))
    log.info("%d unique alignments for %d screen rows (%d failed)",
             len(m), len(v), fails)
    return 0


def score() -> int:
    m = pd.read_csv(RES / "rf2ppi_screen_manifest.csv")
    p = b29.parse_log(WORK / f"{LIST}.log")
    d = m.merge(p, left_on="stem", right_on="key", how="inner")
    lab = pd.read_csv(RES / "armD_scores_labelled.csv")
    dec, tru = lab[lab.y == 0].prob, lab[lab.y == 1].prob
    cut = float(dec.quantile(0.95))
    gate = 3.76
    d["under_gate"] = d.pae_min_AB <= gate
    d.to_csv(RES / "rf2ppi_screen.csv", index=False)

    log.info("%d of %d alignments scored", len(d), len(m))
    log.info("calibration: decoys median %.3f (95th %.3f), true pairs median %.3f",
             dec.median(), cut, tru.median())
    log.info("\nRF2-PPI probability over the screen: median %.3f, 90th %.3f, max %.3f",
             d.prob.median(), d.prob.quantile(.9), d.prob.max())
    log.info("  over the decoy 95th centile: %d of %d (%.1f%%)",
             int((d.prob > cut).sum()), len(d), 100 * (d.prob > cut).mean())

    a, b = d[d.under_gate], d[~d.under_gate]
    log.info("\npairs AlphaFold3 puts under its %.2f A gate: n=%d, RF2-PPI median %.3f",
             gate, len(a), a.prob.median())
    log.info("pairs it does not:                      n=%d, RF2-PPI median %.3f",
             len(b), b.prob.median())
    from scipy.stats import mannwhitneyu, spearmanr
    if len(a) and len(b):
        u = mannwhitneyu(a.prob, b.prob, alternative="greater")
        log.info("  Mann-Whitney one-sided P = %.3g; AUROC = %.3f",
                 u.pvalue, u.statistic / (len(a) * len(b)))
    rho = spearmanr(d.pae_min_AB, d.prob)
    log.info("\nSpearman, interface PAE vs RF2-PPI probability: rho %+.3f (P %.2g)",
             rho.statistic, rho.pvalue)
    log.info("  lower PAE is better and higher probability is better, so agreement "
             "would be NEGATIVE rho")
    if d.partner_len.notna().any():
        rl = spearmanr(d.partner_len.fillna(d.partner_len.median()), d.prob)
        log.info("\nThe confound: partner length vs RF2-PPI probability, rho %+.3f (P %.2g)",
                 rl.statistic, rl.pvalue)
        q = d.dropna(subset=["partner_len"]).copy()
        q["bin"] = pd.qcut(q.partner_len, 5, duplicates="drop")
        log.info("%s", q.groupby("bin", observed=True)
                 .agg(n=("prob", "size"), median_len=("partner_len", "median"),
                      median_prob=("prob", "median")).to_string())
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.build:
        return build()
    if a.run:
        b29.run_rf2(WORK, LIST)
        return score()
    return score()


if __name__ == "__main__":
    raise SystemExit(main())
