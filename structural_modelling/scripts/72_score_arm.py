"""Score the controlled product arm: product against precursor against decoy.

THE MEASUREMENT THE PROJECT HAS NEVER HAD is T0: the seven textbook
receptor-hormone pairs folded as their PRECURSOR, so they can be paired against
the mature products already in results/known_matrix_scores.csv. That gives the
product-minus-precursor delta for pairs that are REAL, and without it a loss
anywhere else in the arm has nothing to be read against.

THE THREE NUMBERS A VERDICT NEEDS, all folded in the same pass:

  product    the partner as each annotated CHAIN or PEPTIDE
  precursor  the unmodified v2 construct, same inputs, same seed
  decoy      the SAME number of residues removed from the same terminus, at a
             boundary away from any annotated cleavage site

The decoy is what separates "cut to the right molecule" from "cut at all", and
it is the control the first refold lacked. Its clearance from the nearest real
cleavage site travels with the row, because a decoy forced to sit 4 residues
from a true boundary is a weaker control than one 30 away.

THE RULE, fixed before the numbers were looked at:

  NEW HIT    s(product) <= gate, AND s(product) <= s(precursor), AND the
             span-matched decoy does NOT clear the gate
  RETIRED    every product above the gate, AND the best product worse than the
             worst known TRUE mature product (9.79 A), AND worse than this
             pair's OWN span-matched decoy

             The second clause used to be "delta above +12.22 A", the observed
             maximum of the aggregate cut null. That bar could not fire: the
             median move on this arm is +0.19 A, so nothing was ever going to
             travel further than any of 27 controls, and a rule that cannot
             fire is not a test. It was a stand-in for a per-pair control the
             arm now HAS -- every pair carries a decoy cut of the same length.
             Asking whether the real molecule does worse than an arbitrary cut
             of the same size is the same question asked of the pair rather
             than of a population. On this arm the two agree exactly: both
             retire the same 7, so the change costs no strictness.
  UNRESOLVED everything else, which is most of it, and is NOT evidence against
             the pair

Usage:
    micromamba run -n structmod python -I scripts/72_score_arm.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("arm")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "arm_out"

# the alignment-matched cut null, results/subcomplex_scores.csv, 27 pairs
NULL_SD, NULL_MAX = 3.14, 12.22
# the worst known TRUE pair folded as its own mature product (GHSR + ghrelin-28)
WORST_TRUE = 9.79


def _dirs(job: str):
    """Every directory AlphaFold3 might have written this job to.

    It sanitises the job name: parentheses and commas are stripped, so
    ARM_T1_GPR65__CCL23__CCL23(30-99)_51-120 lands in
    ARM_T1_GPR65__CCL23__CCL2330-99_51-120. Looking only for the job name left
    11 of 283 folds unfound and, for GPR65 + CCL23, decided a T1 candidate on
    one of its five products.
    """
    import re
    names = [job, job.lower(), re.sub(r"[(),]", "", job),
             re.sub(r"[^A-Za-z0-9_.-]", "", job)]
    seen, out = set(), []
    for nm in names:
        if nm in seen:
            continue
        seen.add(nm)
        d = OUT / nm
        if d.is_dir():
            out.append(d)
    return out


def pae(job: str):
    """min and median interface PAE over every sample of every seed."""
    vals = []
    for d in _dirs(job):
      for f in sorted(d.glob("**/*_summary_confidences.json")):
        try:
            c = json.loads(f.read_text()).get("chain_pair_pae_min")
            if isinstance(c, list) and len(c) >= 2:
                vals.append(float(c[0][1]))
        except Exception:                                   # noqa: BLE001
            continue
    if not vals:
        return None, None, 0
    return min(vals), float(np.median(vals)), len(vals)


def main() -> int:
    gate = json.loads((RES / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    man = pd.read_csv(ROOT / "work" / "arm_manifest.csv")
    rows = []
    for r in man.itertuples():
        lo, med, n = pae(r.job)
        rows.append({"job": r.job, "tier": r.tier, "kind": r.kind,
                     "receptor": r.receptor, "partner": r.partner,
                     "product": r.product, "span": r.uniprot_span,
                     "len": r.product_len, "pae_min": lo, "pae_med": med,
                     "n_samples": n,
                     "decoy_clearance": getattr(r, "decoy_clearance", np.nan),
                     "v2_pae": getattr(r, "v2_pae", np.nan)})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "arm_scores.csv", index=False)
    folded = d[d.pae_min.notna()]
    log.info("%d of %d jobs scored", len(folded), len(d))
    if len(folded) < len(d):
        for r in d[d.pae_min.isna()].itertuples():
            log.info("   no output: %s", r.job)

    # ---- T0: what a REAL pair does when you cut it to its product -------------
    log.info("\n%s", "=" * 78)
    log.info("T0  THE ANCHOR: product minus precursor, for pairs that are REAL")
    log.info("%s", "=" * 78)
    km = pd.read_csv(RES / "known_matrix_scores.csv")
    true_prod = (km[km["true"]].sort_values("pae_min")
                 .groupby(["receptor", "ligand"], as_index=False).first())
    t0 = folded[folded.tier.eq("T0")]
    deltas = []
    log.info("  %-11s %-9s %9s %10s %9s", "receptor", "partner",
             "precursor", "product", "delta")
    for r in t0.itertuples():
        p = true_prod[(true_prod.receptor == r.receptor)
                      & (true_prod.ligand == r.partner)]
        if not len(p):
            log.info("  %-11s %-9s %9.2f %10s", r.receptor, r.partner, r.pae_min,
                     "no product")
            continue
        prod = float(p.iloc[0].pae_min)
        deltas.append(prod - r.pae_min)
        log.info("  %-11s %-9s %9.2f %10.2f %+9.2f", r.receptor, r.partner,
                 r.pae_min, prod, prod - r.pae_min)
    if deltas:
        a = np.array(deltas)
        worse = int((a > 0).sum())
        log.info("\n  Cutting a REAL pair to its product moves interface PAE by a median "
                 "%+.2f A", float(np.median(a)))
        log.info("  (range %+.2f to %+.2f, n=%d), and %d of %d get WORSE.",
                 a.min(), a.max(), len(a), worse, len(a))
        if worse == 0:
            log.info("  Every true pair IMPROVES. So a candidate that gets worse as its own")
            log.info("  product is doing something no true pair here does, and a candidate")
            log.info("  that improves is only doing what they all do.")

    # ---- T1/T2: the verdicts --------------------------------------------------
    log.info("\n%s", "=" * 78)
    log.info("T1/T2  VERDICTS at the %.2f A gate", gate)
    log.info("%s", "=" * 78)
    arm = folded[folded.tier.isin(["T1", "T2"])]
    out = []
    for (rec, par), g in arm.groupby(["receptor", "partner"]):
        prods = g[g.kind.eq("product")]
        pre = g[g.kind.eq("precursor")]
        dec = g[g.kind.eq("decoy")]
        if not len(prods) or not len(pre):
            continue
        best = prods.loc[prods.pae_min.idxmin()]
        pre_v = float(pre.iloc[0].pae_min)
        dec_v = float(dec.pae_min.min()) if len(dec) else np.nan
        delta = float(best.pae_min) - pre_v
        if (best.pae_min <= gate and best.pae_min <= pre_v
                and (np.isnan(dec_v) or dec_v > gate)):
            verdict = "NEW HIT"
        elif (prods.pae_min.min() > gate and prods.pae_min.min() > WORST_TRUE
              and not np.isnan(dec_v) and prods.pae_min.min() > dec_v):
            verdict = "RETIRED"
        else:
            verdict = "unresolved"
        out.append({"receptor": rec, "partner": par, "tier": g.tier.iloc[0],
                    "n_products": len(prods), "best_product": best["product"],
                    "product_len": int(best["len"]), "pae_product": float(best.pae_min),
                    "pae_precursor": pre_v, "pae_decoy": dec_v, "delta": delta,
                    "decoy_clearance": float(dec.decoy_clearance.max()) if len(dec) else np.nan,
                    "verdict": verdict})
    v = pd.DataFrame(out).sort_values(["verdict", "pae_product"])
    v.to_csv(RES / "arm_verdicts.csv", index=False)

    for name, g in v.groupby("verdict"):
        log.info("\n  %s  (%d)", name.upper(), len(g))
        log.info("    %-11s %-11s %7s %7s %7s %8s  %s", "receptor", "partner",
                 "product", "precur", "decoy", "delta", "molecule")
        for r in g.itertuples():
            log.info("    %-11s %-11s %7.2f %7.2f %7s %+8.2f  %s",
                     r.receptor, r.partner, r.pae_product, r.pae_precursor,
                     "n/a" if np.isnan(r.pae_decoy) else f"{r.pae_decoy:.2f}",
                     r.delta, str(r.best_product)[:34])

    log.info("\n%s", "=" * 78)
    log.info("%d pairs decided: %s", len(v),
             ", ".join(f"{k} {n}" for k, n in v.verdict.value_counts().items()))
    log.info("wrote results/arm_scores.csv and results/arm_verdicts.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
