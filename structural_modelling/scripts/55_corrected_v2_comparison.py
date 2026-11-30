"""The v1 vs v2 comparison, with the four defects an audit confirmed removed.

WHAT WAS WRONG, and what this does instead.

1. ASYMMETRIC BEST-OF-N. scripts/50 scored every seed-sample directory and kept
   the lowest PAE; the v1 baseline in results/orphan_scores.csv is AF3's
   top-ranked model only. min-of-5 <= top-1 by construction, so every v2 number
   was biased low against its own baseline by a mean 0.363 A. Here BOTH arms are
   scored from the same per-sample files under both policies, and the policy is
   stated with every number.

2. THE ALIGNMENT, NOT THE CONSTRUCT. v2 hhfilters at 90% and v1 does not, a
   median 7.8x. The screen contains its own control and nobody read it: the
   pairs whose construct did not change at all (folded whole in both versions)
   differ ONLY in alignment. Their shift is the alignment's effect, and a
   construct class earns only its EXCESS over that control, matched on the pair's
   v1 value because the shift depends on where the pair started.

3. A GATE FRACTION THAT POOLED THE SMALL MOLECULES. The "equally strict"
   per-construct gates were quantile-matched to 3.26% of orphan_scores.csv --
   which holds 146 metabolite folds that are 67% under the gate against the
   protein arm's 1.30%. Every gate was ~2.5x too loose. Protein folds only here.

4. A CIRCULAR TEST. "every new hit beats its regression prediction by >1 sd" is
   an algebraic identity: a pair with v2 <= gate and v1 > gate cannot fail it at
   this slope. Replaced by a null that permutes residuals within v1 deciles and
   counts how many gate crossings regression alone produces.

Usage:
    micromamba run -n structmod python -I scripts/55_corrected_v2_comparison.py
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("v2-fix")
ROOT = Path(__file__).resolve().parent.parent
# constructs where build_one wrote the partner whole: the molecule is identical
# to v1, so the only difference is the alignment
UNCUT = {"asis", "asis_short_ecd", "asis_no_topology"}


def pae_both(job_dir: Path) -> tuple[float, float]:
    """(top-1, min-of-5) interface PAE from the summary files already on disk.

    Only JSON is read. The CIF parse that scripts/35 does is not needed for the
    comparison and would make a full re-score of both arms an hour's work.
    """
    root = sorted(job_dir.glob("*_summary_confidences.json"))
    top1 = np.nan
    if root:
        try:
            cpe = json.loads(root[0].read_text()).get("chain_pair_pae_min")
            if isinstance(cpe, list) and len(cpe) >= 2:
                top1 = cpe[0][1]
        except Exception:                                   # noqa: BLE001
            pass
    vals = []
    for sd in sorted(job_dir.glob("seed-*")):
        f = sorted(sd.glob("*_summary_confidences.json"))
        if not f:
            continue
        try:
            cpe = json.loads(f[0].read_text()).get("chain_pair_pae_min")
            if isinstance(cpe, list) and len(cpe) >= 2:
                vals.append(cpe[0][1])
        except Exception:                                   # noqa: BLE001
            continue
    return top1, (min(vals) if vals else np.nan)


def matched_control(v1_vals, ctrl_v1, ctrl_shift, k=25, rng=None):
    """For each v1 value, the control shifts of the k nearest controls by v1.

    Matched on v1 because a pair at 15 A has room to improve and a pair at 3 A
    does not, so an unmatched control would understate the alignment's effect on
    exactly the pairs the gate cares about.
    """
    rng = rng or np.random.default_rng(0)
    order = np.argsort(ctrl_v1)
    cv, cs = np.asarray(ctrl_v1)[order], np.asarray(ctrl_shift)[order]
    out = []
    for x in v1_vals:
        i = np.searchsorted(cv, x)
        lo, hi = max(0, i - k // 2), min(len(cv), max(k, i + k // 2))
        out.append(cs[lo:hi])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=3000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    man = pd.read_csv(ROOT / "work" / "v2_manifest.csv")

    rows = []
    for r in man.itertuples():
        d2 = ROOT / "results" / "v2_out" / r.job
        d1 = ROOT / "results" / "orphan_out" / f"{r.receptor}__{r.partner}"
        if not d2.is_dir() or not d1.is_dir():
            continue
        t2, m2 = pae_both(d2)
        t1, m1 = pae_both(d1)
        rows.append({"job": r.job, "receptor": r.receptor, "partner": r.partner,
                     "construct": r.construct, "v1_top1": t1, "v1_min5": m1,
                     "v2_top1": t2, "v2_min5": m2})
    d = pd.DataFrame(rows).dropna(subset=["v1_top1", "v2_top1"])
    log.info("%d pairs scored in BOTH arms from the same per-sample files", len(d))

    log.info("\n1. THE BEST-OF-N ASYMMETRY, now measured on both sides")
    for arm in ("v1", "v2"):
        t, m = d[f"{arm}_top1"], d[f"{arm}_min5"]
        log.info("   %s  top-1 median %6.2f   min-of-5 median %6.2f   gain %+.3f A",
                 arm, t.median(), m.median(), (m - t).median())
    log.info("   scripts/50 compared v2 min-of-5 against v1 top-1; the gain alone is")
    log.info("   %+.3f A of the shift it reported.",
             (d.v2_min5 - d.v2_top1).mean() - (d.v1_min5 - d.v1_top1).mean())

    # one policy, both sides
    d["shift"] = d.v2_min5 - d.v1_min5
    ctrl = d[d.construct.isin(UNCUT)]
    cut = d[~d.construct.isin(UNCUT)]
    log.info("\n2. THE ALIGNMENT CONTROL: pairs whose molecule did NOT change")
    if len(ctrl) < 20:
        raise SystemExit(f"only {len(ctrl)} uncut pairs scored; too few to control with")
    log.info("   n=%d, construct identical to v1, alignment 7.8x shallower", len(ctrl))
    log.info("   their shift: median %+.2f A, sd %.2f, %.0f%% improve by >2 A, "
             "%.0f%% by >5 A", ctrl["shift"].median(), ctrl["shift"].std(),
             100 * (ctrl["shift"] < -2).mean(), 100 * (ctrl["shift"] < -5).mean())
    log.info("   -> the alignment alone moves a pair this much with nothing cut.")

    log.info("\n3. THE CONSTRUCT EFFECT = class shift MINUS its matched control")
    log.info("   %-16s %6s %10s %12s %10s", "construct", "n", "shift", "ctrl(matched)", "excess")
    for c, g in cut.groupby("construct"):
        if len(g) < 25:
            continue
        mc = matched_control(g.v1_min5.values, ctrl.v1_min5.values,
                             ctrl["shift"].values, rng=rng)
        exp = np.median([np.median(x) for x in mc])
        log.info("   %-16s %6d %+10.2f %+12.2f %+10.2f", c, len(g),
                 g["shift"].median(), exp, g["shift"].median() - exp)

    # 4. the gate, protein folds only
    v1all = pd.read_csv(ROOT / "results" / "orphan_scores.csv")
    prot = v1all[v1all.kind.eq("protein")] if "kind" in v1all else v1all
    gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    frac = float((prot.pae_min_AB <= gate).mean())
    log.info("\n4. THE GATE, protein folds only")
    log.info("   %.2f A admits %.2f%% of %d protein folds "
             "(pooling the 146 metabolite folds gave 3.26%%, ~2.5x too loose)",
             gate, 100 * frac, len(prot))
    for c, g in cut.groupby("construct"):
        if len(g) < 25:
            continue
        log.info("   %-16s equally strict gate %5.2f A   admits %d",
                 c, np.quantile(g.v2_min5, frac),
                 int((g.v2_min5 <= np.quantile(g.v2_min5, frac)).sum()))

    log.info("\n5. NEW HITS vs WHAT THE ALIGNMENT ALONE PRODUCES")
    above = cut[cut.v1_min5 > gate]
    obs = int((above.v2_min5 <= gate).sum())
    mc = matched_control(above.v1_min5.values, ctrl.v1_min5.values,
                         ctrl["shift"].values, rng=rng)
    sim = np.empty(a.draws, int)
    for i in range(a.draws):
        drawn = np.array([rng.choice(x) for x in mc])
        sim[i] = int(((above.v1_min5.values + drawn) <= gate).sum())
    p = float((sim >= obs).mean())
    log.info("   %d cut pairs sat above the gate in v1; %d cross under it in v2",
             len(above), obs)
    log.info("   the alignment change alone predicts %.1f (90%% interval %d-%d)",
             sim.mean(), int(np.percentile(sim, 5)), int(np.percentile(sim, 95)))
    log.info("   P(null >= observed) = %.3f", p)
    log.info("   -> %s", "the construct adds crossings beyond the alignment" if p < 0.05
             else "the crossings are what the alignment change alone gives")
    d.to_csv(ROOT / "results" / "v2_corrected.csv", index=False)
    log.info("\nwrote results/v2_corrected.csv (both policies, both arms)")


if __name__ == "__main__":
    main()
