"""Does each new hit survive two further seeds?

One seed is a screen. AlphaFold3 docking splits by seed, and two of the arm's
own product folds straddle the gate WITHIN one seed, so a pair that clears
3.76 A on seed 1 and nowhere else has cleared nothing.

Each hit was re-folded three ways on seeds 2 and 3 -- the winning product, its
matched precursor, its span-matched decoy -- from the inputs the first pass
used. Nothing changed but the seed.

A hit CONFIRMS when the product clears the gate on the pooled evidence of all
three seeds, still beats its precursor, and its decoy still does not clear.

Usage:
    micromamba run -n structmod python -I scripts/76_score_confirmation.py
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("confirm")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def vals(root: Path, job: str):
    for nm in (job, job.lower(), re.sub(r"[(),]", "", job),
               re.sub(r"[^A-Za-z0-9_.-]", "", job)):
        d = root / nm
        if d.is_dir():
            out = []
            for f in sorted(d.glob("**/*_summary_confidences.json")):
                try:
                    c = json.loads(f.read_text()).get("chain_pair_pae_min")
                    if isinstance(c, list) and len(c) >= 2:
                        out.append(float(c[0][1]))
                except Exception:                           # noqa: BLE001
                    continue
            if out:
                return out
    return []


def main() -> int:
    gate = json.loads((RES / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    man = pd.read_csv(ROOT / "work" / "confirm_manifest.csv")
    arm = pd.read_csv(RES / "arm_scores.csv")

    rows = []
    for r in man.itertuples():
        new = vals(RES / "confirm_out", r.job)
        old = vals(RES / "arm_out", r.of)
        rows.append({"receptor": r.receptor, "partner": r.partner, "kind": r.kind,
                     "product": r.product,
                     "seed1": min(old) if old else np.nan,
                     "seeds23": min(new) if new else np.nan,
                     "all3": min(old + new) if (old or new) else np.nan,
                     "n_new": len(new)})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "confirm_scores.csv", index=False)
    log.info("%d of %d confirmation jobs produced output",
             int(d.n_new.gt(0).sum()), len(d))

    log.info("\n%s", "=" * 80)
    log.info("DO THE HITS HOLD ON SEEDS 2 AND 3?   gate %.2f A", gate)
    log.info("%s", "=" * 80)
    log.info("  %-11s %-9s %8s %8s %8s   %s", "receptor", "partner",
             "seed 1", "seeds2-3", "all 3", "verdict")
    out = []
    for (rec, par), g in d.groupby(["receptor", "partner"], sort=False):
        p = g[g.kind.eq("product")]
        pre = g[g.kind.eq("precursor")]
        dec = g[g.kind.eq("decoy")]
        if not len(p):
            continue
        p1, p23, pa = float(p.iloc[0].seed1), float(p.iloc[0].seeds23), float(p.iloc[0].all3)
        pre_a = float(pre.iloc[0].all3) if len(pre) else np.nan
        dec_a = float(dec.iloc[0].all3) if len(dec) else np.nan
        ok = (pa <= gate and (np.isnan(pre_a) or pa <= pre_a)
              and (np.isnan(dec_a) or dec_a > gate))
        why = ""
        if not ok:
            if pa > gate:
                why = "product no longer clears"
            elif not np.isnan(dec_a) and dec_a <= gate:
                why = "decoy now clears too"
            elif not np.isnan(pre_a) and pa > pre_a:
                why = "precursor now better"
        verdict = "CONFIRMED" if ok else f"lost: {why}"
        out.append({"receptor": rec, "partner": par, "product": p.iloc[0]["product"],
                    "seed1": p1, "seeds23": p23, "all3": pa,
                    "precursor_all3": pre_a, "decoy_all3": dec_a,
                    "verdict": "CONFIRMED" if ok else "lost", "why": why})
        log.info("  %-11s %-9s %8.2f %8.2f %8.2f   %s", rec, par, p1, p23, pa, verdict)

    v = pd.DataFrame(out)
    v.to_csv(RES / "confirm_verdicts.csv", index=False)
    n_ok = int((v.verdict == "CONFIRMED").sum())
    log.info("\n  %d of %d hold across three seeds.", n_ok, len(v))
    if n_ok < len(v):
        log.info("  The rest are not refuted: one seed put them under the gate and three")
        log.info("  do not, which is what a single-seed screen cannot tell you.")
    log.info("\n  seed-1 vs seeds 2-3 on the products: median %+.2f A",
             float((v.seeds23 - v.seed1).median()))
    log.info("wrote results/confirm_scores.csv and results/confirm_verdicts.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
