"""Re-fold every new hit, its precursor and its decoy on two further seeds.

A single seed is a screen, not a result: AlphaFold3 docking splits by seed, and
two of the existing product folds already straddle the gate WITHIN one seed
(PACAP-38 is under it on 3 of 5 samples, spexin-2 on 2 of 5). A pair that clears
3.76 A on seed 1 and nowhere else has not cleared anything.

So each of the 11 new hits is re-folded three ways -- the product that cleared,
its matched precursor and its span-matched decoy -- on seeds 2 and 3, from the
inputs the first pass used. Nothing about the construct changes; only the seed
does, which is the point.

Usage:
    micromamba run -n structmod python -I scripts/73_build_confirmation.py
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("confirm")
ROOT = Path(__file__).resolve().parent.parent
ARM_IN = ROOT / "work" / "arm_inputs"
OUT = ROOT / "work" / "confirm_inputs"
MAN = ROOT / "work" / "confirm_manifest.csv"
SEEDS = [2, 3]


def main() -> int:
    v = pd.read_csv(ROOT / "results" / "arm_verdicts.csv")
    hits = v[v.verdict == "NEW HIT"]
    if not len(hits):
        raise SystemExit("no new hits to confirm")
    scores = pd.read_csv(ROOT / "results" / "arm_scores.csv")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for h in hits.itertuples():
        g = scores[(scores.receptor == h.receptor) & (scores.partner == h.partner)]
        # the product that actually cleared, plus its two controls
        prod = g[g.kind.eq("product") & g["product"].eq(h.best_product)]
        pre = g[g.kind.eq("precursor")]
        dec = g[g.kind.eq("decoy")]
        if not len(prod):
            log.warning("%s + %s: cannot find the winning product row", h.receptor, h.partner)
            continue
        for kind, sel in (("product", prod), ("precursor", pre), ("decoy", dec)):
            if not len(sel):
                log.info("  %s + %s: no %s to confirm", h.receptor, h.partner, kind)
                continue
            src = ARM_IN / f"{sel.iloc[0].job}.json"
            if not src.exists():
                log.warning("  missing input %s", src.name)
                continue
            d = json.loads(src.read_text())
            name = "CF_" + sel.iloc[0].job
            d["name"] = name
            d["modelSeeds"] = SEEDS
            (OUT / f"{name}.json").write_text(json.dumps(d))
            size = sum(len(c["protein"]["sequence"]) for c in d["sequences"])
            rows.append({"job": name, "of": sel.iloc[0].job, "kind": kind,
                         "receptor": h.receptor, "partner": h.partner,
                         "product": sel.iloc[0]["product"],
                         "seed1_pae": float(sel.iloc[0].pae_min), "size": size})

    m = pd.DataFrame(rows).sort_values("size").reset_index(drop=True)
    m["fold_order"] = m.index + 1
    tmp = MAN.with_suffix(".csv.tmp")
    m.to_csv(tmp, index=False)
    os.replace(tmp, MAN)

    log.info("\n%d jobs over %d pairs, 2 seeds each = %d folds",
             len(m), m.groupby(["receptor", "partner"]).ngroups, len(m) * len(SEEDS))
    for k, g in m.groupby("kind"):
        log.info("  %-10s %2d", k, len(g))
    log.info("\n%d tokens; at ~52 s per seed that is about %.1f GPU-h",
             int(m["size"].sum()), len(m) * len(SEEDS) * 52 / 3600)
    log.info("wrote %s and %d inputs to %s", MAN.name, len(m), OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
