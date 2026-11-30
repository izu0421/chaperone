"""Score the v2 re-screen: the same 4,854 pairs, each folded as the molecule that exists.

The v1 screen folded 83% of these wrong -- a membrane partner whole instead of
its ectodomain, a secreted partner as its precursor. Every construct test run on
the v1 shortlist attacked one of those faults after the gate. This folds the
right chain before it.

What this reports, and why each part:

  THE SHIFT, per construct class. If cutting to an ectodomain changes nothing,
  the 2,559 ectodomain jobs were not worth folding and the v1 result stands. If
  it changes a lot, v1's candidate list was a list about the wrong molecules.

  THE NEW LIST at the same gate, and how much of it is the same pairs. A re-screen
  that returns the same candidates has not tested anything; one that returns
  different ones has.

  WHAT CHANGED PER PAIR, both directions. Pairs that lost the interface are the
  v1 artefacts. Pairs that GAINED one are the more interesting half: a real pair
  the v1 construct was hiding, which no amount of post-hoc testing on the v1
  shortlist could ever have found.

  COVERAGE FIRST, always. 85 of 4,854 pairs have no partner alignment and were
  never built (results/v2_not_built.csv), so the denominator is 4,769 and saying
  "4,854" would overstate it.

Nothing here is interpretable until the Foster calibration says whether the gate
discriminates at all; this prints that file's verdict alongside if it exists.

Usage:
    micromamba run -n structmod python -I scripts/50_score_v2_screen.py --workers 12
"""
from __future__ import annotations

import argparse
import importlib.util as iu
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("v2-score")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "v2_out"
_fr = iu.spec_from_file_location("fr", ROOT / "scripts" / "_freshness.py")
freshness = iu.module_from_spec(_fr)
_fr.loader.exec_module(freshness)


_s = iu.spec_from_file_location("sc35", ROOT / "scripts" / "35_score_subcomplex_and_mature.py")
sc35 = iu.module_from_spec(_s); sys.modules["sc35"] = sc35; _s.loader.exec_module(sc35)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    man = pd.read_csv(ROOT / "work" / "v2_manifest.csv")

    targets, meta = [], []
    for r in man.itertuples():
        d = OUT / r.job
        if not d.is_dir():
            continue
        for sd in sc35.seed_dirs(d):
            targets.append(sd); meta.append((r.job, r.receptor, r.partner, r.construct))
    built, folded = len(man), len({m[0] for m in meta})
    log.info("COVERAGE: %d pairs in the sheet, %d built, %d folded (%.1f%% of built)",
             4854, built, folded, 100 * folded / built)
    nb = ROOT / "results" / "v2_not_built.csv"
    if nb.exists():
        log.info("  %d never built, all for a missing partner alignment; see %s",
                 len(pd.read_csv(nb)), nb.name)
    if folded < 50:
        raise SystemExit("too few folds to score yet")

    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(sc35.score_multi, targets))
    df = pd.DataFrame(rows)
    for i, k in enumerate(("job", "receptor", "partner", "construct")):
        df[k] = [m[i] for m in meta]
    df = df[df.iptm.notna()]
    best = df.sort_values("pae_min_AB").groupby(
        ["job", "receptor", "partner", "construct"], as_index=False).first()
    sc = ROOT / "results" / "v2_scores.csv"
    best.to_csv(sc, index=False)
    freshness.stamp(sc, OUT, n_pairs=len(best))

    # the v1 number for the same pair
    v1 = pd.read_csv(ROOT / "results" / "orphan_scores.csv")
    v1 = v1[v1.kind.eq("protein")] if "kind" in v1 else v1
    key = {(str(r.receptor), str(r.partner)): r.pae_min_AB for r in v1.itertuples()}
    best["pae_v1"] = [key.get((r.receptor, r.partner)) for r in best.itertuples()]
    k = best[best.pae_v1.notna()].copy()
    k["shift"] = k.pae_min_AB - k.pae_v1

    log.info("\nTHE SHIFT, by what the construct changed (%d pairs with both folds)", len(k))
    log.info("  %-18s %6s %10s %10s %9s", "construct", "n", "v1 median", "v2 median", "shift")
    for c, g in k.groupby("construct"):
        log.info("  %-18s %6d %10.2f %10.2f %+9.2f", c, len(g), g.pae_v1.median(),
                 g.pae_min_AB.median(), g["shift"].median())

    log.info("\nTHE LIST AT THE %.2f A GATE", gate)
    new = set(best.loc[best.pae_min_AB <= gate].apply(
        lambda r: (r.receptor, r.partner), axis=1)) if len(best) else set()
    old = {p for p, v in key.items() if v <= gate}
    log.info("  v1 admitted %d pairs, v2 admits %d", len(old), len(new))
    log.info("  in both: %d   only v1: %d   only v2: %d",
             len(new & old), len(old - new), len(new - old))
    if new - old:
        log.info("\n  PAIRS THE RIGHT CONSTRUCT REVEALED (v1 missed them):")
        for rec, par in sorted(new - old)[:20]:
            row = best[(best.receptor == rec) & (best.partner == par)].iloc[0]
            log.info("    %-10s + %-12s %5.2f A  (v1 %5.2f)  %s", rec, par,
                     row.pae_min_AB, row.pae_v1 if pd.notna(row.pae_v1) else float("nan"),
                     row.construct)
    if old - new:
        log.info("\n  PAIRS THE RIGHT CONSTRUCT REMOVED (v1 artefacts), top 20 by v1 score:")
        for rec, par in sorted(old - new, key=lambda p: key[p])[:20]:
            row = best[(best.receptor == rec) & (best.partner == par)]
            v2v = row.pae_min_AB.iloc[0] if len(row) else float("nan")
            log.info("    %-10s + %-12s v1 %5.2f -> v2 %5.2f  %s", rec, par, key[(rec, par)],
                     v2v, row.construct.iloc[0] if len(row) else "not folded")

    fs = ROOT / "results" / "foster_scores.csv"
    log.info("\nIS ANY OF THIS INTERPRETABLE?")
    if fs.exists():
        log.info("  the Foster calibration has been scored; read results/foster_scores.csv "
                 "for whether this gate discriminates on pairs with known answers")
    else:
        log.info("  the Foster calibration has NOT been scored yet. Until it is, this list "
                 "is a ranking, not a set of hypotheses.")
    log.info("\nwrote results/v2_scores.csv")


if __name__ == "__main__":
    main()
