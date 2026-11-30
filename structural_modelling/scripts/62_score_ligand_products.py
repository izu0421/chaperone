"""Does the pair hold up when the partner is the molecule the cell releases?

Four pairs were folded as prohormones. Each is re-folded here as every annotated
product, with the receptor chain, both alignments and the seed copied unchanged
from the v2 input, so the product is the only difference.

THE CONFOUND, STATED BEFORE THE NUMBERS. Cutting a precursor to its peptide makes
the chain shorter, and interface PAE tracks peptide length: on the Foster set,
rho = +0.312 (p = 3e-7), longer scoring worse. So a product that IMPROVES on its
precursor has partly been handed that improvement by being small, and the result
is weak evidence. A product that gets WORSE has done so against the length bias,
which makes a loss the more informative direction here.

Usage:
    micromamba run -n structmod python -I scripts/62_score_ligand_products.py
"""
from __future__ import annotations

import importlib.util as iu
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("product-score")
ROOT = Path(__file__).resolve().parent.parent

_s = iu.spec_from_file_location("sc35", ROOT / "scripts" / "35_score_subcomplex_and_mature.py")
sc35 = iu.module_from_spec(_s)
_s.loader.exec_module(sc35)


def best_pae(job_dir: Path) -> tuple[float, float, int]:
    """(min over samples, median over samples, n samples) interface PAE."""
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
    if not vals:
        return np.nan, np.nan, 0
    return float(min(vals)), float(np.median(vals)), len(vals)


def main() -> None:
    gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    man = pd.read_csv(ROOT / "work" / "product_manifest.csv")
    rows = []
    for r in man.itertuples():
        d = ROOT / "results" / "product_out" / r.job
        if not d.is_dir():
            continue
        mn, md, n = best_pae(d)
        v2d = ROOT / "results" / "v2_out" / f"V2_{r.receptor}__{r.partner}"
        v2mn, v2md, v2n = best_pae(v2d)
        rows.append({"receptor": r.receptor, "partner": r.partner,
                     "product": r.product, "span": r.uniprot_span,
                     "len": r.product_len, "precursor_len": r.v2_partner_len,
                     "pae_min": mn, "pae_med": md, "n": n,
                     "pre_min": v2mn, "pre_med": v2md})
    if not rows:
        raise SystemExit("no product folds scored")
    d = pd.DataFrame(rows).sort_values(["receptor", "partner", "pae_med"])
    d["delta"] = d.pae_med - d.pre_med
    d.to_csv(ROOT / "results" / "ligand_product_scores.csv", index=False)

    log.info("\n%-16s %-30s %5s %8s %9s %9s  %s", "pair", "product", "len",
             "PAE med", "precursor", "change", "")
    for (rec, par), g in d.groupby(["receptor", "partner"], sort=False):
        for r in g.itertuples():
            mark = ("under the gate" if r.pae_med <= gate else
                    "above the gate" if r.pre_med <= gate else "")
            log.info("%-16s %-30s %5d %8.2f %9.2f %+9.2f  %s",
                     f"{rec}+{par}", str(r.product)[:30], r.len, r.pae_med,
                     r.pre_med, r.delta, mark)
    log.info("\nGate %.2f A. Products scored as the median over AF3's samples, "
             "and the precursor the same way, so the two are comparable.", gate)
    log.info("A product that IMPROVED has been partly handed that by being shorter "
             "(Foster rho=+0.312 for length vs PAE); a product that got WORSE did so "
             "against that bias.")
    kept = d[d.pae_med <= gate]
    lost = d[(d.pre_med <= gate) & (d.pae_med > gate)]
    log.info("\n%d of %d products sit under the gate; %d pairs were under it as a "
             "precursor and are not as their product", len(kept), len(d), len(lost))
    log.info("wrote results/ligand_product_scores.csv")


if __name__ == "__main__":
    main()
