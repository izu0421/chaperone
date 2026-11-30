"""Can this pipeline place a peptide on the receptor that actually binds it?

THE GAP. Tonight's product refolds concluded that ten of twelve gate hits were
precursor artefacts, on the strength of the real ligand scoring far worse than
the prohormone. That reading has an alternative: maybe the pipeline cannot place
a short peptide at all once its alignment has been sliced to 14-38 columns, in
which case every product fold fails and the conclusion is about the method.

The screen has never had this control. scripts/39 reserved arms named
P_known_positive and P_known_negative and said in its own docstring that "if
not, nothing else here means anything" -- and zero were ever folded.

THE TEST. Fold each peptide from tonight's result against its KNOWN receptor,
with the same convention as the product arm: paired omicMSA, hhfilter at 90%,
then the partner sliced to the annotated product span.

    neuromedin S  -> NMUR1, NMUR2        the real neuromedin receptors
    ghrelin-28/27 -> GHSR                the real ghrelin receptor
    spexin-1      -> GALR2, GALR3        the real spexin receptors
    PACAP-38      -> ADCYAP1R1           the real PACAP receptor
    neurotrophin-4-> NTRK2               the real NT-4 receptor

WHAT EACH OUTCOME MEANS. If the known pairs fold well, the pipeline can place a
sliced peptide and the orphan failures are about the orphans. If the known pairs
fold as badly as the orphan ones, the product arm measures slicing damage and
tonight's ten refutations say nothing. The orphan folds are the comparison, so
this is a positive control with its negatives already in hand.

Usage:
    micromamba run -n structmod python -I scripts/64_build_known_ligand_controls.py
"""
from __future__ import annotations

import importlib.util as iu
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("known")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "work" / "known_inputs"
MAN = ROOT / "work" / "known_manifest.csv"
FEAT = ROOT / "work" / "uniprot_mature_features.json"
SEEDS = [1]

_s37 = iu.spec_from_file_location("b37", ROOT / "scripts" / "37_build_ectodomain_arm.py")
b37 = iu.module_from_spec(_s37)
sys.modules["b37"] = b37
_s37.loader.exec_module(b37)
b7 = b37.b7

# (receptor gene, receptor accession, ligand gene, ligand accession, product name)
# Each is a textbook pairing, so a failure here is the method's failure.
CONTROLS = [
    ("NMUR1", "Q9HB89", "NMS", "Q5H8A3", "Neuromedin-S"),
    ("NMUR2", "Q9GZQ4", "NMS", "Q5H8A3", "Neuromedin-S"),
    ("GHSR", "Q92847", "GHRL", "Q9UBU3", "Ghrelin-28"),
    ("GHSR", "Q92847", "GHRL", "Q9UBU3", "Ghrelin-27"),
    ("GALR2", "O43603", "SPX", "Q9BT56", "Spexin-1"),
    ("GALR3", "O60755", "SPX", "Q9BT56", "Spexin-1"),
    ("ADCYAP1R1", "P41586", "ADCYAP1", "P18509",
     "Pituitary adenylate cyclase-activating polypeptide 38"),
    ("NTRK2", "Q16620", "NTF4", "P34130", "Neurotrophin-4"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feat = json.loads(FEAT.read_text())
    rows = pd.read_csv(MAN).to_dict("records") if MAN.exists() else []
    have = {r["job"] for r in rows}

    for rec, racc, lig, lacc, prod in CONTROLS:
        f = feat.get(lig) or {}
        prods = (f.get("peptide") or []) + (f.get("chain") or [])
        hit = [p for p in prods if (p.get("desc") or "").strip() == prod]
        if not hit:
            log.warning("%s: no product %r in the cached features for %s", rec, prod, lig)
            continue
        p = hit[0]
        tag = prod.replace(" ", "-")[:28]
        name = f"KN_{rec}__{lig}__{tag}"
        if name in have or (OUT / f"{name}.json").exists():
            continue
        try:
            qA, qB, rA, rB = b7.build_pair(racc, lacc)
            kA, kB = b7.hhfilter_pairs(qA, qB, rA, rB)
        except Exception as exc:                            # noqa: BLE001
            log.warning("%s + %s: MSA failed (%s)", rec, lig, str(exc)[:60])
            continue
        msaA = b7.a3m([("query", qA)] + kA)
        msaB = b7.a3m([("query", qB)] + kB)
        # the product span is UniProt numbering on the FULL ligand here, because
        # nothing has been cut yet -- unlike the product arm, where chain B was
        # already sliced and the span had to be offset
        lo, hi = p["s"], p["e"]
        if hi > len(qB):
            log.warning("%s: product %d-%d exceeds the %d-residue query", name, lo, hi, len(qB))
            continue
        want = (f.get("seq") or "")[lo - 1:hi]
        if want and qB[lo - 1:hi] != want:
            log.error("%s: OFFSET CHECK FAILED (query %r vs UniProt %r)", name,
                      qB[lo - 1:hi][:18], want[:18])
            continue
        qp, msap = b37.slice_query(qB, msaB, lo, hi)
        assert len(qp) == hi - lo + 1
        chain = lambda cid, s, m: {"protein": {"id": cid, "sequence": s, "pairedMsa": m,
                                               "unpairedMsa": m, "templates": []}}
        (OUT / f"{name}.json").write_text(json.dumps(
            {"name": name, "modelSeeds": SEEDS, "dialect": "alphafold3", "version": 1,
             "sequences": [chain("A", qA, msaA), chain("B", qp, msap)]}))
        rows.append({"job": name, "receptor": rec, "ligand": lig, "product": prod,
                     "span": f"{lo}-{hi}", "product_len": hi - lo + 1,
                     "rec_len": len(qA), "n_rows": len(kA) + 1,
                     "size": len(qA) + len(qp)})
        have.add(name)
        log.info("  %-46s %-28s %3d aa  receptor %4d aa  %d MSA rows",
                 name, prod[:28], hi - lo + 1, len(qA), len(kA) + 1)

    if not rows:
        raise SystemExit("nothing built")
    m = pd.DataFrame(rows).drop_duplicates("job").sort_values("size").reset_index(drop=True)
    m["fold_order"] = m.index + 1
    tmp = MAN.with_suffix(".csv.tmp")
    m.to_csv(tmp, index=False)
    os.replace(tmp, MAN)
    log.info("\n%d known pairs, %d tokens total", len(m), int(m["size"].sum()))
    log.info("the orphan folds in results/ligand_product_scores.csv are the comparison")


if __name__ == "__main__":
    main()
