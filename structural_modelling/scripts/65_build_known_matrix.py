"""Every known peptide against every known receptor: the diagonal is the answer.

scripts/64 folded 8 textbook pairs and found only 3 clear the screen's gate, with
an orphan outranking the true receptor for 2 of 4 peptides. That is a strong
signal but it has no negatives: each peptide was folded against its own receptor
and nothing else, so "GHSR scores 8.77" could mean the method is bad OR that
8.77 is simply what this construct gives everywhere.

A full cross gives both at once. Fold each peptide against each receptor:

                NMUR1 NMUR2 GHSR GALR2 GALR3 ADCYAP1R1 NTRK2
  neuromedin S    *     *
  ghrelin-28                 *
  spexin-1                        *     *
  PACAP-38                                       *
  neurotrophin-4                                        *

The starred cells are true pairs; every other cell is a negative that is matched
on construct, on alignment convention, on receptor class and on peptide -- which
is what [[feedback_negative_control_matching]] asks for and what a decoy drawn
from elsewhere would not give.

WHAT IT MEASURES, in the regime the screen actually runs in:
  - AUROC of interface PAE over 8 positives and ~27 negatives;
  - per peptide, does its true receptor rank FIRST among seven? That is the
    deorphanisation question, and the Foster calibration answered it only for
    full-length constructs on alignments 7,905 rows deep.

Usage:
    micromamba run -n structmod python -I scripts/65_build_known_matrix.py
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
log = logging.getLogger("matrix")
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

# The known receptors, plus THE ORPHANS THAT APPEARED TO BEAT THEM. Those
# comparisons were made across two arms, and a cross-arm PAE comparison has been
# wrong twice today. Putting the orphans in the same matrix, folded in the same
# pass against the same peptides, removes the question entirely: the orphan and
# the true receptor then differ only in being different receptors.
#
# An earlier note blamed the cross-arm gap on paired-alignment depth (the
# orphans had 2-8x more rows). That explanation does not survive: depth does not
# predict interface PAE across 1,592 screen pairs (rho = -0.022, p = 0.37) and
# the under-gate rate is flat across depth quintiles. So the orphan advantage is
# unexplained, and this matrix is how to find out whether it is real.
RECEPTORS = [("NMUR1", "Q9HB89"), ("NMUR2", "Q9GZQ4"), ("GHSR", "Q92847"),
             ("GALR2", "O43603"), ("GALR3", "O60755"),
             ("ADCYAP1R1", "P41586"), ("NTRK2", "Q16620"),
             # the orphans, from results/ligand_product_scores.csv
             ("MRGPRX2", "Q96LB1"), ("MRGPRX4", "Q96LB0"), ("MRGPRX1", "Q96LB2"),
             ("GPRC5A", "Q8NFJ5"), ("GPR142", "Q7Z601"), ("GPR158", "Q5T848"),
             ("GPR32", "O75388")]
PEPTIDES = [("NMS", "Q5H8A3", "Neuromedin-S", {"NMUR1", "NMUR2"}),
            ("GHRL", "Q9UBU3", "Ghrelin-28", {"GHSR"}),
            ("SPX", "Q9BT56", "Spexin-1", {"GALR2", "GALR3"}),
            ("ADCYAP1", "P18509",
             "Pituitary adenylate cyclase-activating polypeptide 38", {"ADCYAP1R1"}),
            ("NTF4", "P34130", "Neurotrophin-4", {"NTRK2"})]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feat = json.loads(FEAT.read_text())
    rows = pd.read_csv(MAN).to_dict("records") if MAN.exists() else []
    have = {r["job"] for r in rows}
    built = skipped = 0

    for lig, lacc, prod, true_recs in PEPTIDES:
        f = feat.get(lig) or {}
        hit = [p for p in (f.get("peptide") or []) + (f.get("chain") or [])
               if (p.get("desc") or "").strip() == prod]
        if not hit:
            log.warning("%s: product %r not in the cached features", lig, prod)
            continue
        p = hit[0]
        for rec, racc in RECEPTORS:
            tag = prod.replace(" ", "-")[:24]
            name = f"KN_{rec}__{lig}__{tag}"
            if name in have or (OUT / f"{name}.json").exists():
                skipped += 1
                continue
            try:
                qA, qB, rA, rB = b7.build_pair(racc, lacc)
                kA, kB = b7.hhfilter_pairs(qA, qB, rA, rB)
            except Exception as exc:                        # noqa: BLE001
                log.warning("%s + %s: MSA failed (%s)", rec, lig, str(exc)[:50])
                continue
            msaA = b7.a3m([("query", qA)] + kA)
            msaB = b7.a3m([("query", qB)] + kB)
            lo, hi = p["s"], p["e"]
            want = (f.get("seq") or "")[lo - 1:hi]
            if hi > len(qB) or (want and qB[lo - 1:hi] != want):
                log.error("%s: span %d-%d does not match the query", name, lo, hi)
                continue
            qp, msap = b37.slice_query(qB, msaB, lo, hi)
            ch = lambda cid, s, m: {"protein": {"id": cid, "sequence": s,
                                                "pairedMsa": m, "unpairedMsa": m,
                                                "templates": []}}
            (OUT / f"{name}.json").write_text(json.dumps(
                {"name": name, "modelSeeds": SEEDS, "dialect": "alphafold3",
                 "version": 1, "sequences": [ch("A", qA, msaA), ch("B", qp, msap)]}))
            rows.append({"job": name, "receptor": rec, "ligand": lig, "product": prod,
                         "span": f"{lo}-{hi}", "product_len": hi - lo + 1,
                         "rec_len": len(qA), "n_rows": len(kA) + 1,
                         "size": len(qA) + len(qp),
                         "is_true_pair": rec in true_recs})
            have.add(name)
            built += 1

    if not rows:
        raise SystemExit("nothing built")
    m = pd.DataFrame(rows).drop_duplicates("job")
    # the 8 rows scripts/64 wrote have no is_true_pair column; fill it in
    truth = {(r, l) for l, _, _, recs in PEPTIDES for r in recs}
    m["is_true_pair"] = [bool(x) if pd.notna(x) else (r, l) in truth
                         for x, r, l in zip(m.get("is_true_pair", pd.Series([None] * len(m))),
                                            m.receptor, m.ligand)]
    m = m.sort_values("size").reset_index(drop=True)
    m["fold_order"] = m.index + 1
    tmp = MAN.with_suffix(".csv.tmp")
    m.to_csv(tmp, index=False)
    os.replace(tmp, MAN)
    log.info("built %d new, %d already present; matrix is %d cells, %d tokens",
             built, skipped, len(m), int(m["size"].sum()))
    log.info("  %d true pairs, %d matched negatives",
             int(m.is_true_pair.sum()), int((~m.is_true_pair).sum()))


if __name__ == "__main__":
    main()
