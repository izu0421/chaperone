"""Re-fold the pairs that matter with the molecule the cell actually releases.

scripts/60 measured that the "mature" construct cuts only SIGNAL, so 472 of
1,369 mature jobs fold a prohormone or an undecided precursor. Rebuilding all of
them is a v3 job. These are the ones that cannot wait, because a published or
shortlisted claim rests on each:

  GPR158 + NMS        the project's one surviving v1 candidate, folded as a
                      127-residue prohormone; neuromedin S is 33 residues
  MRGPRX2 + SPX       folded 90 residues; spexin-1 is 14, spexin-2 is 18
  MRGPRX2 + GNRH2     folded the precursor
  GPR142 + ADCYAP1    folded the precursor; PACAP-38, PACAP-27 and PRP are
                      three different ligands and the screen is asking which

ONE FOLD PER PRODUCT, never a rule that picks one. There is no principled way to
choose between ghrelin-28, ghrelin-27 and obestatin for a given receptor; which
one binds IS the question. A script that silently picks the longest would be
answering it by fiat.

NUMBERING. Chain B in the v2 input is ALREADY cut -- V2_MRGPRX2__SPX holds
UniProt 27-116 -- so a product's UniProt span must be offset into that chain
before slicing. Applying UniProt coordinates to an already-cut chain is a
documented way to cut the wrong residues, so the offset is computed from the
manifest span and the result is checked against the UniProt subsequence.

Everything else is copied from the v2 input unchanged: the receptor chain, both
alignments, the seed. The product is the only difference.

Usage:
    micromamba run -n structmod python -I scripts/61_build_correct_ligand_products.py
"""
from __future__ import annotations

import argparse
import importlib.util as iu
import json
import logging
import os
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("product")
ROOT = Path(__file__).resolve().parent.parent
V2_IN = ROOT / "work" / "v2_inputs"
OUT = ROOT / "work" / "product_inputs"
MAN = ROOT / "work" / "product_manifest.csv"
FEAT = ROOT / "work" / "uniprot_mature_features.json"
SEEDS = [1]
# The four this started with, each one carrying a published or shortlisted claim.
SEED_PAIRS = [("GPR158", "NMS"), ("MRGPRX2", "SPX"), ("MRGPRX2", "GNRH2"),
              ("GPR142", "ADCYAP1")]


def pairs_from_gate(gate: float = 3.76):
    """Every pair under the gate whose mature partner was folded as the wrong
    molecule or an undecided one, per scripts/60.

    This test turned out to be the most discriminating one available: it
    resolved MRGPRX2 to spexin-1 over spexin-2 and GPR142 to PACAP-38 over the
    PACAP-related peptide, each against a sibling of nearly identical length, so
    the length bias cannot explain the contrast. It is also immune to the
    statistics an audit invalidated, because the spans come from UniProt
    annotation and the comparison is within one pair.
    """
    import pandas as pd
    t = pd.read_csv(ROOT / "results" / "v2_receptor_topology.csv")
    a = pd.read_csv(ROOT / "results" / "mature_span_audit.csv")
    m = t[t.pae <= gate].merge(a, on="partner", how="left")
    need = m[m.case.notna() & (m.case.str.contains("ambiguous", na=False)
                               | (m.frac_not_mature.fillna(0) > 0.05))]
    return [(r.receptor, r.partner) for r in need.itertuples()]

_s37 = iu.spec_from_file_location("b37", ROOT / "scripts" / "37_build_ectodomain_arm.py")
b37 = iu.module_from_spec(_s37)
_s37.loader.exec_module(b37)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-gate", action="store_true",
                    help="every under-gate pair whose mature span is wrong or "
                         "undecided, instead of the four seed pairs")
    a = ap.parse_args()
    pairs = pairs_from_gate() if a.from_gate else SEED_PAIRS
    pairs = sorted(set(pairs) | set(SEED_PAIRS)) if a.from_gate else pairs
    log.info("%d pairs to rebuild as their actual products", len(pairs))
    OUT.mkdir(parents=True, exist_ok=True)
    feat = json.loads(FEAT.read_text())
    man = pd.read_csv(ROOT / "work" / "v2_manifest.csv").set_index("job")
    rows = pd.read_csv(MAN).to_dict("records") if MAN.exists() else []
    have = {r["job"] for r in rows}

    for rec, par in pairs:
        job = f"V2_{rec}__{par}"
        src = V2_IN / f"{job}.json"
        if not src.exists():
            log.warning("%s: no v2 input", job)
            continue
        f = feat.get(par) or {}
        if not f.get("seq"):
            log.warning("%s: no UniProt features for %s", job, par)
            continue
        # where chain B starts in UniProt numbering
        try:
            start = int(str(man.loc[job, "span"]).split("-")[0])
        except Exception:                                   # noqa: BLE001
            log.warning("%s: no usable span in the manifest", job)
            continue
        d = json.loads(src.read_text())
        ch = {c["protein"]["id"]: c["protein"] for c in d["sequences"]}
        A, B = ch["A"], ch["B"]
        qB, msaB = B["sequence"], B.get("unpairedMsa") or ""

        # BOTH, never a preference. "Prefer PEPTIDE over CHAIN" picked preptin
        # (UniProt PEPTIDE 93-126) as the ligand for IGF2 and dropped IGF-II
        # itself, which is the CHAIN 25-91 and the molecule anyone means by
        # "IGF2". A prohormone can release several products and the CHAIN can be
        # one of them; which one binds is the question, so each is folded.
        prods = []
        seen = set()
        for c in (f.get("chain") or []):
            key = (c["s"], c["e"])
            if key not in seen:
                seen.add(key)
                prods.append({"s": c["s"], "e": c["e"],
                              "desc": c.get("desc") or "chain"})
        for c in (f.get("peptide") or []):
            key = (c["s"], c["e"])
            if key not in seen:
                seen.add(key)
                prods.append(dict(c))
        if not prods:
            log.warning("%s: %s has neither PEPTIDE nor CHAIN", job, par)
            continue
        log.info("\n%s  chain B is UniProt %d-%d (%d aa); %d product(s)",
                 job, start, start + len(qB) - 1, len(qB), len(prods))
        for p in prods:
            lo, hi = p["s"] - start + 1, p["e"] - start + 1      # into chain B
            if lo < 1 or hi > len(qB) or lo >= hi:
                log.warning("   %-34s UniProt %d-%d falls outside the folded chain "
                            "-- skipped", p.get("desc") or "?", p["s"], p["e"])
                continue
            want = f["seq"][p["s"] - 1:p["e"]]
            got = qB[lo - 1:hi]
            if want != got:
                log.error("   %-34s OFFSET CHECK FAILED: chain says %r, UniProt says "
                          "%r -- skipped", p.get("desc") or "?", got[:20], want[:20])
                continue
            qp, msap = b37.slice_query(qB, msaB, lo, hi)
            assert len(qp) == hi - lo + 1, f"slice gave {len(qp)}"
            # The span is in the tag because a 28-character truncation silently
            # dropped PACAP-27: "Pituitary adenylate cyclase-activating
            # polypeptide 38" and "...polypeptide 27" both truncate to
            # "Pituitary-adenylate-cyclase-", so the second collided with the
            # first and hit the `if name in have: continue` guard before any log
            # line. The script promises one fold per product and quietly folded
            # one. "Insulin-like growth factor II Ala-25 Del" likewise became
            # ...factor-I, which reads as a different gene.
            desc = str(p.get("desc") or "product").replace(" ", "-").replace("/", "-")
            tag = f"{desc[:24]}_{p['s']}-{p['e']}"
            name = f"PR_{rec}__{par}__{tag}"
            if name in have:
                continue
            (OUT / f"{name}.json").write_text(json.dumps(
                {"name": name, "modelSeeds": SEEDS, "dialect": "alphafold3",
                 "version": 1, "sequences": [
                     {"protein": {"id": "A", "sequence": A["sequence"],
                                  "pairedMsa": A.get("pairedMsa") or "",
                                  "unpairedMsa": A.get("unpairedMsa") or "",
                                  "templates": []}},
                     {"protein": {"id": "B", "sequence": qp, "pairedMsa": msap,
                                  "unpairedMsa": msap, "templates": []}}]}))
            rows.append({"job": name, "receptor": rec, "partner": par,
                         "product": p.get("desc") or "", "uniprot_span":
                         f"{p['s']}-{p['e']}", "product_len": hi - lo + 1,
                         "v2_partner_len": len(qB),
                         "size": len(A["sequence"]) + len(qp)})
            have.add(name)
            log.info("   %-34s UniProt %4d-%-4d -> chain %3d-%-3d  %3d aa  (v2 folded %d)",
                     p.get("desc") or "?", p["s"], p["e"], lo, hi, hi - lo + 1, len(qB))

    if not rows:
        raise SystemExit("nothing built")
    m = pd.DataFrame(rows).drop_duplicates("job").sort_values("size").reset_index(drop=True)
    m["fold_order"] = m.index + 1
    tmp = MAN.with_suffix(".csv.tmp")
    m.to_csv(tmp, index=False)
    os.replace(tmp, MAN)
    log.info("\n%d jobs, %d tokens total", len(m), int(m["size"].sum()))


if __name__ == "__main__":
    main()
