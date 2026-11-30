"""Fold every oligomer-flagged candidate again with the partner's missing subunit present.

WHY THIS EXISTS. A partner folded as a lone chain exposes every surface its real
assembly buries, and a candidate receptor docks onto one confidently. Five of
the nineteen v1 candidates died of this, found one at a time by hand after the
gate. scripts/51 now flags the partners at risk from UniProt, and 447 of 1,007
partners in this screen are obligate oligomers -- so the flag selects work, and
this script is that work.

THE TEST. Fold the candidate with a second copy of the partner construct
present. If the candidate was sitting on the partner's own assembly face, the
second copy takes that face and the candidate's interface collapses. If the
candidate was sitting somewhere else, it survives.

ONE THING CHANGES, AND ONLY ONE. The partner chain and its alignment are copied
VERBATIM out of the v2 input JSON, never rebuilt. This project has already
retracted a result that rebuilt an MSA and a construct at the same time and read
the sum as the construct's effect: depth-matched, a +1.09 A "collapse" was
+0.15 A. So the only difference between the v2 fold and this one is the extra
chain.

THE CONTROL IS NOT OPTIONAL. Two copies of the partner are also folded alone. If
they do not pair, then a collapse in the candidate fold says nothing -- the
construct simply failed to assemble anything, which is not evidence about the
candidate. The control runs first in the fold order for that reason.

THE APPROXIMATION, STATED. For a homo-oligomer a second copy of the same chain
is the real missing subunit. For a hetero-oligomer it is a stand-in: GABA-A
needs alpha and gamma next to beta, not a second beta. The subunits of these
families are homologous and sit in structurally equivalent positions, so a
second copy still occupies the assembly face and the test still asks the right
question -- but a collapse is then evidence that the face is an assembly face,
not a measurement of the native complex. Pairs whose SUBUNIT text names specific
siblings are listed at the end for a second round that builds them properly.

Usage:
    micromamba run -n structmod python -I scripts/52_build_assembly_tests.py
    micromamba run -n structmod python -I scripts/52_build_assembly_tests.py --all-under-gate
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("asm")
ROOT = Path(__file__).resolve().parent.parent
V2_IN = ROOT / "work" / "v2_inputs"
OUT = ROOT / "work" / "assembly_inputs"
MAN = ROOT / "work" / "assembly_manifest.csv"
SEEDS = [1]                      # as v2 ran; the comparison must match it
HOMO = ("homodimer", "homotrimer", "homo-oligomer (>=4)", "disulfide dimer",
        "oligomeric (>=4)")


def siblings(txt: str) -> list[str]:
    """Gene symbols the SUBUNIT text names as the other subunits.

    Only used to report what a proper second round would need. Matches
    all-caps tokens with a digit or 3+ letters, which is what a human gene
    symbol looks like in these comments, and drops the sentence furniture.
    """
    STOP = {"THE", "AND", "WITH", "FORM", "VIA", "ATP", "GTP", "DNA", "RNA",
            "PDZ", "SH2", "SH3", "ER", "NOT", "ONE", "TWO", "MAY", "CAN",
            "SUBUNIT", "COMPLEX", "ITIM", "ITAM", "PMID"}
    toks = re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", txt or "")
    return sorted({t for t in toks if t not in STOP})[:8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-under-gate", action="store_true",
                    help="test every pair under the gate, not only the flagged ones")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    tf = ROOT / "results" / "v2_scores_triaged.csv"
    if not tf.exists():
        raise SystemExit("run scripts/51_oligomer_flag.py first")
    b = pd.read_csv(tf)
    hits = b[b.pae_min_AB <= gate].copy()
    # Half the partners cannot be classified from UniProt text at all (303
    # "unclear" + 201 "unknown" of 1,007), and the two versions of the
    # classifier were wrong in opposite directions on the cases that mattered.
    # The test itself costs two small folds, so for pairs that have already
    # passed the gate it is cheaper to MEASURE the assembly state than to guess
    # it. Restricted to poses the receptor topology says are reachable, because
    # there is nothing to learn about a pair already rejected for sitting on the
    # cytoplasmic face.
    sel = hits if a.all_under_gate else hits[hits.obligate.fillna(False)]
    tf = ROOT / "results" / "v2_receptor_topology.csv"
    if a.all_under_gate and tf.exists():
        reach = set(pd.read_csv(tf).query("verdict == 'reachable'").job)
        before = len(sel)
        sel = sel[sel.job.isin(reach)]
        log.info("topology filter: %d of %d under-gate pairs sit on a reachable "
                 "face; the rest are already out and are not folded", len(sel), before)
    log.info("%d pairs under the %.2f A gate, %d flagged obligate -> testing %d",
             len(hits), gate, int(hits.obligate.fillna(False).sum()), len(sel))
    if not len(sel):
        raise SystemExit("nothing to test")

    rows = pd.read_csv(MAN).to_dict("records") if MAN.exists() else []
    have = {r["job"] for r in rows}
    built = skipped = 0
    need_siblings = []
    for r in sel.itertuples():
        src = V2_IN / f"{r.job}.json"
        if not src.exists():
            log.warning("  %s: no v2 input on disk, skipping", r.job)
            skipped += 1
            continue
        d = json.loads(src.read_text())
        chains = {c["protein"]["id"]: c["protein"] for c in d["sequences"]}
        if set(chains) != {"A", "B"}:
            log.warning("  %s: expected chains A,B got %s", r.job, sorted(chains))
            skipped += 1
            continue
        A, B = chains["A"], chains["B"]
        if r.oligomer_class not in HOMO:
            need_siblings.append((r.receptor, r.partner, r.oligomer_class,
                                  siblings(str(r.evidence))))

        def ch(cid, p):
            return {"protein": {"id": cid, "sequence": p["sequence"],
                                "pairedMsa": p.get("pairedMsa") or "",
                                "unpairedMsa": p.get("unpairedMsa") or "",
                                "templates": []}}

        jobs = {
            # control first: if two partner copies do not pair here, a collapse
            # in the candidate fold is not evidence about the candidate
            f"ASM_ctl_{r.partner}": [ch("A", B), ch("B", B)],
            f"ASM_{r.receptor}__{r.partner}": [ch("A", A), ch("B", B), ch("C", B)],
        }
        for name, seqs in jobs.items():
            if name in have:
                continue
            (OUT / f"{name}.json").write_text(json.dumps(
                {"name": name, "modelSeeds": SEEDS, "dialect": "alphafold3",
                 "version": 1, "sequences": seqs}))
            size = sum(len(x["protein"]["sequence"]) for x in seqs)
            rows.append({"job": name, "arm": "control" if name.startswith("ASM_ctl") else "candidate",
                         "receptor": r.receptor if not name.startswith("ASM_ctl") else "",
                         "partner": r.partner, "oligomer_class": r.oligomer_class,
                         "v2_pae": r.pae_min_AB, "construct": r.construct, "size": size})
            have.add(name)
            built += 1
            log.info("  %-34s %d chains %4d tokens  (v2 %.2f A, %s)", name,
                     len(seqs), size, r.pae_min_AB, r.oligomer_class)

    man = pd.DataFrame(rows).drop_duplicates("job")
    # controls before candidates, then smallest first: a vacuous test should be
    # known before its candidate burns GPU
    man["_o"] = (man.arm != "control").astype(int)
    man = man.sort_values(["_o", "size"]).drop(columns="_o").reset_index(drop=True)
    man["fold_order"] = man.index + 1
    tmp = MAN.with_suffix(".csv.tmp")
    man.to_csv(tmp, index=False)
    os.replace(tmp, MAN)
    log.info("\nbuilt %d new jobs, skipped %d; manifest now %d jobs, %d tokens total",
             built, skipped, len(man), int(man["size"].sum()))
    log.info("  %d controls, %d candidate tests",
             int((man.arm == "control").sum()), int((man.arm == "candidate").sum()))

    if need_siblings:
        log.info("\nHETERO-OLIGOMERS: a second copy of the same chain is a stand-in here.")
        log.info("A proper second round needs the named sibling subunits:")
        for rec, par, cls, sibs in need_siblings:
            log.info("  %-10s + %-10s %-22s needs: %s", rec, par, cls,
                     ", ".join(sibs) or "(none named in SUBUNIT text)")


if __name__ == "__main__":
    main()
