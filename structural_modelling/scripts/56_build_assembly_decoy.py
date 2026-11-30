"""The control the assembly test was missing: a THIRD CHAIN THAT IS NOT THE SUBUNIT.

WHY. scripts/52 folds candidate + partner + a second copy of the partner, and
reads a PAE collapse as "the candidate was sitting on the partner's own assembly
face". That reading has a competing explanation: a three-chain prediction is
harder than a two-chain one, so PAE can rise from the extra chain alone.

The footprint overlap separates them where it is large -- GPR75+DAG1 collapses
with 73% of the candidate's footprint on the second copy, a real assembly face.
It does NOT separate them where the overlap is zero: GPR6+GABRB2 collapses by
+17.31 A with 0% overlap, which the second copy taking the face cannot explain.

So fold each pair with a third chain that is length-matched to the partner and
has nothing to do with it, drawn from another candidate's partner in this same
screen. If PAE collapses here too, the collapse is the chain count. If it does
not, the collapse in scripts/52 was the subunit.

Same chains, same alignments, same seed as the v2 fold and the assembly fold.
The decoy is chosen deterministically by length rank so the set is reproducible.

Usage:
    micromamba run -n structmod python -I scripts/56_build_assembly_decoy.py
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("decoy")
ROOT = Path(__file__).resolve().parent.parent
V2_IN = ROOT / "work" / "v2_inputs"
OUT = ROOT / "work" / "decoy_inputs"
MAN = ROOT / "work" / "decoy_manifest.csv"
SEEDS = [1]


_SEQ_CACHE: dict[str, str] = {}


def seq_of(fname: str) -> str:
    """Chain B's sequence for a v2 input file, cached."""
    if fname not in _SEQ_CACHE:
        j = json.loads((V2_IN / fname).read_text())
        ch = {c["protein"]["id"]: c["protein"] for c in j["sequences"] if "protein" in c}
        _SEQ_CACHE[fname] = ch.get("B", {}).get("sequence", "")
    return _SEQ_CACHE[fname]


def jaccard4(a: str, b: str) -> float:
    """4-mer Jaccard similarity: a cheap homology proxy, no alignment needed."""
    if not a or not b:
        return 0.0
    ka = {a[i:i + 4] for i in range(len(a) - 3)}
    kb = {b[i:i + 4] for i in range(len(b) - 3)}
    return len(ka & kb) / max(1, len(ka | kb))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v = pd.read_csv(ROOT / "results" / "assembly_verdicts.csv")
    pairs = v[["receptor", "partner", "v2_pae"]].drop_duplicates(["receptor", "partner"])
    log.info("%d pairs from the assembly test need a chain-count control", len(pairs))

    # The decoy pool is restricted to SECRETED partners (construct "mature").
    # A 4-mer homology filter was tried first and let CHRNB3 through as the
    # decoy for GABRB2: both are Cys-loop pentameric receptor subunits, about
    # 20% identical, which is far too diverged to share exact 4-mers and quite
    # close enough to pack together. Sequence similarity is the wrong criterion.
    # A secreted protein has no membrane assembly to share with a membrane
    # partner at all, which is the property the control actually needs.
    mat = pd.read_csv(ROOT / "work" / "v2_manifest.csv")
    secreted = set(mat.loc[mat.construct.eq("mature"), "job"])
    pool = []
    for f in sorted(V2_IN.glob("*.json")):
        if f.stem not in secreted:
            continue
        try:
            j = json.loads(f.read_text())
        except Exception:                                   # noqa: BLE001
            continue
        ch = {c["protein"]["id"]: c["protein"] for c in j["sequences"] if "protein" in c}
        if set(ch) != {"A", "B"}:
            continue
        stem = f.stem.replace("V2_", "")
        if "__" not in stem:
            continue
        rec, par = stem.split("__", 1)
        pool.append((par, len(ch["B"]["sequence"]), f.name, rec))
    log.info("decoy pool: %d SECRETED partner chains", len(pool))

    rows = pd.read_csv(MAN).to_dict("records") if MAN.exists() else []
    have = {r["job"] for r in rows}
    built = 0
    for p in pairs.itertuples():
        src = V2_IN / f"V2_{p.receptor}__{p.partner}.json"
        if not src.exists():
            log.warning("  no v2 input for %s+%s", p.receptor, p.partner)
            continue
        j = json.loads(src.read_text())
        ch = {c["protein"]["id"]: c["protein"] for c in j["sequences"]}
        A, B = ch["A"], ch["B"]
        L = len(B["sequence"])
        # closest in length, different protein, different receptor, and NOT a
        # structural relative. The first build picked CHRNB3 as the decoy for
        # GABRB2 -- both are Cys-loop pentameric receptor subunits, so they
        # would genuinely pack together and the control would have tested the
        # same thing it was meant to rule out. 4-mer Jaccard stands in for
        # homology: unrelated proteins sit near 0.02, relatives well above.
        seqB = B["sequence"]
        cand = [x for x in pool
                if x[0] != p.partner and x[3] != p.receptor
                and x[0][:4] != p.partner[:4]
                and jaccard4(seqB, seq_of(x[2])) < 0.06]
        cand.sort(key=lambda x: (abs(x[1] - L), x[0]))
        if not cand:
            continue
        dpar, dlen, dfile, _ = cand[0]
        D = {c["protein"]["id"]: c["protein"]
             for c in json.loads((V2_IN / dfile).read_text())["sequences"]}["B"]

        def mk(cid, pr):
            return {"protein": {"id": cid, "sequence": pr["sequence"],
                                "pairedMsa": pr.get("pairedMsa") or "",
                                "unpairedMsa": pr.get("unpairedMsa") or "",
                                "templates": []}}

        name = f"DEC_{p.receptor}__{p.partner}__{dpar}"
        if name in have:
            continue
        (OUT / f"{name}.json").write_text(json.dumps(
            {"name": name, "modelSeeds": SEEDS, "dialect": "alphafold3",
             "version": 1, "sequences": [mk("A", A), mk("B", B), mk("C", D)]}))
        size = len(A["sequence"]) + len(B["sequence"]) + len(D["sequence"])
        rows.append({"job": name, "receptor": p.receptor, "partner": p.partner,
                     "decoy": dpar, "partner_len": L, "decoy_len": dlen,
                     "v2_pae": p.v2_pae, "size": size,
                     "decoy_sim": jaccard4(B["sequence"], D["sequence"])})
        have.add(name)
        built += 1
        sim = jaccard4(B["sequence"], D["sequence"])
        log.info("  %-34s decoy %-9s %3d aa vs partner %3d aa  4-mer sim %.3f",
                 name, dpar, dlen, L, sim)

    man = pd.DataFrame(rows).drop_duplicates("job").sort_values("size").reset_index(drop=True)
    man["fold_order"] = man.index + 1
    tmp = MAN.with_suffix(".csv.tmp")
    man.to_csv(tmp, index=False)
    os.replace(tmp, MAN)
    log.info("\nbuilt %d, manifest %d jobs, %d tokens", built, len(man),
             int(man["size"].sum()))
    bad = man[(man.decoy_len - man.partner_len).abs() > 0.25 * man.partner_len]
    if len(bad):
        log.warning("%d decoys differ from their partner by >25%% in length; the "
                    "chain-count control is only as good as that match:", len(bad))
        for r in bad.itertuples():
            log.warning("   %s: decoy %d aa vs partner %d aa", r.job, r.decoy_len,
                        r.partner_len)


if __name__ == "__main__":
    main()
