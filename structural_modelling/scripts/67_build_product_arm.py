"""Build the controlled product arm: every fold carries its own controls.

WHY THIS EXISTS, AND WHY IT IS NOT A SCREEN-WIDE SWEEP.

`scripts/61` re-folded 13 under-gate pairs as their annotated products and 10
ended up above the gate. That was published as 10 precursor artefacts. It is
not, and the control that says so was already in the repo:
`results/subcomplex_scores.csv`, arms X_baseline (uncut) and M_mature (cut),
27 pairs, 18-34 residues removed, identical MSA row counts in BOTH chains.

    cutting a partner AT ALL:  mean +1.11, median +0.06, sd 3.14 A, max +12.22 A
                               worse in 16 of 27
                               4 of 10 under-gate pairs pushed ABOVE the gate
                               1 of 17 above-gate pairs rescued below it

Against that null, 0 of 13 product losses clear the maximum and 4 clear 2 sd.
Compounding it, 4 of the 7 textbook receptor-hormone pairs in
`results/known_matrix_scores.csv` ALSO fail the 3.76 A gate as their real mature
product. A majority of genuine pairs failing is the same outcome the refold
produced, so at this n a loss is not attributable to the pair.

So the fix is not more pairs, it is more CONTROLS PER PAIR, folded in the same
pass. Every pair here gets three kinds of job:

    product    one per annotated CHAIN or PEPTIDE, never a rule that picks one
    precursor  the unmodified v2 construct, same pass, same GPU
    decoy      the SAME number of residues removed from the same terminus, at a
               boundary >= 10 aa from every annotated cleavage site

The decoy is the one that matters and the one the first arm lacked. Without it
"cut to the right molecule" and "cut at all" are the same experiment.

TIERS, in the order they should be folded.

    T0  the 7 known-true pairs' PRECURSORS. Their mature products are already
        folded in results/known_matrix_scores.csv, so this closes a paired
        contrast the project has never measured: what does the product-minus-
        precursor delta look like for pairs that ARE real? Every loss elsewhere
        in the arm is read against this.
    T1  live UNDER-gate candidates whose construct is not a released product and
        which have never been product-refolded. These are falsification tests on
        the pairs the shortlist currently rests on, so they are worth more than
        any hit-hunt.
    T2  pairs ABOVE the gate, within 2 A of it, whose construct is wrong or
        undecided. The reverse direction nobody has tested: a real pair the
        prohormone was hiding. No post-hoc test on a shortlist can find these.
    T3  pairs whose current construct IS a genuine product but which have
        untested siblings from the same precursor.

WHAT THIS SCRIPT DOES NOT DO. It does not launch anything. It writes inputs and
a manifest and prints the cost, because the GPUs are finishing v2.

Usage:
    micromamba run -n structmod python -I scripts/67_build_product_arm.py
    micromamba run -n structmod python -I scripts/67_build_product_arm.py --tiers T0,T1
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
log = logging.getLogger("arm")
ROOT = Path(__file__).resolve().parent.parent
V2_IN = ROOT / "work" / "v2_inputs"
KNOWN_IN = ROOT / "work" / "known_inputs"
OUT = ROOT / "work" / "arm_inputs"
MAN = ROOT / "work" / "arm_manifest.csv"
SKIP = ROOT / "results" / "arm_skipped.csv"
FEAT = ROOT / "work" / "uniprot_mature_features.json"
SEEDS = [1]
GATE_DEFAULT = 3.76
MIN_CLEARANCE = 4             # below this a "decoy" is just the product again

_s37 = iu.spec_from_file_location("b37", ROOT / "scripts" / "37_build_ectodomain_arm.py")
b37 = iu.module_from_spec(_s37)
_s37.loader.exec_module(b37)

KNOWN_TRUE = [("ADCYAP1R1", "ADCYAP1"), ("GALR2", "SPX"), ("GALR3", "SPX"),
              ("GHSR", "GHRL"), ("NMUR1", "NMS"), ("NMUR2", "NMS"),
              ("NTRK2", "NTF4")]


def mismatches(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def products_of(f: dict) -> list[dict]:
    """Every annotated released species: CHAIN or PEPTIDE, both, never a rule.

    scripts/60 used to test "exactly one PEPTIDE" before "exactly one CHAIN",
    which discarded every CHAIN whenever one PEPTIDE existed: FGA resolved to
    fibrinopeptide A and threw away fibrinogen alpha chain 36-866. Order here is
    presentation only -- all of them are kept.
    """
    out, seen = [], set()
    for kind in ("chain", "peptide"):
        for c in (f.get(kind) or []):
            key = (c["s"], c["e"])
            if key in seen:
                continue
            seen.add(key)
            out.append({"s": c["s"], "e": c["e"],
                        "desc": c.get("desc") or kind, "kind": kind})
    return out


def decoy_window(qB: str, start: int, length: int, boundaries: set[int]):
    """A cut of the SAME length, at a boundary as far as possible from any real
    cleavage site.

    Returns (lo, hi, clearance) in 1-based chain-B coordinates, or None.

    Taking the BEST AVAILABLE clearance and recording it, instead of refusing
    below a fixed 10 aa, is deliberate. The strict rule left 62 of 127 products
    with no decoy at all, and a product with no decoy has no control -- which is
    exactly the hole this arm exists to close. A short precursor carrying many
    annotated products simply has nowhere to put a distant cut; a 6 aa clearance
    still answers "is it this molecule or just a cut of this size", and the
    clearance travels with the row so scoring can discount it. Only a window
    that is essentially the product itself (< MIN_CLEARANCE) is refused.
    """
    n = len(qB)
    if length >= n or length < 5:
        return None
    best, best_clear = None, -1
    for lo in range(1, n - length + 2):
        hi = lo + length - 1
        if boundaries:
            clear = min(min(abs((lo + start - 1) - b) for b in boundaries),
                        min(abs((hi + start - 1) - b) for b in boundaries))
        else:
            clear = 99
        if clear > best_clear:
            best, best_clear = (lo, hi), clear
    if best is None or best_clear < MIN_CLEARANCE:
        return None
    return best[0], best[1], best_clear


def write_job(name: str, A: dict, seq: str, msa: str) -> int:
    (OUT / f"{name}.json").write_text(json.dumps(
        {"name": name, "modelSeeds": SEEDS, "dialect": "alphafold3", "version": 1,
         "sequences": [
             {"protein": {"id": "A", "sequence": A["sequence"],
                          "pairedMsa": A.get("pairedMsa") or "",
                          "unpairedMsa": A.get("unpairedMsa") or "", "templates": []}},
             {"protein": {"id": "B", "sequence": seq, "pairedMsa": msa,
                          "unpairedMsa": msa, "templates": []}}]}))
    return len(A["sequence"]) + len(seq)


def select(gate: float) -> pd.DataFrame:
    """Pick the pairs for T1/T2/T3 from the corrected audit."""
    a = pd.read_csv(ROOT / "results" / "mature_span_audit.csv")
    v = pd.read_csv(ROOT / "results" / "v2_scores.csv")
    v = v[v.construct.eq("mature")]
    j = v.merge(a, on="partner", how="left")

    def span(s):
        try:
            x = str(s).split("-")
            return int(x[0]), int(x[1])
        except Exception:                                   # noqa: BLE001
            return None
    j["cur"] = j.cur_span.map(span)
    j["right"] = j.right_span.map(span)

    def status(r):
        if "ambiguous" in str(r.case):
            return "undecided"
        if r.right is None:
            return "no product"
        return "already a product" if r.right == r.cur else "wrong molecule"
    j["status"] = j.apply(status, axis=1)

    # already product-refolded by scripts/61 -- do not pay for them twice
    done = set()
    lp = ROOT / "results" / "ligand_product_scores.csv"
    if lp.exists():
        done = {(r.receptor, r.partner) for r in pd.read_csv(lp).itertuples()}
    j["done"] = [(r.receptor, r.partner) in done for r in j.itertuples()]

    j["tier"] = None
    exposed = j.status.isin(["wrong molecule", "undecided"])
    j.loc[exposed & (j.pae_min_AB <= gate) & ~j.done, "tier"] = "T1"
    j.loc[exposed & (j.pae_min_AB > gate) & (j.pae_min_AB <= gate + 2)
          & ~j.done, "tier"] = "T2"
    j.loc[j.status.eq("already a product") & (j.n_products > 1)
          & (j.pae_min_AB <= gate + 2) & ~j.done, "tier"] = "T3"
    return j[j.tier.notna()].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=float, default=GATE_DEFAULT)
    ap.add_argument("--tiers", default="T0,T1,T2,T3")
    a = ap.parse_args()
    want = set(a.tiers.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    feat = json.loads(FEAT.read_text())
    v2man = pd.read_csv(ROOT / "work" / "v2_manifest.csv").set_index("job")
    rows, skipped = [], []

    # ---------------- T0: the known-true precursors --------------------------
    if "T0" in want:
        kman = ROOT / "work" / "known_manifest.csv"
        if not kman.exists():
            log.warning("T0 skipped: %s missing", kman)
        else:
            km = pd.read_csv(kman)
            for rec, par in KNOWN_TRUE:
                g = km[(km.receptor == rec) & (km.ligand == par)]
                if not len(g):
                    skipped.append({"tier": "T0", "receptor": rec, "partner": par,
                                    "reason": "no known_manifest row"})
                    continue
                src = KNOWN_IN / f"{g.iloc[0].job}.json"
                if not src.exists():
                    skipped.append({"tier": "T0", "receptor": rec, "partner": par,
                                    "reason": f"no input {src.name}"})
                    continue
                d = json.loads(src.read_text())
                ch = {c["protein"]["id"]: c["protein"] for c in d["sequences"]}
                A = ch["A"]
                f = feat.get(par) or {}
                if not f.get("seq"):
                    skipped.append({"tier": "T0", "receptor": rec, "partner": par,
                                    "reason": "no UniProt features"})
                    continue
                sig = max([x["e"] for x in (f.get("signal") or [])], default=0)
                pre = f["seq"][sig:]            # the v2 "mature" convention
                name = f"ARM_T0_{rec}__{par}__precursor_{sig+1}-{len(f['seq'])}"
                size = write_job(name, A, pre, "")
                rows.append({"job": name, "tier": "T0", "kind": "precursor",
                             "receptor": rec, "partner": par,
                             "product": "PRECURSOR (signal cut only)",
                             "uniprot_span": f"{sig+1}-{len(f['seq'])}",
                             "product_len": len(pre), "size": size})

    # ---------------- T1/T2/T3: products + precursor + decoy -----------------
    sel = select(a.gate) if want & {"T1", "T2", "T3"} else pd.DataFrame()
    if len(sel):
        sel = sel[sel.tier.isin(want)]
    log.info("selected %d pairs: %s", len(sel),
             sel.tier.value_counts().to_dict() if len(sel) else {})

    for r in sel.itertuples():
        rec, par, tier = r.receptor, r.partner, r.tier
        job = f"V2_{rec}__{par}"
        src = V2_IN / f"{job}.json"
        if not src.exists():
            skipped.append({"tier": tier, "receptor": rec, "partner": par,
                            "reason": "no v2 input"})
            continue
        f = feat.get(par) or {}
        if not f.get("seq"):
            skipped.append({"tier": tier, "receptor": rec, "partner": par,
                            "reason": "no UniProt features"})
            continue
        try:
            start = int(str(v2man.loc[job, "span"]).split("-")[0])
        except Exception:                                   # noqa: BLE001
            skipped.append({"tier": tier, "receptor": rec, "partner": par,
                            "reason": "no usable span in v2 manifest"})
            continue
        d = json.loads(src.read_text())
        ch = {c["protein"]["id"]: c["protein"] for c in d["sequences"]}
        A, B = ch["A"], ch["B"]
        qB, msaB = B["sequence"], B.get("unpairedMsa") or ""

        prods = products_of(f)
        if not prods:
            skipped.append({"tier": tier, "receptor": rec, "partner": par,
                            "reason": "no CHAIN or PEPTIDE annotated"})
            continue

        boundaries = set()
        for p in prods:
            boundaries |= {p["s"], p["e"]}

        built_any = False
        for p in prods:
            lo, hi = p["s"] - start + 1, p["e"] - start + 1
            if lo < 1 or hi > len(qB) or lo >= hi:
                skipped.append({"tier": tier, "receptor": rec, "partner": par,
                                "product": p["desc"],
                                "uniprot_span": f"{p['s']}-{p['e']}",
                                "reason": "span falls outside the folded chain"})
                continue
            want_seq, got = f["seq"][p["s"] - 1:p["e"]], qB[lo - 1:hi]
            # A SUBSTITUTION IS NOT A FRAME ERROR. The old guard refused on any
            # inequality, which silently dropped 19 products over 8 partners --
            # 6 of them losing every product -- because the omicMSA query
            # carries a different allele (CCL23 V106M, CCL15 I24T). A frame
            # error shifts everything; a polymorphism moves one residue.
            nm = mismatches(want_seq, got)
            if len(want_seq) != len(got) or nm > max(1, len(want_seq) // 20):
                skipped.append({"tier": tier, "receptor": rec, "partner": par,
                                "product": p["desc"],
                                "uniprot_span": f"{p['s']}-{p['e']}",
                                "reason": f"frame check failed: {nm} mismatches "
                                          f"over {len(want_seq)} aa"})
                continue
            qp, msap = b37.slice_query(qB, msaB, lo, hi)
            desc = str(p["desc"]).replace(" ", "-").replace("/", "-")
            tag = f"{desc[:24]}_{p['s']}-{p['e']}"
            name = f"ARM_{tier}_{rec}__{par}__{tag}"
            size = write_job(name, A, qp, msap)
            rows.append({"job": name, "tier": tier, "kind": "product",
                         "receptor": rec, "partner": par, "product": p["desc"],
                         "uniprot_span": f"{p['s']}-{p['e']}",
                         "product_len": len(qp), "size": size,
                         "n_mismatch": nm, "v2_pae": r.pae_min_AB})
            built_any = True

            # the decoy: same length removed, boundary far from any real site
            dw = decoy_window(qB, start, len(qp), boundaries)
            if dw is None:
                skipped.append({"tier": tier, "receptor": rec, "partner": par,
                                "product": p["desc"], "reason":
                                "chain too short for a same-length decoy cut"})
            else:
                dlo, dhi, clearance = dw
                dq, dmsa = b37.slice_query(qB, msaB, dlo, dhi)
                dname = f"ARM_{tier}_{rec}__{par}__DECOY_{dlo}-{dhi}"
                if not (OUT / f"{dname}.json").exists():
                    dsize = write_job(dname, A, dq, dmsa)
                    rows.append({"job": dname, "tier": tier, "kind": "decoy",
                                 "receptor": rec, "partner": par,
                                 "product": f"decoy cut matched to {p['desc']}",
                                 "uniprot_span": f"{dlo+start-1}-{dhi+start-1}",
                                 "product_len": len(dq), "size": dsize,
                                 "decoy_clearance": clearance,
                                 "v2_pae": r.pae_min_AB})

        # the matched precursor, same pass
        if built_any:
            pname = f"ARM_{tier}_{rec}__{par}__PRECURSOR"
            if not (OUT / f"{pname}.json").exists():
                psize = write_job(pname, A, qB, msaB)
                rows.append({"job": pname, "tier": tier, "kind": "precursor",
                             "receptor": rec, "partner": par,
                             "product": "PRECURSOR (the v2 construct)",
                             "uniprot_span": str(v2man.loc[job, "span"]),
                             "product_len": len(qB), "size": psize,
                             "v2_pae": r.pae_min_AB})

    if not rows:
        raise SystemExit("nothing built")
    m = (pd.DataFrame(rows).drop_duplicates("job")
         .sort_values(["tier", "size"]).reset_index(drop=True))
    m["fold_order"] = m.index + 1
    tmp = MAN.with_suffix(".csv.tmp")
    m.to_csv(tmp, index=False)
    os.replace(tmp, MAN)
    if skipped:
        pd.DataFrame(skipped).to_csv(SKIP, index=False)

    log.info("\n%s", "=" * 72)
    log.info("THE ARM: %d folds", len(m))
    log.info("%s", "=" * 72)
    log.info("  %-6s %7s %9s %9s %7s", "tier", "folds", "products", "precursor", "decoy")
    for t, g in m.groupby("tier"):
        k = g.kind.value_counts()
        log.info("  %-6s %7d %9d %9d %7d", t, len(g), k.get("product", 0),
                 k.get("precursor", 0), k.get("decoy", 0))
    log.info("  %-6s %7d %9d %9d %7d", "all", len(m),
             (m.kind == "product").sum(), (m.kind == "precursor").sum(),
             (m.kind == "decoy").sum())
    log.info("\n  pairs: %d   tokens: %d   at 52 s/fold ~ %.1f GPU-h",
             m.groupby(["receptor", "partner"]).ngroups, int(m["size"].sum()),
             len(m) * 52 / 3600)
    if skipped:
        s = pd.DataFrame(skipped)
        log.info("\n  %d products/pairs NOT built, with reasons in %s:",
                 len(s), SKIP.name)
        for why, g in s.groupby("reason"):
            log.info("    %-56s %d", why[:56], len(g))
    log.info("\nwrote %s and %d inputs to %s", MAN.name, len(m), OUT)
    log.info("NOT launched. The GPUs are finishing v2.")


if __name__ == "__main__":
    main()
