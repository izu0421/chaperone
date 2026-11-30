"""Did the candidate dock onto the partner's own assembly face?

Three numbers per pair, and the order matters because each makes the next
readable or meaningless:

  1. THE CONTROL. Two copies of the partner construct, folded alone. If they do
     not pair, this partner's test is VACUOUS: a collapse in the candidate fold
     would then mean only that the construct assembles nothing, which is not
     evidence about the candidate. Reported first, and a vacuous control
     suppresses the verdict instead of producing one.

  2. THE CANDIDATE'S INTERFACE, with the extra subunit present, against the same
     pair's v2 fold. Everything else is identical -- same chains, same
     alignments, same seed -- so the difference is the extra chain and nothing
     else.

  3. THE FOOTPRINT OVERLAP, which is the mechanism rather than the symptom. Of
     the partner residues the receptor touches, how many are residues the
     partner's own copy touches? GPR83 on GRIA4 scored 78%, a 7.7x enrichment
     over a randomly placed footprint, and that is what made the call certain
     instead of suggestive. A pair can keep a low PAE and still be sitting on
     the assembly face if the second copy simply failed to compete.

Usage:
    micromamba run -n structmod python -I scripts/53_score_assembly_tests.py
"""
from __future__ import annotations

import json
import importlib.util as iu
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("asm-score")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "assembly_out"
CUT = 4.5
_fr = iu.spec_from_file_location("fr", ROOT / "scripts" / "_freshness.py")
freshness = iu.module_from_spec(_fr)
_fr.loader.exec_module(freshness)



def seed_dirs(d: Path) -> list[Path]:
    subs = [p for p in sorted(d.glob("seed-*")) if p.is_dir()]
    return subs or ([d] if list(d.glob("*_summary_confidences.json")) else [])


def contacts(atoms_a, atoms_b):
    from scipy.spatial import cKDTree
    ca = np.array([a.coord for a in atoms_a])
    cb = np.array([a.coord for a in atoms_b])
    if not len(ca) or not len(cb):
        return 0, set(), set(), np.nan
    t = cKDTree(cb)
    pairs = t.query_ball_point(ca, CUT)
    n = int(sum(len(p) for p in pairs))
    rA = {atoms_a[i].get_parent().id[1] for i, p in enumerate(pairs) if p}
    rB = {atoms_b[j].get_parent().id[1] for p in pairs for j in p}
    return n, rA, rB, float(t.query(ca, k=1)[0].min())


def score(d: Path) -> dict:
    rec: dict = {"job": d.name, "note": ""}
    f = sorted(d.glob("*_summary_confidences.json"))
    if len(f) != 1:
        return {**rec, "note": f"{len(f)} summaries"}
    s = json.loads(f[0].read_text())
    cpe = s.get("chain_pair_pae_min")
    rec["iptm"] = s.get("iptm")
    rec["n_chain"] = len(cpe) if isinstance(cpe, list) else np.nan
    if isinstance(cpe, list) and len(cpe) >= 2:
        rec["pae_AB"] = cpe[0][1]                      # receptor <-> partner
        if len(cpe) >= 3:
            rec["pae_AC"] = cpe[0][2]                  # receptor <-> second copy
            rec["pae_BC"] = cpe[1][2]                  # partner <-> second copy
    cif = sorted(d.glob("*_model.cif"))
    if not cif:
        return {**rec, "note": "no cif"}
    try:
        from Bio.PDB import MMCIFParser
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            st = MMCIFParser(QUIET=True).get_structure(d.name, str(cif[0]))
        ch = [[a for a in c.get_atoms() if a.element != "H"] for c in next(iter(st))]
        if len(ch) == 2:                               # the control: B vs B
            n, _, _, sep = contacts(ch[0], ch[1])
            rec["n_contact_BC"] = n
            rec["min_sep_BC"] = sep
        elif len(ch) >= 3:
            nAB, _, resB_from_A, sepAB = contacts(ch[0], ch[1])
            nBC, _, resB_from_C, _ = contacts(ch[2], ch[1])
            rec["n_contact_AB"] = nAB
            rec["n_contact_BC"] = nBC
            rec["min_sep_AB"] = sepAB
            # the mechanism: is the receptor's footprint the assembly footprint?
            if resB_from_A and resB_from_C:
                inter = resB_from_A & resB_from_C
                rec["overlap_frac"] = len(inter) / len(resB_from_A)
                nres_B = len({a.get_parent().id[1] for a in ch[1]})
                # expected overlap if the receptor footprint were placed at random
                exp = len(resB_from_A) * len(resB_from_C) / max(1, nres_B)
                rec["overlap_enrich"] = len(inter) / exp if exp else np.nan
                rec["n_res_A_on_B"] = len(resB_from_A)
                rec["n_res_C_on_B"] = len(resB_from_C)
    except Exception as exc:                                    # noqa: BLE001
        rec["note"] = f"cif: {str(exc)[:40]}"
    return rec


def main() -> None:
    man = pd.read_csv(ROOT / "work" / "assembly_manifest.csv")
    rows = []
    for r in man.itertuples():
        d = OUT / r.job
        if not d.is_dir():
            continue
        for sd in seed_dirs(d):
            rows.append({**score(sd), "arm": r.arm, "receptor": r.receptor,
                         "partner": r.partner, "oligomer_class": r.oligomer_class,
                         "v2_pae": r.v2_pae})
    if not rows:
        raise SystemExit("nothing folded yet")
    df = pd.DataFrame(rows)
    done = {str(x) for x in df.job}
    log.info("%d of %d jobs scored", len(done), len(man))

    # One row per partner, not five. `set_index("partner")` kept every sample and
    # the loop below overwrote ok[p] on each, so the verdict was whichever row
    # landed last -- always seed-1_sample-4. ASIP's five samples give 93, 109,
    # 140, 60, 59 contacts; the last is 59, so a control that paired in 3 of 5
    # samples was recorded as never pairing and its candidate became
    # INCONCLUSIVE. The median is the honest summary.
    ctl = (df[df.arm.eq("control")]
           .groupby("partner")
           .agg({c: "median" for c in ("n_contact_BC", "pae_BC", "min_sep_BC")
                 if c in df.columns}))
    log.info("\n1. THE CONTROLS -- do two copies of the partner pair at all?")
    log.info("   %-12s %10s %10s  %s", "partner", "contacts", "PAE B-C", "readable?")
    ok = {}
    for p, r in ctl.iterrows():
        good = bool(r.get("n_contact_BC", 0) >= 100)
        ok[p] = good
        log.info("   %-12s %10.0f %10s  %s", p, r.get("n_contact_BC", np.nan),
                 f"{r.get('pae_BC', np.nan):.2f}" if pd.notna(r.get("pae_BC")) else "-",
                 "yes" if good else "NO -- test is vacuous for this partner")

    cand = df[df.arm.eq("candidate")]
    log.info("\n2 & 3. THE CANDIDATES")
    log.info("   %-22s %7s %7s %8s %9s %8s  %s", "pair", "v2", "+subunit", "shift",
             "overlap", "enrich", "verdict")
    out = []
    for r in cand.sort_values("v2_pae").itertuples():
        shift = r.pae_AB - r.v2_pae if pd.notna(getattr(r, "pae_AB", None)) else np.nan
        ovl = getattr(r, "overlap_frac", np.nan)
        enr = getattr(r, "overlap_enrich", np.nan)
        # FOOTPRINT FIRST, PAE SHIFT NEVER. A decoy control (scripts/56/57)
        # measured the cost of simply adding a matched-size third chain at a
        # median +10.92 A -- larger than this test's own effects -- and in 5 of
        # 11 pairs an unrelated chain wrecked the fold harder than the real
        # subunit, so the shift cannot be corrected by subtraction either. The
        # overlap is computed inside ONE structure and the chain count cannot
        # reach it.
        if not ok.get(r.partner, False):
            v = "INCONCLUSIVE -- control did not pair"
        elif pd.notna(enr) and enr >= 1.5 and pd.notna(ovl) and ovl >= 0.15:
            v = f"FAIL -- {100 * ovl:.0f}% of the footprint is the assembly face ({enr:.1f}x)"
        elif pd.isna(ovl):
            v = "UNTESTED -- no footprint measured"
        elif pd.notna(shift) and shift > 2:
            v = f"suspect -- PAE +{shift:.1f} A but the footprint does not overlap"
        else:
            v = "NOT REFUTED -- the footprint is elsewhere"
        log.info("   %-22s %7.2f %8.2f %+8.2f %8s %8s  %s",
                 f"{r.receptor}+{r.partner}", r.v2_pae, r.pae_AB, shift,
                 f"{100 * ovl:.0f}%" if pd.notna(ovl) else "-",
                 f"{enr:.1f}x" if pd.notna(enr) else "-", v)
        out.append({"receptor": r.receptor, "partner": r.partner,
                    "oligomer_class": r.oligomer_class, "v2_pae": r.v2_pae,
                    "pae_with_subunit": r.pae_AB, "shift": shift,
                    "overlap_frac": ovl, "overlap_enrich": enr,
                    "control_paired": ok.get(r.partner, False), "verdict": v})
    o = pd.DataFrame(out)
    ov = ROOT / "results" / "assembly_verdicts.csv"
    o.to_csv(ov, index=False)
    freshness.stamp(ov, ROOT / "results" / "assembly_out", n_pairs=len(o))
    log.info("\n%d refuted on footprint, %d suspect, %d not refuted, %d inconclusive "
             "(of %d sample-level rows)",
             int(o.verdict.str.startswith("FAIL").sum()),
             int(o.verdict.str.startswith("suspect").sum()),
             int(o.verdict.str.startswith("NOT REFUTED").sum()),
             int(o.verdict.str.startswith("INCONCLUSIVE").sum()), len(o))
    log.info("   the PAE shift column is shown but NOT used: see "
             "scripts/57 for why a 3-chain PAE is not comparable to a 2-chain one")
    log.info("wrote results/assembly_verdicts.csv")


if __name__ == "__main__":
    main()
