"""The orphan screen's shortlist, with every filter applied in the order that makes it readable.

ONE COMMAND, because the order matters and eight filters applied from memory at
06:40 is how a retraction happens.

THE ORDER, and why each step comes where it does:

  0. CALIBRATION. The gate only means something if it discriminates on pairs
     with known answers. Reported first, from the Foster set, at BOTH alignment
     depths -- the full-depth number was measured 16x deeper than the screen
     runs, so it is the depth-matched one that licenses anything.

  1. THE GATE, on protein folds only. The admission fraction is 1.30%, not the
     3.26% that pooling 146 small-molecule folds gives.

  2. REACHABILITY. The receptor is folded uncut, so a partner can dock on its
     cytoplasmic face and the gate will not notice: across the whole screen
     only ~34% of folds are reachable, and passing the gate does not improve
     that (Fisher p=0.49). This is a precondition, not a score.

  3. THE ASSEMBLY FACE, read on FOOTPRINT OVERLAP and never on the PAE shift.
     A decoy control put the cost of adding any third chain at a median
     +10.92 A, which is larger than this test's own effects.

  4. WHAT THE WHOLE RE-SCREEN IS WORTH, against the in-screen control of pairs
     whose construct did not change. Printed last because a shortlist that is
     not distinguishable from the alignment change is a list of nothing.

Usage:
    micromamba run -n structmod python -I scripts/59_final_shortlist.py
"""
from __future__ import annotations

import argparse
import json
import importlib.util as iu
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("final")
ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
_fr = iu.spec_from_file_location("fr", ROOT / "scripts" / "_freshness.py")
freshness = iu.module_from_spec(_fr)
_fr.loader.exec_module(freshness)



def have(name: str) -> Path | None:
    p = R / name
    return p if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-stale", action="store_true",
                    help="report from tables older than the folds on disk; the "
                         "result is a partial view and says so")
    a = ap.parse_args()
    gate = json.loads((R / "protein_thresholds.json").read_text())["gate"]["pae_min_AB_max"]
    log.info("=" * 76)
    log.info("0. IS THE GATE CALIBRATED?")
    log.info("=" * 76)
    for arm, f, note in (("full depth (~7,900 MSA rows)", "foster_scores.csv",
                          "16x deeper than the screen -- does NOT license it"),
                         ("depth-matched (~1,012 rows)", "foster90_scores.csv",
                          "v2 runs at ~479; this is the one that licenses the gate")):
        p = have(f)
        if not p:
            log.info("  %-28s NOT YET SCORED   (%s)", arm, note)
            continue
        d = pd.read_csv(p)
        P, N = d[d.label.eq(1)], d[d.label.eq(0)]
        from scipy import stats as st
        r = st.rankdata(np.concatenate([-P.pae_min_AB, -N.pae_min_AB]))
        au = (r[:len(P)].sum() - len(P) * (len(P) + 1) / 2) / (len(P) * len(N))
        tp = int((P.pae_min_AB <= gate).sum())
        fp = int((N.pae_min_AB <= gate).sum())
        log.info("  %-28s AUROC %.3f  n=%d  precision at %.2f A = %.3f (%d/%d)",
                 arm, au, len(d), gate, tp / max(1, tp + fp), tp, tp + fp)
        log.info("      %s", note)

    tp_ = have("v2_receptor_topology.csv")
    if tp_ is None:
        raise SystemExit("run scripts/58 first")
    # Six numbers reported on 2026-11-25 came from tables written while folds
    # were still landing: this shortlist was built from an assembly table 23
    # minutes stale, and re-scoring the same folds rejected 4 of its 13 pairs.
    # Refuse rather than quietly report a partial view as the answer.
    freshness.require_current(tp_, R / "v2_out", allow_stale=a.allow_stale)
    t = pd.read_csv(tp_)
    log.info("\n" + "=" * 76)
    log.info("1-2. THE GATE AND REACHABILITY, over %d scored folds", len(t))
    log.info("=" * 76)
    reach = t.verdict.eq("reachable")
    hit = t.pae <= gate
    log.info("  under the %.2f A gate      : %d", gate, int(hit.sum()))
    log.info("  reachable, whole screen   : %d of %d (%.0f%%)",
             int(reach.sum()), len(t), 100 * reach.mean())
    log.info("  reachable among gate hits : %d of %d (%.0f%%)",
             int((hit & reach).sum()), int(hit.sum()),
             100 * reach[hit].mean() if hit.sum() else 0)
    log.info("  -> the gate selects reachable poses no better than the screen at large;")
    log.info("     it is a precondition that must be applied, not a property it confers.")

    s = pd.read_csv(R / "v2_scores_triaged.csv")[
        ["receptor", "partner", "oligomer_class", "obligate"]].drop_duplicates(
        ["receptor", "partner"])
    h = t[hit].merge(s, on=["receptor", "partner"], how="left")

    af = have("assembly_verdicts.csv")
    if af is not None:
        freshness.require_current(af, R / "assembly_out", allow_stale=a.allow_stale)
        av = pd.read_csv(af)
        # AGREEMENT ACROSS SAMPLES, not just the median. The per-sample rows show
        # the footprint overlap moving a long way within one pair: GPR75+DAG1
        # gives 43-80% and 1.3-7.9x across its five samples, and MRGPRX1+LHB
        # flips between 5% and 41%. A median alone hides that, and a verdict
        # that holds in 2 of 5 samples is not the same claim as one that holds
        # in 5 of 5. AF3 samples are the only replication this test has.
        av["_fail"] = (av.overlap_enrich >= 1.5) & (av.overlap_frac >= 0.15)
        a = av.groupby(["receptor", "partner"], as_index=False).agg(
            ovl=("overlap_frac", "median"), enr=("overlap_enrich", "median"),
            ovl_lo=("overlap_frac", "min"), ovl_hi=("overlap_frac", "max"),
            n_fail=("_fail", "sum"), n_samp=("_fail", "size"),
            ctl=("control_paired", "first"))
        h = h.merge(a, on=["receptor", "partner"], how="left")
    else:
        h["ovl"] = np.nan
        h["enr"] = np.nan

    def final(r):
        if r["verdict"] != "reachable":
            return "OUT  unreachable receptor face"
        if pd.isna(r.get("enr")):
            return "SHORTLIST -- assembly test NOT RUN"
        # The control comes first or the test says nothing. If two copies of the
        # partner construct do not pair with each other, then the candidate not
        # being displaced -- or appearing to be -- is about the construct failing
        # to assemble, not about the candidate. scripts/53 already refuses to
        # issue a verdict in that case and this script was overriding it:
        # GPR139+ASIP was called an assembly-face artefact on 5 of 5 samples of a
        # test that never had a working control.
        if r.get("ctl") is False or r.get("ctl") == "False":
            return "SHORTLIST -- assembly test VACUOUS (control did not pair)"
        nf, ns = r.get("n_fail", 0), r.get("n_samp", 0)
        if ns and nf >= 0.6 * ns:
            return (f"OUT  assembly face ({100 * r['ovl']:.0f}%, {r['enr']:.1f}x, "
                    f"{int(nf)}/{int(ns)} samples)")
        if ns and nf > 0:
            return (f"SHORTLIST but UNSTABLE -- assembly face in {int(nf)}/{int(ns)} "
                    f"samples ({100 * r['ovl_lo']:.0f}-{100 * r['ovl_hi']:.0f}%)")
        return "SHORTLIST (reachable, footprint not the assembly face)"

    h["final"] = h.apply(final, axis=1)
    h = h.sort_values("pae")
    log.info("\n" + "=" * 76)
    log.info("3. THE LIST")
    log.info("=" * 76)
    log.info("  %-22s %6s %7s %6s %9s  %s", "pair", "PAE", "extracel", "cyto",
             "footprint", "verdict")
    for r in h.itertuples():
        fp = (f"{100 * r.ovl_lo:.0f}-{100 * r.ovl_hi:.0f}%"
              if pd.notna(getattr(r, "ovl_lo", np.nan)) else "-")
        log.info("  %-22s %6.2f %7s %6s %9s  %s", f"{r.receptor}+{r.partner}", r.pae,
                 f"{100 * r.frac_extra:.0f}%" if pd.notna(r.frac_extra) else "-",
                 f"{100 * r.frac_cyto:.0f}%" if pd.notna(r.frac_cyto) else "-",
                 fp, r.final)
    log.info("\n%s", h["final"].str.replace(r" \(.*", "", regex=True).value_counts().to_string())
    h.to_csv(R / "final_shortlist.csv", index=False)
    log.info("\nwrote results/final_shortlist.csv")

    log.info("\n" + "=" * 76)
    log.info("4. IS THE RE-SCREEN DISTINGUISHABLE FROM ITS OWN ALIGNMENT CHANGE?")
    log.info("=" * 76)
    try:
        out = subprocess.run(
            [sys.executable, "-I", str(ROOT / "scripts" / "55_corrected_v2_comparison.py")],
            capture_output=True, text=True, timeout=1800)
        keep = [ln for ln in out.stdout.splitlines() + out.stderr.splitlines()
                if any(k in ln for k in ("excess", "construct ", "ectodomain", "mature",
                                         "alignment alone", "P(null", "cross under",
                                         "their shift", "->"))]
        for ln in keep[-14:]:
            log.info("  %s", ln.split(" ", 1)[-1] if ln[:4].isdigit() else ln)
    except Exception as exc:                                # noqa: BLE001
        log.info("  scripts/55 did not run: %s", str(exc)[:80])


if __name__ == "__main__":
    main()
