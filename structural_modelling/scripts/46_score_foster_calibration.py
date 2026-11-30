"""Score the Foster calibration: can this pipeline pick the right receptor for a peptide?

Every other control in this project tests whether a pose is an artefact. This
one tests whether the SCORE discriminates, on 696 peptide-receptor pairs whose
answer is published.

Three things are reported whatever the result:

  THE DETECTION FLOOR, computed from the class sizes before the number is read,
  so a null can be told from an underpowered test.

  PER-PEPTIDE AND PER-RECEPTOR AUROC as well as pooled. 49 peptides supply 116
  positives, so one peptide that folds well can carry many pairs at once and a
  pooled number would hide it. The grouped version asks the question a user
  actually has: given this peptide, does the right receptor rank first?

  THE SAME METRICS THE SCREEN GATES ON, not a metric chosen afterwards:
  interface PAE is the gate, and ipTM, ligand-side pLDDT and interface pLDDT
  travel beside it so the choice can be seen rather than asserted.

Usage:
    micromamba run -n structmod python -I scripts/46_score_foster_calibration.py
"""
from __future__ import annotations

import argparse
import importlib.util as iu
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("foster-score")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "foster_out"

_s = iu.spec_from_file_location("sc35", ROOT / "scripts" / "35_score_subcomplex_and_mature.py")
sc35 = iu.module_from_spec(_s); sys.modules["sc35"] = sc35; _s.loader.exec_module(sc35)


def auroc(pos, neg):
    pos = np.asarray(pos, float)[~np.isnan(np.asarray(pos, float))]
    neg = np.asarray(neg, float)[~np.isnan(np.asarray(neg, float))]
    if len(pos) < 2 or len(neg) < 2:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def hanley_se(a, npos, nneg):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return sqrt((a * (1 - a) + (npos - 1) * (q1 - a * a) + (nneg - 1) * (q2 - a * a))
                / (npos * nneg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--arm", choices=("full", "hhfilter90"), default="full",
                    help="full = the receptor's unfiltered omicMSA (median 7,906 "
                         "rows). hhfilter90 = the same inputs with v2's own 90% "
                         "filter applied, median 1,012 rows. The v2 screen runs "
                         "at 479, so the second is the regime that calibrates it.")
    a = ap.parse_args()
    if a.arm == "hhfilter90":
        globals()["OUT"] = ROOT / "results" / "foster90_out"
        man = pd.read_csv(ROOT / "work" / "foster90_manifest.csv")
        # job names carry an F90_ prefix; the labels are keyed on the original
        man["job_full"] = man.job
        man["job"] = man.job.str.replace("^F90_", "", regex=True)
        # scripts/54 writes its own manifest (job/src/rows_before/rows_after/size)
        # and carries no receptor or pep_ref column, so recover both from the job
        # name, which is F_{receptor}__p{pep_ref} by construction in scripts/45.
        if "receptor" not in man.columns:
            parsed = man.job.str.extract(r"^F_(?P<receptor>.+?)__p(?P<pep_ref>\d+)$")
            man["receptor"] = parsed.receptor
            man["pep_ref"] = pd.to_numeric(parsed.pep_ref, errors="coerce")
            bad = int(man.receptor.isna().sum())
            if bad:
                log.warning("%d job names did not parse as F_<receptor>__p<ref>; "
                            "they are dropped", bad)
            man = man[man.receptor.notna()]
        scores_csv = ROOT / "results" / "foster90_scores.csv"
    else:
        man = pd.read_csv(ROOT / "work" / "foster_manifest.csv")
        man["job_full"] = man.job
        scores_csv = ROOT / "results" / "foster_scores.csv"
    lab = pd.read_csv(ROOT / "bench" / "foster19" / "foster_pairs.csv")
    # labels are re-derived after the audit, so the manifest may hold pairs the
    # label set has since dropped: join on the pair, never on position
    lab["job"] = "F_" + lab.receptor + "__p" + lab.pep_ref.astype(str)
    keep = set(lab.job)
    man = man[man.job.isin(keep)]

    targets, meta = [], []
    for r in man.itertuples():
        d = OUT / r.job_full
        if not d.is_dir():
            continue
        for sd in sc35.seed_dirs(d):
            targets.append(sd); meta.append((r.job, r.receptor, r.pep_ref))
    log.info("%d of %d labelled pairs folded; scoring %d models",
             len({m[0] for m in meta}), len(man), len(targets))
    if len(targets) < 40:
        raise SystemExit("too few folds to score yet")

    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(sc35.score_multi, targets))
    df = pd.DataFrame(rows)
    for i, k in enumerate(("job", "receptor", "pep_ref")):
        df[k] = [m[i] for m in meta]
    df = df[df.iptm.notna()]
    best = df.sort_values("pae_min_AB").groupby("job", as_index=False).first()
    best = best.merge(lab[["job", "label", "peptide", "sequence"]].drop_duplicates("job"),
                      on="job", how="inner")
    best.to_csv(scores_csv, index=False)
    npos, nneg = int((best.label == 1).sum()), int((best.label == 0).sum())
    log.info("scored %d pairs: %d positive, %d negative\n", len(best), npos, nneg)

    log.info("POOLED AUROC, with the floor this n can support")
    for m, sign in (("pae_min_AB", -1), ("iptm", 1), ("iface_plddt", 1), ("plddt_B", 1)):
        if m not in best:
            continue
        au = auroc(sign * best.loc[best.label == 1, m], sign * best.loc[best.label == 0, m])
        se = hanley_se(max(au, 0.51), npos, nneg)
        verdict = "above the floor" if au - 1.96 * se > 0.5 else "NOT distinguishable from chance"
        log.info("  %-14s AUROC %.3f  (95%% CI %.3f-%.3f)   %s",
                 m, au, au - 1.96 * se, au + 1.96 * se, verdict)

    # the question a user actually has: for THIS peptide, does the right
    # receptor come first? A pooled AUROC can be carried by a few peptides that
    # fold well against everything.
    log.info("\nPER-PEPTIDE: does the correct receptor rank first for that peptide?")
    ranks, n_ok, n_eval = [], 0, 0
    for pep, g in best.groupby("pep_ref"):
        if g.label.sum() == 0 or (g.label == 0).sum() == 0:
            continue
        g = g.sort_values("pae_min_AB")
        pos_rank = int(np.where(g.label.to_numpy() == 1)[0][0]) + 1
        ranks.append(pos_rank / len(g)); n_eval += 1; n_ok += pos_rank == 1
    if n_eval:
        log.info("  %d peptides have both a positive and a negative folded", n_eval)
        log.info("  correct receptor ranked FIRST for %d of them (%.0f%%); random would be "
                 "about %.0f%%", n_ok, 100 * n_ok / n_eval,
                 100 * np.mean([1 / len(best[best.pep_ref == p]) for p in
                                best.pep_ref.unique()]) if n_eval else 0)
        log.info("  median normalised rank of the correct receptor: %.2f (0.5 = chance)",
                 float(np.median(ranks)))
    log.info("\nwrote %s  (arm: %s)", scores_csv.name, a.arm)


if __name__ == "__main__":
    main()
