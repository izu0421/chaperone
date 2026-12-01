"""A second engine on the screen's own hits.

Everything the screen concludes about a protein pair comes from AlphaFold3:
the gate is fitted on AF3 interface PAE, the construct arm compares AF3 folds
with each other, and the topology veto reads an AF3 structure. A fault common
to AF3 would be invisible to all of it.

RoseTTAFold2-PPI is independent of that. It does not predict a structure; it
returns an interaction probability from a paired alignment, and it is the
engine arm D already measured on the published benchmark, so its output is
calibrated here against 500 true pairs and 2,000 decoys that were scored the
same way.

Four classes go in together, and the classes are the point:

  confirmed   the construct arm's six, which cleared three seeds against their
              own precursor and a length-matched decoy
  tentative   the agent's eight, every one at low or medium confidence
  vetoed      the four that beat precursor AND decoy but put every contact on
              the cytoplasmic face. AF3 liked these. A second engine that also
              likes them says the veto is doing work AF3's score cannot
  rejected    pairs the agent threw out for a reason unrelated to geometry

MSAs are built by scripts/29, whose --validate mode reproduces arm D's own
numbers on pairs arm D already scored, so the format is checked rather than
assumed. RF2-PPI is non-deterministic -- the authors report sd > 0.1 for about
5% of cases -- so each pair is run in triplicate and the spread is reported.

Usage:
    micromamba run -n structmod python -I scripts/82_rf2ppi_on_hits.py --build
    micromamba run -n structmod python -I scripts/82_rf2ppi_on_hits.py --run
"""
from __future__ import annotations

import argparse
import importlib.util as iu
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("rf2-hits")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
WORK = ROOT / "work" / "armD_hits"
LR = Path("/data/yzy21/yy/space_agent/lr_atlas")
CHAP = Path("/data/yzy21/yy/space_agent/chaperone")
N_REPS = 3

_s = iu.spec_from_file_location("b29", ROOT / "scripts" / "29_build_armD_msas.py")
b29 = iu.module_from_spec(_s)
_s.loader.exec_module(b29)


def pair_list() -> pd.DataFrame:
    """The four classes, read from the published verdicts rather than retyped."""
    meta = json.loads((CHAP / "reports/hits/meta.json").read_text())
    rows = []
    for v in meta.values():
        if not v["role"].startswith("protein"):
            continue
        lab = v["label"].split(" —")[0]
        if " + " not in lab:
            continue
        a, b = lab.split(" + ")
        cat = v["role"].split("-")[1]
        if cat == "rejected":
            cat = "vetoed" if ("Vetoed on topology" in v["why"]
                               or "vetoed on topology" in v["why"]) else "rejected"
        rows.append({"receptor": a, "partner": b, "klass": cat})
    d = pd.DataFrame(rows).drop_duplicates(["receptor", "partner"])
    # accessions from the sheet the screen was built from
    sheet = pd.read_csv(LR / "bench/af3_orphan_sheet_v2.csv")
    acc = {}
    for r in sheet.itertuples():
        acc.setdefault(r.receptor_gene, r.receptor_uniprot)
        if isinstance(r.partner_uniprot, str):
            acc.setdefault(r.partner_gene, r.partner_uniprot)
    d["acc_a"] = d.receptor.map(acc)
    d["acc_b"] = d.partner.map(acc)
    miss = d[d.acc_a.isna() | d.acc_b.isna()]
    if len(miss):
        log.warning("%d pairs have no accession and are dropped: %s", len(miss),
                    list(miss.receptor + "+" + miss.partner))
    return d.dropna(subset=["acc_a", "acc_b"]).reset_index(drop=True)


def build(d: pd.DataFrame) -> pd.DataFrame:
    WORK.mkdir(parents=True, exist_ok=True)
    out = []
    for r in d.itertuples():
        stem = f"{r.acc_a}_{r.acc_b}"
        dest = WORK / f"{stem}.i90.a3m"
        try:
            L1 = (b29.build_one(r.acc_a, r.acc_b, WORK) if not dest.exists()
                  else _l1_of(dest, r.acc_a))
        except Exception as e:                                   # noqa: BLE001
            log.warning("%-24s build failed: %s", f"{r.receptor}+{r.partner}", e)
            continue
        if L1 is None:
            log.warning("%-24s no usable alignment", f"{r.receptor}+{r.partner}")
            continue
        out.append({**r._asdict(), "stem": stem, "L1": L1})
        log.info("%-24s %-9s L1=%4d  rows=%d", f"{r.receptor}+{r.partner}", r.klass,
                 L1, sum(1 for ln in dest.read_text().splitlines() if ln.startswith(">")))
    b = pd.DataFrame(out).drop(columns=["Index"], errors="ignore")
    b.to_csv(RES / "rf2ppi_hits_manifest.csv", index=False)
    for rep in range(1, N_REPS + 1):
        (WORK / f"hits_rep{rep}").write_text(
            "".join(f"{r.stem}.i90.a3m\t{int(r.L1)}\n" for r in b.itertuples()))
    log.info("\n%d pairs built -> %s; %d replicate input lists", len(b), WORK, N_REPS)
    return b


def _l1_of(path: Path, acc_a: str) -> int:
    """Chain-A query length, recovered from an a3m already on disk."""
    mA, qA, _ = b29.b7.read_omic(acc_a)
    keep = [i for i, c in enumerate(mA) if c == "*"]
    return len(keep)


def score() -> int:
    b = pd.read_csv(RES / "rf2ppi_hits_manifest.csv")
    reps = []
    for rep in range(1, N_REPS + 1):
        logf = WORK / f"hits_rep{rep}.log"
        if not logf.exists():
            log.warning("missing %s", logf.name)
            continue
        p = b29.parse_log(logf)
        p["rep"] = rep
        reps.append(p)
    if not reps:
        raise SystemExit("no RF2-PPI output; run with --run first")
    p = pd.concat(reps)
    agg = (p.groupby("key").prob.agg(["mean", "std", "min", "max", "count"])
           .rename(columns={"mean": "prob", "std": "sd"}).reset_index())
    d = b.merge(agg, left_on="stem", right_on="key", how="left")

    lab = pd.read_csv(RES / "armD_scores_labelled.csv")
    dec, tru = lab[lab.y == 0].prob, lab[lab.y == 1].prob
    cut95 = float(dec.quantile(0.95))
    d["pct_of_decoys"] = [float((dec < x).mean()) if pd.notna(x) else np.nan for x in d.prob]
    d["pct_of_true"] = [float((tru < x).mean()) if pd.notna(x) else np.nan for x in d.prob]
    d["beats_decoy_95th"] = d.prob > cut95
    d.to_csv(RES / "rf2ppi_hits.csv", index=False)

    log.info("CALIBRATION from arm D: %d decoys (median %.3f, 95th %.3f), "
             "%d true pairs (median %.3f)", len(dec), dec.median(), cut95,
             len(tru), tru.median())
    log.info("\n%-9s %-9s %-9s %7s %7s %8s %8s  %s", "receptor", "partner", "class",
             "prob", "sd", "vs decoy", "vs true", "over the decoy 95th?")
    for k in ("confirmed", "tentative", "vetoed", "rejected"):
        g = d[d.klass == k].sort_values("prob", ascending=False)
        for r in g.itertuples():
            if pd.isna(r.prob):
                continue
            log.info("%-9s %-9s %-9s %7.3f %7.3f %7.0f%% %7.0f%%  %s",
                     r.receptor, r.partner, r.klass, r.prob, r.sd or 0,
                     100 * r.pct_of_decoys, 100 * r.pct_of_true,
                     "yes" if r.beats_decoy_95th else "no")
        if len(g):
            log.info("   %-9s n=%d  median %.3f  over the decoy 95th: %d/%d",
                     k, len(g), g.prob.median(), int(g.beats_decoy_95th.sum()), len(g))
    log.info("\nwrote results/rf2ppi_hits.csv")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.build:
        build(pair_list())
        return 0
    if a.run:
        for rep in range(1, N_REPS + 1):
            b29.run_rf2(WORK, f"hits_rep{rep}")
        return score()
    return score()


if __name__ == "__main__":
    raise SystemExit(main())
