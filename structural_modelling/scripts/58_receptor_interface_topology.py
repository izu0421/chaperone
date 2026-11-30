"""Where on the receptor does each v2 candidate actually sit?

THE GAP THIS CLOSES. scripts/37 had a receptor-cut path, written because
"removing only the partner's tail still leaves the impossible face available".
scripts/44 dropped it, so v2 removes the partner's unreachable half and keeps the
receptor's. An audit measured the consequence on the 33 pairs under the gate: 18
have at least a quarter of the receptor-side interface on cytoplasmic
topological domains, and 8 of the 22 new hits have ZERO receptor-side contact on
any extracellular domain -- a secreted or ectodomain partner docking on a face it
cannot reach. That is the failure that killed 4 of the 19 v1 candidates.

WHY NO REFOLDING IS NEEDED. The receptor is folded full length and uncut in both
v1 and v2, so its residue numbering IS UniProt numbering. The interface residues
come out of the model already on disk and the topology comes from UniProt, so
this is a filter over existing folds, not a new arm.

WHAT IT IS AND IS NOT. A pose that is mostly cytoplasmic cannot be what a
secreted ligand does, so this rejects. It does not rank: a pose on the
extracellular face is not thereby real. Applied as a precondition to the gate,
never as evidence for a pair that passes it.

Usage:
    micromamba run -n structmod python -I scripts/58_receptor_interface_topology.py
    micromamba run -n structmod python -I scripts/58_receptor_interface_topology.py --gate-only
"""
from __future__ import annotations

import argparse
import json
import importlib.util as iu
import logging
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("topo")
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "work" / "receptor_topology.json"
CUT = 4.5
_fr = iu.spec_from_file_location("fr", ROOT / "scripts" / "_freshness.py")
freshness = iu.module_from_spec(_fr)
_fr.loader.exec_module(freshness)

UA = {"User-Agent": "research-script/1.0"}          # no contact details: private


def topology(acc: str) -> dict:
    """{'extra': [(s,e)], 'cyto': [(s,e)], 'tm': [(s,e)]}, 1-based inclusive."""
    url = (f"https://rest.uniprot.org/uniprotkb/{acc}.json"
           "?fields=ft_topo_dom,ft_transmem,length")
    d = json.loads(urllib.request.urlopen(
        urllib.request.Request(url, headers=UA), timeout=30).read())
    out = {"extra": [], "cyto": [], "tm": [], "length": d.get("sequence", {}).get("length")}
    for f in d.get("features", []):
        try:
            s = int(f["location"]["start"]["value"])
            e = int(f["location"]["end"]["value"])
        except Exception:                                   # noqa: BLE001
            continue
        desc = str(f.get("description") or "")
        if f["type"] == "Transmembrane":
            out["tm"].append((s, e))
        elif f["type"] == "Topological domain":
            if "xtracellular" in desc:
                out["extra"].append((s, e))
            elif "ytoplasmic" in desc:
                out["cyto"].append((s, e))
    return out


def iface_residues(args) -> dict:
    """Receptor-side interface residue numbers for the best-PAE sample."""
    job, d = args
    best, bestpae = None, np.inf
    for sd in sorted(Path(d).glob("seed-*")):
        f = sorted(sd.glob("*_summary_confidences.json"))
        if not f:
            continue
        try:
            cpe = json.loads(f[0].read_text()).get("chain_pair_pae_min")
            if isinstance(cpe, list) and len(cpe) >= 2 and cpe[0][1] < bestpae:
                bestpae, best = cpe[0][1], sd
        except Exception:                                   # noqa: BLE001
            continue
    if best is None:
        return {"job": job, "note": "no sample"}
    cif = sorted(best.glob("*_model.cif"))
    if not cif:
        return {"job": job, "note": "no cif"}
    try:
        from Bio.PDB import MMCIFParser
        from scipy.spatial import cKDTree
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            st = MMCIFParser(QUIET=True).get_structure(job, str(cif[0]))
        ch = [[a for a in c.get_atoms() if a.element != "H"] for c in next(iter(st))]
        if len(ch) < 2:
            return {"job": job, "note": f"{len(ch)} chains"}
        ca = np.array([a.coord for a in ch[0]])
        t = cKDTree(np.array([a.coord for a in ch[1]]))
        pairs = t.query_ball_point(ca, CUT)
        res = sorted({ch[0][i].get_parent().id[1] for i, p in enumerate(pairs) if p})
        return {"job": job, "pae": bestpae, "res": res}
    except Exception as exc:                                # noqa: BLE001
        return {"job": job, "note": f"cif: {str(exc)[:40]}"}


def frac_in(res, spans) -> float:
    if not res:
        return float("nan")
    hit = sum(1 for r in res if any(s <= r <= e for s, e in spans))
    return hit / len(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gate-only", action="store_true",
                    help="only the pairs under the gate, for a quick check")
    a = ap.parse_args()
    gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                      )["gate"]["pae_min_AB_max"]
    man = pd.read_csv(ROOT / "work" / "v2_manifest.csv")
    if a.gate_only:
        sc = ROOT / "results" / "v2_scores.csv"
        if sc.exists():
            keep = set(pd.read_csv(sc).query("pae_min_AB <= @gate").job)
            man = man[man.job.isin(keep)]
    sheet = pd.read_csv("/data/yzy21/yy/space_agent/lr_atlas/bench/af3_orphan_sheet_v2.csv")
    acc = dict(zip(sheet.receptor_gene, sheet.receptor_uniprot))

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    recs = sorted({r for r in man.receptor.dropna().unique() if acc.get(r)})
    todo = [r for r in recs if r not in cache]
    log.info("%d receptors, %d cached, fetching %d topologies", len(recs),
             len(recs) - len(todo), len(todo))
    for i, r in enumerate(todo, 1):
        try:
            cache[r] = topology(acc[r])
        except Exception as exc:                            # noqa: BLE001
            log.warning("  %s: %s", r, str(exc)[:60])
            cache[r] = {"extra": [], "cyto": [], "tm": [], "length": None}
        if i % 50 == 0:
            CACHE.write_text(json.dumps(cache))
    CACHE.write_text(json.dumps(cache))
    no_topo = [r for r in recs if not cache.get(r, {}).get("extra")
               and not cache.get(r, {}).get("cyto")]
    log.info("%d of %d receptors have NO topology annotation -- those pairs cannot "
             "be filtered and must not be read as passing", len(no_topo), len(recs))

    jobs = [(r.job, str(ROOT / "results" / "v2_out" / r.job)) for r in man.itertuples()
            if (ROOT / "results" / "v2_out" / r.job).is_dir()]
    log.info("measuring the receptor-side interface on %d folds", len(jobs))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        out = list(ex.map(iface_residues, jobs))
    got = {o["job"]: o for o in out if o.get("res")}

    rows = []
    for r in man.itertuples():
        o = got.get(r.job)
        if not o:
            continue
        tp = cache.get(r.receptor, {})
        if not tp.get("extra") and not tp.get("cyto"):
            rows.append({"job": r.job, "receptor": r.receptor, "partner": r.partner,
                         "construct": r.construct, "pae": o["pae"], "n_iface": len(o["res"]),
                         "frac_extra": np.nan, "frac_cyto": np.nan,
                         "verdict": "no topology annotation"})
            continue
        fe, fc = frac_in(o["res"], tp["extra"]), frac_in(o["res"], tp["cyto"])
        v = ("REJECT -- no extracellular contact at all" if fe == 0 else
             "REJECT -- mostly cytoplasmic" if fc >= 0.5 else
             "flag -- substantially cytoplasmic" if fc >= 0.25 else
             "reachable")
        rows.append({"job": r.job, "receptor": r.receptor, "partner": r.partner,
                     "construct": r.construct, "pae": o["pae"], "n_iface": len(o["res"]),
                     "frac_extra": fe, "frac_cyto": fc, "verdict": v})
    d = pd.DataFrame(rows)
    out = ROOT / "results" / "v2_receptor_topology.csv"
    d.to_csv(out, index=False)
    # record how many folds existed, so a consumer can refuse a stale table
    freshness.stamp(out, ROOT / "results" / "v2_out", n_scored=len(d))
    log.info("\nACROSS ALL %d SCORED FOLDS", len(d))
    log.info("%s", d.verdict.value_counts().to_string())

    hit = d[d.pae <= gate].sort_values("pae")
    if len(hit):
        log.info("\nTHE %d PAIRS UNDER THE %.2f A GATE", len(hit), gate)
        log.info("  %-22s %6s %7s %8s %8s  %s", "pair", "PAE", "n_res",
                 "extra", "cyto", "verdict")
        for r in hit.itertuples():
            log.info("  %-22s %6.2f %7d %7s %8s  %s", f"{r.receptor}+{r.partner}",
                     r.pae, r.n_iface,
                     f"{100 * r.frac_extra:.0f}%" if pd.notna(r.frac_extra) else "-",
                     f"{100 * r.frac_cyto:.0f}%" if pd.notna(r.frac_cyto) else "-",
                     r.verdict)
        n_ok = int(hit.verdict.eq("reachable").sum())
        log.info("\n  %d of %d sit on a face a secreted or ectodomain partner can "
                 "actually reach", n_ok, len(hit))
    log.info("\nwrote results/v2_receptor_topology.csv")


if __name__ == "__main__":
    main()
