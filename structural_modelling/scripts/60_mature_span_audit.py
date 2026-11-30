"""How wrong is the "mature" construct, per partner, and what is the right span?

scripts/44 computes the mature span as (SIGNAL_end + 1, C-terminus). UniProt's
PROPEPTIDE and PEPTIDE features are never read, so a prohormone is folded as a
prohormone. An audit found 563 of 1,369 mature jobs affected, and in at least one
case -- GPR65+CD52, a pair that was under the gate -- every partner interface
residue sat inside a region UniProt annotates "Removed in mature form".

This measures the damage before anything is rebuilt, because the fix is not one
rule: some partners have a single CHAIN, some have several PEPTIDE products and
no single "the ligand", and some have neither. Those need different handling and
a script that silently picks one is how the first version went wrong.

It also frame-checks: scripts/44 applies UniProt coordinates to the omicMSA
query without confirming the two sequences are the same molecule. Where they are
not, every cut lands on the wrong residues.

Usage:
    micromamba run -n structmod python -I scripts/60_mature_span_audit.py
"""
from __future__ import annotations

import importlib.util as iu
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("mature")
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "work" / "uniprot_mature_features.json"
UA = {"User-Agent": "research-script/1.0"}          # no contact details: private

_s = iu.spec_from_file_location("b7", ROOT / "scripts" / "07_build_af3_inputs.py")
b7 = iu.module_from_spec(_s)
sys.modules["b7"] = b7
_s.loader.exec_module(b7)


def features(acc: str) -> dict:
    url = (f"https://rest.uniprot.org/uniprotkb/{acc}.json"
           "?fields=ft_signal,ft_propep,ft_peptide,ft_chain,sequence")
    d = json.loads(urllib.request.urlopen(
        urllib.request.Request(url, headers=UA), timeout=30).read())
    out = {"seq": d.get("sequence", {}).get("value", ""),
           "signal": [], "propep": [], "peptide": [], "chain": []}
    for f in d.get("features", []):
        try:
            s = int(f["location"]["start"]["value"])
            e = int(f["location"]["end"]["value"])
        except Exception:                                   # noqa: BLE001
            continue
        k = {"Signal": "signal", "Propeptide": "propep",
             "Peptide": "peptide", "Chain": "chain"}.get(f["type"])
        if k:
            out[k].append({"s": s, "e": e,
                           "desc": str(f.get("description") or "")[:60]})
    return out


def main() -> None:
    man = pd.read_csv(ROOT / "work" / "v2_manifest.csv")
    mat = man[man.construct.eq("mature")]
    sheet = pd.read_csv("/data/yzy21/yy/space_agent/lr_atlas/bench/af3_orphan_sheet_v2.csv")
    acc = dict(zip(sheet.partner_gene, sheet.partner_uniprot))
    parts = sorted({p for p in mat.partner.unique() if acc.get(p)})
    log.info("%d mature jobs over %d distinct partners", len(mat), len(parts))

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [p for p in parts if p not in cache]
    log.info("fetching features for %d partners (%d cached)", len(todo), len(parts) - len(todo))
    # A FAILED FETCH IS NOT A RESULT. The first run cached {} on any exception,
    # so 79 partners came back as "no UniProt sequence" and were reported as a
    # biological category. Re-fetching them one at a time succeeded for every one
    # checked, including SPX -- which is in the shortlist. A transient error
    # written into a cache is indistinguishable from an answer forever after, so
    # failures are retried and then counted separately, never cached.
    failed = []
    for i, p in enumerate(todo, 1):
        got = None
        for attempt in range(3):
            try:
                got = features(acc[p])
                break
            except Exception as exc:                        # noqa: BLE001
                if attempt == 2:
                    log.warning("  %s (%s): %s", p, acc[p], str(exc)[:50])
                time.sleep(0.5 * (attempt + 1))
        if got and got.get("seq"):
            cache[p] = got
        else:
            failed.append(p)
        if i % 40 == 0:
            CACHE.write_text(json.dumps(cache))
        time.sleep(0.05)
    CACHE.write_text(json.dumps(cache))
    # drop any empty entries an earlier run cached, so they are retried next time
    stale = [k for k, v in cache.items() if not (v or {}).get("seq")]
    for k in stale:
        cache.pop(k)
    if stale:
        CACHE.write_text(json.dumps(cache))
        log.info("dropped %d empty cache entries from an earlier run", len(stale))
    if failed:
        log.warning("%d partners could NOT be fetched after 3 tries: %s",
                    len(failed), ", ".join(failed[:20]))

    rows = []
    for p in parts:
        f = cache.get(p) or {}
        if not f.get("seq"):
            rows.append({"partner": p, "case": "FETCH FAILED -- not a category"})
            continue
        # what scripts/44 did
        sig = max([x["e"] for x in f["signal"]], default=0)
        cur = (sig + 1, len(f["seq"]))
        peps = f["peptide"]
        chains = f["chain"]
        props = f["propep"]
        # A released product is any annotated CHAIN or PEPTIDE. Testing PEPTIDE before
        # CHAIN was wrong: it threw away every CHAIN whenever exactly one PEPTIDE existed,
        # so FGA resolved to fibrinopeptide A (16 aa) and discarded fibrinogen alpha chain
        # (36-866), and IGF2 resolved to preptin and discarded IGF-II itself. Both members
        # of each of those pairs are really released, which is the definition of ambiguous.
        prods = [("peptide", x) for x in peps] + [("chain", x) for x in chains]
        if len(prods) == 1:
            kind, x = prods[0]
            case, right = f"one {kind.upper()} product", (x["s"], x["e"])
        elif len(prods) > 1:
            np_, nc_ = len(peps), len(chains)
            case, right = (f"{len(prods)} products ({np_} PEPTIDE, {nc_} CHAIN) "
                           f"-- ambiguous"), None
        elif props:
            lo = max([x["e"] for x in props if x["s"] <= sig + 2] + [sig])
            case, right = "CHAIN absent, PROPEP trimmed", (lo + 1, len(f["seq"]))
        else:
            case, right = "signal only (current rule is correct)", cur
        # how much of what was folded is not in the mature product
        waste = None
        if right:
            folded = set(range(cur[0], cur[1] + 1))
            keep = set(range(right[0], right[1] + 1))
            waste = len(folded - keep) / max(1, len(folded))
        rows.append({"partner": p, "case": case, "len": len(f["seq"]),
                     "cur_span": f"{cur[0]}-{cur[1]}",
                     "right_span": f"{right[0]}-{right[1]}" if right else "",
                     "frac_not_mature": waste, "n_peptide": len(peps),
                     "n_chain": len(chains), "n_propep": len(props),
                     "n_products": len(prods)})
    d = pd.DataFrame(rows)
    d = d.merge(mat.groupby("partner", as_index=False).size().rename(
        columns={"size": "n_jobs"}), on="partner", how="left")
    d.to_csv(ROOT / "results" / "mature_span_audit.csv", index=False)

    log.info("\nWHAT KIND OF MOLECULE EACH PARTNER IS")
    for c, g in d.groupby("case"):
        log.info("  %-42s %4d partners  %5d jobs", c, len(g), int(g.n_jobs.sum()))
    bad = d[d.frac_not_mature.fillna(0) > 0.1]
    log.info("\n%d partners (%d jobs) fold a chain that is >10%% non-mature",
             len(bad), int(bad.n_jobs.sum()))
    log.info("  worst 15 by fraction folded that the cell removes:")
    for r in bad.nlargest(15, "frac_not_mature").itertuples():
        log.info("    %-10s %5.0f%%  folded %-12s should be %-12s (%s)",
                 r.partner, 100 * r.frac_not_mature, r.cur_span, r.right_span, r.case)
    amb = d[d.case.str.contains("ambiguous", na=False)]
    if len(amb):
        log.info("\n%d partners have SEVERAL peptide products and no single answer "
                 "(%d jobs). These need the pair's own ligand named, not a rule:",
                 len(amb), int(amb.n_jobs.sum()))
        for r in amb.nlargest(10, "n_jobs").itertuples():
            log.info("    %-10s %d products over %d residues, %d jobs",
                     r.partner, r.n_peptide, r.len, int(r.n_jobs))

    log.info("\nFRAME CHECK: does the omicMSA query match the UniProt sequence?")
    off = same = missing = 0
    for p in parts[:400]:
        f = cache.get(p) or {}
        if not f.get("seq"):
            continue
        try:
            _, q, _ = b7.read_omic(acc[p])
        except Exception:                                   # noqa: BLE001
            missing += 1
            continue
        if q.replace("-", "") == f["seq"]:
            same += 1
        else:
            off += 1
    log.info("  %d match, %d DIFFER, %d have no omicMSA (of %d checked)",
             same, off, missing, min(400, len(parts)))
    if off:
        log.info("  -> UniProt coordinates applied to a different sequence cut the "
                 "wrong residues in those %d partners.", off)
    log.info("\nwrote results/mature_span_audit.csv")


if __name__ == "__main__":
    main()
