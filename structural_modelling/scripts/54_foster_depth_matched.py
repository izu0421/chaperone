"""Re-fold the Foster calibration at the alignment depth the v2 screen runs at.

THE PROBLEM. The calibration reported AUROC 0.729 and a gate precision of 0.735.
It was folded with the receptor's full unfiltered omicMSA: a median 7,905 rows.
The v2 re-screen hhfilters at 90% identity and runs at 479. A calibration
measured at 16x the alignment depth of the screen it calibrates is a statement
about a different model, and this project has already retracted one result for
reading an alignment change as something else.

THE DESIGN. Take the Foster input that was already folded and change EXACTLY ONE
THING: hhfilter chain A's alignment to 90% identity. Same receptor sequence, same
peptide, same seed, same everything. The peptide chain has no alignment in either
version (a 14-residue ligand has none to have), so it is copied untouched.

WHAT IT DECIDES. If the AUROC survives the filter, alignment depth does not drive
discrimination and the 0.729 transfers to v2. If it collapses, then the gate has
never been calibrated in the regime the screen runs in, and the 33 candidate
pairs have no precision estimate at all.

Usage:
    micromamba run -n structmod python -I scripts/54_foster_depth_matched.py
"""
from __future__ import annotations

import importlib.util as iu
import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("f90")
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "work" / "foster_inputs"
OUT = ROOT / "work" / "foster90_inputs"
MAN = ROOT / "work" / "foster90_manifest.csv"

_s = iu.spec_from_file_location("b7", ROOT / "scripts" / "07_build_af3_inputs.py")
b7 = iu.module_from_spec(_s)
_s.loader.exec_module(b7)


def filter_a3m(msa: str, ident: int = 90) -> tuple[str, int, int]:
    """hhfilter one chain's a3m, exactly as scripts/44 filters the pair.

    Returns the filtered text and the row counts before and after, so a filter
    that silently did nothing is visible instead of being assumed.
    """
    before = msa.count(">")
    if before <= 1:
        return msa, before, before            # a peptide has no alignment to filter
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "in.a3m", Path(td) / "out.a3m"
        src.write_text(msa)
        r = subprocess.run([str(b7.HHFILTER), "-i", str(src), "-o", str(dst),
                            "-id", str(ident)], capture_output=True, text=True)
        if r.returncode != 0 or not dst.exists():
            raise RuntimeError(f"hhfilter failed: {r.stderr[:200]}")
        out = dst.read_text()
    return out, before, out.count(">")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.json"))
    if not files:
        raise SystemExit(f"no inputs at {SRC}")
    log.info("%d Foster inputs to re-filter", len(files))
    rows, failed = [], 0
    for i, f in enumerate(files, 1):
        j = json.loads(f.read_text())
        name = f"F90_{j['name']}"
        try:
            tot_b = tot_a = 0
            for s in j["sequences"]:
                if "protein" not in s:
                    continue
                p = s["protein"]
                for k in ("unpairedMsa", "pairedMsa"):
                    if p.get(k):
                        p[k], b_, a_ = filter_a3m(p[k])
                        if k == "unpairedMsa":
                            tot_b += b_
                            tot_a += a_
        except Exception as exc:                            # noqa: BLE001
            log.warning("  %s: %s", j["name"], str(exc)[:80])
            failed += 1
            continue
        j["name"] = name
        (OUT / f"{name}.json").write_text(json.dumps(j))
        rows.append({"job": name, "src": j["name"].replace("F90_", ""),
                     "rows_before": tot_b, "rows_after": tot_a,
                     "size": sum(len(s["protein"]["sequence"])
                                 for s in j["sequences"] if "protein" in s)})
        if i % 100 == 0:
            log.info("  %d/%d", i, len(files))
    man = pd.DataFrame(rows).sort_values("size").reset_index(drop=True)
    man["fold_order"] = man.index + 1
    tmp = MAN.with_suffix(".csv.tmp")
    man.to_csv(tmp, index=False)
    os.replace(tmp, MAN)
    log.info("\nbuilt %d, failed %d", len(man), failed)
    log.info("alignment rows: median %.0f -> %.0f  (%.1fx shallower)",
             man.rows_before.median(), man.rows_after.median(),
             man.rows_before.median() / max(1, man.rows_after.median()))
    log.info("v2 runs at a median 479 rows; this set is now at %.0f",
             man.rows_after.median())
    if man.rows_after.median() >= man.rows_before.median():
        log.error("THE FILTER DID NOTHING -- the comparison would be vacuous")
    log.info("wrote %s", MAN.name)


if __name__ == "__main__":
    main()
