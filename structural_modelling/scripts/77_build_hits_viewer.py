"""One viewer, holding only the hits the project currently stands behind.

This replaces five dated viewers. Every one of those was a snapshot of an
argument that has since moved, and keeping them reachable meant the published
site offered a reader several incompatible answers with no way to tell which
was live. The hits here come from two tables and nowhere else:

  results/confirm_verdicts.csv   the construct arm, verdict CONFIRMED -- a
                                 product that clears the gate on the pooled
                                 evidence of three seeds, beats its own
                                 precursor, and is not matched by a decoy cut
                                 of identical length. Each appears as a TRIPLE,
                                 because the product alone cannot tell "this
                                 molecule binds" from "a chain of this length
                                 binds".

  results/v2_shortlist.csv       the completed re-screen, status CLEAN -- under
                                 the gate, interface on the extracellular face,
                                 no clash, and no pending construct question.

Nothing else is published. A pair that is unresolved, retired, or waiting on a
construct decision has no structure here, which is the point: the page should
not be browsable as if those were findings.

Usage:
    micromamba run -n structmod python -I scripts/77_build_hits_viewer.py
"""
from __future__ import annotations

import importlib.util as iu
import json
import logging
import re
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("hits-viewer")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DEST = Path("/data/yzy21/yy/space_agent/chaperone/reports/hits")
SHELL = ROOT / "assets" / "viewer_shell.html"
HSA = "https://www.yizhouyu.com/humanspatialatlas/"
CUT = 4.5

_s23 = iu.spec_from_file_location("b23", ROOT / "scripts" / "23_build_pose_viewer.py")
b23 = iu.module_from_spec(_s23)
_s23.loader.exec_module(b23)


def fold_dir(root: Path, job: str):
    """AlphaFold3 strips ( ) and , from a job name when it writes the directory."""
    for nm in (job, job.lower(), re.sub(r"[(),]", "", job),
               re.sub(r"[^A-Za-z0-9_.-]", "", job)):
        d = root / nm
        if d.is_dir():
            return d
    return None


GROUPS = [
    ("confirmed", "Confirmed hits: the molecule the cell releases",
     "Each clears the 3.76 A gate as the peptide actually secreted, on the pooled evidence "
     "of three seeds, beats its own precursor, and is not matched by a decoy cut of the same "
     "length. None of these was on any shortlist -- they exist only once the partner is "
     "folded as the right molecule, which is why no post-hoc test on a shortlist could have "
     "reached them."),
    ("precursor", "The same pair, folded as the precursor",
     "What the screen folded instead: the unprocessed chain, same receptor, same alignments. "
     "GPR39 + FGA is the clearest case -- 17.15 A as the precursor against 2.37 A as "
     "fibrinopeptide A over three seeds."),
    ("decoy", "The same number of residues, cut in the wrong place",
     "The control that makes the first panel readable. Same partner, same terminus, the same "
     "count of residues removed, at a boundary away from any annotated cleavage site. If a "
     "hit were only the consequence of shortening the chain, this would reproduce it. For "
     "GPR39 + FGA it stays at 16.57 A."),
    ("screen", "Screen hits: clean on the completed re-screen",
     "4,769 folds, 74 pairs under the gate, and these are the ones with no outstanding "
     "objection: interface on the extracellular face, no clash, and the partner already "
     "folded as a molecule the cell can make. Pairs still pending a construct decision, and "
     "pairs whose interface sits on the wrong membrane face, are deliberately absent."),
]


def panels():
    out = []
    cv = pd.read_csv(RES / "confirm_verdicts.csv")
    arm = pd.read_csv(RES / "arm_scores.csv")
    av = pd.read_csv(RES / "arm_verdicts.csv").set_index(["receptor", "partner"])
    ok = cv[cv.verdict == "CONFIRMED"].sort_values("all3")
    for r in ok.itertuples():
        g = arm[(arm.receptor == r.receptor) & (arm.partner == r.partner)]
        prod = g[g.kind.eq("product") & g["product"].eq(r.product)]
        pre, dec = g[g.kind.eq("precursor")], g[g.kind.eq("decoy")]
        lab = f"{r.receptor} + {r.partner}"
        n_aa = int(av.loc[(r.receptor, r.partner), "product_len"])
        if len(prod):
            out.append((RES / "arm_out", prod.iloc[0].job, "confirmed",
                        f"{r.product}, {n_aa} residues: <b>{r.all3:.2f} A</b> pooled over "
                        f"three seeds ({r.seed1:.2f} on seed 1), against "
                        f"{r.precursor_all3:.2f} as the precursor and "
                        f"{r.decoy_all3:.2f} for the decoy cut",
                        f"{lab} — product"))
        if len(pre):
            out.append((RES / "arm_out", pre.iloc[0].job, "precursor",
                        f"the construct the screen folded: {r.precursor_all3:.2f} A over "
                        f"three seeds", f"{lab} — precursor"))
        if len(dec) and not np.isnan(r.decoy_all3):
            out.append((RES / "arm_out", dec.iloc[0].job, "decoy",
                        f"the same number of residues removed elsewhere: "
                        f"{r.decoy_all3:.2f} A", f"{lab} — decoy cut"))

    sl = pd.read_csv(RES / "v2_shortlist.csv")
    how = {"ectodomain": "partner folded as its ectodomain",
           "mature": "partner folded as the molecule the cell releases",
           "asis": "partner folded whole",
           "asis_short_ecd": "receptor's long extracellular domain shortened"}
    for r in sl[sl.status.eq("CLEAN")].sort_values("pae_min_AB").itertuples():
        out.append((RES / "v2_out", f"V2_{r.receptor}__{r.partner}", "screen",
                    f"<b>{r.pae_min_AB:.2f} A</b> interface PAE, ipTM {r.iptm:.2f}; "
                    f"{how.get(r.construct, r.construct)}",
                    f"{r.receptor} + {r.partner}"))
    return out


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "s").mkdir(exist_ok=True)
    topo = json.loads((RES / "orphan_topology.json").read_text())

    meta = {}
    for root, job, role, why, label in panels():
        d = fold_dir(root, job)
        if d is None:
            log.warning("%-46s NO FOLD DIRECTORY", job[:46])
            continue
        cif = sorted(d.glob("**/*_model.cif"))
        if not cif:
            log.warning("%-46s no CIF", job[:46])
            continue
        st = gemmi.read_structure(str(cif[0]))
        st.setup_entities()
        model = st[0]
        names = [c.name for c in model]
        if len(names) != 2:
            log.warning("%-46s %d chains", job[:46], len(names))
            continue
        rec_chain, lig_chain = names

        ns = gemmi.NeighborSearch(st, 5.0).populate()
        contacts = set()
        for res in model[lig_chain]:
            for atom in res:
                for m in ns.find_atoms(atom.pos, "\0", radius=CUT):
                    cra = m.to_cra(model)
                    if cra.chain.name == rec_chain:
                        contacts.add(cra.residue.seqid.num)

        receptor = label.split(" + ")[0]
        tp = topo.get(receptor, [])
        # a renumbered or truncated receptor would make every span label a lie
        ends = [int(t["end"]) for t in tp if str(t.get("end", "")).isdigit()]
        ch = model[rec_chain]
        intact = bool(ends) and ch[len(ch) - 1].seqid.num == max(ends)
        if tp and not intact:
            log.warning("%-46s receptor chain ends at %d, topology at %d -- spans dropped",
                        job[:46], ch[len(ch) - 1].seqid.num, max(ends) if ends else -1)
            tp = []
        spans = {}
        for n in sorted(contacts):
            k = b23.span_of(tp, n)
            if k:
                spans.setdefault(k, []).append(n)

        def centroid(kind):
            pts = [[a.pos.x, a.pos.y, a.pos.z] for res in model[rec_chain]
                   if b23.span_of(tp, res.seqid.num) == kind
                   for a in res if a.name == "CA"]
            return ([sum(c[i] for c in pts) / len(pts) for i in range(3)]
                    if pts else None)
        cyt, ext = centroid("CYT"), centroid("EXT")

        st.remove_alternative_conformations()
        st.remove_hydrogens()
        (DEST / "s" / f"{job}.pdb").write_text(st.make_pdb_string())
        meta[job] = {
            "file": f"s/{job}.pdb", "role": role, "why": why, "stage": "current",
            "label": label, "receptor": receptor,
            "receptor_chain": rec_chain, "ligand_chain": lig_chain,
            "contacts": sorted(contacts), "n_contacts": len(contacts),
            "spans": spans, "tm_contacts": len(spans.get("TM", [])),
            "cyt_contacts": len(spans.get("CYT", [])),
            "ext_contacts": len(spans.get("EXT", [])),
            "spans_both_faces": bool(spans.get("EXT") and spans.get("CYT")),
            "is_ppi": True, "partner_residues": len(model[lig_chain]),
            "buried_fraction": None, "iptm": None,
            "axis": ({"ext": [round(x, 2) for x in ext],
                      "cyt": [round(x, 2) for x in cyt]} if cyt and ext else None),
            "tm_spans": [[int(t["start"]), int(t["end"])] for t in tp
                         if "Transmembrane" in str(t.get("type", ""))
                         and str(t.get("start", "")).isdigit()],
        }
        log.info("%-46s %-10s %3d res, %3d contacts", job[:46], role,
                 len(model[lig_chain]), len(contacts))

    for f in (DEST / "s").glob("*.pdb"):
        if f.stem not in meta:
            f.unlink()
    (DEST / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    shell = SHELL.read_text()
    a = shell.index("const GROUPS = [")
    b = shell.index("];", a) + 2
    shell = shell[:a] + "const GROUPS = [\n" + "".join(
        "  {role: %s, title: %s,\n   note: %s},\n"
        % (json.dumps(r), json.dumps(t), json.dumps(n)) for r, t, n in GROUPS
    ) + "];" + shell[b:]
    # the shell only styles the roles the 2026-11-24 viewer used
    shell = shell.replace(
        ".t-recommended{background:#13351f;color:#7fd99f}",
        ".t-recommended{background:#13351f;color:#7fd99f}\n"
        ".t-confirmed{background:#13351f;color:#7fd99f}\n"
        ".t-screen{background:#0f2a44;color:#8fc3f0}\n"
        ".t-precursor{background:#2a2420;color:#d8bd93}\n"
        ".t-decoy{background:#3a1216;color:#f0a3ab}")
    shell = shell.replace("<title>Which molecule holds the interface</title>",
                          "<title>The hits, with their controls</title>")
    shell = shell.replace("<h1>Which molecule holds the interface</h1>",
                          "<h1>The hits, with their controls</h1>")
    i = shell.index('<p class="sub">')
    j = shell.index("</p>", i) + 4
    n_c = sum(1 for m in meta.values() if m["role"] == "confirmed")
    n_s = sum(1 for m in meta.values() if m["role"] == "screen")
    shell = shell[:i] + (
        f'<p class="sub">Every structure the orphan-GPCR screen currently stands behind, and '
        f'nothing else. {n_c} construct hits, each shown as a triple -- the molecule the cell '
        f'releases, the precursor the screen folded instead, and a decoy cut removing the same '
        f'number of residues from the same terminus -- because a hit has to beat both. '
        f'{n_s} screen hits with no outstanding objection. Earlier dated viewers have been '
        f'removed: they described verdicts the project no longer holds. '
        f'<a href="../../" style="color:#8fc3f0">chaperone</a> &middot; '
        f'<a href="{HSA}" style="color:#8fc3f0">Human Spatial Atlas</a>, where these '
        f'receptors’ expression is mapped. Click one to load it.</p>'
    ) + shell[j:]
    shell = shell.replace("<code>scripts/23_build_pose_viewer.py</code>",
                          "<code>scripts/77_build_hits_viewer.py</code>")
    (DEST / "index.html").write_text(shell)

    tot = sum((DEST / "s" / f"{j}.pdb").stat().st_size for j in meta)
    log.info("\n%d structures, %.1f MB -> %s", len(meta), tot / 1e6, DEST)
    for r, t, _ in GROUPS:
        log.info("  %-10s %2d  %s", r, sum(1 for m in meta.values()
                                           if m["role"] == r), t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
