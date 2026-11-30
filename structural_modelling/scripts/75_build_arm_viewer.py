"""The structures behind the arm's verdicts: product, precursor and decoy, per pair.

scripts/69 published the pairs the first refold could speak to. This one is built
from results/arm_verdicts.csv, so it shows what the controlled arm decided and
cannot describe a verdict the project no longer holds.

Each pair appears as a TRIPLE, which is the argument:

  product    the molecule the cell releases
  precursor  the same receptor and alignments, uncut
  decoy      the same number of residues removed from the same terminus, at a
             boundary away from any annotated cleavage site

A hit has to beat both. Looking at the product alone cannot distinguish "this
molecule binds" from "a chain of this length binds", and the decoy is the panel
that settles it.

Usage:
    micromamba run -n structmod python -I scripts/75_build_arm_viewer.py

SUPERSEDED by scripts/77_build_hits_viewer.py. The directory this wrote has been
deleted: it published a verdict set the project no longer holds, and five dated
viewers on one site meant a reader was offered five incompatible answers with no
way to tell which was live. Kept for the record of how the viewer was built.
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
log = logging.getLogger("arm-viewer")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DEST = Path("/data/yzy21/yy/space_agent/chaperone/reports/"
            "product_arm_2026-11-27/structures")
SHELL = Path("/data/yzy21/yy/space_agent/chaperone/reports/"
             "product_refold_2026-11-26/structures/index.html")
CUT = 4.5
N_PAIRS = 6              # a page where every row is a 300-800 KB structure

_s23 = iu.spec_from_file_location("b23", ROOT / "scripts" / "23_build_pose_viewer.py")
b23 = iu.module_from_spec(_s23)
_s23.loader.exec_module(b23)


def fold_dir(job: str):
    """AlphaFold3 strips ( ) and , from a job name when it writes the directory."""
    for nm in (job, job.lower(), re.sub(r"[(),]", "", job),
               re.sub(r"[^A-Za-z0-9_.-]", "", job)):
        d = RES / "arm_out" / nm
        if d.is_dir():
            return d
    return None


GROUPS = [
    ("hit-product", "The molecule the cell releases",
     "Each of these clears the 3.76 A gate as the peptide actually secreted, beats its own "
     "precursor, and is not matched by a decoy cut of the same length. None was on any "
     "shortlist: they exist only once the partner is folded as the right molecule."),
    ("hit-precursor", "The same pair, folded as the precursor",
     "What the screen folded instead. GPR39 + FGA is the clearest case in the set: 17.15 A "
     "as the precursor against 2.42 A as fibrinopeptide A."),
    ("hit-decoy", "The same number of residues, cut in the wrong place",
     "The control that makes the panel above readable, and the one the first refold did not "
     "have. Same partner, same terminus, the same count of residues removed, at a boundary "
     "away from any annotated cleavage site. If a hit were only the consequence of shortening "
     "the chain, this would reproduce it. For GPR39 + FGA it stays at 16.57 A."),
    ("retired", "Retired: worse than any real pair, and worse than its own decoy",
     "Retiring a pair takes two things: worse than the worst known TRUE pair folded as its own "
     "mature product (9.79 A, GHSR + ghrelin-28), and worse than its own decoy, so the real "
     "molecule does worse than an arbitrary cut of the same size."),
]


def panels():
    v = pd.read_csv(RES / "arm_verdicts.csv")
    s = pd.read_csv(RES / "arm_scores.csv")
    out = []
    hits = v[v.verdict == "NEW HIT"].sort_values("pae_product").head(N_PAIRS)
    for r in hits.itertuples():
        g = s[(s.receptor == r.receptor) & (s.partner == r.partner)]
        prod = g[g.kind.eq("product") & g["product"].eq(r.best_product)]
        pre = g[g.kind.eq("precursor")]
        dec = g[g.kind.eq("decoy")]
        lab = f"{r.receptor} + {r.partner}"
        if len(prod):
            out.append((prod.iloc[0].job, "hit-product",
                        f"{r.best_product}, {int(r.product_len)} residues: "
                        f"{r.pae_product:.2f} A, against {r.pae_precursor:.2f} as the "
                        f"precursor", f"{lab} — product"))
        if len(pre):
            out.append((pre.iloc[0].job, "hit-precursor",
                        f"the construct the screen folded: {r.pae_precursor:.2f} A",
                        f"{lab} — precursor"))
        if len(dec) and not np.isnan(r.pae_decoy):
            out.append((dec.iloc[0].job, "hit-decoy",
                        f"the same number of residues removed elsewhere: "
                        f"{r.pae_decoy:.2f} A", f"{lab} — decoy cut"))
    for r in v[v.verdict == "RETIRED"].sort_values("pae_product",
                                                   ascending=False).head(4).itertuples():
        g = s[(s.receptor == r.receptor) & (s.partner == r.partner)]
        prod = g[g.kind.eq("product") & g["product"].eq(r.best_product)]
        if len(prod):
            out.append((prod.iloc[0].job, "retired",
                        f"{r.best_product}: {r.pae_product:.2f} A, against "
                        f"{r.pae_precursor:.2f} as the precursor and "
                        f"{r.pae_decoy:.2f} for the decoy",
                        f"{r.receptor} + {r.partner}"))
    return out


def main() -> int:
    raise SystemExit("superseded by scripts/77_build_hits_viewer.py; the viewer it wrote has been deleted")


def _retired_main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "s").mkdir(exist_ok=True)
    topo = {}
    tf = RES / "orphan_topology.json"
    if tf.exists():
        topo = json.loads(tf.read_text())

    meta = {}
    for job, role, why, label in panels():
        d = fold_dir(job)
        if d is None:
            log.warning("%-54s NO FOLD DIRECTORY", job[:54])
            continue
        cif = sorted(d.glob("**/*_model.cif"))
        if not cif:
            log.warning("%-54s no CIF", job[:54])
            continue
        st = gemmi.read_structure(str(cif[0]))
        st.setup_entities()
        model = st[0]
        names = [c.name for c in model]
        if len(names) != 2:
            log.warning("%-54s %d chains", job[:54], len(names))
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
            "file": f"s/{job}.pdb", "role": role, "why": why, "stage": "arm",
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
        log.info("%-54s %-14s %3d residues, %3d contacts", job[:54], role,
                 len(model[lig_chain]), len(contacts))

    stale = [f for f in (DEST / "s").glob("*.pdb") if f.stem not in meta]
    for f in stale:
        f.unlink()
    (DEST / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    shell = SHELL.read_text()
    a = shell.index("const GROUPS = [")
    b = shell.index("];", a) + 2
    groups_js = "const GROUPS = [\n" + "".join(
        "  {role: %s, title: %s,\n   note: %s},\n"
        % (json.dumps(r), json.dumps(t), json.dumps(n)) for r, t, n in GROUPS) + "];"
    shell = shell[:a] + groups_js + shell[b:]
    shell = shell.replace("<title>Which molecule holds the interface</title>",
                          "<title>Product, precursor, decoy</title>")
    shell = shell.replace("<h1>Which molecule holds the interface</h1>",
                          "<h1>Product, precursor, decoy</h1>")
    i = shell.index('<p class="sub">')
    j = shell.index("</p>", i) + 4
    shell = shell[:i] + (
        '<p class="sub">Every pair here appears three times: as the molecule the cell '
        'releases, as the precursor the screen folded instead, and as a decoy cut that '
        'removes the same number of residues from the same terminus at a boundary away '
        'from any annotated cleavage site. A hit has to beat both. Looking at the product '
        'alone cannot tell "this molecule binds" from "a chain of this length binds", and '
        'the decoy is what settles it. Click one to load it.</p>'
    ) + shell[j:]
    (DEST / "index.html").write_text(shell)

    tot = sum((DEST / "s" / f"{j}.pdb").stat().st_size for j in meta)
    log.info("\n%d structures, %.1f MB -> %s", len(meta), tot / 1e6, DEST)
    for r, t, _ in GROUPS:
        log.info("  %-14s %2d  %s", r, sum(1 for m in meta.values() if m["role"] == r), t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
