"""The structures behind the construct argument, as paired folds.

The published viewer (`scripts/23`) was built from the 2026-11-24 triage. That
triage is superseded: it still lists MRGPRX2 + GNRH2 as REJECTED for spanning
both membrane faces, a rule this project has since withdrawn, and it contains
none of the product refolds, none of the known-answer controls and none of the
v2 re-screen. A reader following the link sees a shortlist the project no longer
holds -- which is the exact failure `scripts/23` was written to avoid.

WHAT THIS VIEWER ARGUES. The screen folded 740 of 1,221 secreted partners as a
molecule the cell never releases. Re-folding each as its annotated product, with
the receptor chain, both alignments and the seed copied from the original input
so the span is the only difference, moves the interface. That claim is a pair of
structures, so the viewer shows them as pairs: the precursor the screen folded,
and the product the cell actually secretes, for the same receptor.

AND WHAT BOUNDS IT. Cutting a partner at all moves interface PAE with a standard
deviation of 3.14 A and a tail to +12.22 A (results/subcomplex_scores.csv, 27
alignment-matched pairs), and 4 of the 7 textbook receptor-hormone pairs fail the
3.76 A gate as their real mature product. So the known answers are on the same
page and in the same viewer: without them a reader cannot tell a refuted pair
from an ordinary one.

Usage:
    micromamba run -n structmod python -I scripts/69_build_refold_viewer.py

SUPERSEDED by scripts/77_build_hits_viewer.py. The directory this wrote has been
deleted: it published a verdict set the project no longer holds, and five dated
viewers on one site meant a reader was offered five incompatible answers with no
way to tell which was live. Kept for the record of how the viewer was built.
"""
from __future__ import annotations

import importlib.util as iu
import json
import logging
import shutil
from pathlib import Path

import gemmi

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("refold-viewer")
ROOT = Path(__file__).resolve().parent.parent
DEST = Path("/data/yzy21/yy/space_agent/chaperone/reports/"
            "product_refold_2026-11-26/structures")
SHELL = Path("/data/yzy21/yy/space_agent/chaperone/reports/"
             "protein_pae_2026-11-24_v2/structures/index.html")
CUT = 4.5

_s23 = iu.spec_from_file_location("b23", ROOT / "scripts" / "23_build_pose_viewer.py")
b23 = iu.module_from_spec(_s23)
_s23.loader.exec_module(b23)

OUTDIR = {"product": "product_out", "known": "known_out", "v2": "v2_out"}

# (job, arm, role, why, label). Every PAE quoted is pae_min from
# results/ligand_product_scores.csv or results/known_matrix_scores.csv.
PANELS = [
    # ---- the three that survive, folded as the peptide the cell releases ----------
    ("PR_MRGPRX2__SPX__Spexin-1", "product", "survivor",
     "spexin-1, the 14-residue hormone: 1.54 A, better than the 90-residue spexin "
     "chain at 2.59 and the precursor at 2.59. It improved while getting shorter",
     "MRGPRX2 + spexin-1"),
    ("PR_GPRC5A__NTF4__Neurotrophin-4", "product", "survivor",
     "the 130-residue mature neurotrophin: 2.16 A, from 3.26 as the precursor",
     "GPRC5A + neurotrophin-4"),
    ("PR_GPR142__ADCYAP1__Pituitary-adenylate-cyclase-", "product", "survivor",
     "PACAP-38, the 38-residue hormone: 3.28 A. Its sibling from the same precursor "
     "gives 18.98, so this arm tells the two products apart",
     "GPR142 + PACAP-38"),

    # ---- the precursor each of those was folded as ---------------------------------
    ("V2_MRGPRX2__SPX", "v2", "precursor",
     "what the screen folded: 90 residues of the spexin precursor, 2.59 A",
     "MRGPRX2 + SPX precursor"),
    ("V2_GPRC5A__NTF4", "v2", "precursor",
     "the NTF4 precursor as folded by the screen, 3.26 A", "GPRC5A + NTF4 precursor"),
    ("V2_GPR142__ADCYAP1", "v2", "precursor",
     "the ADCYAP1 precursor as folded by the screen, 3.57 A",
     "GPR142 + ADCYAP1 precursor"),

    # ---- the same precursor cut to a DIFFERENT product -----------------------------
    ("PR_GPR142__ADCYAP1__PACAP-related-peptide", "product", "sibling",
     "PACAP-related peptide, cut from the same precursor as PACAP-38: 18.98 A. A pose "
     "carried by the precursor's bulk would not care which fragment it was shown",
     "GPR142 + PACAP-related peptide"),
    ("PR_MRGPRX2__SPX__Spexin-2", "product", "sibling",
     "spexin-2, the other peptide from the same precursor: 3.60 A against spexin-1's "
     "1.54, so the arm resolves to one product", "MRGPRX2 + spexin-2"),
    ("PR_MRGPRX2__GNRH2__Progonadoliberin-2", "product", "sibling",
     "the 97-residue prohormone: 2.13 A. This is what carries the interface -- not the "
     "hormone", "MRGPRX2 + progonadoliberin-2"),

    # ---- lost the interface as the released product --------------------------------
    ("PR_MRGPRX2__GNRH2__Gonadoliberin-2", "product", "lost",
     "gonadoliberin-2, the decapeptide GNRH2 actually secretes: 6.49 A from the "
     "prohormone's 2.13. A +4.3 A move, which is inside one sd of the cut null, so this "
     "is unresolved rather than refuted", "MRGPRX2 + gonadoliberin-2"),
    ("PR_GPR158__NMS__Neuromedin-S", "product", "lost",
     "neuromedin S, PEPTIDE 109-141: 15.21 A against the 127-residue precursor's 3.01. "
     "The largest loss in the arm, and still just inside the cut null's maximum of "
     "+12.22 A", "GPR158 + neuromedin S"),
    ("PRE_GPR158__NMS", "product", "precursor",
     "the same receptor, same alignment, same seed, folded as the 127-residue "
     "prohormone: 3.01 A", "GPR158 + NMS precursor"),
    ("PR_GPR65__CD52__CAMPATH-1-antigen", "product", "lost",
     "the 12-residue CAMPATH-1 antigen: 15.71 A from the precursor's 3.67",
     "GPR65 + CAMPATH-1 antigen"),
    ("PR_GPRC5C__IGF2__Preptin", "product", "lost",
     "preptin, PEPTIDE 93-126: 26.86 A. IGF2 also releases IGF-II itself (CHAIN 25-91), "
     "which gives 11.60 -- both are annotated products and neither holds the interface",
     "GPRC5C + preptin"),

    # ---- known answers: what a REAL receptor-hormone pair does in this pipeline -----
    ("KN_ADCYAP1R1__ADCYAP1__Pituitary-adenylate-cyclase-", "known", "truepair",
     "PACAP-38 in its own receptor: 1.48 A. The one textbook case where the true "
     "receptor beats every orphan", "ADCYAP1R1 + PACAP-38"),
    ("KN_GALR2__SPX__Spexin-1", "known", "truepair",
     "spexin-1 in GALR2, the receptor that really binds it: 3.30 A -- and MRGPRX2, an "
     "orphan, reaches 1.54 on the same peptide", "GALR2 + spexin-1"),
    ("KN_NMUR2__NMS__Neuromedin-S", "known", "truepair",
     "neuromedin S in NMUR2: 5.83 A. A real pair that FAILS the 3.76 A gate",
     "NMUR2 + neuromedin S"),
    ("KN_NMUR1__NMS__Neuromedin-S", "known", "truepair",
     "and in NMUR1: 7.12 A. Both real receptors fail the gate on this hormone, which is "
     "why GPR158's 15.21 is read as a difference and not as a refutation",
     "NMUR1 + neuromedin S"),
    ("KN_GHSR__GHRL__Ghrelin-28", "known", "truepair",
     "ghrelin-28 in GHSR, the canonical ghrelin receptor: 9.79 A. The gate recovers 4 of "
     "9 textbook pairs, and this is one of the five it misses",
     "GHSR + ghrelin-28"),
    ("KN_NTRK2__NTF4__Neurotrophin-4", "known", "truepair",
     "neurotrophin-4 in NTRK2, its real receptor: 3.40 A -- and GPRC5A reaches 2.16 on "
     "the same ligand", "NTRK2 + neurotrophin-4"),
]

GROUPS = [
    ("survivor", "Survived the correct construct",
     "Three pairs keep their interface when the partner is folded as the peptide the "
     "cell actually releases, and all three IMPROVE while getting shorter. Cutting a "
     "partner does not do that on its own: measured on 27 alignment-matched pairs, a cut "
     "moves interface PAE by a median +0.06 A and makes a pair worse 16 times in 27."),
    ("precursor", "What the screen folded instead",
     "scripts/44 cut each secreted partner at the signal peptide and folded everything "
     "after it, never reading UniProt PROPEPTIDE, PEPTIDE or CHAIN. 740 of 1,221 mature "
     "pairs fold the wrong molecule or an undecided one. These are the same receptors "
     "against the precursor, so the only difference from the panel above is the span."),
    ("sibling", "The same precursor, cut to a different product",
     "The strongest evidence in this arm, because the length barely changes and the "
     "alignment does not change at all. PACAP-38 gives 3.28 A and PACAP-related peptide "
     "18.98 from one precursor; spexin-1 gives 1.54 and spexin-2 3.60. A pose held up by "
     "the precursor's bulk could not tell these apart."),
    ("lost", "Lost the interface as the released product",
     "Ten of thirteen pairs end up above the gate. That is NOT ten artefacts: cutting a "
     "partner at all moves interface PAE with sd 3.14 A and a tail to +12.22 A, and none "
     "of these losses clears that maximum. Four clear two standard deviations. The rest "
     "are unresolved, and are shown here as such."),
    ("truepair", "Known answers: real receptor and real hormone",
     "The control that makes everything above readable, and the one the project defined "
     "in scripts/39 and never ran until now. Four of these seven textbook pairs FAIL the "
     "3.76 A gate when folded as their own mature product. When genuine pairs fail at the "
     "rate the candidates do, failure is not evidence."),
]


def main() -> int:
    raise SystemExit("superseded by scripts/77_build_hits_viewer.py; the viewer it wrote has been deleted")


def _retired_main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "s").mkdir(exist_ok=True)
    topo = {}
    tf = ROOT / "results" / "orphan_topology.json"
    if tf.exists():
        topo = json.loads(tf.read_text())

    meta = {}
    for job, arm, role, why, label in PANELS:
        d = ROOT / "results" / OUTDIR[arm] / job
        cif = d / f"{job}_model.cif"
        if not cif.exists():
            cand = sorted(d.glob("**/*_model.cif"))
            if not cand:
                log.warning("%-52s NO STRUCTURE", job)
                continue
            cif = cand[0]
        st = gemmi.read_structure(str(cif))
        st.setup_entities()
        model = st[0]
        names = [c.name for c in model]
        if len(names) != 2:
            log.warning("%-52s %d chains, skipped", job, len(names))
            continue
        rec_chain, lig_chain = names[0], names[1]

        ns = gemmi.NeighborSearch(st, 5.0).populate()
        contacts = set()
        for res in model[lig_chain]:
            for atom in res:
                for m in ns.find_atoms(atom.pos, "\0", radius=CUT):
                    cra = m.to_cra(model)
                    if cra.chain.name == rec_chain:
                        contacts.add(cra.residue.seqid.num)

        receptor = label.split(" + ")[0].replace(" ECD", "")
        tp = topo.get(receptor, [])
        spans = {}
        for n in sorted(contacts):
            s_ = b23.span_of(tp, n)
            if s_:
                spans.setdefault(s_, []).append(n)

        def _centroid(kind):
            pts = [[a.pos.x, a.pos.y, a.pos.z] for res in model[rec_chain]
                   if b23.span_of(tp, res.seqid.num) == kind
                   for a in res if a.name == "CA"]
            if not pts:
                return None
            n = len(pts)
            return [sum(c[i] for c in pts) / n for i in range(3)]
        cyt_c, ext_c = _centroid("CYT"), _centroid("EXT")

        st.remove_alternative_conformations()
        st.remove_hydrogens()
        (DEST / "s" / f"{job}.pdb").write_text(st.make_pdb_string())

        n_lig = sum(len(r) for r in model[lig_chain])
        meta[job] = {
            "file": f"s/{job}.pdb", "role": role, "why": why, "stage": arm,
            "label": label, "receptor": receptor,
            "receptor_chain": rec_chain, "ligand_chain": lig_chain,
            "contacts": sorted(contacts), "n_contacts": len(contacts),
            "spans": spans,
            "tm_contacts": len(spans.get("TM", [])),
            "cyt_contacts": len(spans.get("CYT", [])),
            "ext_contacts": len(spans.get("EXT", [])),
            "spans_both_faces": bool(spans.get("EXT") and spans.get("CYT")),
            "is_ppi": True, "partner_residues": len(model[lig_chain]),
            "partner_atoms": n_lig,
            "buried_fraction": None, "iptm": None,
            "axis": ({"ext": [round(v, 2) for v in ext_c],
                      "cyt": [round(v, 2) for v in cyt_c]} if cyt_c and ext_c else None),
            "tm_spans": [[int(t["start"]), int(t["end"])] for t in tp
                         if "Transmembrane" in str(t.get("type", ""))
                         and str(t.get("start", "")).isdigit()],
        }
        log.info("%-52s %-10s %3d residues, %3d contacts", job, role,
                 len(model[lig_chain]), len(contacts))

    stale = [f for f in (DEST / "s").glob("*.pdb") if f.stem not in meta]
    for f in stale:
        f.unlink()
    if stale:
        log.info("removed %d structure(s) no longer in the set", len(stale))

    (DEST / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    # the viewer shell, with this arm's groups swapped in
    shell = SHELL.read_text()
    start = shell.index("const GROUPS = [")
    end = shell.index("];", start) + 2
    groups_js = "const GROUPS = [\n" + "".join(
        "  {role: %s, title: %s,\n   note: %s},\n"
        % (json.dumps(r), json.dumps(t), json.dumps(n)) for r, t, n in GROUPS) + "];"
    shell = shell[:start] + groups_js + shell[end:]

    # the masthead copy belongs to the old arm; this one argues something else
    shell = shell.replace(
        "<title>Where the partner sits</title>",
        "<title>Which molecule holds the interface</title>")
    shell = shell.replace("<h1>Where the partner sits</h1>",
                          "<h1>Which molecule holds the interface</h1>")
    old_sub_start = shell.index('<p class="sub">')
    old_sub_end = shell.index("</p>", old_sub_start) + 4
    shell = shell[:old_sub_start] + (
        '<p class="sub">The screen cut each secreted partner at its signal peptide and '
        'folded everything after it, so 740 of 1,221 mature pairs were folded as a '
        'prohormone the cell never releases. Each pair here appears twice \u2014 as the '
        'precursor the screen folded, and as the product the cell actually secretes, with '
        'the receptor chain, both alignments and the seed copied across so the span is the '
        'only difference. The textbook receptor\u2013hormone pairs are in the same viewer, '
        'because four of the seven fail the gate as their own mature product and without '
        'them a refuted pair and an ordinary one look alike. Click one to load it.</p>'
    ) + shell[old_sub_end:]
    (DEST / "index.html").write_text(shell)

    tot = sum((DEST / "s" / f"{j}.pdb").stat().st_size for j in meta)
    log.info("\n%d structures, %.1f MB -> %s", len(meta), tot / 1e6, DEST)
    for r, t, _ in GROUPS:
        log.info("  %-10s %2d  %s", r, sum(1 for m in meta.values() if m["role"] == r), t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
