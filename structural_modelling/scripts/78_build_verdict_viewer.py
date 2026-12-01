"""The hits, grouped by the verdict against them and why it was reached.

The previous viewer grouped by the ROLE a structure played in the construct arm
(product, precursor, decoy). That answers "what was folded" and not "what do we
think". This one groups by verdict, in two sections and three categories each,
and every entry carries the specific reason it landed where it did.

Proteins take the chaperone agent's verdict, because that is what the agent
layer is for: it assembles evidence from six databases and a fixed gate turns
that into a verdict. The construct arm is folded into the same three categories
with its own reason, since a pair that holds across three seeds against its own
precursor and a length-matched decoy is confirmed by a different instrument.

  confirmed  the agent's CONFIRMED_NOVEL, or held across three seeds
  undecided  INSUFFICIENT_EVIDENCE -- novel, but nothing independent supports it
  rejected   IMPLAUSIBLE, a PTM/glycan artefact, or a subcomplex; or retired by
             the construct arm

Small molecules take a deterministic rule, because no agent triages them. Two
calibrated gates, both fitted on 16 receptors whose ligand is known against 189
non-binding pairs:

  confidence  results/small_molecule_thresholds.json, "comparable" point --
              ipTM >= 0.91 and ligand pLDDT >= 77.03
  pose        results/pose_thresholds.json -- enclosure >= 0.92, no steric
              clash, and no contact with the cytoplasmic face. On the
              calibration set 0 of 16 cognate ligands touch that face and 72 of
              189 non-binders do, so it is the single most discriminating check
              in the arm.

  confirmed   clears both
  undecided   the pose is clean but the confidence falls short
  rejected    the pose fails, with the failing measurement named

LIKELY_PROMISCUOUS_POCKET is carried as a caveat on an entry, never as a
rejection: an orthosteric pocket that takes several related metabolites is a
property of the receptor, not a fault in the prediction.

One veto overrides every confirmation, on both arms. If a pair's interface has
contacts on the receptor's cytoplasmic face and NONE on its extracellular face,
it is rejected whatever its score. A secreted or extracellular partner cannot
reach the inner face of the membrane, and a partner docked there is usually
sitting in the G-protein cavity. The construct arm gated on interface PAE alone
and never checked this, which is how four of its ten hits -- GPR39 with
fibrinopeptides A and B, GPR45 with cholecystokinin-8, GPR65 with CCL23 --
reached the page with every contact on the wrong side of the membrane.

A stray cytoplasmic contact alongside real extracellular ones is not vetoed:
the test is the ABSENCE of extracellular contact, not the presence of
cytoplasmic contact.

Usage:
    micromamba run -n structmod python -I scripts/78_build_verdict_viewer.py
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
log = logging.getLogger("verdict-viewer")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CHAP = Path("/data/yzy21/yy/space_agent/chaperone")
DEST = CHAP / "reports" / "hits"
SHELL = ROOT / "assets" / "viewer_shell.html"
LR = Path("/data/yzy21/yy/space_agent/lr_atlas")
HSA = "https://www.yizhouyu.com/humanspatialatlas/"
CUT = 4.5
# the shallowest pose any of 16 known cognate ligands adopts; a small molecule
# deeper than this is below the pocket, in the G-protein cavity
LIG_FLOOR = json.loads(
    (Path(__file__).resolve().parent.parent / "results"
     / "ligand_depth_threshold.json").read_text())["floor"]

# how many structures each group publishes; the note always states the true total
CAP = {"protein-confirmed": 10, "protein-tentative": 10, "protein-undecided": 8,
       "protein-rejected": 11, "ligand-confirmed": 6, "ligand-tentative": 4,
       "ligand-undecided": 6, "ligand-rejected": 8}

_s23 = iu.spec_from_file_location("b23", ROOT / "scripts" / "23_build_pose_viewer.py")
b23 = iu.module_from_spec(_s23)
_s23.loader.exec_module(b23)

AGENT_CATEGORY = {
    "CONFIRMED_NOVEL": "confirmed",
    "INSUFFICIENT_EVIDENCE": "undecided",
    "IMPLAUSIBLE": "rejected",
    "LIKELY_ARTIFACT_PTM": "rejected",
    "LIKELY_SUBCOMPLEX": "rejected",
    "LIKELY_PROMISCUOUS_POCKET": "confirmed",   # a caveat, not a rejection
}
AGENT_SHORT = {
    "CONFIRMED_NOVEL": "confirmed novel",
    "INSUFFICIENT_EVIDENCE": "insufficient evidence",
    "IMPLAUSIBLE": "implausible",
    "LIKELY_ARTIFACT_PTM": "likely a PTM or glycan artefact",
    "LIKELY_SUBCOMPLEX": "likely a subcomplex",
    "LIKELY_PROMISCUOUS_POCKET": "promiscuous pocket (caveat, not a rejection)",
}


def trim(text: str, n: int = 320) -> str:
    """The agent's rationale, cut at a sentence boundary so it never ends mid-clause."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if len(t) <= n:
        return t
    cut = t[:n]
    stop = max(cut.rfind(". "), cut.rfind("; "))
    return (cut[:stop + 1] if stop > n * 0.5 else cut.rstrip() + "…")


def fold_dir(root: Path, job: str):
    for nm in (job, job.lower(), re.sub(r"[(),]", "", job),
               re.sub(r"[^A-Za-z0-9_.-]", "", job)):
        d = root / nm
        if d.is_dir():
            return d
    return None


def gwas_note():
    """Per-gene disease association from the GWAS Catalog, via cellsleuth.

    Putative and nothing stronger. Most of what the catalog holds for these
    genes is a molecular quantity rather than a disease -- GHRL's strongest
    association is with ghrelin measurement, a cis-pQTL for its own product --
    so only traits surviving that filter are counted, and each count is placed
    against the 32,410 genes the catalog maps, whose median is 9.
    """
    f = RES / "gwas_gate_passing.csv"
    if not f.exists():
        return {}, {}
    d = pd.read_csv(f).set_index("gene")
    shared = {}
    sf = RES / "gwas_pair_sharing_null.json"
    if sf.exists():
        shared = json.loads(sf.read_text()).get("shared", {})
    out = {}
    for g, r in d.iterrows():
        if r.n_disease_assoc > 0:
            out[g] = (f"{int(r.n_disease_assoc)} genome-wide disease associations over "
                      f"{int(r.n_disease_traits)} traits, best P {r.best_disease_p:.0e} "
                      f"({int(r.n_assoc)} in all; {r.background_percentile:.0%} of mapped "
                      f"genes have fewer) \u2014 {r.disease_traits}")
        elif r.n_assoc:
            out[g] = (f"no genome-wide disease association. Its {int(r.n_assoc)} "
                      f"association(s) are molecular quantities, not illness")
        else:
            out[g] = "no genome-wide association with any trait"
    return out, shared


def entries():
    """(root, job, role, why, label, is_ppi, caveat) for everything published."""
    out = []
    gate = json.loads((RES / "protein_thresholds.json").read_text())["gate"]["pae_min_AB_max"]

    # ---------------- proteins: the construct arm ------------------------
    arm = pd.read_csv(RES / "arm_verdicts.csv")
    cf = pd.read_csv(RES / "confirm_verdicts.csv")
    sc = pd.read_csv(RES / "arm_scores.csv")
    held = cf[cf.verdict == "CONFIRMED"].merge(
        arm[["receptor", "partner", "best_product", "product_len"]],
        on=["receptor", "partner"]).sort_values("all3")
    for r in held.itertuples():
        g = sc[(sc.receptor == r.receptor) & (sc.partner == r.partner)
               & sc.kind.eq("product") & sc["product"].eq(r.product)]
        if not len(g):
            continue
        out.append((RES / "arm_out", g.iloc[0].job, "protein-confirmed",
                    f"<b>Construct arm.</b> Folded as {r.product}, "
                    f"{int(r.product_len)} residues: <b>{r.all3:.2f} Å</b> interface PAE "
                    f"pooled over three seeds, against {r.precursor_all3:.2f} for the "
                    f"precursor the screen folded and {r.decoy_all3:.2f} for a decoy cut "
                    f"removing the same number of residues from the same terminus. It beats "
                    f"both, so the molecule is doing the work and not the chain length.",
                    f"{r.receptor} + {r.partner}", True, None))
    # pairs the table vetoed on topology: they are no longer CONFIRMED, so they
    # would otherwise drop off the page entirely and take the reason with them
    for r in cf[cf.verdict == "VETOED_TOPOLOGY"].sort_values("all3").itertuples():
        g = sc[(sc.receptor == r.receptor) & (sc.partner == r.partner)
               & sc.kind.eq("product") & sc["product"].eq(r.product)]
        if not len(g):
            continue
        out.append((RES / "arm_out", g.iloc[0].job, "protein-rejected",
                    f"<b>Construct arm, vetoed on topology.</b> As {r.product} it reaches "
                    f"{r.all3:.2f} \u00c5 across three seeds and beats both its precursor "
                    f"({r.precursor_all3:.2f}) and its decoy ({r.decoy_all3:.2f}) \u2014 so "
                    f"the molecule test passes. But all {int(r.n_contacts)} receptor "
                    f"contacts sit on the cytoplasmic side ({int(r.cyt)} annotated "
                    f"cytoplasmic, {int(r.tm)} transmembrane, {int(r.ext)} extracellular) "
                    f"and none reaches the outer half of the membrane (mean position "
                    f"{r.t_mean:.2f} on a 0\u20131 axis from the cytoplasmic face to the "
                    f"extracellular one). A secreted peptide cannot bind there; a G "
                    f"protein does. The arm never asked where the interface was.",
                    f"{r.receptor} + {r.partner}", True, None))
    for r in arm[arm.verdict == "RETIRED"].sort_values(
            "pae_product", ascending=False).head(3).itertuples():
        g = sc[(sc.receptor == r.receptor) & (sc.partner == r.partner)
               & sc.kind.eq("product") & sc["product"].eq(r.best_product)]
        if not len(g):
            continue
        out.append((RES / "arm_out", g.iloc[0].job, "protein-rejected",
                    f"<b>Construct arm, retired.</b> As {r.best_product} it reaches "
                    f"{r.pae_product:.2f} Å, worse than the worst known true pair folded "
                    f"as its own mature product (9.79 Å) and worse than its own decoy at "
                    f"{r.pae_decoy:.2f}. The real molecule does worse than an arbitrary cut of "
                    f"the same size.", f"{r.receptor} + {r.partner}", True, None))

    # ---------------- proteins: the chaperone agent ----------------------
    v = pd.read_csv(CHAP / "reports/screen_verdicts_current/verdicts.csv")
    pv = v[v.partner_kind.eq("protein")].copy()
    pv["cat"] = pv.verdict.map(AGENT_CATEGORY)
    for cat, grp in pv.groupby("cat"):
        grp = grp.sort_values("iptm", ascending=False)
        for r in grp.itertuples():
            # Every CONFIRMED_NOVEL the agent returns is low or medium confidence --
            # 18 low, 1 medium, none high -- so keeping them beside the construct
            # arm's hits, which cleared three seeds against two controls, puts very
            # different evidence under one heading.
            cat_here = ("tentative"
                        if cat == "confirmed"
                        and str(r.confidence).lower() in ("low", "medium") else cat)
            # protein_b is the RECEPTOR; AlphaFold3 wrote the directory receptor-first,
            # so building the job name the other way round finds nothing and the whole
            # agent layer silently drops out of the page
            out.append((RES / "orphan_out", f"{r.protein_b}__{r.protein_a}",
                        f"protein-{cat_here}",
                        f"<b>chaperone agent: {AGENT_SHORT.get(r.verdict, r.verdict)}</b> "
                        f"({r.confidence} confidence, ipTM {r.iptm:.2f}). {trim(r.rationale)}",
                        f"{r.protein_b} + {r.protein_a}", True, None))

    # ---------------- small molecules: the calibrated rule ---------------
    # The "sensitive" operating point, not "comparable". Comparable recovers only
    # 75% of the 16 known cognate ligands, which for a screen whose whole purpose
    # is to generate pairs worth testing is the wrong trade: a quarter of real
    # ligands discarded to raise precision from 0.39 to 0.50. Sensitive recovers
    # 94% of them.
    _pts = json.loads((RES / "small_molecule_thresholds.json").read_text())["points"]
    sm, sm_strict = _pts["sensitive"], _pts["comparable"]
    pz = json.loads((RES / "pose_thresholds.json").read_text())
    IPTM, PLDDT, BURIAL = sm["iptm"]["cut"], sm["plddt_B"]["cut"], pz["burial_cut"]
    pose = pd.read_csv(RES / "orphan_pose.csv")
    pose = pose[pose.kind.eq("metabolite")].copy()
    sheet = pd.read_csv(LR / "bench/af3_orphan_sheet_v2.csv")
    name = (sheet[sheet.partner_kind.eq("metabolite")]
            .drop_duplicates(["receptor_gene", "partner_gene"])
            .set_index(["receptor_gene", "partner_gene"]).metabolite.to_dict())
    pose["metabolite"] = [name.get((r.receptor, r.partner), r.partner)
                          for r in pose.itertuples()]
    pose["cyt"] = pose.touches_cytoplasmic.astype(str).str.lower().eq("true")
    pose["clash_"] = pose.clash.astype(str).str.lower().eq("true")
    pose["conf_ok"] = (pose.iptm >= IPTM) & (pose.plddt_B >= PLDDT)
    pose["pose_ok"] = (pose.buried_fraction >= BURIAL) & (~pose.cyt) & (~pose.clash_)
    # clearing the stricter point too is what separates a confident call from one
    # that exists only because the gate was opened to recover real ligands
    pose["strict_ok"] = ((pose.iptm >= sm_strict["iptm"]["cut"])
                         & (pose.plddt_B >= sm_strict["plddt_B"]["cut"]))
    pose["cat"] = np.where(pose.conf_ok & pose.pose_ok & pose.strict_ok, "confirmed",
                   np.where(pose.conf_ok & pose.pose_ok, "tentative",
                    np.where(~pose.pose_ok, "rejected", "undecided")))
    # one structure per (receptor, metabolite): several producer genes name the
    # same molecule, and publishing four folds of GPR26 + glutamate says nothing
    # that one does not
    pose = (pose.sort_values(["cat", "iptm"], ascending=[True, False])
            .drop_duplicates(["receptor", "metabolite"]))
    promiscuous = {(r.protein_a, str(r.protein_b))
                   for r in v[v.verdict.eq("LIKELY_PROMISCUOUS_POCKET")].itertuples()}

    for r in pose.itertuples():
        if r.cat == "tentative":
            why = (f"<b>Clears the sensitive gate only.</b> ipTM {r.iptm:.2f} and ligand "
                   f"pLDDT {r.plddt_B:.1f} clear the operating point that recovers 94% of "
                   f"the 16 known cognate ligands, but not the stricter one "
                   f"(ipTM {sm_strict['iptm']['cut']}, pLDDT "
                   f"{sm_strict['plddt_B']['cut']:.1f}) that recovers 75% at higher "
                   f"precision. The pose is clean: {r.buried_fraction:.2f} enclosed, no "
                   f"clash, no cytoplasmic contact, and no deeper than a real ligand sits. "
                   f"Real enough to test, not to assert.")
        elif r.cat == "confirmed":
            why = (f"<b>Clears both calibrated gates.</b> ipTM {r.iptm:.2f} "
                   f"(cut {IPTM}) and ligand pLDDT {r.plddt_B:.1f} (cut {PLDDT:.2f}), "
                   f"with the ligand {r.buried_fraction:.2f} enclosed, no clash, and no "
                   f"contact with the cytoplasmic face. Both cuts are fitted on 16 "
                   f"receptors whose ligand is known against 189 non-binding pairs.")
        elif r.cat == "undecided":
            short = []
            if r.iptm < IPTM:
                short.append(f"ipTM {r.iptm:.2f} against a cut of {IPTM}")
            if r.plddt_B < PLDDT:
                short.append(f"ligand pLDDT {r.plddt_B:.1f} against {PLDDT:.2f}")
            why = (f"<b>Pose is clean, confidence falls short.</b> The ligand is "
                   f"{r.buried_fraction:.2f} enclosed in the pocket with no clash and no "
                   f"cytoplasmic contact, but {' and '.join(short)}. Nothing refutes it; "
                   f"nothing yet supports it.")
        else:
            bad = []
            if r.cyt:
                bad.append("the interface touches the <b>cytoplasmic face</b>, where a "
                           "metabolite in the orthosteric pocket cannot be — 0 of 16 "
                           "cognate pairs do this and 72 of 189 non-binders do")
            if r.buried_fraction < BURIAL:
                bad.append(f"the ligand is only <b>{r.buried_fraction:.2f} enclosed</b> "
                           f"against a cut of {BURIAL}, so it lies on the surface instead "
                           f"of in a pocket")
            if r.clash_:
                bad.append("the model carries a <b>steric clash</b>")
            why = ("<b>Fails the pose check: </b>" + "; ".join(bad) +
                   f". Confidence was {'high' if r.iptm >= IPTM else 'low'} "
                   f"(ipTM {r.iptm:.2f}), which is the point — the geometry decides.")
        cav = ("The receptor's pocket also scores for related metabolites. Carried as a "
               "caveat, not a rejection: a promiscuous orthosteric pocket is a property "
               "of the receptor."
               if (r.receptor, r.metabolite) in promiscuous
               or any(r.receptor == a for a, _ in promiscuous) and r.cat == "confirmed"
               else None)
        out.append((RES / "orphan_out", r.job, f"ligand-{r.cat}", why,
                    f"{r.receptor} + {r.metabolite}", False, cav))
    return out, gate


GROUPS = [
    ("protein-confirmed", "Proteins — confirmed novel and plausible",
     "Three things have to hold at once, and each is checked by a different instrument. "
     "NOVEL: six evidence databases find the pair genuinely unreported, so it is not an "
     "interaction someone has already described. BIOLOGICALLY PLAUSIBLE: the partner is "
     "where it would have to be to meet the receptor — secreted, or on the cell surface "
     "— which is the check that rejects a cytosolic or nuclear protein however well it "
     "folds. STRUCTURALLY PLAUSIBLE: the modelled interface is on the extracellular side "
     "of the membrane, measured as the majority of contacts lying in the outer half of an "
     "axis from the cytoplasmic centroid to the extracellular one. A pair failing any one "
     "of the three is not here. The construct arm adds a fourth test of its own: the "
     "partner folded as the molecule the cell actually releases clears the gate across "
     "three seeds, beats its own precursor, and beats a decoy cut of identical length. "
     "Its partners satisfy the biological test by construction: the arm only builds a "
     "partner UniProt annotates as processed into a released PEPTIDE or CHAIN, which is "
     "what makes it a molecule the cell can present to a receptor at all."),
    ("protein-tentative", "Proteins — mid/low confidence",
     "The agent calls these novel and nothing contradicts the fold, but it returns every "
     "one at low or medium confidence: the evidence databases are thin rather than silent, "
     "or the fold itself is marginal. They are hypotheses, kept apart from the construct "
     "arm's hits because that arm cleared three seeds against its own precursor and a "
     "length-matched decoy, which is a different quality of evidence."),
    ("protein-undecided", "Proteins — undecided",
     "Novel, and nothing independent supports or refutes them. The agent returns "
     "INSUFFICIENT_EVIDENCE when the databases are silent and the fold alone is carrying the "
     "claim. These are not weak hits; they are untested ones."),
    ("protein-rejected", "Proteins — rejected",
     "Rejected for a stated reason, not for a low score. Most are a post-translational "
     "modification or a glycan the fold could not know about, a subcomplex the partner "
     "belongs to, or a compartment the pair cannot share. The construct-arm retirements are "
     "different again: the real released molecule does worse than an arbitrary cut of the "
     "same size."),
    ("ligand-confirmed", "Small molecules — confirmed novel and plausible",
     "The same three, read for a small molecule. NOVEL: the receptor has no annotated "
     "ligand. BIOLOGICALLY PLAUSIBLE: an enzyme or transporter in the atlas makes or "
     "releases the metabolite, so there is a cell that could present it. STRUCTURALLY "
     "PLAUSIBLE: the molecule sits in the orthosteric pocket — enclosed, no clash, no "
     "cytoplasmic contact, and no deeper in the bundle than any of 16 known cognate "
     "ligands sits. Both calibrated gates are fitted on those 16 receptors, never on the "
     "orphans themselves."),
    ("ligand-tentative", "Small molecules — mid/low confidence",
     "These clear the sensitive operating point, which recovers 94% of the 16 known "
     "cognate ligands, but not the stricter one, which recovers 75% at higher precision. "
     "Their poses are clean and no deeper than a real ligand sits. They exist because the "
     "gate was opened to stop discarding a quarter of real ligands, and they carry the "
     "cost of that choice."),
    ("ligand-undecided", "Small molecules — undecided",
     "The metabolite sits in the pocket with clean geometry, but the confidence falls under "
     "the calibrated cut. Nothing here is refuted; the screen has simply not resolved them."),
    ("ligand-rejected", "Small molecules — rejected",
     "Rejected on geometry, with the failing measurement named on each entry. The commonest "
     "reason by far is that the metabolite docks against the cytoplasmic face, where an "
     "orthosteric ligand cannot be: no cognate pair in the calibration set does this and 38% "
     "of known non-binders do."),
]


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "s").mkdir(exist_ok=True)
    topo = json.loads((RES / "orphan_topology.json").read_text())
    rows, gate = entries()
    GWAS, SHARED = gwas_note()

    # A pair can reach this list twice, once from the agent's fold and once from
    # the construct arm. That is useful when the two instruments agree and a
    # contradiction when they do not: MAS1L + CALCB was appearing as confirmed
    # and as rejected at the same time. The strictest verdict wins, and the
    # entry that survives says what the other instrument concluded.
    # A rejection is a refutation and wins. "Undecided" is not: the agent returns
    # INSUFFICIENT_EVIDENCE when six databases are silent, which does not
    # contradict the construct arm finding that the released product holds the
    # interface against its own precursor and a length-matched decoy. They answer
    # different questions, and MRGPRX2 + somatostatin-14 is exactly that case.
    RANK = {"rejected": 0, "confirmed": 1, "tentative": 2, "undecided": 3}
    strictest = {}
    for _, _, role, _why, label, *_ in rows:
        cat = role.split("-")[1]
        if label not in strictest or RANK[cat] < RANK[strictest[label]]:
            strictest[label] = cat
    kept, dropped = [], []
    for row in rows:
        root, job, role, why, label, is_ppi, caveat = row
        cat = role.split("-")[1]
        if cat != strictest[label]:
            dropped.append((label, cat, strictest[label]))
            continue
        kept.append(row)
    rows = kept
    if dropped:
        log.info("Contradictions resolved to the strictest verdict:")
        for label, was, now in dropped:
            log.info("   %-26s %s by one instrument, %s by another -> %s",
                     label, was, now, now)
        log.info("   (a rejection outranks a confirmation; a confirmation "
                 "outranks a silent database)")

    counts = {}
    for _, _, role, *_ in rows:
        counts[role] = counts.get(role, 0) + 1

    meta, seen, used, resolved = {}, set(), {}, {}
    vetoed = []
    for root, job, role, why, label, is_ppi, caveat in rows:
        if job in seen:
            continue
        # no cap test here: every candidate has to be read, because the topology
        # veto below decides which group it belongs to and a count taken before
        # the veto describes a page that no longer exists
        d = fold_dir(root, job)
        if d is None:
            log.warning("%-44s NO FOLD DIR", job[:44])
            continue
        cif = sorted(d.glob("**/*_model.cif"))
        if not cif:
            continue
        st = gemmi.read_structure(str(cif[0]))
        st.setup_entities()
        model = st[0]
        names = [c.name for c in model]
        if len(names) != 2:
            continue
        rec_chain, lig_chain = names
        ns = gemmi.NeighborSearch(st, 5.0).populate()
        contacts = set()
        for res in model[lig_chain]:
            for atom in res:
                for mm in ns.find_atoms(atom.pos, "\0", radius=CUT):
                    cra = mm.to_cra(model)
                    if cra.chain.name == rec_chain:
                        contacts.add(cra.residue.seqid.num)
        receptor = label.split(" + ")[0]
        tp = topo.get(receptor, [])
        ends = [int(t["end"]) for t in tp if str(t.get("end", "")).isdigit()]
        ch = model[rec_chain]
        if tp and ends and ch[len(ch) - 1].seqid.num != max(ends):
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
            return ([sum(c[i] for c in pts) / len(pts) for i in range(3)] if pts else None)
        cyt, ext = centroid("CYT"), centroid("EXT")
        n_ext, n_cyt = len(spans.get("EXT", [])), len(spans.get("CYT", []))
        # Where the interface actually sits, measured rather than inferred from
        # annotation. Each contact is projected onto the membrane normal running
        # from the cytoplasmic centroid (t = 0) to the extracellular one (t = 1).
        # Annotation alone cannot place a contact inside a helix, and it reads
        # both ways: MRGPRX2 + gastrin-6 has no annotated extracellular contact
        # and sits at 0.71, in the orthosteric pocket, while GPR153 +
        # noradrenaline has no annotated CYTOPLASMIC contact and sits at 0.42,
        # in the lower half of the bundle.
        t_mean = frac_out = None
        if cyt is not None and ext is not None and contacts:
            _ax = np.array(ext) - np.array(cyt)
            _L = float(np.linalg.norm(_ax))
            if _L > 0:
                _u = _ax / _L
                _ts = [float(np.dot(np.array([a.pos.x, a.pos.y, a.pos.z])
                                    - np.array(cyt), _u) / _L)
                       for res in model[rec_chain] if res.seqid.num in contacts
                       for a in res if a.name == "CA"]
                if _ts:
                    _ts = np.array(_ts)
                    t_mean, frac_out = float(_ts.mean()), float((_ts > 0.5).mean())
        # Two different questions, because the two kinds of partner differ
        # physically. A secreted PROTEIN cannot be inside the membrane at all, so
        # the bulk of its interface has to be in the extracellular half. A small
        # MOLECULE enters the pocket and can sit deep in the helix bundle with no
        # extracellular contact whatever, so the midpoint means nothing to it;
        # what matters is whether it sits deeper than any real ligand does. The
        # floor is the shallowest pose among 16 known cognate pairs (ADRB2 +
        # adrenaline, 0.57), from results/ligand_depth_threshold.json.
        _is_lig = role.startswith("ligand")
        if _is_lig:
            _fails = t_mean is not None and t_mean < LIG_FLOOR
        else:
            _fails = frac_out is not None and frac_out <= 0.5
        # "tentative" belongs here too: adding that group without adding it to this
        # tuple silently stopped the veto firing on 18 agent calls
        if _fails and tp and role.split("-")[1] in ("confirmed", "tentative",
                                                    "undecided"):
            was = role.split("-")[1]
            if _is_lig:
                why = (f"<b>Deeper than any real ligand.</b> The interface is centred at "
                       f"{t_mean:.2f} on an axis running 0 at the cytoplasmic face to 1 at "
                       f"the extracellular one. All 16 receptors whose ligand is known "
                       f"place it between {LIG_FLOOR:.2f} and 0.87, median 0.74, and the "
                       f"shallowest is adrenaline in ADRB2 at {LIG_FLOOR:.2f}. A pocket "
                       f"can be deep; it cannot be deeper than every pose a real ligand "
                       f"adopts, because below the bundle is where the G protein binds. "
                       f"Previously listed as {was}: " + why)
            else:
                why = (f"<b>Vetoed on topology.</b> Only {frac_out:.0%} of the "
                       f"{len(contacts)} receptor contacts lie in the extracellular half "
                       f"of the membrane, with the interface centred at {t_mean:.2f} on an "
                       f"axis running 0 at the cytoplasmic face to 1 at the extracellular "
                       f"one ({n_ext} annotated extracellular, "
                       f"{len(spans.get('TM', []))} transmembrane, {n_cyt} cytoplasmic). A "
                       f"secreted partner cannot bind there; a G protein does. "
                       f"Previously listed as {was}: " + why)
            role = f"{role.split('-')[0]}-rejected"
        st.remove_alternative_conformations()
        st.remove_hydrogens()
        pdb = st.make_pdb_string()
        resolved[role] = resolved.get(role, 0) + 1
        if "Vetoed on topology" in why or "Deeper than any real ligand" in why:
            vetoed.append(label)
        if used.get(role, 0) >= CAP.get(role, 99):
            continue
        (DEST / "s" / f"{job}.pdb").write_text(pdb)
        _parts = []
        for _g in [x.strip() for x in label.split("\u2014")[0].split(" + ")]:
            if _g in GWAS:
                _parts.append(f"<b>{_g}</b> {GWAS[_g]}")
        _sh = SHARED.get(label.split(" \u2014")[0])
        if _sh:
            _parts.append(f"<b>Both</b> associated with {'; '.join(_sh)}, but "
                          f"trait-count-matched random pairs share one just as often "
                          f"(2.12 expected, 2 observed over 14 pairs, P = 0.71), so this "
                          f"is not evidence for the pair")
        meta[job] = {
            "file": f"s/{job}.pdb", "role": role, "why": why, "stage": "verdict",
            "gwas": " &nbsp;&middot;&nbsp; ".join(_parts) if _parts else None,
            "label": label, "receptor": receptor, "caveat": caveat,
            "receptor_chain": rec_chain, "ligand_chain": lig_chain,
            "contacts": sorted(contacts), "n_contacts": len(contacts), "spans": spans,
            "tm_contacts": len(spans.get("TM", [])),
            "cyt_contacts": len(spans.get("CYT", [])),
            "ext_contacts": len(spans.get("EXT", [])),
            "spans_both_faces": bool(spans.get("EXT") and spans.get("CYT")),
            "t_mean": t_mean, "frac_extracellular_half": frac_out,
            "is_ppi": bool(is_ppi), "partner_residues": len(model[lig_chain]),
            "buried_fraction": None, "iptm": None,
            "axis": ({"ext": [round(x, 2) for x in ext],
                      "cyt": [round(x, 2) for x in cyt]} if cyt and ext else None),
            "tm_spans": [[int(t["start"]), int(t["end"])] for t in tp
                         if "Transmembrane" in str(t.get("type", ""))
                         and str(t.get("start", "")).isdigit()],
        }
        seen.add(job)
        used[role] = used.get(role, 0) + 1
        log.info("%-44s %-19s %3d contacts", job[:44], role, len(contacts))

    for f in (DEST / "s").glob("*.pdb"):
        if f.stem not in meta:
            f.unlink()
    # the headings must count what the page now says, not what it said before
    for k in list(counts):
        pass
    if vetoed:
        log.info("\nTOPOLOGY VETO moved %d entries out of confirmed/undecided:", len(vetoed))
        for v in vetoed:
            log.info("   %s", v)
    (DEST / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    shell = SHELL.read_text()
    a = shell.index("const GROUPS = [")
    b = shell.index("];", a) + 2
    groups_js = "const GROUPS = [\n" + "".join(
        "  {role: %s, title: %s,\n   note: %s},\n"
        % (json.dumps(r), json.dumps(t + f"  ({resolved.get(r, 0)})"), json.dumps(n))
        for r, t, n in GROUPS) + "];"
    shell = shell[:a] + groups_js + shell[b:]
    for r, _, _ in GROUPS:
        colour = ("#13351f;color:#7fd99f" if r.endswith("confirmed")
                  else "#3a1216;color:#f0a3ab" if r.endswith("rejected")
                  else "#2a2420;color:#d8bd93")
        shell = shell.replace(".t-recommended{background:#13351f;color:#7fd99f}",
                              f".t-{r}{{background:{colour}}}\n"
                              ".t-recommended{background:#13351f;color:#7fd99f}")
    # the badge should read "confirmed", not the internal slug
    shell = shell.replace(
        'class="tag t-${m.role}">${m.role}</span>',
        'class="tag t-${m.role}">${m.role.split("-")[1]}</span>')
    shell = shell.replace("<title>Which molecule holds the interface</title>",
                          "<title>Verification of protein–protein or protein–ligand interactions with the chaperone agent</title>")
    shell = shell.replace("<h1>Which molecule holds the interface</h1>",
                          "<h1>Verification of protein–protein or protein–ligand interactions with the chaperone agent</h1>")
    i = shell.index('<p class="sub">')
    j = shell.index("</p>", i) + 4
    n_p = sum(v for k, v in resolved.items() if k.startswith("protein"))
    n_l = sum(v for k, v in resolved.items() if k.startswith("ligand"))
    shell = shell[:i] + (
        f'<p class="sub">An AlphaFold3 co-folding screen proposes that two molecules '
        f'can sit together. That is a prediction, not an interaction, so every candidate '
        f'is put to an agent that assembles orthogonal evidence from six databases and '
        f'hands the judgement to fixed code \u2014 because an agent that both gathers '
        f'evidence and rules on it will rationalise the hypothesis it was given. '
        f'{n_p} protein pairs and {n_l} receptor\u2013metabolite pairs were verified this '
        f'way. A pair is kept only if it is unreported, if the partner is somewhere it '
        f'could actually meet the receptor, and if the modelled interface is on the '
        f'extracellular side of the membrane. Every entry carries the measurement that '
        f'placed it. '
        f'<a href="../../" style="color:#8fc3f0">chaperone</a> &middot; '
        f'<a href="{HSA}" style="color:#8fc3f0">Human Spatial Atlas</a>. '
        f'Click one to load it.</p>') + shell[j:]
    shell = shell.replace("<code>scripts/23_build_pose_viewer.py</code>",
                          "<code>scripts/78_build_verdict_viewer.py</code>")
    # the caveat line, under the reason
    shell = shell.replace(
        "     <span class=\"why\">${m.why}</span>`;",
        "     <span class=\"why\">${m.why}</span>` +\n"
        "    (m.caveat ? `<span class=\"why\" style=\"color:#d8bd93\">Caveat: "
        "${m.caveat}</span>` : '') +"
        "    (m.gwas ? `<span class=\"why\" style=\"color:#8fc3f0\">Putative disease "
        "link (GWAS Catalog): ${m.gwas}</span>` : '');")
    (DEST / "index.html").write_text(shell)

    tot = sum((DEST / "s" / f"{j}.pdb").stat().st_size for j in meta)
    log.info("\n%d structures, %.1f MB -> %s", len(meta), tot / 1e6, DEST)
    for r, t, _ in GROUPS:
        log.info("  %-19s published %2d of %3d   %s", r, used.get(r, 0),
                 resolved.get(r, 0), t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
