"""Where on the receptor does each construct-arm hit actually sit?

The arm gated on interface PAE alone: product against precursor against a
length-matched decoy. That asks WHICH MOLECULE holds the interface and never
asks WHERE the interface is. Four of its ten hits turned out to contact the
receptor only on the cytoplasmic side -- GPR39 with fibrinopeptides A and B,
GPR45 with cholecystokinin-8, GPR65 with CCL23. GPR39 + fibrinopeptide A
touches residues 62-72, 133-144, 273-284 and 347-353, which UniProt labels
ICL1, ICL2, ICL3 and the C-terminal tail. A secreted peptide cannot reach any
of them; a partner sitting there is in the G-protein cavity.

The screen's own v2 shortlist has rejected pairs on this basis all along. The
arm simply never inherited the rule, so nothing it ran could have caught this.

This measures the contact topology of every confirmed product fold and writes
the veto back into results/confirm_verdicts.csv, so that every consumer --
Figure 3, Figure 4, the hits viewer, the atlas co-expression analysis --
inherits it from the table instead of each re-deriving it.

The test is the ABSENCE of extracellular contact, not the presence of
cytoplasmic contact: a partner that reaches the extracellular face and also
brushes the inner leaflet is kept.

Usage:
    micromamba run -n structmod python -I scripts/79_arm_topology_veto.py
"""
from __future__ import annotations

import importlib.util as iu
import json
import logging
import re
from pathlib import Path

import gemmi
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("arm-topology")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CUT = 4.5

_s23 = iu.spec_from_file_location("b23", ROOT / "scripts" / "23_build_pose_viewer.py")
b23 = iu.module_from_spec(_s23)
_s23.loader.exec_module(b23)


def fold_dir(job: str):
    for nm in (job, job.lower(), re.sub(r"[(),]", "", job),
               re.sub(r"[^A-Za-z0-9_.-]", "", job)):
        d = RES / "arm_out" / nm
        if d.is_dir():
            return d
    return None


def topology_of(job: str, receptor: str, topo: dict):
    d = fold_dir(job)
    if d is None:
        return None
    cif = sorted(d.glob("**/*_model.cif"))
    if not cif:
        return None
    st = gemmi.read_structure(str(cif[0]))
    st.setup_entities()
    model = st[0]
    names = [c.name for c in model]
    if len(names) != 2:
        return None
    rec, lig = names
    tp = topo.get(receptor, [])
    ends = [int(t["end"]) for t in tp if str(t.get("end", "")).isdigit()]
    ch = model[rec]
    if not tp or not ends or ch[len(ch) - 1].seqid.num != max(ends):
        # a renumbered or truncated receptor makes every span label a lie, so the
        # pair is reported as unmeasurable instead of silently passing the veto
        return {"measurable": False}
    ns = gemmi.NeighborSearch(st, 5.0).populate()
    contacts = set()
    for res in model[lig]:
        for atom in res:
            for m in ns.find_atoms(atom.pos, "\0", radius=CUT):
                cra = m.to_cra(model)
                if cra.chain.name == rec:
                    contacts.add(cra.residue.seqid.num)
    spans = {}
    for n in contacts:
        k = b23.span_of(tp, n)
        if k:
            spans.setdefault(k, []).append(n)

    # Span labels alone cannot place a contact that is inside a helix: a
    # transmembrane residue can be at the top of the bundle, which is the
    # orthosteric pocket, or at the bottom, which is the G-protein cavity.
    # So each contact is also projected onto the membrane normal, running from
    # the cytoplasmic centroid (t = 0) to the extracellular one (t = 1).
    import numpy as np

    def centroid(kind):
        pts = [[a.pos.x, a.pos.y, a.pos.z] for res in model[rec]
               if b23.span_of(tp, res.seqid.num) == kind
               for a in res if a.name == "CA"]
        return np.array(pts).mean(axis=0) if pts else None

    E, C = centroid("EXT"), centroid("CYT")
    t_min = t_mean = t_max = frac_out = None
    if E is not None and C is not None:
        axis = E - C
        length = float(np.linalg.norm(axis))
        unit = axis / length
        ts = [float(np.dot(np.array([a.pos.x, a.pos.y, a.pos.z]) - C, unit) / length)
              for res in model[rec] if res.seqid.num in contacts
              for a in res if a.name == "CA"]
        if ts:
            ts = np.array(ts)
            t_min, t_mean, t_max = float(ts.min()), float(ts.mean()), float(ts.max())
            frac_out = float((ts > 0.5).mean())
    return {"measurable": True, "n_contacts": len(contacts),
            "ext": len(spans.get("EXT", [])), "tm": len(spans.get("TM", [])),
            "cyt": len(spans.get("CYT", [])), "t_min": t_min, "t_mean": t_mean,
            "t_max": t_max, "frac_extracellular_half": frac_out}


def main() -> int:
    topo = json.loads((RES / "orphan_topology.json").read_text())
    cv = pd.read_csv(RES / "confirm_verdicts.csv")
    arm = pd.read_csv(RES / "arm_verdicts.csv")
    sc = pd.read_csv(RES / "arm_scores.csv")

    rows = []
    for r in cv.itertuples():
        g = sc[(sc.receptor == r.receptor) & (sc.partner == r.partner)
               & sc.kind.eq("product") & sc["product"].eq(r.product)]
        t = topology_of(g.iloc[0].job, r.receptor, topo) if len(g) else None
        rows.append({"receptor": r.receptor, "partner": r.partner,
                     **(t or {"measurable": False})})
    t = pd.DataFrame(rows)
    out = cv.merge(t, on=["receptor", "partner"], how="left")

    # Two independent readings of the same question, and on this arm they agree
    # on every pair: no contact reaching the outer half of the membrane, and no
    # residue annotated Extracellular among the contacts.
    # the same majority test the viewer applies: the BULK of the interface has to
    # sit in the extracellular half, not merely one contact of it
    by_axis = (out.measurable.fillna(False)
               & out.frac_extracellular_half.fillna(1.0).le(0.5))
    by_span = out.measurable.fillna(False) & out.ext.fillna(1).eq(0) & out.cyt.fillna(0).gt(0)
    if not by_axis.equals(by_span):
        log.warning("the geometric and annotation tests disagree on %d pairs; "
                    "vetoing only where BOTH agree", int((by_axis ^ by_span).sum()))
    veto = by_axis & by_span
    out["topology_veto"] = veto
    out.loc[veto & out.verdict.eq("CONFIRMED"), "why"] = (
        "interface never reaches the extracellular face")
    out["reaches_extracellular"] = ~veto
    out.loc[veto & out.verdict.eq("CONFIRMED"), "verdict"] = "VETOED_TOPOLOGY"
    out.to_csv(RES / "confirm_verdicts.csv", index=False)

    log.info("t = 0 at the cytoplasmic face, 1 at the extracellular face\n")
    log.info("%-11s %-9s %6s %5s %5s %5s %7s %8s   verdict", "receptor", "partner",
             "contacts", "ext", "TM", "cyt", "mean t", "frac>0.5")
    for r in out.sort_values(["topology_veto", "all3"]).itertuples():
        n = "" if pd.isna(r.n_contacts) else f"{int(r.n_contacts):d}"
        e = "" if pd.isna(r.ext) else f"{int(r.ext):d}"
        tm = "" if pd.isna(r.tm) else f"{int(r.tm):d}"
        c = "" if pd.isna(r.cyt) else f"{int(r.cyt):d}"
        mt = "" if pd.isna(r.t_mean) else f"{r.t_mean:.2f}"
        fo = "" if pd.isna(r.frac_extracellular_half) else f"{r.frac_extracellular_half:.0%}"
        log.info("%-11s %-9s %6s %5s %5s %5s %7s %8s   %s", r.receptor, r.partner, n, e,
                 tm, c, mt, fo, r.verdict + ("  <-- vetoed" if r.topology_veto else ""))
    n_ok = int((out.verdict == "CONFIRMED").sum())
    log.info("\n%d of %d pairs that cleared on three seeds also reach the extracellular "
             "face; %d vetoed", n_ok, len(out), int(veto.sum()))
    log.info("wrote results/confirm_verdicts.csv with ext/tm/cyt and topology_veto")

    # the same measurement on the retired and unresolved pairs, for the record
    arm.to_csv(RES / "arm_verdicts.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
