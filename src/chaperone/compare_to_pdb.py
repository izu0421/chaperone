"""Does the modelled partner sit where real ligands sit on this receptor family?

The other structural arm, analyze_fold.py, reads the model on its own terms: how
confident the interface is, which residues touch, which side of the membrane they are
on. None of that can say whether the pose is a BINDING MODE, because the model never
saw a ligand. The experimental record can. Superposing the model's receptor onto solved
structures of the same receptor, or of its closest solved relatives, puts our partner
and their ligands in one frame, and the question becomes geometric:

    does the partner occupy the space an experimental ligand occupies?

A partner that lands on the orthosteric pocket is in the binding mode the family uses.
One that lands on the lipid-facing surface or the cytoplasmic face is somewhere no
solved complex binds anything, and that is evidence against the pose which does not
come from the folder's own confidence.

As with analyze_fold, this module SURFACES the fact and does not judge it. Two
receptors can interact through faces no ligand uses, and a genuinely novel site is not
refuted by the absence of a precedent for it; the agent weighs that with the rest.

References come from GPCRdb, which curates every GPCR structure with its class, its
state and what is bound in it, and generic residue numbering so that a contact can be
named 6.55 and compared across receptors that share no numbering.

Four things cost this module a day and each would silently return the wrong answer:

1. The receptor chain is found by aligning to OUR receptor, never by its description:
   "G-protein coupled receptor 4" contains the same words as the G protein beside it,
   so a scaffolding stoplist on the text deletes the receptor itself.
2. Superposition trims outliers in stages. Fitting every aligned pair put one receptor
   on its homologue at 12 A, which is not a frame any geometry can be judged in.
3. A PDB small-molecule ligand takes the auth chain of the receptor it binds, so
   excluding the receptor's chain excludes its ligand with it.
4. A homodimer's second protomer is not a ligand.

Usage:
    python -m chaperone.compare_to_pdb --cif model.cif --receptor GPR4
    python -m chaperone.compare_to_pdb --cif model.cif --receptor GPR4 --json
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import re

import gemmi
import httpx
import numpy as np

GPCRDB = "https://gpcrdb.org/services"
RCSB = "https://files.rcsb.org/download"
UA = {"User-Agent": "chaperone/1.0 (structural precedent arm)"}
CACHE = Path.home() / ".cache" / "chaperone" / "pdb_precedent"

# bound to a GPCR in a structure and NOT its ligand
SCAFFOLD = ("guanine nucleotide-binding", "g-protein", "g protein", "gtp-binding",
            "g-alpha", "g alpha", "galpha", "subunit alpha", "subunit beta",
            "subunit gamma",
            "arrestin", "nanobody", "nb35", "scfv", "fab", "antibody", "immunoglobulin",
            "lysozyme", "bril", "apocytochrome", "cytochrome b562", "rubredoxin",
            "glycogen synthase", "maltose-binding", "green fluorescent", "legobody",
            "transducin", "mini-g", "minig")
SOLVENT = {"HOH", "DOD", "NA", "CL", "K", "MG", "CA", "ZN", "SO4", "PO4", "GOL", "EDO",
           "PEG", "PGE", "1PE", "P6G", "ACT", "FMT", "TRS", "MES", "EPE", "CLR", "CHS",
           "OLC", "OLA", "OLB", "PLM", "STE", "MYR", "POV", "PEE", "PC1", "PGW", "LMT",
           "LMN", "DGA", "Y01", "BU1", "DMS", "IPA", "NAG", "BMA", "MAN", "FUC",
           "GDP", "GTP", "GNP", "ATP", "ADP", "CHD", "HEX", "D12", "UNL"}
CLASSES = ("001", "002", "003", "004", "005", "006")
ORTHOSTERIC = {"3.32", "3.33", "3.36", "5.42", "5.43", "5.46", "6.48", "6.51", "6.52",
               "6.55", "7.39", "7.42", "7.43"}

_NANOBODY = re.compile(r"\bnb\s?\d+\b")

MIN_ALIGNED = 80        # backbone pairs below which a superposition is not trusted
MAX_RMSD = 5.0          # and above which it is not a frame to judge position in
NEAR = 4.0              # two atoms this close share space, in angstrom
OVERLAP_ATOMS = 10      # partner atoms in the ligand's space to call it the same site
CONTACT = 4.5           # receptor residue within this of the partner

# Every sequence alignment here goes through align(): BLOSUM62 with BLAST's gap penalties.
# gemmi's default (match +1, mismatch -1, gap open -1, gap extend -1) makes gaps so cheap
# that a global alignment scatters them to collect identities: two unrelated sequences
# score about 27% identical under it, so a "% identical" printed from it has a floor.
# Second trap: gemmi's BLOSUM62 is keyed on THREE-letter residue names. Handed one-letter
# codes, every lookup misses and it falls back, silently, to match +1 / mismatch -4 with
# gap open -11, which shatters any alignment below ~50% identity (MRGPRF v MRGPRX1:
# 97 aligned pairs instead of 232). align() expands to three-letter names for that reason.
# ligand_fold and script 95 import align(); do not call gemmi's aligner directly.
SCORING = gemmi.AlignmentScoring("b")
SCORING.gapo = -11
SCORING.gape = -1
_THREE = {gemmi.find_tabulated_residue(n).one_letter_code.upper(): n for n in (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")}


def align(seq_a: str, seq_b: str):
    """Global BLOSUM62 alignment of two one-letter sequences (gemmi AlignmentResult)."""
    return gemmi.align_string_sequences([_THREE.get(ch, "UNK") for ch in seq_a],
                                        [_THREE.get(ch, "UNK") for ch in seq_b], [], SCORING)


def _cached(url: str, name: str, ttl_days: int = 30, binary: bool = False):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / name
    if p.exists() and (time.time() - p.stat().st_mtime) < ttl_days * 86400:
        return p.read_bytes() if binary else p.read_text()
    r = httpx.get(url, headers=UA, timeout=180.0, follow_redirects=True)
    r.raise_for_status()
    p.write_bytes(r.content) if binary else p.write_text(r.text)
    return r.content if binary else r.text


def _aa(chain):
    return [r for r in chain
            if (i := gemmi.find_tabulated_residue(r.name)) and i.is_amino_acid()]


def _seq(residues) -> str:
    return gemmi.one_letter_code([r.name for r in residues]).upper()


def _matched_ca(res_a, res_b):
    """CA pairs between two chains, from a gemmi global alignment."""
    sa, sb = _seq(res_a), _seq(res_b)
    aln = align(sa, sb)
    pa, pb, i, j, same = [], [], 0, 0, 0
    for op in aln.cigar_str().replace("M", "M ").replace("I", "I ").replace("D", "D ").split():
        n, kind = int(op[:-1]), op[-1]
        if kind == "M":
            for k in range(n):
                x = res_a[i + k].find_atom("CA", "*")
                y = res_b[j + k].find_atom("CA", "*")
                if x and y:
                    pa.append(x.pos)
                    pb.append(y.pos)
                    same += sa[i + k] == sb[j + k]
            i += n
            j += n
        elif kind == "I":
            i += n
        else:
            j += n
    return pa, pb, same / max(len(pa), 1)


def _fit_trimmed(mobile, target, cycles: int = 6):
    """Superpose with outlier rejection, tightening in stages."""
    idx = list(range(len(mobile)))
    sup = gemmi.superpose_positions([target[i] for i in idx], [mobile[i] for i in idx])
    for cut in (10.0, 6.0, 4.0, 3.5):
        for _ in range(cycles):
            d = [gemmi.Position(*sup.transform.apply(mobile[i]).tolist()).dist(target[i])
                 for i in idx]
            keep = [i for i, dd in zip(idx, d) if dd <= cut]
            if len(keep) < MIN_ALIGNED or len(keep) == len(idx):
                break
            idx = keep
            sup = gemmi.superpose_positions([target[i] for i in idx], [mobile[i] for i in idx])
    return sup, idx


def _chain_descriptions(cif_text: str) -> dict[str, str]:
    """chain letter -> entity description, read from the mmCIF block."""
    doc = gemmi.cif.read_string(cif_text)
    block = doc.sole_block()
    desc = {}
    ids = list(block.find_values("_entity.id") or [])
    texts = list(block.find_values("_entity.pdbx_description") or [])
    for eid, txt in zip(ids, texts):
        desc[gemmi.cif.as_string(eid)] = gemmi.cif.as_string(txt)
    out = {}
    for row in block.find("_entity_poly.", ["entity_id", "pdbx_strand_id"]):
        for ch in gemmi.cif.as_string(row[1]).split(","):
            out[ch.strip()] = desc.get(gemmi.cif.as_string(row[0]), "")
    for row in block.find("_struct_asym.", ["id", "entity_id"]):
        out.setdefault(gemmi.cif.as_string(row[0]), desc.get(gemmi.cif.as_string(row[1]), ""))
    return out


def _ligand_atoms(st, receptor_chain: str, desc: dict[str, str], receptor_seq: str):
    """Per-entity atoms of whatever is bound, as [(label, [positions])].

    Grouped per entity rather than pooled, because an entity has to be judged on its
    own: a stoplist keyed on words cannot catch every scaffold ("g-alpha q" matches
    none of the obvious ones), and the reliable test is geometric — anything bound on
    the cytoplasmic side of a GPCR is not its ligand. compare() applies that.
    """
    out = []
    for ch in st[0]:
        receptor_own = ch.name == receptor_chain
        label = (desc.get(ch.name, "") or "").lower()
        poly = _aa(ch)
        if poly and not receptor_own:
            scaffold = "coupled receptor" not in label and any(k in label for k in SCAFFOLD)
            if not scaffold and len(poly) >= 20 and receptor_seq:
                other = _seq(poly)
                aln = align(receptor_seq, other)
                if aln.calculate_identity() > 90:      # a second protomer, not a ligand
                    scaffold = True
            if not scaffold and not _NANOBODY.search(label):
                out.append((f"{ch.name}:{label[:40] or ('peptide' if len(poly) < 20 else 'protein')}",
                            [a.pos for r in poly for a in r]))
        for r in ch:                  # het groups, in any chain, the receptor's included
            if r.name in SOLVENT:
                continue
            info = gemmi.find_tabulated_residue(r.name)
            if info and (info.is_amino_acid() or info.is_water()):
                continue
            out.append((r.name, [a.pos for a in r]))
    return out


def gpcrdb_entry(gene: str) -> dict | None:
    """The GPCRdb record for a human gene symbol, or None if it is not a GPCR."""
    for code in CLASSES:
        data = json.loads(_cached(f"{GPCRDB}/proteinfamily/proteins/{code}/",
                                  f"proteins_{code}.json"))
        for p in data:
            if p.get("species") != "Homo sapiens":
                continue
            if gene.upper() in {g.upper() for g in (p.get("genes") or [])}:
                return p
    return None


def references(gene: str, limit: int = 8) -> list[dict]:
    """Solved structures to judge this receptor's pose against, best first.

    Its own structures come first, but never take every slot: a receptor solved only in
    the apo state (every proton receptor, so far) would otherwise have no reference
    carrying a ligand, and the arm would return "no precedent" for want of a comparison
    rather than for want of an answer.
    """
    me = gpcrdb_entry(gene)
    if not me:
        return []
    structs = json.loads(_cached(f"{GPCRDB}/structure/", "structures.json"))
    by_entry = {}
    for code in CLASSES:
        for p in json.loads(_cached(f"{GPCRDB}/proteinfamily/proteins/{code}/",
                                    f"proteins_{code}.json")):
            if p.get("species") == "Homo sapiens":
                by_entry[p["entry_name"]] = p

    rank = {"Peptide": 0, "Small molecule": 1, "Lipid": 2, "Protein": 3}
    rows = []
    for s in structs:
        p = by_entry.get(s["protein"].lower())
        if not p or p.get("receptor_class") != me.get("receptor_class"):
            continue
        ligs = s.get("ligands") or []
        kinds = [l.get("type") for l in ligs if l.get("type")]
        names = "; ".join(l.get("name", "") for l in ligs)
        lig_rank = min([rank.get(k, 4) for k in kinds] or [4])
        if "apo" in names.lower():
            lig_rank = 4
        gene_here = ((p.get("genes") or [None])[0] or "").upper()
        rows.append(dict(pdb=s["pdb_code"], receptor=gene_here,
                         own=gene_here == gene.upper(), lig_rank=lig_rank,
                         state=s.get("state"), resolution=s.get("resolution") or 99.0,
                         ligand_names=names[:120], sequence=p.get("sequence") or ""))

    # Rank the relatives by sequence identity to this receptor. Without it "the closest
    # solved relative" is whatever the class happens to contain, which for GPR83 meant
    # comparing against unrelated class A structures instead of PRLHR and NPY4R, and
    # the superposition then failed for a reason that looked like absence of precedent.
    me_seq = me.get("sequence") or ""
    ident_of = {}
    for r in rows:
        if r["receptor"] in ident_of or not r["sequence"] or not me_seq:
            continue
        aln = align(me_seq, r["sequence"])
        ident_of[r["receptor"]] = aln.calculate_identity() / 100.0
    for r in rows:
        r["identity"] = 1.0 if r["own"] else ident_of.get(r["receptor"], 0.0)
        r.pop("sequence", None)

    own = sorted([r for r in rows if r["own"]], key=lambda r: (r["lig_rank"], r["resolution"]))
    with_lig = sorted([r for r in rows if r["lig_rank"] <= 2],
                      key=lambda r: (r["lig_rank"], not r["own"], -r["identity"],
                                     r["resolution"]))
    out, seen = [], set()
    for r in own[: max(limit - 4, 2)] + with_lig[:4] + own + with_lig:
        if r["pdb"] not in seen:
            seen.add(r["pdb"])
            out.append(r)
        if len(out) >= limit:
            break
    return out


def generic_numbers(gene: str) -> list[dict]:
    me = gpcrdb_entry(gene)
    if not me:
        return []
    return json.loads(_cached(f"{GPCRDB}/residues/{me['entry_name']}/",
                              f"residues_{me['entry_name']}.json"))


def compare(cif: str | Path, receptor_gene: str, receptor_chain: str = "A",
            partner_chain: str = "B", limit: int = 8) -> dict:
    """Where the modelled partner sits, judged against experimental structures.

    Returns the facts, not a verdict: one row per reference with how much of the
    partner falls in its ligand's space, the receptor contacts in GPCRdb generic
    numbering, and a `summary` the agent can read in one line.
    """
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    rec = _aa(st[0][receptor_chain])
    part = [a.pos for r in _aa(st[0][partner_chain]) for a in r]
    if not rec or not part:
        return {"error": f"model has no chain {receptor_chain}/{partner_chain}"}

    # which receptor residues the partner touches, named by GPCRdb generic number.
    # Mapped BY ALIGNMENT: a mature or ectodomain construct is renumbered, and
    # transferring positions by residue index would shift the whole site silently.
    gp = generic_numbers(receptor_gene)
    segments, generics = [], []
    ex_pole = cy_pole = None
    if gp:
        gp_seq = "".join(x["amino_acid"] for x in gp)
        aln = align(_seq(rec), gp_seq)
        i = j = 0
        pos_of = {}
        for op in aln.cigar_str().replace("M", "M ").replace("I", "I ").replace("D", "D ").split():
            n, kind = int(op[:-1]), op[-1]
            if kind == "M":
                for k in range(n):
                    pos_of[i + k] = gp[j + k]
                i += n
                j += n
            elif kind == "I":
                i += n
            else:
                j += n
        for idx, r in enumerate(rec):
            if any(min(a.pos.dist(p) for p in part) <= CONTACT for a in r):
                g = pos_of.get(idx)
                if g:
                    segments.append(g["protein_segment"])
                    if g.get("display_generic_number"):
                        generics.append(g["display_generic_number"].split("x")[0])

        # the receptor's two poles, for telling an extracellular ligand from a
        # cytoplasmic one once both are in the same frame
        def _pole(names):
            pts = [ca.pos for i, r in enumerate(rec)
                   if (g := pos_of.get(i)) and g["protein_segment"] in names
                   and (ca := r.find_atom("CA", "*"))]
            return np.mean([[p.x, p.y, p.z] for p in pts], axis=0) if pts else None

        ex_pole, cy_pole = _pole({"N-term", "ECL1", "ECL2", "ECL3"}), _pole(
            {"ICL1", "ICL2", "ICL3", "C-term"})

    rows = []
    for ref in references(receptor_gene, limit=limit):
        try:
            raw = _cached(f"{RCSB}/{ref['pdb'].upper()}.cif.gz", f"{ref['pdb'].lower()}.cif.gz",
                          binary=True)
            text = gzip.decompress(raw).decode("utf8", "replace")
            rs = gemmi.read_structure_string(text)
            rs.setup_entities()
            rs.remove_alternative_conformations()
            desc = _chain_descriptions(text)
        except Exception as e:
            rows.append(dict(pdb=ref["pdb"], error=f"{type(e).__name__}: {e}"))
            continue

        best = (None, None, -1.0, [], [])
        for ch in rs[0]:
            r_res = _aa(ch)
            if len(r_res) < 180:
                continue
            pa, pb, ident = _matched_ca(rec, r_res)
            if ident > best[2]:
                best = (ch.name, r_res, ident, pa, pb)
        r_chain, r_res, ident, pa, pb = best
        if r_chain is None or len(pa) < MIN_ALIGNED:
            rows.append(dict(pdb=ref["pdb"], error="no alignable receptor chain"))
            continue

        sup, kept = _fit_trimmed(pa, pb)
        entities = _ligand_atoms(rs, r_chain, desc, _seq(r_res))
        # Drop anything bound on the cytoplasmic side. A G protein is bound to the
        # receptor and is not its ligand, and no list of names catches every way a
        # deposition writes one down; which side of the membrane it sits on is a
        # property of the structure and catches them all.
        # The poles are in OUR model's frame and the reference's ligands are in the
        # reference's, so the poles move with the fit before the two can be compared.
        ex_here = cy_here = None
        if ex_pole is not None and cy_pole is not None:
            ex_here = np.array(sup.transform.apply(gemmi.Position(*ex_pole)).tolist())
            cy_here = np.array(sup.transform.apply(gemmi.Position(*cy_pole)).tolist())
        lig, used = [], []
        for label, atoms in entities:
            if ex_here is not None and atoms:
                c = np.mean([[p.x, p.y, p.z] for p in atoms], axis=0)
                if np.linalg.norm(c - cy_here) < np.linalg.norm(c - ex_here):
                    continue
            lig += atoms
            used.append(label)
        used = sorted(set(used))
        row = dict(pdb=ref["pdb"], reference=ref["receptor"], own=ref["own"],
                   state=ref["state"], ligand=", ".join(used)[:120] or "none",
                   ligand_names=ref["ligand_names"], aligned_ca=len(kept),
                   rmsd=round(sup.rmsd, 2), seq_identity=round(ident, 3))
        if lig and sup.rmsd <= MAX_RMSD:
            moved = np.array([sup.transform.apply(p).tolist() for p in part])
            L = np.array([[p.x, p.y, p.z] for p in lig])
            d = np.linalg.norm(moved[:, None, :] - L[None, :, :], axis=2)
            row.update(atoms_in_ligand_space=int((d.min(axis=1) <= NEAR).sum()),
                       min_dist_to_ligand=round(float(d.min()), 2))
        rows.append(row)

    judged = [r for r in rows if "atoms_in_ligand_space" in r]
    overlapping = [r for r in judged if r["atoms_in_ligand_space"] >= OVERLAP_ATOMS]
    n_ext = sum(s in {"N-term", "ECL1", "ECL2", "ECL3"} for s in segments)
    n_cyt = sum(s in {"ICL1", "ICL2", "ICL3", "C-term"} for s in segments)
    n_tm = sum(s.startswith("TM") for s in segments)
    ortho = sorted(set(generics) & ORTHOSTERIC)

    # The cytoplasmic test comes first because it needs no reference at all: it reads
    # the model's own contacts against GPCRdb's segments. Asking about precedent first
    # reported "untestable" for poses whose own contacts already said they were on the
    # wrong side of the membrane.
    if n_cyt > n_ext + n_tm:
        summary = (f"the partner sits on the cytoplasmic face ({n_cyt} intracellular "
                   f"contacts against {n_ext + n_tm} outside it), where no solved "
                   f"complex of this family binds a secreted ligand")
    elif not judged:
        summary = (f"no experimental precedent could be tested: {len(rows)} structures "
                   f"tried, none carried a ligand with a trustworthy superposition")
    elif len(overlapping) >= max(1, len(judged) // 2):
        summary = (f"the partner occupies the experimental ligand site in "
                   f"{len(overlapping)} of {len(judged)} structures carrying one"
                   + (f", contacting {', '.join(ortho)}" if ortho else ""))
    else:
        summary = (f"the partner misses the experimental ligand site in all "
                   f"{len(judged)} structures carrying one: a site with no precedent, "
                   f"which is not the same as a refuted one")

    return dict(receptor=receptor_gene, summary=summary, references=rows,
                receptor_contacts=len(segments), extracellular=n_ext,
                transmembrane=n_tm, cytoplasmic=n_cyt,
                orthosteric_positions=ortho, segments=sorted(set(segments)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cif", required=True)
    ap.add_argument("--receptor", required=True, help="gene symbol of the receptor chain")
    ap.add_argument("--receptor-chain", default="A")
    ap.add_argument("--partner-chain", default="B")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    out = compare(a.cif, a.receptor, a.receptor_chain, a.partner_chain, a.limit)
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(out.get("summary", out.get("error", "")))
    for r in out.get("references", []):
        print("  " + json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
