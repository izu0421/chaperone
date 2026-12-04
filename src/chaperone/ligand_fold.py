"""Is the modelled LIGAND folded correctly?

compare_to_pdb.py asks where the partner sits on the receptor. That question assumes
the partner is the right shape to begin with, and nothing in the screen checks it. A
folder asked for a receptor-plus-partner complex will return a partner chain whatever
happens; if that chain is mis-folded, every contact, every interface PAE and every
pose verdict downstream describes a molecule that does not exist.

This arm answers the prior question from the experimental record alone. It takes the
partner chain out of the complex, searches the PDB by sequence for solved structures of
the same protein or its relatives, superposes ours onto each, and reports how far apart
the two folds are. The superposition is of the LIGAND ONLY: the receptor is not in it,
so a pose that is wrong cannot make a fold look right, and a fold that is right cannot
rescue a wrong pose. The two arms are independent by construction.

Three numbers come back for each reference:

  TM-score   length-normalised fold agreement, 1.0 identical, ~0.17-0.30 for unrelated
             pairs. Normalised by OUR chain's length, so it reads as "what fraction of
             what I modelled matches a real structure" and a construct truncated on
             purpose is not punished for the residues it does not contain.
  RMSD       backbone deviation over the aligned pairs, untrimmed. compare_to_pdb trims
             outliers because it needs a frame to measure a position in; here the
             outliers ARE the answer, so nothing is dropped.
  disulfides how many of the solved structure's SS bonds the model reproduces. For the
             cystine-knot and chemokine partners this is the fold's signature, and it
             fails loudly when a chain is right in outline and wrong in topology.

What it cannot do:

  * A peptide shorter than 30 residues has no fold to be correct about. It is a random
    coil in solution and takes its shape from whatever it binds. The arm reports those
    as `no_fold` and gives the RMSD to the BOUND conformation instead, which is a real
    measurement but answers a different question.
  * A construct longer than anything the PDB holds for it comes back `fragment_only`
    with the fraction that does have a counterpart. The screen folded precursors, so
    this is common and it is a fact about the construct, not about the folder.
  * A partner with no solved relative returns `no_reference`. That is absence of
    evidence; it is recorded as such and never as a failure.
  * A metabolite is not a chain. Those are reported as `not_a_chain` with their atom
    count so the table stays complete.

NULL_TM95 below is measured, not assumed: scripts/96 pairs every partner against solved
chains of its own size drawn from the whole PDB by length band and resolution, drops
anything with detectable sequence similarity, and takes the 95th percentile. The pool is
deliberately NOT this project's own reference structures, which are homologues and would
set a threshold nothing could fail. That script re-measures on every run and warns when
the constant has drifted from what the pool supports; the literature's 0.5 is a
different normalisation over a different pool and is reported beside ours, not instead.

Usage:
    python -m chaperone.ligand_fold --cif model.cif --chain B --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gemmi
import httpx
import numpy as np

from chaperone.compare_to_pdb import CACHE, RCSB, _aa, _cached, _seq

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
UNIPROT = "https://rest.uniprot.org/uniprotkb/search"
PDBE_BEST = "https://www.ebi.ac.uk/pdbe/api/mappings/best_structures"
UA = {"User-Agent": "research-script/1.0"}

MIN_FOLD_LEN = 30       # below this a chain has no fold of its own to be right about
MIN_COVERAGE = 0.0      # reported always, never used to hide a reference
MIN_IDENT_SHORT = 0.50  # identity demanded when the match covers under a fifth of us
MIN_IDENT = 0.25        # over the aligned pairs
MIN_PAIRS = 12
MIN_FOLD_PAIRS = 30     # aligned residues below which no fold call is made
MAX_SPAN = 1.6          # aligned span / aligned pairs; above this the alignment is noise

# gemmi's default scoring is match +1, mismatch -1, gap open -1, gap extend -1. Those
# gap penalties are so weak that a global alignment will scatter single-residue gaps
# across a sequence to collect identities wherever they fall: the 176-residue PACAP
# precursor "aligned" to the 340-residue PAC1 receptor chain beside it at 45% identity
# over 172 columns, and six partners were called mis-folded on comparisons like that.
# BLOSUM62 with BLAST's gap penalties gives 0 matched columns for the same pair.
from chaperone.compare_to_pdb import align  # noqa: E402  BLOSUM62 on 3-letter names, gapo -11, gape -1
SS_BOND = 2.5           # SG-SG, angstrom
NULL_TM95 = 0.211       # 95th pct of 347 length-matched non-homologous pairs, measured
                        # by scripts/96 over this entry set; it warns if they diverge
SAME_PROTEIN = 0.80     # identity at which a reference is our molecule, not a relative
RELATED_Z = 8.0         # alignment score this many SDs above shuffles = a homologue.
# Identity cannot make that call: a global BLOSUM62 alignment of two unrelated chains of
# similar length runs 14-26% identical over its pairs (median 0.204 across the 352-chain
# null pool), so the old "identity >= 0.20 is a relative" rule threw out 206 unrelated
# chains and moved the null's 95th percentile from 0.21 to 0.41. The shuffle z separates
# with a wide gap on the same pool: unrelated chains reach 4.98, the five trypsin-family
# proteases drawn against cathepsin G start at 13.8.


# ---------------------------------------------------------------- geometry

def _kabsch(mobile: np.ndarray, target: np.ndarray):
    """Rotation+translation putting mobile onto target. Plain Kabsch, no trimming."""
    mc, tc = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, tc - r @ mc


def _apply(r, t, x):
    return x @ r.T + t


def _d0(length: int) -> float:
    if length < 16:
        return 0.5
    return max(1.24 * (length - 15) ** (1.0 / 3.0) - 1.8, 0.5)


def tm_score(mobile: np.ndarray, target: np.ndarray, norm_len: int) -> tuple[float, np.ndarray]:
    """TM-score over a fixed residue correspondence, with the seeded search.

    The correspondence comes from the sequence alignment, so this is TM-score proper
    (a known equivalence) and not TM-align (which searches for the correspondence too).
    For the same protein that distinction does not matter; for a distant relative this
    value is a lower bound on what TM-align would report.
    """
    n = len(mobile)
    if n < 3:
        return 0.0, np.eye(3)
    d0 = _d0(norm_len)
    best, best_rt = 0.0, None
    seeds = []
    k = n
    while k >= 4:
        seeds.append(k)
        k //= 2
    seeds.append(4)
    for li in dict.fromkeys(seeds):
        stride = max(1, li // 2)
        for start in range(0, n - li + 1, stride):
            idx = np.arange(start, start + li)
            dcut = max(d0, 3.5)
            for _ in range(20):
                r, t = _kabsch(mobile[idx], target[idx])
                d = np.linalg.norm(_apply(r, t, mobile) - target, axis=1)
                tm = float((1.0 / (1.0 + (d / d0) ** 2)).sum() / norm_len)
                if tm > best:
                    best, best_rt = tm, (r, t)
                nxt = np.where(d < dcut)[0]
                if len(nxt) < 3:
                    dcut += 0.5
                    continue
                if len(nxt) == len(idx) and np.array_equal(nxt, idx):
                    break
                idx = nxt
    return best, best_rt if best_rt is not None else (np.eye(3), np.zeros(3))


# ---------------------------------------------------------------- alignment

def _pairs(res_a, res_b):
    """Aligned (index_a, index_b) for residues with a CA, from a global alignment."""
    sa, sb = _seq(res_a), _seq(res_b)
    aln = align(sa, sb)
    out, i, j, same = [], 0, 0, 0
    cig = aln.cigar_str()
    tok, num = [], ""
    for ch in cig:
        if ch.isdigit():
            num += ch
        else:
            tok.append((int(num or 1), ch))
            num = ""
    for n, kind in tok:
        if kind == "M":
            for k in range(n):
                if res_a[i + k].find_atom("CA", "*") and res_b[j + k].find_atom("CA", "*"):
                    out.append((i + k, j + k))
                    same += sa[i + k] == sb[j + k]
            i += n
            j += n
        elif kind == "I":
            i += n
        else:
            j += n
    return out, same / max(len(out), 1)


def _ca(residues, idx):
    return np.array([[residues[i].find_atom("CA", "*").pos.x,
                      residues[i].find_atom("CA", "*").pos.y,
                      residues[i].find_atom("CA", "*").pos.z] for i in idx])


def disulfides(residues) -> set[tuple[int, int]]:
    """SS bonds as index pairs in chain order."""
    sg = [(n, r.find_atom("SG", "*")) for n, r in enumerate(residues) if r.name == "CYS"]
    sg = [(n, a) for n, a in sg if a]
    out = set()
    for x in range(len(sg)):
        for y in range(x + 1, len(sg)):
            if sg[x][1].pos.dist(sg[y][1].pos) <= SS_BOND:
                out.add((sg[x][0], sg[y][0]))
    return out


# ---------------------------------------------------------------- references

def references(seq: str, limit: int = 6, identity_cutoff: float = 0.25) -> list[dict]:
    """Distinct PDB entries whose sequence matches this chain, best first."""
    if len(seq) < 6:
        return []
    key = f"seqsearch_{abs(hash(seq)) % (10 ** 12)}_{identity_cutoff}.json"
    body = {
        "query": {"type": "terminal", "service": "sequence",
                  "parameters": {"evalue_cutoff": 1, "identity_cutoff": identity_cutoff,
                                 "sequence_type": "protein", "value": seq}},
        "request_options": {"scoring_strategy": "sequence",
                            "paginate": {"start": 0, "rows": 60}},
        "return_type": "polymer_entity"}
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / key
    if p.exists():
        data = json.loads(p.read_text())
    else:
        r = httpx.post(SEARCH, json=body, headers=UA, timeout=120.0)
        if r.status_code in (204, 400):
            # 204 is "no hits"; 400 is a sequence the service will not take, which for
            # this set means a chain under ~20 residues. Neither is an error here, and
            # raising on the 400 silently deleted every hormone peptide in the viewer.
            data = {"result_set": []}
        else:
            r.raise_for_status()
            data = r.json()
        p.write_text(json.dumps(data))
    seen, out = set(), []
    for h in data.get("result_set", []):
        pdb = h["identifier"].split("_")[0]
        if pdb in seen:
            continue
        seen.add(pdb)
        out.append(dict(pdb=pdb, entity=h["identifier"], score=round(h.get("score", 0.0), 4)))
        if len(out) >= limit:
            break
    return out


def references_by_gene(gene: str, limit: int = 6) -> list[dict]:
    """PDB entries carrying this gene's protein, for chains too short to search.

    RCSB's sequence service refuses anything under about twenty residues, which is
    exactly the length of a hormone peptide, so the molecules most likely to be
    interesting are the ones it cannot look up. UniProt knows the gene and PDBe knows
    which structures map to it, and that route has no length floor.
    """
    try:
        q = (f"(gene_exact:{gene}) AND (organism_id:9606) AND (reviewed:true)")
        r = httpx.get(UNIPROT, params={"query": q, "fields": "accession", "format": "json",
                                       "size": 3}, headers=UA, timeout=60.0)
        r.raise_for_status()
        accs = [x["primaryAccession"] for x in r.json().get("results", [])]
    except Exception:
        return []
    out, seen = [], set()
    for acc in accs:
        try:
            data = json.loads(_cached(f"{PDBE_BEST}/{acc}", f"pdbe_best_{acc}.json"))
        except Exception:
            continue
        for row in data.get(acc, []):
            pdb = (row.get("pdb_id") or "").upper()
            if not pdb or pdb in seen:
                continue
            seen.add(pdb)
            out.append(dict(pdb=pdb, entity=f"{pdb}_{row.get('entity_id','?')}",
                            score=0.0, via="uniprot"))
            if len(out) >= limit:
                return out
    return out


def rank_key(row: dict, short: bool):
    """Best reference first. One definition, used by the arm and by the viewer's bar.

    A chain with a fold is ranked by how well the fold agrees. A peptide too short to
    have one is ranked by RMSD, because its TM is not a measurement of anything and
    ordering by it put a 3.5 A match ahead of a 2.7 A one.
    """
    if short:
        return (row["rmsd"], -row["n_aligned"])
    return (-row["tm_local"], -row["n_aligned"])


def _best_chain(ref_st, our_res):
    """The reference chain that is our molecule, found by alignment and never by name.

    Coverage is reported and not required: when the PDB holds only the mature peptide of
    a precursor we folded, that IS the answer, and a coverage floor would have returned
    "no solved structure" for seven partners that have one.
    """
    ours = len(our_res)
    # A six-residue hormone cannot clear a twelve-pair floor, and a six-residue match at
    # 25% identity is noise. Both bounds move with the length of what we are asking about.
    min_pairs = MIN_PAIRS if ours >= MIN_FOLD_LEN else max(4, ours // 2)
    min_ident = MIN_IDENT if ours >= MIN_FOLD_LEN else 0.60
    best = None
    for ch in ref_st[0]:
        poly = _aa(ch)
        if len(poly) < min_pairs:
            continue
        pairs, ident = _pairs(our_res, poly)
        if len(pairs) < min_pairs or ident < min_ident:
            continue
        ia = [i for i, _ in pairs]
        ib = [j for _, j in pairs]
        span_a = (ia[-1] - ia[0] + 1) / len(pairs)
        span_b = (ib[-1] - ib[0] + 1) / len(pairs)
        if max(span_a, span_b) > MAX_SPAN:      # a scattered alignment is not a match
            continue
        # No coverage floor. When the PDB holds only the 14-residue mature peptide of a
        # 116-residue precursor, that IS the answer, and a floor returned "no solved
        # structure" for four partners whose mature product is solved. A small match
        # has to be unmistakable instead: under a fifth of our chain, it must be the
        # same sequence and not a distant one.
        cov = len(pairs) / ours
        if cov < 0.20 and ident < MIN_IDENT_SHORT:
            continue
        rank = (round(ident, 2), len(pairs))
        if best is None or rank > best[0]:
            best = (rank, ch.name, poly, pairs, ident, cov)
    return best


# ---------------------------------------------------------------- the arm

def compare_fold(cif: str | Path, partner_chain: str = "B", limit: int = 6,
                 want_transform: bool = False, gene: str | None = None) -> dict:
    """How the modelled partner's fold compares with the solved record.

    Facts, not a verdict: one row per reference with TM-score, RMSD, aligned length,
    identity and disulfide agreement, plus a `call` naming which question could be
    asked at all.
    """
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    st.remove_alternative_conformations()
    try:
        chain = st[0][partner_chain]
    except Exception:
        return {"call": "error", "summary": f"model has no chain {partner_chain}"}
    res = _aa(chain)
    if len(res) < 2:
        atoms = sum(len(r) for r in chain)
        return {"call": "not_a_chain", "n_residues": len(res), "n_atoms": atoms,
                "summary": f"partner is a single {atoms}-atom group, not a folded chain"}

    seq = _seq(res)
    plddt = float(np.mean([a.b_iso for r in res for a in r])) if res else None
    ours_ss = disulfides(res)
    short = len(res) < MIN_FOLD_LEN

    refs = references(seq, limit=limit)
    via_gene = False
    if not refs and gene:
        refs = references_by_gene(gene, limit=limit)
        via_gene = bool(refs)

    rows, fits = [], {}
    for ref in refs:
        try:
            text = _cached(f"{RCSB}/{ref['pdb']}.cif", f"{ref['pdb']}.cif")
        except Exception as exc:
            rows.append(dict(**ref, error=str(exc)[:80]))
            continue
        try:
            ref_st = gemmi.read_structure_string(text)
            ref_st.setup_entities()
            ref_st.remove_alternative_conformations()
        except Exception as exc:
            rows.append(dict(**ref, error=str(exc)[:80]))
            continue
        hit = _best_chain(ref_st, res)
        if hit is None:
            rows.append(dict(**ref, error="no chain of ours in this entry"))
            continue
        _, cname, poly, pairs, ident, cov = hit
        ours_ca = _ca(res, [i for i, _ in pairs])
        theirs_ca = _ca(poly, [j for _, j in pairs])
        # Two normalisations, because they answer different questions. tm_model asks
        # what fraction of the chain WE built has a counterpart in a real structure;
        # tm_local asks whether the part that does have one is folded the same way. A
        # precursor whose mature peptide is solved scores low on the first and high on
        # the second, and collapsing them hides exactly that case.
        tm, rt = tm_score(ours_ca, theirs_ca, len(res))
        tm_local, rt_local = tm_score(ours_ca, theirs_ca, len(pairs))
        r, t = _kabsch(ours_ca, theirs_ca)
        rmsd = float(np.sqrt(((_apply(r, t, ours_ca) - theirs_ca) ** 2).sum(1).mean()))

        # A disulfide the construct cannot form is not a disulfide the model got wrong.
        # The PF4 construct carries 2 of mature PF4's 4 cysteines, so "0 of 2 bonds
        # reproduced" described the span the screen chose and not the fold. Only bonds
        # whose BOTH cysteines are inside our aligned region count against the model.
        fwd = {i: j for i, j in pairs}
        rev = {j: i for i, j in pairs}
        their_ss = disulfides(poly)
        possible = {q for q in their_ss if q[0] in rev and q[1] in rev}
        mapped = {tuple(sorted((fwd[a], fwd[b]))) for a, b in ours_ss
                  if a in fwd and b in fwd}
        matched = len(mapped & possible)
        row = dict(**ref, chain=cname, identity=round(ident, 3), coverage=round(cov, 3),
                   n_aligned=len(pairs), ref_len=len(poly), tm=round(tm, 3),
                   tm_local=round(tm_local, 3),
                   rmsd=round(rmsd, 2), ss_model=len(ours_ss), ss_ref=len(their_ss),
                   ss_possible=len(possible), ss_matched=matched,
                   ss_extra=len(mapped - possible),
                   ss_outside_construct=len(their_ss) - len(possible),
                   same_protein=ident >= SAME_PROTEIN)
        rows.append(row)
        if want_transform:
            fits[ref["pdb"]] = (rt_local, poly, pairs)

    scored = [r for r in rows if "tm" in r]
    scored.sort(key=lambda r: rank_key(r, short))
    out = dict(chain=partner_chain, n_residues=len(res), sequence=seq, via_gene=via_gene,
               mean_plddt=round(plddt, 1) if plddt is not None else None,
               ss_model=len(ours_ss), references=rows, n_scored=len(scored))
    if want_transform:
        out["_fits"] = fits

    if not scored:
        out["call"] = "no_reference"
        out["summary"] = (f"{len(res)} residues; no solved structure of this protein or a "
                          f"relative could be aligned, so the fold is untested")
        return out

    best = scored[0]
    out["best"] = best
    cov_note = ""
    if best["coverage"] < 0.9:
        cov_note = (f"; {best['n_aligned']} of {len(res)} residues have a solved "
                    f"counterpart ({int(best['coverage'] * 100)}%)")
    ss_note = ""
    if best["ss_possible"]:
        ss_note = (f"; {best['ss_matched']} of {best['ss_possible']} disulfides "
                   f"reproduced")
        if best["ss_outside_construct"]:
            ss_note += (f" ({best['ss_outside_construct']} more lie outside the span "
                        f"the screen folded)")
        if best["ss_extra"]:
            ss_note += (f", and {best['ss_extra']} the solved chain does not have")
    elif best["ss_ref"]:
        ss_note = (f"; all {best['ss_ref']} disulfides of the solved chain lie outside "
                   f"the span the screen folded")
    same = ("the same protein" if best["same_protein"]
            else f"a {int(best['identity'] * 100)}%-identical relative")

    if short:
        out["call"] = "no_fold"
        out["summary"] = (f"{len(res)} residues: too short to have a fold of its own. "
                          f"Backbone RMSD to the bound conformation in {best['pdb']} is "
                          f"{best['rmsd']} A over {best['n_aligned']} residues.")
    elif best["n_aligned"] < MIN_FOLD_PAIRS:
        out["call"] = "fragment_only"
        out["summary"] = (f"only {best['n_aligned']} of this {len(res)}-residue chain's "
                          f"residues exist in any solved structure ({best['pdb']}), which "
                          f"is too little to judge a fold. The construct is longer than "
                          f"anything the PDB holds for it.")
    elif best["tm_local"] >= max(NULL_TM95, 0.5):
        out["call"] = "fold_confirmed"
        out["summary"] = (f"TM {best['tm_local']} against {best['pdb']}, {same}, "
                          f"RMSD {best['rmsd']} A over {best['n_aligned']} "
                          f"residues{cov_note}{ss_note}")
    elif best["tm_local"] >= NULL_TM95:
        out["call"] = "fold_partial"
        out["summary"] = (f"TM {best['tm_local']} against {best['pdb']} ({same}) is above "
                          f"the null for unrelated chains ({NULL_TM95}) but below 0.5, so "
                          f"part of the chain matches the solved fold and part does not "
                          f"(RMSD {best['rmsd']} A){cov_note}")
    else:
        out["call"] = "fold_differs"
        out["summary"] = (f"TM {best['tm_local']} against {best['pdb']} ({same}) is at or "
                          f"below the null for unrelated chains ({NULL_TM95}): the "
                          f"modelled chain does not reproduce the solved fold{cov_note}")
    return out


def null_chains(length: int, n: int = 25) -> list[dict]:
    """Solved chains of about this length, to say what an unrelated fold would score.

    Drawn from the whole PDB by length band and resolution, not from this project's own
    references: a null built from the partners' relatives would be a null of homologues,
    and the threshold it gave would be too high to ever fail.
    """
    lo, hi = max(int(length * 0.8), 10), int(length * 1.25) + 2
    key = f"nullband_{lo}_{hi}_{n}.json"
    body = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "entity_poly.rcsb_sample_sequence_length",
            "operator": "range", "value": {"from": lo, "to": hi}}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.resolution_combined",
            "operator": "less_or_equal", "value": 2.0}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "entity_poly.rcsb_entity_polymer_type",
            "operator": "exact_match", "value": "Protein"}}]},
        "return_type": "polymer_entity",
        "request_options": {
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
            "paginate": {"start": 0, "rows": n}}}
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / key
    if p.exists():
        data = json.loads(p.read_text())
    else:
        r = httpx.post(SEARCH, json=body, headers=UA, timeout=120.0)
        data = {"result_set": []} if r.status_code in (204, 400) else r.json()
        p.write_text(json.dumps(data))
    return [dict(pdb=h["identifier"].split("_")[0], entity=h["identifier"])
            for h in data.get("result_set", [])]


def related_z(seq_a: str, seq_b: str, n: int = 20) -> float:
    """Alignment score of a v b in SDs above a v shuffled b (deterministic shuffles)."""
    import random
    score = align(seq_a, seq_b).score
    rnd = random.Random(len(seq_a) * 7919 + len(seq_b))
    shuffled = []
    for _ in range(n):
        x = list(seq_b)
        rnd.shuffle(x)
        shuffled.append(align(seq_a, "".join(x)).score)
    sd = float(np.std(shuffled)) or 1.0
    return (score - float(np.mean(shuffled))) / sd


def null_tm(ours_ca: np.ndarray, other_ca: np.ndarray) -> float:
    """TM between our chain and an unrelated one, residue i to residue i.

    Unrelated sequences have no alignment to pair them by, so the pairing is positional
    and the seeded search does the rest, which is the same machinery the real
    comparisons use. Taking the threshold from the literature instead would import a
    different normalisation and a different pool.
    """
    n = min(len(ours_ca), len(other_ca))
    if n < 10:
        return 0.0
    return tm_score(ours_ca[:n], other_ca[:n], n)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cif", required=True)
    ap.add_argument("--chain", default="B")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    out = compare_fold(a.cif, a.chain, a.limit)
    out.pop("_fits", None)
    if a.json:
        print(json.dumps(out, indent=2))
    else:
        print(out["call"], "-", out["summary"])
        for r in out.get("references", []):
            print(" ", r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
