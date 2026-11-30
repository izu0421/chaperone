"""Flag every partner whose lone-chain fold exposes its own assembly interface.

Why this must run before the v2 list is read, not after:

The v2 re-screen cuts 2,559 partners to their ectodomain. For a protein that
works as a monomer this is the right molecule. For an obligate oligomer it
creates a surface that does not exist in the cell -- the face its own subunits
occupy -- and an orphan GPCR will dock onto that face with high confidence.
Five of the nineteen v1 candidates died of exactly this, one at a time, by hand,
after the gate. At 33% of the v2 screen, 10 of 33 pairs under the gate already
have an obligate-oligomer partner, and three of the four best are GABA-A
subunits folded as single chains.

A hand-written list of twelve names does not scale to 1,500 partners. UniProt's
SUBUNIT comment states the stoichiometry for most of them, so this reads that
field and classifies it. The flag is a caveat on a pair, not a rejection: a real
interaction can sit next to an assembly interface. It says which pairs need the
assembly test (fold the partner WITH its missing subunit and see if the
candidate still fits) before anyone calls them hits.

Usage:
    micromamba run -n structmod python -I scripts/51_oligomer_flag.py
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("olig")
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "work" / "uniprot_subunit.json"
# no contact details in the agent string: the user's email is private
UA = {"User-Agent": "research-script/1.0"}

# How a SUBUNIT comment is read, after an audit found four ways the first
# version got it wrong:
#
#   1. first-match-wins ran over the PATTERN LIST, not over the text, so a
#      stoichiometry word appearing late, in a parenthesis, or about a third
#      protein overrode the one in the first sentence. UniProt states the
#      subject protein's own state first, so position in the TEXT decides here.
#   2. MONOMER_ONLY only matched a comment that was exactly "Monomer.", so
#      "Monomer. Interacts with X." fell through to the oligomer scan. 96 of 447
#      obligate calls were contradicted by their own text.
#   3. there was no pattern for the generic multi-chain vocabulary, so 62 of 351
#      "unclear" partners that plainly state an obligate assembly were exempted
#      from the assembly test.
#   4. `disulfide-linked (homo)?dimer` was unreachable behind `homo-?dimer`.
#
# SELF-ASSEMBLY vs BINDING PARTNER. Only self-assembly buries a face the
# candidate might be docking onto. "Homodimer" does; "interacts with X to form a
# heterodimer" names a binding partner, which is a different claim. The two are
# separated so the assembly test is aimed at the first.
SELF = [
    (r"homo-?(penta|tetra|hexa|hepta|octa|nona|deca)mer", "homo-oligomer (>=4)"),
    (r"homo-?trimer", "homotrimer"),
    (r"disulfide[- ]linked homo-?dimer", "disulfide homodimer"),
    (r"homo-?dimer", "homodimer"),
    (r"(forms|assembles into|exists as) (a |an )?(homo)?(penta|tetra|hexa)mer",
     "homo-oligomer (>=4)"),
    (r"self-?associat", "self-associates"),
]
HETERO = [
    (r"hetero-?(penta|tetra|hexa|hepta|octa)mer", "hetero-oligomer (>=4)"),
    (r"hetero-?trimer", "heterotrimer"),
    (r"hetero-?dimer", "heterodimer"),
    (r"(penta|tetra|hexa)meric", "oligomeric (>=4)"),
    # the generic vocabulary the first version had no pattern for
    (r"\bcomponent of (a|the) [^.]{0,60}(complex|receptor)", "constitutive complex"),
    (r"\bpart of (a|the) [^.]{0,60}(complex|receptor)", "constitutive complex"),
    (r"\b(subunit|chain) of (a|the) [^.]{0,60}(complex|receptor)",
     "constitutive complex"),
    (r"\bforms (a|the) [^.]{0,60}complex with", "constitutive complex"),
]
MONOMER = [(r"\bmonomer\b", "monomer")]
# a mention inside these is about a different protein or a conditional state
QUALIFIED = re.compile(r"(may |can |might |in vitro|upon |when |transient)", re.I)


def classify(txt: str) -> tuple[str, str]:
    """(class, evidence). The EARLIEST stoichiometry statement in the text wins.

    Returns one of: a self-assembly class, a hetero/complex class, "monomer",
    "unclear" (the text says something this cannot parse) or "unknown" (no text).
    """
    if not txt or not txt.strip():
        return "unknown", "no SUBUNIT annotation"
    hits = []
    for pats, kind in ((SELF, "self"), (HETERO, "hetero"), (MONOMER, "monomer")):
        for pat, label in pats:
            m = re.search(pat, txt, re.I)
            if m:
                hits.append((m.start(), kind, label, m.group(0)))
    if not hits:
        return "unclear", txt[:160]
    hits.sort()
    # The text often states BOTH states, and which one is the protein's own
    # needs semantics no regex has. DAG1 reads "Monomer. Heterodimer of alpha-
    # and beta-dystroglycan subunits"; KLRG1 reads "Forms a monomer and
    # homodimer; disulfide-linked". Taking the earliest word calls both
    # monomers, and the assembly test then measured 73% and 27% of the
    # candidate footprint on a second copy -- so the earliest-wins rule is
    # wrong in exactly the cases that matter. CSF2's "Monomer. The signaling
    # GM-CSF receptor complex is a dodecamer" is the opposite case, where the
    # first word IS right, and nothing in the surface form tells them apart.
    # So when both appear, say so and send it to the test rather than guess.
    kinds = {k for _, k, _, _ in hits}
    if "monomer" in kinds and kinds & {"self", "hetero"}:
        other = next(h for h in hits if h[1] in ("self", "hetero"))
        return (f"ambiguous: monomer and {other[2]}",
                f"both states in the text: {txt[:180]}")
    pos, kind, label, word = hits[0]
    # a hedge in the 60 characters before the word downgrades it: "may form a
    # homodimer" is not an obligate assembly
    window = txt[max(0, pos - 60):pos]
    hedged = bool(QUALIFIED.search(window))
    if kind == "monomer":
        return "monomer", f"'{word}' first, at char {pos}: {txt[:120]}"
    if hedged:
        return f"{label} (hedged)", f"hedged by '{window.strip()[-40:]}': {txt[:120]}"
    return label, f"'{word}' at char {pos}: {txt[:160]}"


def fetch(genes: list[str]) -> dict[str, str]:
    """SUBUNIT comment text per gene symbol, cached on disk."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [g for g in genes if g not in cache]
    log.info("%d partners, %d already cached, fetching %d",
             len(genes), len(genes) - len(todo), len(todo))
    for i in range(0, len(todo), 40):
        chunk = todo[i:i + 40]
        q = " OR ".join(f"(gene_exact:{g})" for g in chunk)
        try:
            r = requests.get(
                "https://rest.uniprot.org/uniprotkb/search",
                params={"query": f"({q}) AND organism_id:9606 AND reviewed:true",
                        "fields": "gene_primary,cc_subunit", "format": "json",
                        "size": 500},
                headers=UA, timeout=60)
            r.raise_for_status()
            got = set()
            for e in r.json().get("results", []):
                sym = (e.get("genes") or [{}])[0].get("geneName", {}).get("value")
                if not sym:
                    continue
                txt = " ".join(
                    t.get("value", "")
                    for c in e.get("comments", []) if c.get("commentType") == "SUBUNIT"
                    for t in c.get("texts", []))
                if sym not in cache or len(txt) > len(cache.get(sym, "")):
                    cache[sym] = txt
                got.add(sym)
            for g in chunk:
                cache.setdefault(g, "")
        except Exception as e:                       # a dead chunk must not lose the rest
            log.warning("chunk %d failed (%s); leaving those uncached", i // 40, e)
        if i % 400 == 0 and i:
            CACHE.write_text(json.dumps(cache))
        time.sleep(0.3)
    CACHE.write_text(json.dumps(cache))
    return cache


def main() -> None:
    man = pd.read_csv(ROOT / "work" / "v2_manifest.csv")
    partners = sorted({str(p) for p in man.partner.dropna()})
    cache = fetch(partners)
    rows = []
    for p in partners:
        cls, ev = classify(cache.get(p, ""))
        rows.append({"partner": p, "oligomer_class": cls,
                     "obligate": (cls.startswith("ambiguous")
                                  or (cls not in ("monomer", "unknown", "unclear")
                                      and "hedged" not in cls)),
                     "self_assembly": any(cls == lab for _, lab in SELF),
                     "evidence": ev})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "partner_oligomer_state.csv", index=False)
    log.info("\n%s", df.oligomer_class.value_counts().to_string())
    log.info("\n%d of %d partners are obligate oligomers -> folding them as a lone "
             "chain exposes an assembly face", int(df.obligate.sum()), len(df))

    sf = ROOT / "results" / "v2_scores.csv"
    if sf.exists():
        gate = json.loads((ROOT / "results" / "protein_thresholds.json").read_text()
                          )["gate"]["pae_min_AB_max"]
        b = pd.read_csv(sf).merge(df, on="partner", how="left")
        hits = b[b.pae_min_AB <= gate].sort_values("pae_min_AB")
        log.info("\nTHE %d PAIRS UNDER THE %.2f A GATE, TRIAGED", len(hits), gate)
        log.info("  %-10s %-12s %6s %-18s %s", "receptor", "partner", "PAE",
                 "construct", "partner assembly state")
        for r in hits.itertuples():
            mark = "NEEDS ASSEMBLY TEST" if r.obligate else str(r.oligomer_class)
            log.info("  %-10s %-12s %6.2f %-18s %s", r.receptor, r.partner,
                     r.pae_min_AB, r.construct, mark)
        n = int(hits.obligate.fillna(False).sum())
        log.info("\n  %d of %d need the assembly test before they are hypotheses; "
                 "%d are annotated monomers and can be read as they stand",
                 n, len(hits), int((hits.oligomer_class == "monomer").sum()))
        b.to_csv(ROOT / "results" / "v2_scores_triaged.csv", index=False)
        log.info("wrote results/v2_scores_triaged.csv")


if __name__ == "__main__":
    main()
