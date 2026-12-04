"""Lets the triage agent ask whether a modelled pose is a binding mode the PDB knows.

fold_complex tells the agent how confident a pose is. It cannot tell it whether the
pose is where ligands actually bind, because the folder never saw one. This tool
answers that from the experimental record: it superposes the model's receptor on solved
structures of the same receptor, or of its closest solved relatives, and reports how
much of the partner falls in the space their ligands occupy, plus which GPCRdb generic
positions the partner touches.

It is evidence and not a veto, for the same reason the topology rule stopped being one:
a receptor pair can interface through faces no ligand uses, and a site with no precedent
is not a refuted site. The agent weighs it against the rest.

Scoped to GPCRs, since GPCRdb supplies both the structure inventory and the generic
numbering that makes contacts comparable across receptors. For a non-GPCR receptor the
tool says so rather than guessing.
"""
import asyncio
import json
import time

from anthropic import beta_async_tool

from .compare_to_pdb import compare, gpcrdb_entry


def make_pdb_precedent_tool(pair_id: str, fold_state: dict, tool_call_log: list = None):
    """Build a `compare_pose_to_known_structures` tool scoped to one candidate.

    fold_state: the dict fold_complex writes its results into, so this tool can reach
    the model the agent just produced instead of asking it for a path it does not have.
    """

    @beta_async_tool
    async def compare_pose_to_known_structures(receptor_gene: str,
                                               cif_path: str = None,
                                               receptor_chain: str = "A",
                                               partner_chain: str = "B") -> dict:
        """Check a modelled complex against experimental structures of the same GPCR.

        Superposes the receptor of a fold onto solved structures of that receptor (or
        its closest solved relatives) and reports whether the modelled partner occupies
        the space the experimental ligands occupy, and which GPCRdb generic positions
        it contacts. Use it after folding a GPCR candidate, to tell a pose that sits in
        the orthosteric pocket from one that sits on the lipid-facing or cytoplasmic
        surface, where no solved complex of the family binds anything.

        receptor_gene: gene symbol of the receptor chain, e.g. GPR4.
        cif_path: the model to judge. Defaults to the fold this agent just ran.
        """
        started = time.time()
        # fold_complex stores its result under "full_result", and the model's path
        # inside that is "model_cif" — the same key analyze_fold reads.
        path = cif_path or ((fold_state or {}).get("full_result") or {}).get("model_cif")
        if not path:
            out = {"error": "no model to compare: run fold_complex first, or pass cif_path"}
        elif not gpcrdb_entry(receptor_gene):
            out = {"error": f"{receptor_gene} is not a human GPCR in GPCRdb, so this "
                            "arm has no reference set for it"}
        else:
            try:
                out = await asyncio.to_thread(compare, path, receptor_gene,
                                              receptor_chain, partner_chain)
            except Exception as e:                      # never kill a run over an arm
                out = {"error": f"{type(e).__name__}: {e}"}

        if tool_call_log is not None:
            tool_call_log.append({
                "tool": "compare_pose_to_known_structures",
                "input": {"receptor_gene": receptor_gene, "cif_path": path,
                          "pair_id": pair_id},
                "output": json.dumps(out)[:4000],
                "is_error": "error" in out,
                "elapsed_seconds": round(time.time() - started, 1),
            })
        return out

    return compare_pose_to_known_structures
