"""Lets the triage agent ask whether the LIGAND it just folded is the right shape.

compare_pose_to_known_structures asks where the partner sits on the receptor. That
question takes the partner's shape for granted, and nothing else in the pipeline checks
it: a folder asked for a two-chain complex returns two chains whatever happens, and a
mis-folded partner still produces contacts, an interface PAE and a pose to argue about.

This tool pulls the partner chain out of the complex on its own, finds solved
structures of that protein or its relatives in the PDB by sequence, and reports how far
the modelled fold is from the experimental one. The receptor takes no part in the
superposition, so the two arms cannot prop each other up: a wrong pose cannot make a
fold look right, and a right fold cannot rescue a wrong pose.

Unlike the pose arm this one is not GPCR-scoped — any protein chain with a solved
relative can be checked. Chains under about twenty residues have no fold of their own
and are reported as such, with the RMSD to the bound conformation instead.
"""
import asyncio
import json
import time

from anthropic import beta_async_tool

from .ligand_fold import compare_fold


def make_ligand_fold_tool(pair_id: str, fold_state: dict, tool_call_log: list = None):
    """Build a `check_ligand_fold` tool scoped to one candidate."""

    @beta_async_tool
    async def check_ligand_fold(partner_gene: str = None,
                                cif_path: str = None,
                                partner_chain: str = "B") -> dict:
        """Check whether the modelled ligand chain is folded as solved structures show it.

        Takes the partner chain alone, searches the PDB by sequence for that protein and
        its relatives, superposes, and returns TM-score, backbone RMSD and how many of
        the reference's disulfide bonds the model reproduces. Use it after folding a
        candidate, before reading anything into the interface: a partner whose own fold
        does not match the experimental record makes every contact downstream
        uninterpretable, and one that matches rules that failure mode out.

        partner_gene: gene symbol of the partner chain, used only as a fallback route
            for peptides too short for a sequence search.
        cif_path: the model to check. Defaults to the fold this agent just ran.
        """
        started = time.time()
        path = cif_path or ((fold_state or {}).get("full_result") or {}).get("model_cif")
        if not path:
            out = {"error": "no model to check: run fold_complex first, or pass cif_path"}
        else:
            try:
                out = await asyncio.to_thread(compare_fold, path, partner_chain, 6,
                                              False, partner_gene)
            except Exception as e:                      # never kill a run over an arm
                out = {"error": f"{type(e).__name__}: {e}"}
        out.pop("_fits", None)

        if tool_call_log is not None:
            tool_call_log.append({
                "tool": "check_ligand_fold",
                "input": {"partner_gene": partner_gene, "cif_path": path,
                          "partner_chain": partner_chain, "pair_id": pair_id},
                "output": json.dumps(out)[:4000],
                "is_error": "error" in out,
                "elapsed_seconds": round(time.time() - started, 1),
            })
        return out

    return check_ligand_fold
