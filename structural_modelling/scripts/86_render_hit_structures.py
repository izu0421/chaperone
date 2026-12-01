"""Ray-traced panels of the confirmed hits, in the thy_tf_dna house style.

Style follows notebooks/4_representative_structures of izu0421/thy_tf_dna:
white background, black silhouettes (ray_trace_mode 1), no shadows, cartoon
for both chains, and the interface itself drawn as STICKS with nitrogen blue
and oxygen red. That last part is the point of the figure -- a cartoon alone
shows two things near each other, and what a reader needs to see is which
residues actually touch.

Two differences from the reference, both forced by the subject:

  alignment   they superpose on DNA phosphates, which every panel shares.
              These receptors are different GPCRs, so the superposition is on
              the receptor chain itself (cmd.super, which works across the
              shared 7TM fold) onto one reference receptor.
  orientation they orient on the DNA. Here the view is built from the membrane
              normal, so the extracellular face is UP in every panel and a
              reader can see at a glance that the partner binds above the
              bilayer rather than below it.

Usage:
    micromamba run -n alphaairr python -I scripts/86_render_hit_structures.py
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("render")
HITS = Path("/data/yzy21/yy/space_agent/chaperone/reports/hits")
OUT = Path("/data/yzy21/yy/space_agent/manuscript/figures/structures")
SCALE = 2
CUT = 4.5

# receptor, partner, interface: the two contrasting data colours of the house
# palette, with the partner in red so the eye lands on what is being proposed
# One rule across both arms: grey is the receptor, red is the proposed partner,
# whether that partner is a protein chain or a metabolite. A second colour for
# the metabolite would have made the two arms look like two different figures.
COL = {"REC": "#9AA3AF", "PAR": "#B2182B", "IFC": "#5B6472", "MEM": "#DCE3EC"}


def tm_normal(cmd, obj: str, rec: str, tm_spans, ext, cyt):
    """The membrane normal, from the transmembrane helices themselves.

    The obvious estimate -- extracellular centroid minus cytoplasmic centroid --
    is wrong on these models, and wrong in a way that looks right: the
    cytoplasmic set includes a long disordered C-terminal tail that wanders off
    to one side. Each transmembrane helix runs roughly along the normal, so the
    estimate is the dominant eigenvector of the helix vectors' scatter. That is
    an AXIS fit, invariant to each helix's sign, which matters because flipping
    each helix to agree with the centroid vector scrambles the mean whenever a
    helix is near perpendicular to it. The centroids decide only which end is out.
    """
    want = np.asarray(ext, float) - np.asarray(cyt, float)
    want /= np.linalg.norm(want)
    vecs = []
    for a, b in (tm_spans or []):
        m = cmd.get_model(f"{obj} and chain {rec} and name CA and resi {a}-{b}")
        xyz = np.array([at.coord for at in m.atom], float)
        if len(xyz) < 4:
            continue
        v = xyz[-1] - xyz[0]
        n = np.linalg.norm(v)
        if n < 1e-6:
            continue
        vecs.append(v / n)
    if not vecs:
        return want
    V = np.array(vecs)
    u = np.linalg.eigh(V.T @ V)[1][:, -1]
    return u if float(u @ want) > 0 else -u


def membrane_up_view(cmd, obj: str, up, centre) -> None:
    """Camera rotation that puts the membrane normal up the screen.

    cmd.orient maximises spread, which lays a 7TM bundle on its side, so the
    camera is built by hand from the normal.

    get_view's nine rotation floats are read COLUMN-wise: the columns are the
    camera's axes in world coordinates, so the matrix passed here is the
    transpose of [right; up; forward]. Passing it the other way round still
    renders a plausible-looking panel -- the bundle is upright, just mirrored and
    rotated -- and an earlier version of this file papered over that by negating
    the normal until the lead hit came out the right way up. That compensation
    was wrong for every model whose normal pointed elsewhere, and it put GPR4 +
    CTSG on a 45-degree diagonal. The convention was settled by rendering all
    four candidate matrices and measuring where the partner chain's pixels
    landed: MRGPRF + VEGF-C and GPR4 + CTSG both have the partner on the
    extracellular face, and only this one puts it above the receptor in both.
    """
    up = np.asarray(up, float)
    up /= np.linalg.norm(up)
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(float(up @ tmp)) > 0.9:
        tmp = np.array([1.0, 0.0, 0.0])
    right = np.cross(up, tmp)
    right /= np.linalg.norm(right)
    fwd = np.cross(right, up)
    rot = np.vstack([right, up, fwd]).T.flatten().tolist()
    cmd.set_view(rot + [0.0, 0.0, -150.0] + list(centre) + [50.0, 250.0, -20.0])


def moved_axis(cmd, obj: str, ext, cyt):
    """meta.json's membrane centroids, carried into the superposed frame.

    cmd.super rewrites the object's COORDINATES and also records the transform it
    applied as the object matrix, so anything read back with get_model is already
    in the superposed frame and must not be transformed again -- only the
    centroids, which came from meta.json in the frame the file was written in.
    Applying the matrix to both is what laid MRGPRX2 + GAST flat on its side.
    """
    m = cmd.get_object_matrix(obj)
    if not m:
        return ext, cyt
    M = np.array(m, float).reshape(4, 4)
    f = lambda v: (M[:3, :3] @ np.asarray(v, float) + M[:3, 3]).tolist()
    return f(ext), f(cyt)


def trim(png: Path, pad: int = 26) -> None:
    """Crop the white border, which is most of a ray-traced frame.

    PyMOL sizes the canvas, not the molecule, so a zoom that frames the complex
    correctly still leaves two thirds of the image empty; at figure scale that
    shrinks the contacts to nothing. Cropping to the drawn pixels is what makes
    a 2-inch panel readable.
    """
    from PIL import Image

    im = Image.open(png).convert("RGB")
    a = np.asarray(im)
    ink = (a.astype(int).sum(2) < 740)       # anything not near-white
    if not ink.any():
        return
    ys, xs = np.where(ink)
    box = (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
           min(int(xs.max()) + pad + 1, a.shape[1]),
           min(int(ys.max()) + pad + 1, a.shape[0]))
    im.crop(box).save(png)


def main() -> int:
    import pymol2

    meta = json.loads((HITS / "meta.json").read_text())
    confirmed = {k: v for k, v in meta.items() if v["role"].endswith("confirmed")}
    log.info("%d confirmed structures to render", len(confirmed))
    OUT.mkdir(parents=True, exist_ok=True)

    # the reference every receptor is superposed onto: the protein lead
    ref_job = next(k for k, v in confirmed.items() if v["label"].startswith("MRGPRF + VEGFC"))

    p = pymol2.PyMOL()
    p.start()
    cmd = p.cmd
    for k, hexc in COL.items():
        cmd.set_color(f"yy_{k}", [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_color", "black")
    cmd.set("antialias", 2)
    cmd.set("ambient", 0.4)
    cmd.set("specular", 0.1)
    cmd.set("cartoon_ring_mode", 3)
    cmd.set("cartoon_ring_finder", 1)
    cmd.set("stick_radius", 0.22)
    cmd.set("sphere_scale", 0.26)

    cmd.load(str(HITS / confirmed[ref_job]["file"]), "ref")
    done = []
    for job, v in confirmed.items():
        obj = "m"
        cmd.delete(obj)
        cmd.load(str(HITS / v["file"]), obj)
        rec, lig = v["receptor_chain"], v["ligand_chain"]
        if job != ref_job:
            # across different GPCRs, super() aligns on the shared 7TM fold
            try:
                cmd.super(f"{obj} and chain {rec} and name CA",
                          f"ref and chain {confirmed[ref_job]['receptor_chain']} and name CA")
            except Exception as e:                               # noqa: BLE001
                log.warning("%-26s superposition failed: %s", v["label"][:26], e)
        cmd.hide("everything")
        is_lig = not v["is_ppi"]
        cmd.show("cartoon", f"{obj} and chain {rec}")
        cmd.color("yy_REC", f"{obj} and chain {rec}")
        # drop terminal coil that reaches away from the bundle: it is modelled
        # with no confidence and only steals frame from the interface
        # Draw the receptor's MEMBRANE DOMAIN plus whatever touches the partner,
        # and nothing else. Hiding only disordered coil was not enough: these
        # models carry a modelled C-terminal amphipathic helix that sits well
        # off the bundle, is helical, and so survived a coil-only rule while
        # taking a third of the frame.
        spans = v.get("tm_spans") or []
        keep = "+".join(f"{a}-{b}" for a, b in spans) if spans else ""
        if keep:
            cmd.hide("cartoon", f"{obj} and chain {rec} and not (resi {keep} or byres "
                                f"({obj} and chain {rec} within 14 of "
                                f"({obj} and chain {lig})))")
        cmd.set("cartoon_transparency", 0.55 if is_lig else 0.0, obj)
        if is_lig:
            # a metabolite sits INSIDE the bundle, so it needs both a bigger
            # mark and a see-through cartoon or the panel shows only helices
            cmd.show("sticks", f"{obj} and chain {lig}")
            cmd.show("spheres", f"{obj} and chain {lig}")
            cmd.set("stick_radius", 0.34, f"{obj} and chain {lig}")
            cmd.set("sphere_scale", 0.34, f"{obj} and chain {lig}")
            cmd.color("yy_PAR", f"{obj} and chain {lig}")
        else:
            cmd.show("cartoon", f"{obj} and chain {lig}")
            cmd.color("yy_PAR", f"{obj} and chain {lig}")

        # the contacts, which are what the panel is for
        cmd.select("iface", f"byres ({obj} and chain {rec} within {CUT} of "
                            f"({obj} and chain {lig}))")
        cmd.show("sticks", "iface and not (name C+N+O)")
        cmd.color("yy_IFC", "iface and elem C")
        cmd.color("blue", "iface and elem N")
        cmd.color("red", "iface and elem O")
        if not is_lig:
            cmd.select("iface2", f"byres ({obj} and chain {lig} within {CUT} of "
                                 f"({obj} and chain {rec}))")
            cmd.show("sticks", "iface2 and not (name C+N+O)")
            cmd.color("yy_PAR", "iface2 and elem C")
            cmd.color("blue", "iface2 and elem N")
            cmd.color("red", "iface2 and elem O")

        ax = v.get("axis")
        if ax:
            e, c = moved_axis(cmd, obj, ax["ext"], ax["cyt"])
            n = tm_normal(cmd, obj, rec, v.get("tm_spans"), e, c)
            membrane_up_view(cmd, obj, n, [(a + b) / 2 for a, b in zip(e, c)])
        else:
            cmd.orient(f"{obj} and chain {rec} and name CA")
        # Zoom on the receptor bundle and the partner, NOT on everything: these
        # models carry long disordered termini that wander far from the fold and
        # drove the whole complex down to a fifth of the frame, which is how the
        # contacts became invisible.
        # frame what is actually drawn, so a hidden tail cannot steal the frame
        cmd.zoom("rep cartoon or rep sticks or rep spheres", buffer=2, complete=1)
        png = OUT / f"{job}.png"
        cmd.png(str(png), width=1300 * SCALE, height=1150 * SCALE, dpi=150, ray=1)
        trim(png)
        done.append((v["label"], png.name, v["n_contacts"]))
        log.info("  %-28s %3d contacts -> %s", v["label"][:28], v["n_contacts"], png.name)
    p.stop()
    (OUT / "index.json").write_text(json.dumps(
        {lab: {"png": n, "contacts": c} for lab, n, c in done}, indent=1) + "\n")
    log.info("\n%d panels -> %s", len(done), OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
