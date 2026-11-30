"""Refuse to read a table that is older than the data it summarises.

Six separate numbers reported on 2026-11-25 were computed from tables that were
still being written: a shortlist was built from an assembly table 23 minutes
stale while folds kept landing, an oligomer triage read a score file 340 folds
behind, and "the whole screen" meant 40% of it. Every one of those scripts was
correct in itself. None of them asked whether its input was current.

The rule here is deliberately crude, because a subtle one would not have been
applied: a derived table carries a sidecar recording how many folds existed when
it was written, and a consumer refuses to use it if more have appeared since.

    stamp(out_csv, OUT_DIR)              # after writing a derived table
    require_current(in_csv, OUT_DIR)     # before reading one

`require_current` raises by default. A caller that genuinely wants a partial
view passes allow_stale=True and gets a loud warning, so "I knew it was partial"
is a decision in the code rather than something assumed afterwards.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger("freshness")


def n_folds(*dirs: Path) -> int:
    """Completed folds, counted the only way that is not a lie.

    Directory counts saturate and survive total failure: AlphaFold3 creates
    <job>/ and writes <job>_data.json the moment a batch starts, so a run that
    runs out of memory on every job still produces every directory. A summary
    file exists only for a fold that finished.
    """
    jobs = set()
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        # one entry per JOB, not per model. A job writes a root summary and one
        # per diffusion sample, so counting files gives 6x and will not match
        # any other number in the project.
        for f in d.glob("*/*_summary_confidences.json"):
            jobs.add(f.parent)
        for f in d.glob("*/seed-*/*_summary_confidences.json"):
            jobs.add(f.parent.parent)
    return len(jobs)


def _side(p: Path) -> Path:
    return Path(p).with_suffix(Path(p).suffix + ".meta.json")


def stamp(out: Path, *dirs: Path, **facts) -> None:
    """Record, beside a derived table, how much data existed when it was made."""
    out = Path(out)
    meta = {"n_folds": n_folds(*dirs),
            "dirs": [str(Path(d).name) for d in dirs],
            "mtime": out.stat().st_mtime if out.exists() else None, **facts}
    _side(out).write_text(json.dumps(meta, indent=1))
    log.info("stamped %s at %d folds", out.name, meta["n_folds"])


def require_current(src: Path, *dirs: Path, allow_stale: bool = False,
                    tol: int = 0) -> dict:
    """Refuse `src` if more folds exist now than when it was written.

    tol allows a caller to accept a small lag deliberately; it does not default
    to anything forgiving, because a tolerance that is never hit is a tolerance
    nobody notices growing.
    """
    src = Path(src)
    if not src.exists():
        raise SystemExit(f"{src.name} does not exist -- the script that writes it "
                         f"has not run")
    s = _side(src)
    now = n_folds(*dirs)
    if not s.exists():
        msg = (f"{src.name} has no freshness stamp, so it cannot be known whether "
               f"it covers the {now} folds now on disk. Re-run the script that "
               f"writes it (it will stamp), or pass allow_stale=True.")
        if not allow_stale:
            raise SystemExit(msg)
        log.warning("%s", msg)
        return {"n_folds": None, "now": now, "stale": None}
    meta = json.loads(s.read_text())
    was = meta.get("n_folds")
    lag = now - (was or 0)
    if was is not None and lag > tol:
        msg = (f"{src.name} was written at {was} folds; {now} are on disk now "
               f"({lag} newer). Re-run its producer before using it.")
        if not allow_stale:
            raise SystemExit(msg)
        log.warning("STALE: %s", msg)
    meta["now"] = now
    meta["stale"] = bool(was is not None and lag > tol)
    return meta
