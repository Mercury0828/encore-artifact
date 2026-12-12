"""Provenance manifests: every experiment writes git hash, config hash, seed (guide 12)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from ..plant.params import DEFAULT_CONFIG, REPO_ROOT, config_hash


def git_hash() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "no-commit-yet"
    except Exception:
        return "git-unavailable"


def git_dirty() -> list[str]:
    """Tracked files that differ from HEAD.

    A commit hash names a tree; it does not name the tree that ran unless that
    tree is clean. Recording which files differ is what makes the difference
    between a manifest a reader can check out and a manifest that merely looks
    like one.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=20,
        )
        if out.returncode != 0:
            return ["git-unavailable"]
        return sorted(ln[3:] for ln in out.stdout.splitlines() if ln.strip())
    except Exception:
        return ["git-unavailable"]


# The knobs that decide what was computed, each with the value that means "the
# reported construction". Declared once, because the comparison below needs the
# defaults as well as the current values: a knob added after a result was
# written is absent from that result's manifest, and if the new run leaves it at
# its default then nothing about the computation differs and the older manifest
# is not describing a different construction.
CONSTRUCTION_DEFAULTS = {
    "ENCORE_CALIB": "knn",
    "ENCORE_EXACT_ROWS": "1",
    "ENCORE_GAMMA_SEL": "0.0",
    "ENCORE_NBLOCKS": "6",
    "ENCORE_LOWER_FACE": "1",
    "ENCORE_SUBSTEPS": "4",
    "ENCORE_CT_ALLOWANCE_K": "0.05",
    "ENCORE_DEW_SET": "8.0",
    "ENCORE_PRICE_MODE": "causal",
    "ENCORE_PRICE_SCALE": "1.0",
    "ENCORE_BACKOFF": "1.0",
    "ENCORE_EPS_START": "0.0",
    "ENCORE_REJ_FLOOR": "0.0",
    "ENCORE_PREMISE_ENFORCE": "0.0",
    "ENCORE_NEST_PROJECT": "1",
    # Revision r1 (APEN-D-26-20356): knobs that change what is computed. Every
    # default leaves the submitted construction unchanged.
    "ENCORE_ACT_CALENDAR": "none",  # calls at recorded release hours (E3); none = Bernoulli calls
    "ENCORE_P_ACT": "0.15",         # call probability of the product (E3); config default
    "ENCORE_D_MIN": "30",           # product duration in minutes (E3); config default
    "ENCORE_RESP_CAP": "0",         # ECRS deployment cap, multiple of the offer (E3)
    "ENCORE_C_TANK_MJK": "0",       # chilled-water tank capacity (E7)
    "ENCORE_TANK_KEEP_GAIN": "0",   # keep the base plant's fallback gain (E7)
}


def construction() -> dict:
    """The environment knobs that decide what was computed, with their defaults.

    The plant configuration is hashed below, but the plant is not what varies
    between runs. The construction is: which conformal calibration, whether the
    disturbance set carries its downward faces, whether the temperature limits
    are held between control samples, what dew point the hall holds, and which
    prices the offering rule was allowed to read. Two runs that differ in any of
    these produce different numbers under the same file name, so the answer has
    to travel with the file.

    Recorded explicitly rather than as a hash, so a mismatch says which knob.
    """
    return {k: os.environ.get(k, d) for k, d in CONSTRUCTION_DEFAULTS.items()}


def manifest(seed: int | None = None, config_path=DEFAULT_CONFIG, extra: dict | None = None) -> dict:
    import numpy
    import scipy
    m = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash(),
        "git_dirty": git_dirty(),
        "config_path": str(config_path),
        "config_sha256": config_hash(config_path),
        "construction": construction(),
        "seed": seed,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }
    if extra:
        m.update(extra)
    return m


def write_manifest(path: str | Path, seed: int | None = None,
                   extra: dict | None = None, allow_reconstruction: bool = False
                   ) -> dict:
    """Write the manifest, refusing to replace another construction's results.

    An output tag cannot always express every knob, and when it cannot, a second
    run quietly replaces the first under the same name. The manifest beside the
    file does carry the construction, so the overwrite is detectable even when
    the file name is not. Pass `allow_reconstruction=True` to replace on purpose.
    """
    m = manifest(seed=seed, extra=extra)
    dest = Path(path)
    if dest.exists() and not allow_reconstruction:
        try:
            old = json.loads(dest.read_text(encoding="utf-8")).get("construction")
        except Exception:
            old = None
        new = m["construction"]
        if old and old != new:
            # A knob that did not exist when the older file was written is
            # absent from its manifest. If this run leaves that knob at its
            # default, the two runs computed the same thing and the older
            # manifest is simply older, not contradictory. Anything else, on
            # either side, is a real difference.
            differ = {}
            for k in set(old) | set(new):
                o, n = old.get(k), new.get(k)
                if o == n:
                    continue
                if o is None and n == CONSTRUCTION_DEFAULTS.get(k):
                    continue
                if n is None and o == CONSTRUCTION_DEFAULTS.get(k):
                    continue
                differ[k] = (o, n)
        else:
            differ = {}
        if differ:
            raise RuntimeError(
                f"{dest.name} was written by a different construction and its "
                f"file name cannot express the difference: {differ}. Re-run with "
                f"the recorded construction, give the outputs a tag that "
                f"distinguishes them, or pass allow_reconstruction=True.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m
