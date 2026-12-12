"""A result file must say which construction produced it.

Most experiments name their outputs by the calibration alone, so a run under a
different disturbance set, a different dew-point setpoint, or a different price
information mode writes the same file name. Nothing then distinguishes the two,
and a number cited from one can silently be a number produced by the other. The
manifest carries the answer.

The list of knobs is not written down twice. It is discovered by reading the
source, because a hand-maintained copy is exactly what fails to be updated when
someone adds a knob, and that failure is invisible.
"""

import re
from pathlib import Path

import pytest

from encore.utils.provenance import construction, manifest, write_manifest

REPO = Path(__file__).resolve().parents[1]
KNOB = re.compile(r'os\.environ\.get\(\s*"(ENCORE_[A-Z0-9_]+)"')

# Knobs that select WHICH experiment runs rather than WHAT it computes. A run
# over fewer seeds or fewer weeks is a smaller sample of the same construction,
# and the output tags already record it.
NOT_CONSTRUCTION = {
    "ENCORE_SEEDS", "ENCORE_WEEKS", "ENCORE_CONFIGS", "ENCORE_PAPER_DIR",
    "ENCORE_EPS_SAFE_GRID", "ENCORE_EPS_DEL_GRID", "ENCORE_SITES",
    "ENCORE_PARETO_SEEDS", "ENCORE_R26_SEEDS",
    # Chooses which days are replayed, and stamps "_yr" into every output name,
    # exactly as ENCORE_WEEKS stamps "_wN".
    "ENCORE_ALL_WEEKS",
    # Revision r1: choose which days, seeds or year are replayed (each stamps the
    # output name: _p<from>-<to>, _sd<a>-<b>, _yr<year>), add output columns or
    # files without changing a computed number, or fetch and export data.
    "ENCORE_PERIOD", "ENCORE_MARKET_YEAR", "ENCORE_SEED_SET", "ENCORE_REVISION",
    "ENCORE_CALL_METRICS", "ENCORE_DUMP_OFFERS", "ENCORE_JOBAWARE_SERIES",
    "ENCORE_FETCH_YEARS",
    # Owner D22 (2026-12-12): how many seeds the price-level collectors read (20,
    # or 5 for the submitted table); like ENCORE_PARETO_SEEDS it chooses which runs
    # are read, and a reading other than 20 stamps "_s<n>" into the output names.
    "ENCORE_PXS_SEEDS",
}


def _knobs_in_source() -> set[str]:
    found = set()
    for d in ("src", "experiments"):
        for f in (REPO / d).rglob("*.py"):
            found |= set(KNOB.findall(f.read_text(encoding="utf-8")))
    return found - NOT_CONSTRUCTION


def test_every_knob_in_the_source_is_recorded():
    missing = _knobs_in_source() - set(construction())
    assert not missing, (
        f"{sorted(missing)} change what is computed and are not in the "
        f"manifest, so results produced under them are indistinguishable from "
        f"results without them. Add them to provenance.construction(), or to "
        f"NOT_CONSTRUCTION here if they only select which run happens.")


def test_no_recorded_knob_has_left_the_source():
    stale = set(construction()) - _knobs_in_source()
    assert not stale, (
        f"{sorted(stale)} are recorded but no longer read anywhere, so the "
        f"manifest is describing a knob that does nothing")


def test_the_recorded_value_follows_the_environment(monkeypatch):
    monkeypatch.setenv("ENCORE_DEW_SET", "3.5")
    monkeypatch.setenv("ENCORE_PRICE_MODE", "perfect")
    got = construction()
    assert got["ENCORE_DEW_SET"] == "3.5"
    assert got["ENCORE_PRICE_MODE"] == "perfect"


def test_defaults_are_the_code_defaults(monkeypatch):
    """An unset knob must record what the code will actually do."""
    for k in construction():
        monkeypatch.delenv(k, raising=False)
    got = construction()
    assert got["ENCORE_DEW_SET"] == "8.0"
    assert got["ENCORE_PRICE_MODE"] == "causal"
    assert got["ENCORE_LOWER_FACE"] == "1"
    assert all(v not in ("", None) for v in got.values())


def test_manifest_carries_it():
    m = manifest(seed=0)
    assert set(m["construction"]) == set(construction())
    assert "git_dirty" in m, "a commit hash alone does not identify the tree"


def test_write_manifest_refuses_to_replace_another_construction(tmp_path,
                                                                monkeypatch):
    dest = tmp_path / "provenance.json"
    monkeypatch.setenv("ENCORE_DEW_SET", "8.0")
    write_manifest(dest, seed=0)
    monkeypatch.setenv("ENCORE_DEW_SET", "16.0")
    with pytest.raises(RuntimeError, match="different construction"):
        write_manifest(dest, seed=0)
    # ... unless the replacement is deliberate.
    write_manifest(dest, seed=0, allow_reconstruction=True)


def test_write_manifest_allows_a_rerun_of_the_same_construction(tmp_path):
    dest = tmp_path / "provenance.json"
    write_manifest(dest, seed=0)
    write_manifest(dest, seed=0)
