"""Adding a knob must not invalidate every manifest already on disk.

`write_manifest` refuses to replace a result written under a different
construction. That guard is what keeps two experiments from sharing a file name,
and it is right. But a knob added after a result was written is simply absent
from that result's manifest, and if the new run leaves it at its default then
nothing about the computation differs. Before this rule, adding two knobs made
every existing manifest look contradictory and killed a two-hour pipeline at its
first manifest write.

The tests pin both directions: an absent knob at its default is not a
difference, and an absent knob set away from its default is.
"""
import json
import os

import pytest

from encore.utils.provenance import CONSTRUCTION_DEFAULTS, construction, write_manifest


def write_old(path, drop=(), **overrides):
    """A manifest as an earlier version of the code would have written it."""
    c = dict(CONSTRUCTION_DEFAULTS)
    c.update(overrides)
    for k in drop:
        c.pop(k, None)
    path.write_text(json.dumps({"construction": c}), encoding="utf-8")


@pytest.fixture
def reported(monkeypatch):
    for k, v in CONSTRUCTION_DEFAULTS.items():
        monkeypatch.setenv(k, v)


def test_a_knob_added_later_at_its_default_is_not_a_difference(tmp_path, reported):
    dest = tmp_path / "provenance.json"
    write_old(dest, drop=("ENCORE_EPS_START", "ENCORE_REJ_FLOOR"))
    write_manifest(dest)
    assert json.loads(dest.read_text())["construction"] == construction()


def test_a_knob_added_later_and_set_is_a_difference(tmp_path, reported, monkeypatch):
    dest = tmp_path / "provenance.json"
    write_old(dest, drop=("ENCORE_REJ_FLOOR",))
    monkeypatch.setenv("ENCORE_REJ_FLOOR", "0.10")
    with pytest.raises(RuntimeError, match="ENCORE_REJ_FLOOR"):
        write_manifest(dest)


def test_a_knob_that_disappeared_at_its_default_is_not_a_difference(tmp_path,
                                                                   reported):
    """The mirror case: an older manifest carrying a knob this build dropped."""
    dest = tmp_path / "provenance.json"
    write_old(dest)
    old = json.loads(dest.read_text())
    old["construction"]["ENCORE_GONE"] = "0.0"
    dest.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(RuntimeError, match="ENCORE_GONE"):
        write_manifest(dest)


def test_a_real_difference_still_stops_the_write(tmp_path, reported):
    dest = tmp_path / "provenance.json"
    write_old(dest, ENCORE_DEW_SET="12.0")
    with pytest.raises(RuntimeError, match="ENCORE_DEW_SET"):
        write_manifest(dest)
    assert json.loads(dest.read_text())["construction"]["ENCORE_DEW_SET"] == "12.0"


def test_the_same_construction_is_replaced_without_complaint(tmp_path, reported):
    dest = tmp_path / "provenance.json"
    write_old(dest)
    write_manifest(dest, extra={"marker": 1})
    assert json.loads(dest.read_text())["marker"] == 1


def test_every_recorded_knob_has_a_declared_default():
    assert set(construction()) == set(CONSTRUCTION_DEFAULTS)
