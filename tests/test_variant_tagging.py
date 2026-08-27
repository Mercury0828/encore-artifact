"""A variant run must not be able to replace a reported file or its manifest.

The headline replay writes its data files under a tag and its manifest under a
fixed name. That is how a three-seed probe came to be the reported run's
provenance: the seed count lives in the manifest body, not in `construction()`,
so `write_manifest`'s guard saw no difference and overwrote. These tests pin the
rule that fixed it, namely that the manifest carries the same tag the data files
do and that the reported run's tag is empty.
"""
import importlib
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "src"))

REPORTED = {
    "ENCORE_CALIB": "aci", "ENCORE_GAMMA_SEL": "0.2", "ENCORE_NBLOCKS": "6",
    "ENCORE_EXACT_ROWS": "1", "ENCORE_LOWER_FACE": "1", "ENCORE_SUBSTEPS": "4",
    "ENCORE_CT_ALLOWANCE_K": "0.05", "ENCORE_DEW_SET": "8.0",
    "ENCORE_PRICE_MODE": "causal", "ENCORE_PRICE_SCALE": "1.0",
    "ENCORE_BACKOFF": "1.0", "ENCORE_EPS_START": "0.0",
    "ENCORE_ALL_WEEKS": "0",
}


def load(**overrides):
    """Import the headline experiment under a given construction."""
    old = {k: os.environ.get(k) for k in set(REPORTED) | set(overrides)}
    os.environ.update(REPORTED)
    os.environ.update({k: str(v) for k, v in overrides.items()})
    # Knobs read at import time have to have their modules dropped too, or the
    # reload sees the value the first import captured. The price scale lives in
    # the loaders module and the nesting projection in the offering module.
    for name in ("encore.data.loaders", "encore.market.offering",
                 "phase5_weeks", "phase6_F2_table"):
        sys.modules.pop(name, None)
    try:
        import phase6_F2_table as mod
        return importlib.reload(mod)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_reported_run_carries_no_tag():
    mod = load()
    assert mod.variant_tag() == ""
    assert mod.suffix_for("jobaware_eps03") == "_jobaware_eps03_aci_sel"


@pytest.mark.parametrize("knob,value,expected", [
    ("ENCORE_SEEDS", "5", "_s5"),
    ("ENCORE_EPS_START", "0.51", "_ps0p51"),
    ("ENCORE_ALL_WEEKS", "1", "_yr"),
    ("ENCORE_PRICE_MODE", "perfect", "_perfectpx"),
    ("ENCORE_PRICE_SCALE", "4", "_px4"),
    ("ENCORE_PREMISE_ENFORCE", "1.25", "_premise"),
    ("ENCORE_NEST_PROJECT", "0", "_nonest"),
])
def test_every_variant_is_visible_in_the_tag(knob, value, expected):
    mod = load(**{knob: value})
    assert expected in mod.variant_tag(), mod.variant_tag()
    assert expected in mod.suffix_for("jobaware_eps03")


def test_variant_manifest_cannot_overwrite_the_reported_one():
    """The names have to differ, or the guard never gets a chance to fire."""
    reported = load().variant_tag()
    for knob, value in (("ENCORE_SEEDS", "5"), ("ENCORE_EPS_START", "0.51"),
                        ("ENCORE_ALL_WEEKS", "1"),
                        ("ENCORE_PREMISE_ENFORCE", "1.25"),
                        ("ENCORE_NEST_PROJECT", "0")):
        assert load(**{knob: value}).variant_tag() != reported


def test_the_whole_run_manifest_names_the_calibration():
    """The offset-off control writes a manifest of its own, not over the reported one."""
    reported = load()
    assert reported.run_suffix() == "_aci_sel"
    assert load(ENCORE_GAMMA_SEL="0.0").run_suffix() != reported.run_suffix()
    assert load(ENCORE_CALIB="knn", ENCORE_GAMMA_SEL="0.0").run_suffix() == ""
