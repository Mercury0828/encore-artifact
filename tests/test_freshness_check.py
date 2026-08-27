"""The freshness gate has to catch an artifact that predates its own code.

Every other gate compares the manuscript with an artifact. All of them pass when
the text faithfully quotes a file nobody re-ran, which is how a portfolio result
written before the metric it reports survived nine rounds of checking. The
missing comparison was artifact against code.

Two things have to hold for the gate to be worth running. It must attribute an
artifact to the script that writes it and not to every script in the directory,
because a false attribution reports a script as the reason a file it never
touches is stale. And it must resolve the `encore` modules that script imports,
transitively, because the code that decides an artifact is mostly not in the
experiment file.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import freshness_check as fc                                    # noqa: E402


def test_a_script_is_attributed_only_to_the_files_it_writes(tmp_path,
                                                            monkeypatch):
    exps = tmp_path / "experiments"
    exps.mkdir()
    (exps / "phase9_alpha.py").write_text(
        'from pathlib import Path\n'
        'OUT = Path("x") / "results" / "phase9"\n'
        'def main():\n'
        '    (OUT / "alpha_summary.json").write_text("{}")\n',
        encoding="utf-8")
    (exps / "phase9_beta.py").write_text(
        'from pathlib import Path\n'
        'OUT = Path("x") / "results" / "phase9"\n'
        'def main():\n'
        '    (OUT / "beta_summary.json").write_text("{}")\n',
        encoding="utf-8")
    monkeypatch.setattr(fc, "EXPS", exps)
    monkeypatch.setattr(fc, "_WRITES", {})

    got = fc.producers("results/phase9/alpha_summary.json")
    assert [p.name for p in got] == ["phase9_alpha.py"]


def test_a_name_assembled_from_a_suffix_still_matches(tmp_path, monkeypatch):
    """Outputs are tagged by configuration, so their names are f-strings.

    The literal head is what identifies the file, and the gate has to match on
    it or every tagged artifact comes back with no producer found.
    """
    exps = tmp_path / "experiments"
    exps.mkdir()
    (exps / "phase9_alpha.py").write_text(
        'from pathlib import Path\n'
        'SUFFIX = "_aci"\n'
        'OUT = Path("x") / "results" / "phase9"\n'
        'def main():\n'
        '    (OUT / f"alpha_summary{SUFFIX}.json").write_text("{}")\n',
        encoding="utf-8")
    monkeypatch.setattr(fc, "EXPS", exps)
    monkeypatch.setattr(fc, "_WRITES", {})

    got = fc.producers("results/phase9/alpha_summary_aci_sel.json")
    assert [p.name for p in got] == ["phase9_alpha.py"]


def test_relative_imports_inside_the_package_are_followed(tmp_path,
                                                          monkeypatch):
    """The code that decides an artifact is mostly not in the experiment file.

    A module reached only through a relative import two levels up has to count,
    or a change to the plant model looks like no change at all.
    """
    src = tmp_path / "src"
    (src / "encore" / "plant").mkdir(parents=True)
    (src / "encore" / "tighten").mkdir(parents=True)
    for pkg in ("encore", "encore/plant", "encore/tighten"):
        (src / pkg / "__init__.py").write_text("", encoding="utf-8")
    (src / "encore" / "plant" / "params.py").write_text("X = 1\n",
                                                        encoding="utf-8")
    (src / "encore" / "tighten" / "boxes.py").write_text(
        "from ..plant.params import X\n", encoding="utf-8")
    entry = tmp_path / "experiments" / "phase9_alpha.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("from encore.tighten.boxes import X\n", encoding="utf-8")

    monkeypatch.setattr(fc, "SRC", src)
    reached = {p.name for p in fc.encore_imports(entry, set())}
    assert "boxes.py" in reached
    assert "params.py" in reached          # two levels up, through the package


def test_the_real_repository_has_no_artifact_behind_its_code():
    """The gate on the repository itself, which is what it exists for."""
    assert fc.main() == 0, "run tools/freshness_check.py for the list"
