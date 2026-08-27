"""A face added to the disturbance set must reach every tube that is built.

`build_tube` names each face as its own keyword, so a caller can build a tube
that silently ignores a face the box carries. That is not hypothetical: four
places in this repository named the two upward faces and stopped, and each then
certified against a set pinned at zero from below while the mainline certified
against the calibrated one. The tests below pin the two things that prevent it
recurring, namely that the box-taking constructor carries everything, and that
nothing outside it builds a tube by naming faces.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from encore.plant.params import load_params
from encore.tighten.quantile_boxes import Box
from encore.tighten.tube import build_tube, build_tube_for, lqr_gain

REPO = Path(__file__).resolve().parents[1]
N = 12


@pytest.fixture
def p():
    return load_params()


def _boxes():
    safe = Box(w_Q_hi=2.4e5, E_hi=5.2e8, w_D_hi=5.5, w_Q_lo=2.0e5, E_lo=5.8e8)
    dele = Box(w_Q_hi=1.5e5, E_hi=2.4e8, w_D_hi=3.0, w_Q_lo=1.4e5, E_lo=4.1e8)
    return safe, dele


def test_every_face_of_the_box_reaches_the_tube(p):
    safe, dele = _boxes()
    tb = build_tube_for(p, 3, N, safe, dele, K=lqr_gain(p, 3))
    assert tb.w_Q == pytest.approx(safe.w_Q_sym)
    assert tb.w_D == pytest.approx(safe.w_D)
    assert tb.w_Q_lo == pytest.approx(safe.w_Q_neg)
    assert tb.w_Q_del == pytest.approx(dele.w_Q_sym)
    assert tb.w_Q_lo_del == pytest.approx(dele.w_Q_neg)
    # the energy faces arrive as budgets in full-amplitude steps
    assert tb.n_budget == pytest.approx(safe.E_hi / (safe.w_Q_sym * p.dt_ctrl))
    assert tb.n_budget_lo == pytest.approx(safe.E_lo / (safe.w_Q_neg * p.dt_ctrl))
    assert tb.n_budget_del == pytest.approx(dele.E_hi / (dele.w_Q_sym * p.dt_ctrl))
    assert tb.n_budget_lo_del == pytest.approx(dele.E_lo / (dele.w_Q_neg * p.dt_ctrl))


def test_dropping_the_lower_faces_changes_a_floor_row(p):
    """The omission has to be observable, or the guard above proves nothing.

    The condensation floor row reads the coolant temperature with a negative
    sign, so it is exactly the row a pinned-at-zero set leaves untightened.
    """
    safe, dele = _boxes()
    K = lqr_gain(p, 3)
    full = build_tube_for(p, 3, N, safe, dele, K=K)
    named = build_tube(p, 3, N, w_Q=safe.w_Q_sym, w_D=safe.w_D, K=K,
                       E_budget=safe.E_hi, w_Q_del=dele.w_Q_sym, E_del=dele.E_hi)
    row = [("u", 8, 0, 1.0), ("x", 8, 1, -p.m_dot_max * p.cp)]
    assert full.support(row) > named.support(row) * 1.05
    assert full.support(row, "del") > named.support(row, "del") * 1.05


def test_no_experiment_builds_a_tube_by_naming_faces():
    """Experiments go through the box-taking constructors, not `build_tube`."""
    offenders = []
    for f in sorted((REPO / "experiments").glob("*.py")):
        text = f.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"(?<![_\w])build_tube\s*\(", text):
            line = text[:m.start()].count("\n") + 1
            offenders.append(f"{f.name}:{line}")
    assert not offenders, (
        "these call build_tube directly and will miss any face added to Box; "
        "use build_tube_for or market.offering.envelope_for: " + ", ".join(offenders))
