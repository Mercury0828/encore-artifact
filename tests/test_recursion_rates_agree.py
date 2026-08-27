"""The two recursions' realized rates must equal the coverage they are driven by.

Table 12 reports a realized rate for each of the two recursions, read off the
accumulators the replay keeps. Table 11 reports empirical coverage over the same
held-out hours, computed by a different script from a different artifact. They
are the same quantity seen twice, so they have to agree, and the populations
have to be the ones the caption claims.

  working level    driven by every hour of the stratum   -> marginal coverage
  selection offset driven by the committed hours only    -> committed coverage

A disagreement means one of the two is measuring a population it does not
claim, which is the failure the level accumulators were added to rule out and
which a single zeroed counter already hid once.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
CERT = REPO / "results/phase6/certificate_validity_jobaware_eps03_aci_sel.json"
COV = REPO / "results/phase12/coverage_selection_aci_sel.csv"

pytestmark = pytest.mark.skipif(
    not (CERT.exists() and COV.exists()),
    reason="design-point artifacts absent; run experiments/run_reported.sh")


@pytest.fixture(scope="module")
def artifacts():
    cert = json.loads(CERT.read_text(encoding="utf-8"))
    cov = pd.read_csv(COV)
    return cert, cov


def miss(cov, subset, clause):
    row = cov[(cov["subset"] == subset) & (cov["set"] == clause)]
    return 1.0 - float(row["coverage"].iat[0])


@pytest.mark.parametrize("clause", ["delivery", "safety"])
def test_the_level_rate_is_the_marginal_miss_rate(artifacts, clause):
    cert, cov = artifacts
    lv = cert.get("level")
    assert lv, "the replay wrote no level record; the accounting is not on the path that steps"
    assert lv[clause]["steps"] > 0
    assert lv[clause]["err_rate"] == pytest.approx(miss(cov, "all", clause),
                                                   abs=5e-4)


@pytest.mark.parametrize("clause", ["delivery", "safety"])
def test_the_offset_rate_is_the_committed_miss_rate(artifacts, clause):
    cert, cov = artifacts
    off = cert["offset"][clause]
    assert off["miss_rate"] == pytest.approx(miss(cov, "committed", clause),
                                             abs=5e-4)


@pytest.mark.parametrize("clause", ["delivery", "safety"])
def test_the_projected_identity_reproduces_the_level_rate(artifacts, clause):
    """The bound is a rearranged identity, so it has to close on the run.

    Writing D for the summed endpoint drift and C for what the projection moved,
    the telescoped recursion gives the realized rate exactly. Checking it here
    is what says the accumulators saw every step rather than most of them.
    """
    cert, _ = artifacts
    d = cert["level"][clause]
    alpha = (cert["eps"] if clause == "delivery"
             else cert["safety"]["eps_safe"])
    identity = alpha + ((d["endpoint_drift"] + d["clip_lo"] - d["clip_hi"])
                        / (d["gamma"] * d["steps"]))
    assert identity == pytest.approx(d["err_rate"], abs=1e-9)


@pytest.mark.parametrize("clause", ["delivery", "safety"])
def test_the_reported_bound_holds_on_the_run(artifacts, clause):
    cert, _ = artifacts
    d = cert["level"][clause]
    assert d["err_rate"] <= d["rate_slack"] + (
        cert["eps"] if clause == "delivery" else cert["safety"]["eps_safe"]
    ) + 1e-9
    assert d["rate_slack"] <= d["rate_slack_loose"] + 1e-9
