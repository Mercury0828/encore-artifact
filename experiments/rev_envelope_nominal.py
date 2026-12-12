"""Revision r1 (stage-4 cold reader R-W3): the certified depth from the nominal state.

Section 6.1 states the depth the hall can certify for a 30-minute call from its
nominal operating state, and Fig. envelope_slices draws the deliverable-set slices
of the two-state reduction (coolant loop and junction, facility loop without heat
storage: q_rej = q_ext). The two numbers differ because the reduction removes the
facility-water inventory. This script computes both, at the design wet bulb of
the envelope specification (EnvelopeSpec default) and the dry and humid dew points
of the figure, and writes results/revision_r1/figs/envelope_nominal.json.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from encore.envelope.geometry import max_q  # noqa: E402
from encore.envelope.reachability import EnvelopeSpec, build_lifted  # noqa: E402
from encore.envelope.duration import baseline_power  # noqa: E402
from encore.plant.dynamics import steady_state  # noqa: E402
from encore.plant.params import load_params  # noqa: E402
from encore.plant.virtual_input import T_in_floor  # noqa: E402


def main():
    p = load_params()
    spec0 = EnvelopeSpec()
    out = {"T_wb_C": spec0.T_wb, "d_min": 30.0}
    base = baseline_power(p, spec0.T_wb)
    out["baseline_kW"] = float(base["P_base"] if "P_base" in base else
                               next(v for k, v in base.items() if "P" in k)) / 1e3
    for ns in (2, 3):
        x_nom, _ = steady_state(p, ns, p.Q_IT_nom, p.T_in_nom)
        for dew in (15.0, 22.0):
            L = build_lifted(p, EnvelopeSpec(n_states=ns, T_dew=dew, d_min=30.0))
            x_pre, _ = steady_state(p, ns, p.Q_IT_nom, T_in_floor(p, dew))
            out[f"F_nominal_kW_n{ns}_dew{dew:.0f}"] = max_q(L, x_nom) / 1e3
            out[f"F_precooled_kW_n{ns}_dew{dew:.0f}"] = max_q(L, x_pre) / 1e3
    f = REPO / "results" / "revision_r1" / "figs" / "envelope_nominal.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
