"""Phase 12b — how far the disturbance moved between the fit and the held-out block.

Assumption 2 is exchangeability, and a level fixed on the fit half is the right
level only under it. Whether it holds is a question about the data rather than
about the method, so it is measured. The comparison is the same upper quantile
of each residual channel on the two blocks, and the ratio between them says how
much the regime moved on that channel.

The heat channel moves and the dew channel does not, which is why the working
level of (S6) is driven by realised outcomes and the dew face is not.

The artifact behind those ratios had no producer in the repository until the
freshness gate asked for one.

Outputs: results/phase12/block_drift.json
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from encore.data.residuals import RealRecordPool
from encore.plant.params import load_params
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase12"
SEED = 0
SOURCE = "alibaba_jobaware"
DT_S = 300.0
Q = 0.70            # the upper quantile the two blocks are compared at


def channels(role: str, Q_nom: float) -> dict:
    """The three upward channels of the record, at the comparison quantile.

    The dew draw is seeded, so the two blocks see the same dew pool and the
    channel's ratio reports the pool rather than the draw.
    """
    pool = RealRecordPool(Q_nom, dt_s=DT_S, seed=SEED, role=role, source=SOURCE)
    _, recs = pool.features_records(lower_face=False)
    return {"n_hours": int(recs.shape[0]),
            "peak_W": float(np.quantile(recs[:, 0], Q)),
            "energy_J": float(np.quantile(recs[:, 1], Q)),
            "dew_K": float(np.quantile(recs[:, 2], Q))}


def main() -> None:
    p = load_params()
    fit = channels("fit", p.Q_IT_nom)
    ev = channels("eval", p.Q_IT_nom)
    out = {"quantile": Q, "source": SOURCE, "dt_s": DT_S,
           "blocks": {"fit": fit, "eval": ev}}
    for key in ("peak_W", "energy_J", "dew_K"):
        out[f"ratio_{key}"] = round(ev[key] / fit[key], 4)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "block_drift.json").write_text(json.dumps(out, indent=2),
                                          encoding="utf-8")
    write_manifest(OUT / "provenance_block_drift.json", seed=SEED,
                   extra={"experiment": "phase12b_block_drift", "quantile": Q,
                          "ratios": {k: out[f"ratio_{k}"]
                                     for k in ("peak_W", "energy_J", "dew_K")}})
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
