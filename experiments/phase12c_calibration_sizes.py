"""Phase 12c — how many calibration records a stratum needs, and how many it has.

Proposition S3 places the order statistic at rank ceil((1-alpha)(n+1)), which
exists only when n is large enough for the level being asked for. Reading the
maximum of the normalised coordinates as one score needs the level once. Reading
the five faces separately and correcting for them needs it at the smallest
allocated share, which is a much larger n.

The paper states both, and the second is the reason the construction reads a
max-score rather than five Bonferroni-corrected quantiles. This computes both
from the allocation the boxes actually use, alongside the records each stratum
holds on the fit split, so the comparison is against the data rather than
against a round number.

The artifact behind those counts had no producer in the repository until the
freshness gate asked for one.

Outputs: results/phase12/calibration_sizes.json
"""

import json
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from encore.data.residuals import RealRecordPool
from encore.plant.params import load_params
from encore.tighten.quantile_boxes import ConditionalBoxes
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase12"
SEED = 0
SOURCE = "alibaba_jobaware"
EPS_SAFE, EPS_DEL = 0.05, 0.3
N_BLOCKS = int(os.environ.get("ENCORE_NBLOCKS", "6"))


def min_n(alpha: float) -> int:
    """Smallest n for which rank ceil((1-alpha)(n+1)) is at most n.

    The rank is a real order statistic only then, and below it the quantile the
    level asks for sits outside the sample.
    """
    n = 1
    while math.ceil((1.0 - alpha) * (n + 1)) > n:
        n += 1
    return n


def main() -> None:
    p = load_params()
    pool = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=SOURCE)
    feats, _ = pool.features_records()
    hod = np.round(np.arctan2(feats[:, 0], feats[:, 1]) * 24 /
                   (2 * np.pi)).astype(int) % 24
    width = 24 // N_BLOCKS
    per_block = [int(((hod // width) == b).sum()) for b in range(N_BLOCKS)]

    alloc = list(ConditionalBoxes.FACE_ALLOC5)
    out = {"n_blocks": N_BLOCKS,
           "fit_hours_per_block": per_block,
           # The split halves each stratum, and every stratum but the first
           # holds the same number of hours, so the median is the count a
           # stratum carries and the first one holds one less.
           "cal_records_per_block": int(np.median(per_block)) // 2,
           "cal_records_min": int(min(per_block)) // 2,
           "eps_safe": EPS_SAFE, "eps_del": EPS_DEL,
           "min_n_maxscore_safe": min_n(EPS_SAFE),
           "min_n_bonferroni_safe": min_n(EPS_SAFE * min(alloc)),
           "face_alloc5": alloc}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration_sizes.json").write_text(json.dumps(out, indent=2),
                                                encoding="utf-8")
    write_manifest(OUT / "provenance_calibration_sizes.json", seed=SEED,
                   extra={"experiment": "phase12c_calibration_sizes",
                          "min_n_maxscore_safe": out["min_n_maxscore_safe"],
                          "min_n_bonferroni_safe": out["min_n_bonferroni_safe"]})
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
