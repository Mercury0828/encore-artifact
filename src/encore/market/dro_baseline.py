"""B10 — a Wasserstein distributionally robust budget for the same offering problem.

Reviewer #2 asked for a comparison against distributionally robust optimization
rather than against a plain quantile. This module builds the budget set from a
type-1 Wasserstein ambiguity ball around the empirical distribution of the same
calibration neighbourhood the certified sets use, so the two constructions differ
in exactly one place, namely how the budget face is derived from the same data.

Construction
------------
Each budget face is a linear function of the disturbance record, and for a box the
direction is a coordinate vector. For a face with direction :math:`a`, a distributionally
robust chance constraint

.. math:: \\sup_{Q \\in \\mathcal{B}_\\rho(\\hat P)} Q(a^\\top w > b) \\le \\epsilon

over the type-1 Wasserstein ball of radius :math:`\\rho` is implied by its
conditional-value-at-risk surrogate, and for the empirical centre that surrogate is

.. math:: b \\;=\\; \\mathrm{CVaR}_{\\epsilon}(a^\\top \\hat w) \\;+\\; \\frac{\\rho}{\\epsilon}\\,\\lVert a \\rVert_*

which is the standard reformulation of Mohajerin Esfahani and Kuhn (2018) and of
Chen, Kuhn and Wiesemann (2024) specialized to a single linear face. The first term
is a tail average rather than a quantile, so it already sits above the plain
:math:`(1-\\epsilon)` quantile, and the second term is the ambiguity premium. Both are
computed per face under the same Bonferroni allocation the certified sets target,
so the nominal levels are identical and only the derivation differs.

Radius
------
The radius is not free. It is selected on the fit half alone by the standard
holdout rule: take the smallest radius on a grid whose resulting set covers the
held-back fit records at the nominal level. That is the honest analogue of the
conformal calibration step, and it keeps the comparison from turning on a radius
chosen after seeing the replay.

The object exposes ``.box(feat) -> Box``, so it is a drop-in for the certified box
provider and every other part of the offering, tube, and settlement path is shared.
"""

from __future__ import annotations

import numpy as np

from ..tighten.quantile_boxes import Box, ConditionalBoxes

# Face scales, so one radius is dimensionless across the three channels. The
# record is (peak step residual [W], positive residual energy [J], dew residual [K]),
# whose natural magnitudes differ by orders of magnitude.
_EPS_FLOOR = 1e-12


def _cvar_upper(x: np.ndarray, eps: float) -> float:
    """Upper CVaR at level eps, the mean of the worst eps-fraction of x."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return 0.0
    m = max(1, int(np.ceil(eps * n)))
    return float(np.sort(x)[-m:].mean())


class WassersteinDROBoxes:
    """Type-1 Wasserstein DRO budget boxes (B10).

    Shares the k-NN geometry, the fit/calibration split, and the per-face epsilon
    allocation with the certified construction, so the only difference is that the
    face bound comes from a CVaR surrogate over a Wasserstein ball instead of from
    a conformal order statistic.
    """

    def __init__(self, features: np.ndarray, records: np.ndarray, eps: float = 0.1,
                 k: int = 80, k_cal: int = 150, split_seed: int = 0,
                 face_alloc: tuple | None = None, rho: float | None = None,
                 rho_grid=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)):
        self._cb = ConditionalBoxes(features, records, eps=eps, k=k, k_cal=k_cal,
                                    split_seed=split_seed, face_alloc=face_alloc)
        self.eps = float(eps)
        self.face_alloc = self._cb.face_alloc
        self.n_faces = self._cb.n_faces
        # One scale per face, so a single radius is comparable across channels.
        Yf = self._cb.Yf
        cols = [Yf[:, 0], np.maximum(Yf[:, 1], 0.0), Yf[:, 2]][:self.n_faces]
        cols += [Yf[:, j] for j in range(3, self.n_faces)]
        self.scale = np.array([max(float(np.std(c)), _EPS_FLOOR) for c in cols])
        self.rho = float(rho) if rho is not None else self._select_rho(rho_grid)

    # ------------------------------------------------------------------ radius
    def _select_rho(self, grid) -> float:
        """Smallest radius on the grid that reaches the nominal level on held-out fit data.

        The calibration half of the split is untouched by the CVaR estimate, so it
        plays the role the conformal calibration half plays for the certified sets.
        """
        Xc, Yc = self._cb.Xc, self._cb.Yc
        target = 1.0 - self.eps
        best = float(grid[-1])
        for rho in grid:
            hit = 0
            for i in range(len(Xc)):
                b = self._face_box(self._cb.Yf[self._cb._neighbors(self._cb.Xf,
                                                                   Xc[i], self._cb.k)],
                                   float(rho))
                if b.contains(*[max(float(Yc[i, j]), 0.0) if j == 1
                                else float(Yc[i, j]) for j in range(self.n_faces)]):
                    hit += 1
            if hit / max(1, len(Xc)) >= target:
                best = float(rho)
                break
        return best

    # -------------------------------------------------------------------- box
    def _face_box(self, Y: np.ndarray, rho: float) -> Box:
        n = self.n_faces
        e = [self.face_alloc[j] * self.eps for j in range(n)]
        cols = [Y[:, 0], np.maximum(Y[:, 1], 0.0), Y[:, 2]][:n]
        cols += [Y[:, j] for j in range(3, n)]
        vals = [_cvar_upper(cols[j], max(e[j], _EPS_FLOOR))
                + rho * self.scale[j] / max(e[j], _EPS_FLOOR) for j in range(n)]
        return Box(w_Q_hi=vals[0], E_hi=vals[1], w_D_hi=vals[2],
                   w_Q_lo=vals[3] if n >= 4 else 0.0,
                   E_lo=vals[4] if n >= 5 else np.inf)

    @property
    def construction(self) -> str:
        return f"wasserstein_type1_cvar(rho={self.rho:g})"

    def box(self, c_feat: np.ndarray) -> Box:
        idx = self._cb._neighbors(self._cb.Xf, c_feat, self._cb.k)
        return self._face_box(self._cb.Yf[idx], self.rho)

    def unconditional_box(self) -> Box:
        return self._face_box(self._cb.Yf, self.rho)
