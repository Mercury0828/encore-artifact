"""B9 — chance-constrained / DRO offering baseline (Applied Energy reviewer #7).

A STRONGER, non-strawman comparator to the certified nested split-conformal
offering (B4). B9 keeps EVERYTHING about B4 the same — same offering/settlement/
replay machinery, the SAME separate chance levels (eps_safe=0.05, eps_del=0.3),
the SAME tube margins, LQR gain K, and DVFS fallback — and changes ONE thing:

    the per-face budget box is a PLAIN (1-eps)-empirical quantile of the k-NN
    neighborhood, WITHOUT the localized split-conformal inflation lambda* that
    ConditionalBoxes.box() adds.

This isolates the value of the finite-sample conformal calibration itself. A plain
quantile / DRO budget targets the SAME nominal chance level but carries no
finite-sample coverage guarantee: in bursty, heavy-tailed contexts the raw k-NN
quantile under-covers (the edge-smoothing bias documented in
tighten/quantile_boxes.py, D-031), so B9's budget box is systematically SMALLER than
B4's for the same eps. The head-to-head then answers: does the missing coverage
margin cost delivery/safety (more certificate breaks) or earn more revenue?

Two constructions (guide / reviewer request):
  (a) EMPIRICAL-QUANTILE box  [default, `dro_rho=0.0`]:
        per face j, level 1 - alloc_j * eps  (SAME Bonferroni allocation B4 targets),
        plain np.quantile of the k-NN neighborhood on the FIT half. No inflation.
  (b) WASSERSTEIN / BOX DRO   [`dro_rho > 0`]:
        multiplicatively inflate the empirical box by (1 + rho). rho is a nominal
        ambiguity radius, NOT a finite-sample-calibrated lambda*. Reported when used.

The returned objects are drop-in for make_offers: each exposes `.box(feat) -> Box`
with the same Box API (contains, w_Q_sym, w_D, fields) that offering/tube read, so
B9 offers are built EXACTLY like B4's (make_offers(..., "certified", boxes=bx_del,
boxes_safe=bx_safe, K=K, ...)) — only the box provider differs.
"""

from __future__ import annotations

import numpy as np

from ..tighten.quantile_boxes import Box, ConditionalBoxes


class ChanceConstrainedBoxes:
    """Non-conformal per-face chance-constrained budget boxes (B9).

    Mirrors ConditionalBoxes' k-NN geometry and per-face eps allocation, but the
    box() method returns the RAW (1 - alloc_j*eps)-empirical quantile of the k-NN
    fit neighborhood with NO split-conformal inflation. Optionally inflated by a
    nominal Wasserstein/box-DRO radius rho (construction (b)).

    Deliberately reuses ConditionalBoxes for the fit/cal split and neighbor search so
    the ONLY difference from B4 is the missing `_calibrate` (lambda*) step — the fit
    half, k, features, and eps allocation are identical.
    """

    def __init__(self, features: np.ndarray, records: np.ndarray, eps: float = 0.1,
                 k: int = 150, k_cal: int = 300, split_seed: int = 0,
                 face_alloc: tuple = None, dro_rho: float = 0.0):
        # reuse the exact k-NN / split machinery B4 uses (same fit half, same k)
        self._cb = ConditionalBoxes(features, records, eps=eps, k=k, k_cal=k_cal,
                                    split_seed=split_seed, face_alloc=face_alloc)
        self.eps = eps
        self.face_alloc = self._cb.face_alloc
        self.dro_rho = float(dro_rho)

    @property
    def construction(self) -> str:
        return "empirical_quantile" if self.dro_rho == 0.0 else "wasserstein_box_dro"

    def _raw_face_box(self, Y: np.ndarray) -> Box:
        """Plain per-face (1 - alloc_j*eps) empirical quantile of neighborhood Y.

        SAME target chance level per face as B4's Bonferroni allocation; the
        difference from ConditionalBoxes._box_from is only that B4 later multiplies
        this shape by the conformal lambda* >= 1. Here we STOP at the raw quantile
        (optionally scaled by the nominal DRO radius)."""
        n = self._cb.n_faces
        infl = 1.0 + self.dro_rho
        lv = [1.0 - self.face_alloc[j] * self.eps for j in range(n)]
        cols = [Y[:, 0], np.maximum(Y[:, 1], 0.0), Y[:, 2]][:n]
        cols += [Y[:, j] for j in range(3, n)]
        q = [infl * float(np.quantile(cols[j], lv[j])) for j in range(n)]
        return Box(w_Q_hi=q[0], E_hi=q[1], w_D_hi=q[2],
                   w_Q_lo=q[3] if n >= 4 else 0.0,
                   E_lo=q[4] if n >= 5 else np.inf)

    def box(self, c_feat: np.ndarray) -> Box:
        """Non-conformal chance-constrained conditional box (drop-in for B4)."""
        idx = self._cb._neighbors(self._cb.Xf, c_feat, self._cb.k)
        return self._raw_face_box(self._cb.Yf[idx])

    def unconditional_box(self) -> Box:
        """Pooled-marginal comparator (no k-NN conditioning)."""
        return self._raw_face_box(self._cb.Yf)
