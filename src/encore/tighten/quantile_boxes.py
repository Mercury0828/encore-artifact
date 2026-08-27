"""Conditional (1-eps) quantile sets W(c) via k-NN (guide 6.2, D-026/D-031).

Historical records are HOURLY summaries of the disturbance channels:
    w_max = max over the hour's 5-min steps of the heat-load deviation [W]
    E_pos = sum of positive heat deviations x dt over the hour [J]
    w_D   = dew-point forecast residual for the hour [K]

W(c) is the POLYTOPE {w: w_t <= w_max_bar for all t, sum max(w_t,0) dt <= E_bar} x
{dew <= w_D_bar} — the energy-budget face encodes that bursts are short, which is what
keeps tube margins from treating a burst bound as a persistent load (D-031; a pure box
on w_max collapsed the tightened envelope, documented in results/phase3).

Construction (D-031/D-033): a raw k-NN per-face quantile box gives the SHAPE; a
localized split-conformal step then scales it: history is split into fit/calibration
halves, the box is fit on the fit half, and the multiplicative inflation lambda* is the
ceil((1-eps)(n+1))-th smallest inflation needed to contain each of the n nearest
calibration records. This removes the k-NN edge-smoothing bias that made raw quantile
boxes under-cover in bursty contexts (0.85 observed vs 0.90 target) using DATA ONLY —
the same recipe applies unchanged to the real datasets.
Containment of one hourly record == containment of the hour's disturbance trajectory.
Negative heat deviations are small-noise (right-skewed process); the symmetric per-step
bound w_max_bar dominates their magnitude at the levels used (logged, D-031).

Data-agnostic: refits on real (context, record) tables when datasets land.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Box:
    """The disturbance polytope, written out in full.

        W = { w, delta :  w_t <= w_Q_hi,          -w_t <= w_Q_lo,
                          sum_t [w_t]_+ dt <= E_hi,
                          sum_t [w_t]_- dt <= E_lo,
                          delta <= w_D_hi }

    The two lower faces mirror the two upper ones. They exist because the
    tightening reads this set through its support function, and a constraint row
    whose impulse coefficients are negative is maximized by driving the residual
    DOWN. Without lower faces that direction is unbounded, the support is
    +infinity, and no finite margin certifies the row. The condensation floor is
    exactly such a row: it enters as u_ext,t <= mc_max (T_w,t - floor), so the
    coolant-temperature coefficient is negative and a load that comes in BELOW
    forecast is its worst case.

    Both directions need both kinds of face for the same reason. An amplitude
    bound alone admits a disturbance that sits at its extreme for a whole hour;
    the measured residuals spend about a quarter of an hour there, in either
    direction, so the energy face is what keeps the certified depth from being
    priced against an hour the process does not produce.

    w_Q_lo = 0 pins the set at zero from below, which makes E_lo moot. That is a
    legitimate polytope and the support function is exact for it, but it is only
    an honest description of the disturbance if `contains` enforces it, which it
    now does. Calibrating the lower faces from data is what the mainline runs;
    the pinned default keeps the synthetic and legacy comparators unchanged.
    """

    w_Q_hi: float               # per-step upward heat deviation bound [W]
    E_hi: float                 # positive-deviation energy budget [J]
    w_D_hi: float               # dew residual bound [K]
    w_Q_lo: float = 0.0         # per-step DOWNWARD bound, as a magnitude [W]
    E_lo: float = np.inf        # negative-deviation energy budget [J]

    @property
    def w_Q_sym(self) -> float:
        return max(0.0, self.w_Q_hi)

    @property
    def w_Q_neg(self) -> float:
        return max(0.0, self.w_Q_lo)

    @property
    def E_neg(self) -> float:
        return max(0.0, self.E_lo)

    @property
    def w_D(self) -> float:
        return max(0.0, self.w_D_hi)

    def covering(self, other: "Box") -> "Box":
        """The smallest box containing both, face by face.

        The two nested sets are calibrated by two levels that adapt on their own
        realised outcomes, so `eps_safe < eps_del` orders them only at the frozen
        levels. Once both levels move, the delivery set can leave the safety set,
        and on the reported replay it does so on about one issued hour in six.
        That breaks the nesting the two-clause construction is written on.

        Widening the safety set to cover the delivery set is the repair that
        costs the right thing. A superset can only cover more, so the safety
        clause's realised rate cannot fall, and the price is paid in certified
        depth through the safety margins rather than in the guarantee. Tightening
        the delivery set instead would restore nesting by breaking the delivery
        rate, which is the wrong side to pay on.
        """
        return Box(w_Q_hi=max(self.w_Q_hi, other.w_Q_hi),
                   E_hi=max(self.E_hi, other.E_hi),
                   w_D_hi=max(self.w_D_hi, other.w_D_hi),
                   w_Q_lo=max(self.w_Q_lo, other.w_Q_lo),
                   E_lo=max(self.E_lo, other.E_lo))

    def contains_box(self, other: "Box") -> bool:
        """Whether `other` lies inside this box, face by face."""
        return (other.w_Q_hi <= self.w_Q_hi * (1 + 1e-9)
                and other.E_hi <= self.E_hi * (1 + 1e-9)
                and other.w_D_hi <= self.w_D_hi * (1 + 1e-9)
                and other.w_Q_lo <= self.w_Q_lo * (1 + 1e-9)
                and other.E_neg <= self.E_neg * (1 + 1e-9))

    def contains(self, rec_Q: float, rec_E: float, rec_D: float,
                 rec_neg: float = 0.0, rec_E_neg: float = 0.0) -> bool:
        """Membership of one hourly record.

        `rec_neg` is the hour's downward peak as a non-negative magnitude,
        max(0, -min_t w_t), and `rec_E_neg` is its negative-deviation energy.
        Both default to zero so that three-channel records, which describe a set
        pinned at zero from below, keep their meaning; a five-channel record
        tests every face it was calibrated against. Testing fewer faces than were
        calibrated measures the coverage of a larger set than the margins were
        computed from, which is how a certificate reads clean while a row it
        certifies carries no margin at all.
        """
        return (rec_Q <= self.w_Q_hi) and (rec_E <= self.E_hi) \
            and (rec_D <= self.w_D_hi) and (rec_neg <= self.w_Q_lo) \
            and (rec_E_neg <= self.E_lo)


class ConditionalBoxes:
    """k-NN conditional quantile sets over (heat-max, energy, dew-residual) records,
    with localized split-conformal calibration (D-033)."""

    # a-priori eps allocation across the (amplitude, energy, dew) faces (D-047):
    # any allocation summing to eps is Bonferroni-valid; the weighting is a DESIGN
    # choice fixed before validation, not data snooping. Rebalanced in D-051 once the
    # dew face moved to REAL NWP residuals (heavier-tailed than the earlier model).
    FACE_ALLOC = (0.35, 0.35, 0.30)
    # Four-channel records carry the downward amplitude face. The budget it takes
    # comes out of the two heat faces, which is where the channel lives, so the
    # dew allocation is untouched and the comparison with three-channel runs
    # still isolates the face rather than the level.
    FACE_ALLOC4 = (0.25, 0.25, 0.30, 0.20)
    FACE_ALLOC5 = (0.20, 0.20, 0.25, 0.18, 0.17)

    def __init__(self, features: np.ndarray, records: np.ndarray, eps: float = 0.1,
                 k: int = 150, k_cal: int = 300, split_seed: int = 0,
                 face_alloc: tuple = None):
        if features.shape[0] != records.shape[0] or records.shape[1] not in (3, 4, 5):
            raise ValueError("features (N,f) and records (N,3|4|5) required")
        self.n_faces = int(records.shape[1])
        default = {3: self.FACE_ALLOC, 4: self.FACE_ALLOC4,
                   5: self.FACE_ALLOC5}[self.n_faces]
        self.face_alloc = tuple(face_alloc) if face_alloc else default
        if len(self.face_alloc) != self.n_faces:
            raise ValueError("face_alloc must have one entry per record channel")
        assert abs(sum(self.face_alloc) - 1.0) < 1e-9
        X = np.asarray(features, dtype=float)
        Y = np.asarray(records, dtype=float)
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(X.shape[0])
        half = X.shape[0] // 2
        self.Xf, self.Yf = X[perm[:half]], Y[perm[:half]]       # fit half
        self.Xc, self.Yc = X[perm[half:]], Y[perm[half:]]       # calibration half
        self.eps = eps
        self.k = min(k, half)
        self.k_cal = min(k_cal, X.shape[0] - half)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-12

    def _neighbors(self, X: np.ndarray, c_feat: np.ndarray, k: int) -> np.ndarray:
        z = (X - self.mu) / self.sd
        zq = (np.asarray(c_feat, dtype=float) - self.mu) / self.sd
        d2 = ((z - zq) ** 2).sum(axis=1)
        return np.argpartition(d2, k - 1)[:k]

    FLOORS = (1e3, 1e5, 1e-2, 1e3, 1e5)

    def _box_from(self, Y: np.ndarray) -> Box:
        lvl = 1 - self.eps / 4
        q = [float(np.quantile(Y[:, j], lvl)) for j in range(self.n_faces)]
        return Box(w_Q_hi=q[0], E_hi=q[1], w_D_hi=q[2],
                   w_Q_lo=q[3] if self.n_faces >= 4 else 0.0,
                   E_lo=q[4] if self.n_faces >= 5 else np.inf)

    def raw_box(self, c_feat: np.ndarray) -> Box:
        """Uncalibrated k-NN quantile box (shape only)."""
        return self._box_from(self.Yf[self._neighbors(self.Xf, c_feat, self.k)])

    def _calibrate(self, shape: Box, Yc_local: np.ndarray) -> Box:
        """Per-face conformal inflation at level 1 - alloc_j*eps (Bonferroni over the
        a-priori allocation -> joint >= 1 - eps, D-047)."""
        raw = [shape.w_Q_hi, shape.E_hi, shape.w_D_hi, shape.w_Q_lo, shape.E_lo]
        denom = np.array([max(raw[j], self.FLOORS[j]) for j in range(self.n_faces)])
        n = Yc_local.shape[0]
        lams = []
        for j in range(self.n_faces):
            a = self.face_alloc[j] * self.eps
            rank = min(n - 1, int(np.ceil((1 - a) * (n + 1))) - 1)
            scores = np.sort(np.maximum(Yc_local[:, j], 0.0) / denom[j])
            lams.append(max(1.0, float(scores[rank])))
        hi = denom * np.array(lams)
        return Box(w_Q_hi=hi[0], E_hi=hi[1], w_D_hi=hi[2],
                   w_Q_lo=hi[3] if self.n_faces >= 4 else 0.0,
                   E_lo=hi[4] if self.n_faces >= 5 else np.inf)

    def box(self, c_feat: np.ndarray) -> Box:
        """Conformally calibrated conditional box (per-face, localized)."""
        shape = self.raw_box(c_feat)
        idx = self._neighbors(self.Xc, c_feat, self.k_cal)
        return self._calibrate(shape, self.Yc[idx])

    def unconditional_box(self) -> Box:
        """Pooled-marginal comparator (the no-context baseline for F1), conformally
        calibrated on the pooled calibration half."""
        return self._calibrate(self._box_from(self.Yf), self.Yc)
