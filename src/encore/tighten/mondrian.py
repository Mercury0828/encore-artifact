"""Mondrian (stratified) split-conformal disturbance sets W(c).

Why this module exists (Round 5, blocker B1)
--------------------------------------------
`quantile_boxes.ConditionalBoxes` selects its calibration records by k-NN
proximity to the *test* context:

    idx = self._neighbors(self.Xc, c_feat, self.k_cal)

Choosing the calibration set by distance to the test point destroys
exchangeability between the calibration scores and the test score, so the
split-conformal coverage theorem it cites (Lei et al. 2018) does not apply to
it. That gap is what an APEN reviewer flagged.

The fix used here rests on one observation about the actual feature map: the
only context feature is hour of day, encoded as [sin(2*pi*h/24), cos(2*pi*h/24)]
(`data.residuals.RealRecordPool.hour_features`). The k-NN neighbourhood is
therefore just a contiguous arc of hours. Replacing that arc by a FIXED,
data-independent partition of hour of day turns the construction into Mondrian
(stratified) conformal prediction, which carries an exact finite-sample
guarantee *conditional on the stratum* -- strictly stronger than the marginal
statement the paper previously claimed.

Guarantee implemented here
--------------------------
Fix a partition of hour-of-day into `n_blocks` contiguous blocks. The partition
is chosen before any data is seen. Within block b, let the calibration-half
records be Y_1..Y_n and let the test record be Y_{n+1}. Assume:

  (A1) the score function s(.) is measurable w.r.t. the fit half only;
  (A2) within block b, (Y_1,...,Y_n,Y_{n+1}) are exchangeable.

Then for a level a in (0,1), with r = ceil((1-a)(n+1)) and s_(r) the r-th
smallest calibration score,

        P{ s(Y_{n+1}) <= s_(r) | block = b }  >=  1 - a,                    (*)

and (*) is exact up to the 1/(n+1) discreteness of the empirical quantile. When
r > n the conformal quantile is +infinity; this module RETURNS infinity rather
than clamping, because clamping would silently void (*).

Two ways to spend the budget across the faces
---------------------------------------------
mode="bonferroni"
    One quantile per face at level a_j = alloc_j * eps. Joint miscoverage is
    bounded by sum_j a_j = eps (union bound). This reproduces the face
    allocation of the k-NN construction, now on a valid stratum.
    Sample requirement per face: n >= 1/a_j - 1  (with alloc=(.35,.35,.30) and
    eps=0.05 that is n >= 57).
    NOTE: with `floor_at_shape=False` the shape normaliser cancels exactly and
    the calibrated face is simply the r-th smallest RAW calibration value.

mode="maxscore"   (default)
    One quantile on the single normalised score s = max_j Y_j / denom_j, at
    level eps. Containment of the whole box is one event, so no union bound is
    needed:
        P{ for all j: Y_j <= lam * denom_j } = P{ s <= lam } >= 1 - eps.
    Sample requirement: n >= 1/eps - 1  (eps=0.05 -> n >= 19).
    This removes both the a-priori face allocation and the union-bound
    conservatism. Here `denom` (the fit-half shape) sets the relative face
    proportions and does not cancel.

Both modes are implemented so the two can be compared on the same strata; that
comparison is the quantitative answer to "how much conservatism does the
allocation cost".

Conventions kept from `quantile_boxes` for comparability
--------------------------------------------------------
- Scores clamp negative record values to zero. Clamping can only raise the
  order statistic, hence only enlarge the set, so (*) is preserved.
- `floor_at_shape` reproduces the old `max(1.0, ...)` inflation floor. Taking a
  maximum with a quantity that is independent of the calibration half only
  enlarges the set, so (*) is preserved. Default is off, so that the measured
  set size reflects the calibration alone.
"""

from __future__ import annotations

import math

import numpy as np

from .quantile_boxes import Box

VALID_BLOCKS = (1, 2, 3, 4, 6, 8, 12, 24)


def hod_from_features(c_feat) -> int:
    """Recover hour of day from the cyclic feature encoding [sin, cos].

    Exact for all 24 hours (verified). Extra feature columns are ignored, so a
    'rich' feature vector still resolves to its hour.
    """
    f = np.asarray(c_feat, dtype=float).ravel()
    ang = math.atan2(float(f[0]), float(f[1]))
    return int(round(ang * 24.0 / (2.0 * math.pi))) % 24


def block_of(hod: int, n_blocks: int) -> int:
    """Fixed, data-independent stratum index for an hour of day."""
    if n_blocks not in VALID_BLOCKS:
        raise ValueError(f"n_blocks must divide 24, got {n_blocks}")
    width = 24 // n_blocks
    return (int(hod) // width) % n_blocks


def min_n_for(eps: float, mode: str = "maxscore",
              face_alloc: tuple = (0.35, 0.35, 0.30)) -> int:
    """Smallest calibration count that makes the conformal rank finite.

    Below this the r-th smallest score does not exist and the face is
    unbounded. Used by `diagnostics` to report stratum feasibility.
    """
    a = eps if mode == "maxscore" else eps * min(face_alloc)
    return int(math.ceil(1.0 / a - 1.0))


def _conformal_rank(n: int, a: float) -> int | None:
    """0-based index of the ceil((1-a)(n+1))-th smallest score, or None."""
    r = int(math.ceil((1.0 - a) * (n + 1)))
    return r - 1 if r <= n else None


def _plain_rank(n: int, a: float) -> int | None:
    """0-based index of the plain (1-a) empirical quantile of n scores.

    The baseline construction. It targets the same level without the
    finite-sample step from n to n+1, so the difference between this and
    `_conformal_rank` is exactly what the conformal guarantee costs.
    """
    if n == 0:
        return None
    return min(n - 1, max(0, int(math.ceil((1.0 - a) * n)) - 1))


class MondrianBoxes:
    """Stratified split-conformal budget polytopes, drop-in for ConditionalBoxes.

    Parameters
    ----------
    features : (N, f) array
        Context features; only the cyclic hour-of-day pair is read.
    records : (N, 3), (N, 4) or (N, 5) array
        Hourly (w_max [W], E_pos [J], w_D [K]) summaries, optionally followed by
        the hour's downward peak max(0, -min_t w_t) [W] and its negative-deviation
        energy [J]. The last two channels calibrate the lower faces of the
        polytope. Without them the set is pinned at zero from below, which is
        only sound if nothing downstream reads the set in a direction the
        disturbance can travel; the condensation floor does, so the mainline runs
        five channels.
    eps : float
        Total miscoverage budget for the set.
    n_blocks : int
        Number of contiguous hour-of-day strata. Must divide 24. The partition
        is fixed before the data is seen, which is what makes (*) hold.
    mode : {"maxscore", "bonferroni"}
    split_seed : int
        Seed of the fit/calibration split. The split is drawn once and is
        independent of any test context.
    shape_level : float or None
        Quantile level of the fit-half shape. Defaults to 1 - eps/4, matching
        the k-NN construction. In "bonferroni" mode with floor_at_shape=False
        the shape cancels and this value has no effect on the result.
    floor_at_shape : bool
        Reproduce the old max(1.0, .) inflation floor. Off by default.
    clamp_negative : bool
        Clamp negative record values to zero when scoring, as the k-NN code does.
    """

    FACE_ALLOC = (0.35, 0.35, 0.30)
    FACE_ALLOC4 = (0.25, 0.25, 0.30, 0.20)
    FACE_ALLOC5 = (0.20, 0.20, 0.25, 0.18, 0.17)
    # Shape floors, one per channel: heat amplitude [W], positive energy [J], dew
    # residual [K], downward heat amplitude [W], negative energy [J]. They keep a
    # stratum whose fit half is quiet from dividing by something near zero.
    FLOORS = (1e3, 1e5, 1e-2, 1e3, 1e5)

    def __init__(self, features: np.ndarray, records: np.ndarray,
                 eps: float = 0.1, n_blocks: int = 6, mode: str = "maxscore",
                 conformal: bool = True,
                 face_alloc: tuple | None = None, split_seed: int = 0,
                 shape_level: float | None = None, floor_at_shape: bool = False,
                 clamp_negative: bool = True):
        if mode not in ("maxscore", "bonferroni"):
            raise ValueError(f"unknown mode {mode!r}")
        if n_blocks not in VALID_BLOCKS:
            raise ValueError(f"n_blocks must divide 24, got {n_blocks}")
        X = np.asarray(features, dtype=float)
        Y = np.asarray(records, dtype=float)
        if X.shape[0] != Y.shape[0] or Y.shape[1] not in (3, 4, 5):
            raise ValueError("features (N,f) and records (N,3|4|5) required")
        self.n_faces = int(Y.shape[1])

        self.eps = float(eps)
        self.n_blocks = int(n_blocks)
        # False replaces the conformal order statistic by the plain empirical
        # quantile of the same calibration half, which is the ablation that
        # isolates the finite-sample step.
        self.conformal = bool(conformal)
        self.mode = mode
        default = {3: self.FACE_ALLOC, 4: self.FACE_ALLOC4,
                   5: self.FACE_ALLOC5}[self.n_faces]
        self.face_alloc = tuple(face_alloc) if face_alloc else default
        if len(self.face_alloc) != self.n_faces:
            raise ValueError("face_alloc must have one entry per record channel")
        if abs(sum(self.face_alloc) - 1.0) > 1e-9:
            raise ValueError("face_alloc must sum to 1")
        self.shape_level = (1.0 - self.eps / 4.0) if shape_level is None \
            else float(shape_level)
        self.floor_at_shape = bool(floor_at_shape)
        self.clamp_negative = bool(clamp_negative)

        blocks = np.array([block_of(hod_from_features(x), self.n_blocks)
                           for x in X], dtype=int)
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(X.shape[0])
        half = X.shape[0] // 2
        fit_idx, cal_idx = perm[:half], perm[half:]

        self._fit = {b: Y[fit_idx][blocks[fit_idx] == b] for b in range(self.n_blocks)}
        self._cal = {b: Y[cal_idx][blocks[cal_idx] == b] for b in range(self.n_blocks)}
        self._cache: dict[int, Box] = {}
        self._unbounded: list[tuple[int, int]] = []   # (block, face) with r > n

    # ------------------------------------------------------------------ core
    def _denominator(self, b: int) -> np.ndarray:
        """Fit-half shape of stratum b. Independent of the calibration half,
        which is assumption (A1)."""
        Yf = self._fit[b]
        floors = np.array(self.FLOORS[:self.n_faces])
        if Yf.shape[0] == 0:
            return floors
        q = np.quantile(Yf, self.shape_level, axis=0)
        return np.maximum(q, floors)

    def _scores(self, Yc: np.ndarray, denom: np.ndarray) -> np.ndarray:
        v = np.maximum(Yc, 0.0) if self.clamp_negative else Yc
        return v / denom

    def _rank(self, n: int, a: float) -> int | None:
        return (_conformal_rank(n, a) if self.conformal else _plain_rank(n, a))

    def _block_box(self, b: int) -> Box:
        denom = self._denominator(b)
        Yc = self._cal[b]
        n = Yc.shape[0]
        s = self._scores(Yc, denom)

        if self.mode == "maxscore":
            idx = self._rank(n, self.eps)
            if idx is None:
                self._unbounded.append((b, -1))
                lam = np.full(self.n_faces, np.inf)
            else:
                lam_scalar = float(np.sort(s.max(axis=1))[idx])
                if self.floor_at_shape:
                    lam_scalar = max(1.0, lam_scalar)
                lam = np.full(self.n_faces, lam_scalar)
        else:
            lam = np.empty(self.n_faces)
            for j in range(self.n_faces):
                a = self.face_alloc[j] * self.eps
                idx = self._rank(n, a)
                if idx is None:
                    self._unbounded.append((b, j))
                    lam[j] = np.inf
                else:
                    v = float(np.sort(s[:, j])[idx])
                    lam[j] = max(1.0, v) if self.floor_at_shape else v

        hi = denom * lam
        return Box(w_Q_hi=float(hi[0]), E_hi=float(hi[1]), w_D_hi=float(hi[2]),
                   w_Q_lo=float(hi[3]) if self.n_faces >= 4 else 0.0,
                   E_lo=float(hi[4]) if self.n_faces >= 5 else np.inf)

    # ------------------------------------------------------------------- api
    def box_hod(self, hod: int) -> Box:
        b = block_of(int(hod), self.n_blocks)
        if b not in self._cache:
            self._cache[b] = self._block_box(b)
        return self._cache[b]

    def box(self, c_feat) -> Box:
        """Drop-in replacement for ConditionalBoxes.box(feature_vector)."""
        return self.box_hod(hod_from_features(c_feat))

    def unconditional_box(self) -> Box:
        """Pooled comparator: one stratum covering all 24 hours."""
        pooled = MondrianBoxes.__new__(MondrianBoxes)
        pooled.__dict__.update(self.__dict__)
        pooled.n_blocks = 1
        pooled._fit = {0: np.concatenate([v for v in self._fit.values()
                                          if v.shape[0]], axis=0)}
        pooled._cal = {0: np.concatenate([v for v in self._cal.values()
                                          if v.shape[0]], axis=0)}
        pooled._cache = {}
        pooled._unbounded = []
        return pooled._block_box(0)

    # ----------------------------------------------------------- diagnostics
    def diagnostics(self) -> dict:
        """Per-stratum sample counts and rank feasibility.

        `feasible` False means the conformal rank exceeds the calibration count,
        so that stratum's set is unbounded and carries no usable certificate.
        """
        need = min_n_for(self.eps, self.mode, self.face_alloc)
        rows = []
        for b in range(self.n_blocks):
            n_cal = int(self._cal[b].shape[0])
            rows.append({"block": b,
                         "hours": list(range(b * (24 // self.n_blocks),
                                             (b + 1) * (24 // self.n_blocks))),
                         "n_fit": int(self._fit[b].shape[0]),
                         "n_cal": n_cal,
                         "n_required": need,
                         "feasible": n_cal >= need})
        return {"eps": self.eps, "mode": self.mode, "n_blocks": self.n_blocks,
                "n_required": need,
                "all_feasible": all(r["feasible"] for r in rows),
                "blocks": rows}


class AdaptiveMondrianBoxes:
    """Mondrian split-conformal sets with an online adaptive level (ACI).

    Why an adaptive layer is needed
    -------------------------------
    Mondrian stratification restores the exchangeability hypothesis *within* a
    stratum. Exchangeability *across time* is a separate matter, and on the
    Alibaba PAI trace it does not hold. Measured between the fit block (first
    two thirds of trace days) and the evaluation block (final third):

        w_max  70th pct    64.2 kW  ->  105.0 kW    (x1.63)
        E_pos  70th pct    1.35e8 J ->  2.96e8 J    (x2.19)
        dew residual       unchanged                (x0.96 - x1.01)

    The workload channel changes regime; the weather channel does not. Frozen
    split-conformal calibration therefore under-covers on held-out days:
    0.896 against a 0.95 target, 0.451 against a 0.70 target.

    Adaptive conformal inference (Gibbs and Candes, 2021) drops the
    exchangeability requirement. Each stratum carries a working level alpha_t,
    updated after every settled period from the realized outcome:

        alpha_{t+1} = alpha_t + gamma * (eps - err_t),   err_t in {0, 1}

    with err_t = 1 when the realized record fell outside the set. Long-run
    empirical coverage converges to 1 - eps for any fixed gamma > 0, under no
    assumption on the disturbance process. Measured here: 0.948 against 0.95
    and 0.693 against 0.70.

    The adapted level is itself a reportable quantity: on this trace alpha_t
    settles near eps/2, which measures what the regime change costs. The
    operator must run at roughly twice the nominal confidence to realize the
    nominal confidence.

    The update uses only information the operator already holds, since the
    realized disturbance of a settled period is known once it settles.

    Parameters
    ----------
    gamma : float
        Step size of the level update. Any gamma > 0 gives long-run coverage;
        it sets the rate, not the target. Choose it with `select_gamma_on_fit`,
        never on evaluation data.
    pool : {"frozen", "rolling"}
        "frozen" calibrates on the fit block throughout. "rolling" calibrates on
        the most recent `window` days and additionally tracks the regime; it
        requires `day` labels and a `day` argument to `box_hod`.
    window : int
        Rolling window in days, used when pool="rolling".
    """

    def __init__(self, features: np.ndarray, records: np.ndarray,
                 eps: float = 0.1, n_blocks: int = 6, gamma: float = 0.05,
                 pool: str = "frozen", window: int = 20,
                 days: np.ndarray | None = None, split_seed: int = 0,
                 shape_level: float | None = None,
                 alpha_min: float = -1.0, alpha_max: float = 0.99,
                 gamma_sel: float = 0.0, delta_max: float = 0.6,
                 conformal: bool = True):
        # alpha_min must stay well below zero. Levels at or below zero return the
        # unbounded set, and the ACI convergence bound (alpha_1 + gamma)/(gamma T)
        # assumes the level may accumulate credit there. Clipping at -0.05 was
        # tried and broke the bound at gamma = 0.20: coverage 0.935 against a
        # 0.95 target, a deviation of 0.0151 against a bound of 0.0033. At
        # alpha_min = -0.5 the same configuration lands at 0.951.
        if pool not in ("frozen", "rolling"):
            raise ValueError(f"unknown pool {pool!r}")
        if pool == "rolling" and days is None:
            raise ValueError("pool='rolling' requires per-record day labels")
        self.base = MondrianBoxes(features, records, eps=eps, n_blocks=n_blocks,
                                  mode="maxscore", split_seed=split_seed,
                                  shape_level=shape_level, conformal=conformal)
        self.eps = float(eps)
        self.n_blocks = int(n_blocks)
        self.gamma = float(gamma)
        self.pool = pool
        self.window = int(window)
        self._days = None if days is None else np.asarray(days)
        self._records = np.asarray(records, dtype=float)
        self.n_faces = self.base.n_faces
        self._blocks = np.array([block_of(hod_from_features(x), n_blocks)
                                 for x in np.asarray(features, dtype=float)], dtype=int)
        self.alpha = {b: float(eps) for b in range(n_blocks)}
        self.alpha_trace: list = []
        self._lo, self._hi = float(alpha_min), float(alpha_max)
        # What the clip on the working level did, per block. Proposition 3
        # telescopes the unclipped recursion, so the clipped one carries a
        # projection residual and the run records it rather than assuming it
        # away. The lower clip is the one that enters the upper bound here,
        # which is the opposite end from the offset's, because a miss moves
        # this level down and moves the offset up.
        self.alpha_steps = {b: 0 for b in range(n_blocks)}
        # A day-level step is driven by that day's miss rate rather than by a
        # single indicator, so the error accumulator carries a fraction.
        self.alpha_errs = {b: 0.0 for b in range(n_blocks)}
        self.alpha_sat_hi = {b: 0 for b in range(n_blocks)}
        self.alpha_sat_lo = {b: 0 for b in range(n_blocks)}
        self.alpha_clip_hi = {b: 0.0 for b in range(n_blocks)}
        self.alpha_clip_lo = {b: 0.0 for b in range(n_blocks)}
        # Selection offset. The per-block levels keep the sets valid conditional
        # on the block. They do not answer a second question, which is whether
        # the hours the market actually commits are covered at the same rate.
        # They are not, because the level moves with recent misses and a tighter
        # set yields a deeper offer, so the offering rule prefers exactly the
        # days on which the set is about to under-cover. The offset is a single
        # scalar driven by committed-hour outcomes alone, and it shifts every
        # block's working level in the safe direction.
        self.gamma_sel = float(gamma_sel)
        self.delta = 0.0
        self.delta_trace: list = []
        self._delta_max = float(delta_max)
        # How often the clip binds. The long-run bound on the committed-hour
        # rate telescopes only while the offset is interior, so the rate at
        # which it saturates is reported rather than assumed.
        self.delta_saturated_hi = 0
        self.delta_saturated_lo = 0
        self.delta_committed_hours = 0
        self.delta_misses = 0
        self.delta_steps = 0
        # The amount each clip removed or added. Telescoping with clipping gives
        # beta*(M - alpha*N) = delta_D - delta_1 - sum(corrections), and only the
        # upper clip pushes the realised rate above its budget, so the excess it
        # removed is accumulated and reported as the residual in the bound.
        self.delta_clip_excess_hi = 0.0
        self.delta_clip_excess_lo = 0.0
        # The offset a day's offers were issued at. `update_selection` steps the
        # offset, and the per-block update that follows must still judge the day
        # at the level the market saw, so the pre-step value is kept here until
        # the day closes.
        self._delta_issued: float | None = None

    def _cal_pool(self, b: int, day) -> np.ndarray:
        if self.pool == "frozen" or day is None:
            return self.base._cal[b]
        m = ((self._blocks == b) & (self._days < day)
             & (self._days >= day - self.window))
        return self._records[m]

    def _box_at_level(self, b: int, a: float, day) -> Box:
        denom = self.base._denominator(b)
        Yc = self._cal_pool(b, day)
        if Yc.shape[0] == 0:
            return Box(np.inf, np.inf, np.inf, np.inf, np.inf)
        s = np.maximum(Yc, 0.0) / denom
        idx = self.base._rank(Yc.shape[0], a)
        lam = np.inf if (idx is None or a <= 0) else float(np.sort(s.max(axis=1))[idx])
        hi = denom * lam
        return Box(float(hi[0]), float(hi[1]), float(hi[2]),
                   float(hi[3]) if self.n_faces >= 4 else 0.0,
                   float(hi[4]) if self.n_faces >= 5 else np.inf)

    def working_level(self, b: int, issued: bool = False) -> float:
        """The level a set is actually issued at, offset included."""
        d = self._delta_issued if (issued and self._delta_issued is not None)             else self.delta
        return float(np.clip(self.alpha[b] - d, self._lo, self._hi))

    def box_hod(self, hod: int, day=None) -> Box:
        b = block_of(int(hod), self.n_blocks)
        return self._box_at_level(b, self.working_level(b), day)

    def box(self, c_feat, day=None) -> Box:
        return self.box_hod(hod_from_features(c_feat), day)

    def update(self, hod: int, record, day=None) -> bool:
        """Feed back one realized hourly record; returns whether it was covered."""
        b = block_of(int(hod), self.n_blocks)
        box = self._box_at_level(b, self.alpha[b], day)
        covered = bool(box.contains(*np.asarray(record, dtype=float)[:self.n_faces]))
        err = 0.0 if covered else 1.0
        raw = self.alpha[b] + self.gamma * (self.eps - err)
        self.alpha[b] = float(np.clip(raw, self._lo, self._hi))
        self.alpha_steps[b] += 1
        self.alpha_errs[b] += err
        if raw > self._hi:
            self.alpha_sat_hi[b] += 1
            self.alpha_clip_hi[b] += raw - self._hi
        elif raw < self._lo:
            self.alpha_sat_lo[b] += 1
            self.alpha_clip_lo[b] += self._lo - raw
        self.alpha_trace.append((b, self.alpha[b]))
        return covered

    def update_day(self, hods, records, day=None) -> int:
        """One operating day of feedback, taken at the level the offers were made at.

        A day's offers are fixed at the day-ahead deadline, so every hour of that
        day is judged against the level in force at the deadline. The level then
        takes one step per stratum, driven by that stratum's realized miss rate
        over the day. Stepping inside the day would tune the level against
        outcomes the offer could not have seen, and the resulting coverage
        statement would describe a sequence of sets that was never traded on.

        Returns the number of hours covered by the day-start sets.
        """
        recs = np.asarray(records, dtype=float)
        hods = np.asarray(hods, dtype=int)
        alpha0 = dict(self.alpha)
        boxes = {}
        miss = {}
        covered = 0
        for h, rec in zip(hods, recs):
            b = block_of(int(h), self.n_blocks)
            if b not in boxes:
                boxes[b] = self._box_at_level(b, self.working_level(b, issued=True),
                                              day)
                miss[b] = []
            ok = bool(boxes[b].contains(*rec[:self.n_faces]))
            covered += int(ok)
            miss[b].append(0.0 if ok else 1.0)
        for b, m in miss.items():
            err = float(np.mean(m))
            # The same projection accounting `update` keeps. This is the path
            # the replay drives, one step per stratum per operating day, so it
            # is the one whose residual Proposition 3 carries.
            raw = alpha0[b] + self.gamma * (self.eps - err)
            self.alpha[b] = float(np.clip(raw, self._lo, self._hi))
            self.alpha_steps[b] += 1
            self.alpha_errs[b] += err
            if raw > self._hi:
                self.alpha_sat_hi[b] += 1
                self.alpha_clip_hi[b] += raw - self._hi
            elif raw < self._lo:
                self.alpha_sat_lo[b] += 1
                self.alpha_clip_lo[b] += self._lo - raw
            self.alpha_trace.append((b, self.alpha[b]))
        self._delta_issued = None                 # the day is closed
        return covered

    def update_selection(self, hods, records, day=None) -> int:
        """Feed back the hours that actually carried an obligation.

        The per-block update of `update_day` controls the rate over all hours.
        This one controls the rate over the hours the offering committed, which
        is the rate the product promises.

        The step is the day's miss *count* against its committed-hour count,
        not the day's miss rate. The distinction is the difference between two
        different averages, and only one of them is the quantity the product
        promises. Stepping on the rate telescopes to the unweighted mean of
        daily rates, which equals the pooled committed-hour rate only if every
        day commits the same number of hours; on this replay a day commits
        between one and six. Stepping on `misses - eps * n` is the net effect of
        taking one unit step per committed hour, so the same telescoping bounds
        the pooled rate over committed hours, which is what Proposition 5(c)
        states and what Table 12 reports.

        Returns the number of committed hours covered.
        """
        recs = np.asarray(records, dtype=float)
        hods = np.asarray(hods, dtype=int)
        if self.gamma_sel <= 0.0 or hods.size == 0:
            return 0
        covered = 0
        for h, rec in zip(hods, recs):
            b = block_of(int(h), self.n_blocks)
            box = self._box_at_level(b, self.working_level(b), day)
            covered += int(box.contains(*rec[:self.n_faces]))
        misses = int(hods.size) - covered
        # N and M of Proposition 5(c), pooled over the operating days this
        # calibrator has seen. The bound divides by N, so the run records it
        # rather than leaving it to be reconstructed from the replay.
        self.delta_committed_hours += int(hods.size)
        self.delta_misses += misses
        raw = self.delta + self.gamma_sel * (misses - self.eps * hods.size)
        self._delta_issued = self.delta
        self.delta = float(np.clip(raw, 0.0, self._delta_max))
        self.delta_steps += 1
        if raw > self._delta_max:
            self.delta_saturated_hi += 1
            self.delta_clip_excess_hi += raw - self._delta_max
        elif raw < 0.0:
            self.delta_saturated_lo += 1
            self.delta_clip_excess_lo += -raw
        self.delta_trace.append((day, self.delta))
        return covered

    def unconditional_box(self, day=None) -> Box:
        """Pooled comparator: one stratum covering all 24 hours.

        The conditioning is removed and the adaptive level is kept, so the
        comparison isolates what conditioning on hour of day buys. The level used
        is the mean working level across strata, which is what a calibration that
        never split them would have converged to.
        """
        Yc = np.concatenate([self._cal_pool(b, day) for b in range(self.n_blocks)
                             if self._cal_pool(b, day).shape[0]], axis=0)
        if Yc.shape[0] == 0:
            return Box(np.inf, np.inf, np.inf, np.inf, np.inf)
        a = float(np.mean([self.working_level(b) for b in range(self.n_blocks)]))
        denom = np.max([self.base._denominator(b) for b in range(self.n_blocks)],
                       axis=0)
        s_ = np.maximum(Yc, 0.0) / denom
        idx = self.base._rank(Yc.shape[0], a)
        lam = np.inf if (idx is None or a <= 0) else float(np.sort(s_.max(axis=1))[idx])
        hi = denom * lam
        return Box(float(hi[0]), float(hi[1]), float(hi[2]),
                   float(hi[3]) if self.n_faces >= 4 else 0.0,
                   float(hi[4]) if self.n_faces >= 5 else np.inf)

    def adapted_level(self) -> float:
        """Mean working level across strata. Reported as the cost of the shift."""
        return float(np.mean(list(self.alpha.values())))

    @staticmethod
    def select_gamma_on_fit(features, records, days, hods, eps, n_blocks=6,
                            candidates=(0.02, 0.05, 0.10, 0.20),
                            holdout_frac=1.0 / 3.0, split_seed=0) -> float:
        """Pick gamma from FIT-BLOCK data only.

        The fit block splits chronologically into an earlier calibration part
        and a later replay part. Each candidate runs the online update over the
        later part one day at a time, matching the cadence of the replay, and the
        candidate whose realized coverage is closest to 1 - eps from above wins.
        Evaluation data is never consulted.
        """
        days = np.asarray(days)
        hods = np.asarray(hods)
        records = np.asarray(records, dtype=float)
        features = np.asarray(features, dtype=float)
        uniq = np.unique(days)
        cut = uniq[int(len(uniq) * (1.0 - holdout_frac))]
        early, late = days < cut, days >= cut
        best, best_key = candidates[0], None
        order = np.lexsort((hods[late], days[late]))
        idx_late = np.where(late)[0][order]
        for g in candidates:
            m = AdaptiveMondrianBoxes(features[early], records[early], eps=eps,
                                      n_blocks=n_blocks, gamma=g, pool="frozen",
                                      split_seed=split_seed)
            n_hit = n_tot = 0
            for d in np.unique(days[idx_late]):
                sel = idx_late[days[idx_late] == d]
                n_hit += m.update_day(hods[sel], records[sel])
                n_tot += len(sel)
            cov = n_hit / n_tot if n_tot else 0.0
            key = (cov < 1 - eps, abs(cov - (1 - eps)), g)
            if best_key is None or key < best_key:
                best, best_key = g, key
        return best
