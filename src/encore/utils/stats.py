"""Small statistics/reproducibility helpers (D-046)."""

from __future__ import annotations

import zlib

from scipy.stats import beta


def stable_seed(*parts) -> int:
    """Deterministic cross-process seed from arbitrary parts.

    Python's built-in hash() is salted per process (PYTHONHASHSEED), which silently
    made every experiment that seeded with hash((date, seed)) non-reproducible across
    runs — caught in the pre-paper audit (D-046). CRC32 is stable everywhere.
    """
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact binomial CI for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def cluster_bootstrap_ci(failures, clusters, conf: float = 0.95,
                         n_boot: int = 20000, seed: int = 0) -> tuple[float, float]:
    """Confidence interval for a failure rate whose observations come in clusters.

    `failures` is one 0/1 outcome per observation and `clusters` the label of the
    independent unit each observation belongs to. The replay resamples a small
    pool of real trace days, so two obligations that drew the same trace day are
    not two draws from the disturbance process. Clopper-Pearson over the
    obligation count treats them as if they were and therefore reports an
    interval narrower than the evidence supports.

    The interval below resamples whole clusters with replacement, which is the
    standard nonparametric block bootstrap for clustered binary data. It widens
    with the number of clusters rather than the number of observations, so it
    answers the question the certificate poses: how much independent evidence is
    there, not how many times was it replayed.

    A percentile interval cannot reach above the largest resampled rate, so when
    every observation succeeded the upper limit is reported through the same
    rule-of-three the exact interval uses on the cluster count. That keeps the
    zero-failure case honest instead of returning a point at zero.
    """
    import numpy as np

    f = np.asarray(failures, dtype=float)
    c = np.asarray(clusters)
    if f.size == 0:
        return (0.0, 1.0)
    labels, inv = np.unique(c, return_inverse=True)
    m = labels.size
    per = [f[inv == i] for i in range(m)]
    k_of = np.array([x.sum() for x in per])
    n_of = np.array([x.size for x in per])
    if k_of.sum() == 0:
        return (0.0, float(clopper_pearson(0, m, conf)[1]))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, m, size=(n_boot, m))
    rates = k_of[pick].sum(axis=1) / np.maximum(n_of[pick].sum(axis=1), 1)
    lo, hi = np.quantile(rates, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    return (float(lo), float(hi))
