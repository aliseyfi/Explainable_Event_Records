"""Statistics of Chapters 3 and 4: Wilson intervals, exact sign test, the 45 to 55% equivalence band, kappa."""
import math
from scipy.stats import binomtest

Z = 1.96
BAND = (0.45, 0.55)


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def sign_test(b, c):
    """Exact two-sided sign test on discordant pairs (b: only one way, c: only the other)."""
    return binomtest(b, b + c, 0.5).pvalue if b + c else float("nan")


def inside_band(lo, hi, band=BAND):
    return lo >= band[0] and hi <= band[1]


def kappa(a, b):
    """Cohen's kappa for two lists of binary labels."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in pairs) / n
    pa, pb = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def pct(k, n):
    return 100 * k / n if n else float("nan")


def fmt_rate(k, n):
    if not n:
        return "", ""
    lo, hi = wilson(k, n)
    return f"{pct(k, n):.1f}", f"{100*lo:.1f} to {100*hi:.1f}"


def fmt_p(p):
    if p != p:
        return ""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def test_vs_half(k, n):
    """Exact two-sided binomial test of k of n non-tie preferences against 50%."""
    return binomtest(k, n, 0.5).pvalue if n else float("nan")


def ties_as_half(first, ties, pairs):
    return (first + ties / 2) / pairs if pairs else float("nan")


def cluster_bootstrap(counts, n_boot=10000, seed=1, diffs=(("D", "S"),)):
    """Paired percentile bootstrap over articles for the grounding rate (Section 4.4).

    counts: {model: {article_id: (supported, event_stating)}} on the same articles for every model.
    Each resample draws whole articles with replacement, the same draw for all models, and computes total
    supported over total event-stating sentences. Returns {model: (lo, hi)} and {(a, b): (diff, lo, hi)}.
    """
    import numpy as np
    models = sorted(counts)
    ids = sorted(set.intersection(*(set(counts[m]) for m in models)))
    sup = np.array([[counts[m][a][0] for a in ids] for m in models], dtype=float)
    es = np.array([[counts[m][a][1] for a in ids] for m in models], dtype=float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = sup[:, draw].sum(axis=2) / es[:, draw].sum(axis=2)      # models x n_boot
    ci = {m: tuple(np.nanpercentile(rates[i], [2.5, 97.5])) for i, m in enumerate(models)}
    point = {m: sup[i].sum() / es[i].sum() for i, m in enumerate(models)}
    out = {}
    for a, b in diffs:
        if a in models and b in models:
            d = rates[models.index(a)] - rates[models.index(b)]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            out[(a, b)] = (point[a] - point[b], lo, hi)
    return ci, out
