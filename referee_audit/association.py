import numpy as np


def count_term(z):
    """Return sum(n log2 n) / N. Marginal terms cancel in the permutation contrast."""
    z = np.sort(z)
    c = np.diff(np.r_[0, np.flatnonzero(z[:-1] != z[1:]) + 1, len(z)])
    return (c * np.log2(c)).sum() / len(z)


def join_edges(t, rng):
    """Relink incoming and outgoing edges within each middle label and position."""
    z = t.copy()
    for i in range(1, t.shape[1] - 1):
        target = z[:, i].argsort(kind="stable")
        source = rng.permutation(len(t))
        source = source[t[source, i].argsort(kind="stable")]
        z[target, i + 1] = t[source, i + 1]
    return z


def pooled(t, d):
    x, y = t[:, :-d].ravel(), t[:, d:].ravel()
    return count_term(x * 10000 + y)
