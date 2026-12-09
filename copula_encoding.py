"""
copula_encoding.py -- parameter-free, bounded, injective angle encoding for quantum feature maps.

    theta = scale * (2u - 1),  scale = pi/4  ->  |theta| <= pi/4,  every |dtheta| <= pi/2

    u inside the baseline range [v_min, v_max]:
        baseline empirical CDF (mid-ranks for ties, linear between order statistics),
        rescaled to [d/2, 1 - d/2], where d = tail_reserve
    u outside that range (values the baseline never produced):
        upper: u = 1 - (d/2) * exp(-(x - v_max) / s)
        lower: u =     (d/2) * exp(-(v_min - x) / s)
        s = IQR / 1.349 of the baseline (a fixed rule, never tuned)

Fit on baseline (normal) fit windows only. There is no bandwidth, so nothing is selected.
"""

import numpy as np


class CopulaAngleEncoder:
    def __init__(self, scale=np.pi / 4, tail_reserve=0.2):
        if not 0.0 < scale <= np.pi / 4:
            raise ValueError("scale must lie in (0, pi/4] so that every |dtheta| <= pi/2")
        if not 0.0 <= tail_reserve < 1.0:
            raise ValueError("tail_reserve must lie in [0, 1)")
        self.scale = float(scale)
        self.tail_reserve = float(tail_reserve)

    def fit(self, G_fit):
        G_fit = np.asarray(G_fit, dtype=np.float64)
        if G_fit.ndim != 2 or len(G_fit) < 2 or not np.isfinite(G_fit).all():
            raise ValueError("G_fit must be a finite (n_windows >= 2, n_nodes) array")
        n = len(G_fit)
        self.nodes_ = []
        for j in range(G_fit.shape[1]):
            col = G_fit[:, j]
            v, counts = np.unique(col, return_counts=True)
            first = np.concatenate(([0], np.cumsum(counts)[:-1]))
            p = (first + (counts + 1) / 2.0) / (n + 1)       # mean plotting position per unique value
            q75, q25 = np.percentile(col, [75, 25])
            s = (q75 - q25) / 1.349
            if not s > 0:
                s = col.std()
            if not s > 0:
                s = 1.0
            self.nodes_.append((v, p, float(s)))
        self.n_fit_ = n
        return self

    def _u(self, x, v, p, s):
        d = self.tail_reserve
        if len(v) == 1:                                      # constant node: smooth symmetric map around v
            return 0.5 + 0.5 * np.sign(x - v[0]) * (1.0 - np.exp(-np.abs(x - v[0]) / s))
        u = np.empty_like(x)
        lo, hi = x < v[0], x > v[-1]
        mid = ~(lo | hi)
        F = np.interp(x[mid], v, p)
        u[mid] = d / 2 + (1 - d) * (F - p[0]) / (p[-1] - p[0])
        u[hi] = 1.0 - (d / 2) * np.exp(-(x[hi] - v[-1]) / s)
        u[lo] = (d / 2) * np.exp(-(v[0] - x[lo]) / s)
        return u

    def transform(self, G):
        G = np.asarray(G, dtype=np.float64)
        if G.ndim != 2 or G.shape[1] != len(self.nodes_):
            raise ValueError(f"G must be (n_windows, {len(self.nodes_)})")
        if not np.isfinite(G).all():
            raise ValueError("G contains NaN/inf; impute before encoding")
        U = np.column_stack([self._u(G[:, j], *self.nodes_[j]) for j in range(G.shape[1])])
        return self.scale * (2.0 * U - 1.0)

    def fit_transform(self, G_fit):
        return self.fit(G_fit).transform(G_fit)


def copula_angles(G_fit, G, scale=np.pi / 4, tail_reserve=0.2):
    """Functional form: fit on baseline fit windows G_fit, encode G."""
    return CopulaAngleEncoder(scale, tail_reserve).fit(G_fit).transform(G)