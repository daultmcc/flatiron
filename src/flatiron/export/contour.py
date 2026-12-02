"""The relative loudness contour D = L − E of both ears, for an EQ host to draw
(DESIGN.md, "Export formats", TinCan contours).

Pipeline step 1 only: no baseline, features or filters, and no checkpoint
filters (the host draws the contour under its own presets). Each ear's level
is set so the two differ by c_p, the whole contours' balance over the
reference range (0 where the fit has none), and the common level is removed.
"""

from dataclasses import dataclass

import numpy as np

from flatiron.fit.pipeline import ear_input
from flatiron.model.grid import interp_matrix, log_grid
from flatiron.session.cross import cross_range

EARS = ("L", "R")


@dataclass
class Contour:
    freq: np.ndarray  # Hz, both ears
    D: dict[str, np.ndarray]  # dB
    sd: dict[str, np.ndarray]  # dB
    balance: tuple[float, float] | None  # c_p and its SD, or None (the gauge: equal means)


def _union(grids: list[np.ndarray], lo: float, hi: float) -> np.ndarray:
    """Every ear's grid points within [lo, hi], merged (points within 1e-6 relative are one)."""
    pts = np.sort(np.concatenate([g[(g >= lo * (1 - 1e-9)) & (g <= hi * (1 + 1e-9))] for g in grids]))
    keep = np.concatenate([[True], np.diff(np.log(pts)) > 1e-6])
    return pts[keep]


def relative_contour(pf) -> Contour:
    """D for both ears of a ProfileFit, on one grid: the union of the ears' grid
    points over the range both measured, clipped to what the reference covers."""
    if set(pf.fits) != set(EARS):
        raise ValueError("a contour export needs both ears fitted")
    st, ears = pf.correction.settings, pf.correction.ears
    inputs = {e: ear_input(pf.fits[e], st, ears[e].consensus, None, ears[e].anchor) for e in EARS}
    grids = [pf.fits[e].grid for e in EARS]
    lo, hi = max(float(g[0]) for g in grids), min(float(g[-1]) for g in grids)
    for e in EARS:
        c = ears[e].consensus
        if c is not None:
            lo, hi = max(lo, float(c.grid[0])), min(hi, float(c.grid[-1]))
    if lo >= hi:
        raise ValueError("the ears (and the reference) have no range in common")
    freq = _union(grids, lo, hi)

    info = pf.fits["L"].interaural
    ref = tuple(info["ref_hz"]) if info else cross_range((lo, hi))
    balance = (float(info["c_db"]), float(info["c_sd"])) if info else None
    c = balance[0] if balance else 0.0
    D, sd = {}, {}
    for e, sign in zip(EARS, (0.5, -0.5)):
        g = pf.fits[e].grid
        m = interp_matrix(g, log_grid(*ref)).mean(axis=0)  # as c_p averages the contour
        P = np.eye(g.size) - np.outer(np.ones(g.size), m)  # its mean over the reference range removed
        A = interp_matrix(g, freq) @ P
        D[e] = A @ inputs[e].D + sign * c
        sd[e] = np.sqrt(np.clip(np.diag(A @ inputs[e].cov_D @ A.T), 0.0, None))
    w = np.gradient(np.log2(freq))
    common = float(sum(w @ D[e] for e in EARS) / (2 * w.sum()))  # equal weight per octave
    return Contour(freq, {e: D[e] - common for e in EARS}, sd, balance)
