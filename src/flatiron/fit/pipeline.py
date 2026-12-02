"""From a perceptual fit to correction filters, per ear (DESIGN.md, "Pipeline").

Every setting here is downstream of the cached perceptual fit, so it can be
changed without new trials.
"""

import hashlib
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.linalg import block_diag

from flatiron.audio.biquad import PeakingFilter
from flatiron.fit.baseline import fit_baseline, fit_shared_baseline, split
from flatiron.fit.decompose import averaged_jacobian, fit_joint_baseline, fit_shared_joint_baseline
from flatiron.fit.consensus import SPLIT_OCT, EarConsensus, SplitConsensus, builtin_broad, ear_reference, shares
from flatiron.fit.features import BROAD, NARROW, Feature, GroupCurve, find_features, seating_step
from flatiron.fit.filters import FilterBounds, FilterFit, fit_filters, preamp_db, response
from flatiron.fit.gap import hats
from flatiron.fit.features import weighted_median
from flatiron.fit.reference import ANCHORED, CONSENSUS_PREFIX, SPEAKER_PREFIX, Anchor, reference
from flatiron.model.grid import (MEASURE_HI, MEASURE_LO, interp_matrix, local_linear_smoother, log_grid,
                                 smoother_matrix)
from flatiron.model.probit import ProbitFit

FINE_STEP_OCT = 1 / 96
MAX_BANDS = 128  # per channel; each exporter refuses more than it can hold
METHODS = ("features", "smooth", "match")
BASELINES = ("robust", "joint")
BASELINE_ERRORS = ("averaged", "local")
# Where a consensus or speaker reference's broad shape comes from: its own
# members' (measured), or a built-in reference's broad part.
REFERENCE_BROADS = ("measured", "diffuse", "free")
# Broad lobes that aren't corrected as a whole are searched for narrow
# features against a local smooth over this width (FWHM, octaves).
INNER_SMOOTH_OCT = 0.5


# The default correction range sits this far inside the measured range, so the
# baseline and taper have room at the edges and the range follows a changed
# measured range unless it's set itself. An explicit one closer than
# CORRECTED_WARN_OCT draws a warning.
CORRECTED_MARGIN_OCT = 0.2
CORRECTED_WARN_OCT = 0.15


def corrected_default(measured: tuple[float, float]) -> tuple[float, float]:
    # Rounded to 3 figures so it reads cleanly: 850 Hz to 15 kHz gives 976 Hz to 13.1 kHz.
    k = 2.0 ** CORRECTED_MARGIN_OCT
    return float(f"{measured[0] * k:.3g}"), float(f"{measured[1] / k:.3g}")


DEFAULT_CORRECTED = corrected_default((MEASURE_LO, MEASURE_HI))


@dataclass(frozen=True)
class CorrectionSettings:
    max_width_oct: float = 1.0  # W: anything broader is left to the user's EQ
    reference: str = "diffuse"  # diffuse | free | none | path to a CSV | consensus:SLUG,SLUG | speaker:SLUG,SLUG
    phon: float = 60.0
    baseline_penalty: float = 0.1  # baseline stiffness (tuned in the simulator; 1e-3 absorbed clustered features)
    # joint: the posterior mean of the tonality under an explicit model of D
    # (fit/decompose.py), which can't tip between two readings the way the
    # robust fit can. robust: the Tukey-weighted spline (pipeline step 2).
    # Only the features method has such a baseline; the others ignore it.
    baseline: str = "joint"
    # One baseline for both ears (DESIGN.md, "Shared baseline"): their broad
    # shape is taken to be the same, each with its own level. False: each ear
    # its own, which also takes up broad differences between the ears. Only
    # the features method has such a baseline.
    shared_baseline: bool = True
    # How the joint baseline's error reaches the residual: through its Jacobian
    # averaged over the data's own error (DESIGN.md, "The joint baseline"), or
    # through the local one at the data (quicker; it overstates or understates
    # where points sit near the edge between tonality and feature).
    baseline_error: str = "averaged"
    k: float = 2.0
    k_broad: float = 2.5
    # Soft rejection: features within this many SDs of k or k_broad are partly
    # corrected instead of kept or dropped. 0: the plain test.
    soft_width: float = 0.5
    narrow_max_oct: float = 1 / 2  # 1/3 dropped a 0.4-octave, 7 dB resonance as broad
    broad_strength: float = 1.0  # 0..1, scales broad features only
    max_cut_db: float = 12.0
    max_boost_narrow_db: float = 6.0
    max_boost_broad_db: float = 6.0
    f_lo: float = DEFAULT_CORRECTED[0]  # follows the measured range (see default_settings in fit.run)
    f_hi: float = DEFAULT_CORRECTED[1]  # trials near the top of the range are hard to judge; don't go below 12 kHz
    taper_oct: float = 1 / 3  # fade beyond [f_lo, f_hi], limited by the measured margin
    bands: int = 24  # per channel; LSP x32 and EasyEffects hold 32, TinCan 128 (256 in all)
    q_min: float = 0.7
    q_max: float = 16.0
    max_gain_db: float = 12.0
    min_gain_db: float = 0.5
    fit_tol_db: float = 0.5  # the filter fit stops when it's this close to the target everywhere it can reach
    consistency: bool = True  # the seating step: correct each feature to the median seating's level
    # Keep the broad shape of the original response (the default): correct
    # narrow features only, then add broad compensation so the correction's own
    # average over about max_width_oct (W) is zero. Broad tonal changes are left
    # to the user. False: correct to the fixed target, broad features included
    # (scaled by broad_strength).
    preserve_tonality: bool = True
    # "features" (the default): detect significant features against the
    # baseline. "smooth" (experimental): the baseline is the curve smoothed
    # over smooth_oct (FWHM), and every residual is corrected, with no
    # feature detection; it corrects more, noise included. "match"
    # (experimental): no baseline at all; the whole curve is corrected toward
    # the reference, tonality included.
    method: str = "features"
    smooth_oct: float = 0.5
    # A consensus reference (DESIGN.md, "Consensus reference") is broad + k · narrow.
    # consensus_prior scales a(f), the prior SD of the listener's own narrow
    # structure (0: keep none of the narrow part). consensus_coupling_db: the SD
    # of narrow structure every cup adds, which headphones alone can't tell from
    # the listener's.
    consensus_prior: float = 1.0
    consensus_coupling_db: float = 1.0
    # With speakers in the consensus: the window (FWHM) of their gain's
    # regression; the SD of a speaker's own narrow colouration (None: estimated
    # from two or more speakers, else 1 dB); and the SD of the headphones-only
    # share as an estimate of the true one (None: estimated from the speakers).
    speaker_window_oct: float = 0.3
    speaker_colour_db: float | None = None
    consensus_gain_sd: float | None = None
    # The channel-balance prior's SDs (DESIGN.md, "Channel balance") as a
    # multiple of the defaults; 0: each ear fitted on its own. Unlike the rest,
    # this changes the perceptual fit (cached separately, and quick).
    balance: float = 1.0
    # Use cross-ear trials, centring and threshold sessions in the two-ear fit
    # (DESIGN.md, "Using cross-ear trials"). Changes the perceptual fit too.
    cross_ear_fit: bool = True
    # Threshold sessions in the two-ear fit, through the listener's
    # loudness-threshold gap, and the built-in references anchored at
    # threshold (DESIGN.md, "Threshold-anchored reference"). Changes the
    # perceptual fit too.
    threshold_fit: bool = False
    # A consensus or speaker reference's broad shape: its members' own
    # (measured), or the broad part of the diffuse or free reference (anchored
    # at threshold with threshold_fit, else at phon).
    reference_broad: str = "measured"

    def __post_init__(self):
        if self.reference.startswith(CONSENSUS_PREFIX) and not self.consensus:
            raise ValueError("a consensus reference needs at least one profile")
        if self.reference.startswith(SPEAKER_PREFIX) and not self.speakers:
            raise ValueError("a speaker reference needs at least one speaker profile")
        if self.reference_broad not in REFERENCE_BROADS:
            raise ValueError(f"the reference's broad shape must be one of {', '.join(REFERENCE_BROADS)}")
        if not 0 <= self.soft_width <= 2:
            raise ValueError("the soft width must be 0 to 2 SDs")
        if not 0 <= self.consensus_prior <= 10:
            raise ValueError("the consensus prior's scale must be 0 to 10")
        if not 0 <= self.consensus_coupling_db <= 6:
            raise ValueError("the coupling SD must be 0 to 6 dB")
        if not 0.1 - 1e-9 <= self.speaker_window_oct <= 1 + 1e-9:
            raise ValueError("the speaker window must be 0.1 to 1 octave")
        if self.speaker_colour_db is not None and not 0 <= self.speaker_colour_db <= 6:
            raise ValueError("the speaker colouration must be 0 to 6 dB (or auto)")
        if self.consensus_gain_sd is not None and not 0.05 - 1e-9 <= self.consensus_gain_sd <= 2:
            raise ValueError("the gain SD must be 0.05 to 2 (or auto)")
        if not 0 <= self.balance <= 10:
            raise ValueError("the balance prior's scale must be 0 to 10 (0: off)")
        if not 1 / 3 - 1e-9 <= self.max_width_oct <= 2 + 1e-9:
            raise ValueError("max feature width must be 1/3 to 2 octaves")
        if not 0 <= self.broad_strength <= 1:
            raise ValueError("broad strength must be 0 to 1")
        if not 0 < self.bands <= MAX_BANDS:
            raise ValueError(f"band budget must be 1 to {MAX_BANDS}")
        if not 0.1 <= self.fit_tol_db <= 6:
            raise ValueError("the filter fit's tolerance must be 0.1 to 6 dB")
        if not self.f_lo < self.f_hi:
            raise ValueError("f_lo must be below f_hi")
        if self.baseline not in BASELINES:
            raise ValueError(f"baseline must be one of {', '.join(BASELINES)}")
        if self.baseline_error not in BASELINE_ERRORS:
            raise ValueError(f"the baseline's error must be one of {', '.join(BASELINE_ERRORS)}")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        if not 1 / 8 - 1e-9 <= self.smooth_oct <= 1 + 1e-9:
            raise ValueError("smoothing width must be 1/8 to 1 octave")
        if self.method == "smooth" and not self.preserve_tonality:
            raise ValueError("the smooth method corrects narrow residuals only; it doesn't combine with --broad-strength above 0")

    @property
    def consensus(self) -> tuple[str, ...]:
        """The profiles a consensus reference is built from (empty for a fixed reference)."""
        if not self.reference.startswith(CONSENSUS_PREFIX):
            return ()
        return tuple(x for x in self.reference[len(CONSENSUS_PREFIX):].split(",") if x)

    @property
    def speakers(self) -> tuple[str, ...]:
        """The speaker profiles a speaker reference is built from (empty otherwise)."""
        if not self.reference.startswith(SPEAKER_PREFIX):
            return ()
        return tuple(x for x in self.reference[len(SPEAKER_PREFIX):].split(",") if x)

    @property
    def listed(self) -> tuple[str, ...]:
        """The profiles a consensus or speaker reference is built from."""
        return self.consensus or self.speakers

@dataclass
class EarCorrection:
    ear: str
    grid: np.ndarray
    L: np.ndarray
    L_sd: np.ndarray
    E: np.ndarray  # reference shape on the grid
    baseline: np.ndarray  # of D = L − E
    R: np.ndarray
    R_sd: np.ndarray
    features: list[Feature]
    target_grid: np.ndarray  # C on the grid, before tapering
    freqs: np.ndarray  # fine evaluation grid
    target: np.ndarray  # C on the fine grid, tapered
    sd: np.ndarray  # SD of the target on the fine grid
    fit: FilterFit
    left_out: list[tuple[float, float, float]] = field(default_factory=list)  # (f_lo, f_hi, max |err| dB)
    sessions_checked: int = 0  # groups in the seating step
    session_R: list[np.ndarray] = field(default_factory=list)  # each group's residual, same baseline
    session_trials: list[int] = field(default_factory=list)  # trials behind each of session_R
    compensation: list[PeakingFilter] = field(default_factory=list)  # tonality-preserving filters (in fit.filters)
    fixed: list[PeakingFilter] = field(default_factory=list)  # filters kept from before (incremental refit)
    consensus: EarConsensus | None = None  # the reference, if it's a consensus or speakers
    baseline_sd: np.ndarray | None = None  # the joint baseline's posterior SD (None for the others)
    # With the threshold fit: the listener's loudness-threshold gap (g + δ),
    # taken out of both L and E here, so the curve shown is the measured
    # response at threshold and the reference has no g in it (L − E is the same).
    anchor: Anchor | None = None
    # Where the boost or cut caps clipped the correction (see clipped_spans).
    clipped: list[tuple[float, float, float, float]] = field(default_factory=list)
    # The baseline's SD from the data's error, through J (both ears' data, for a
    # shared one): how far it would move with other data. None without a baseline.
    baseline_err: np.ndarray | None = None

    @property
    def filters(self) -> list[PeakingFilter]:
        return self.fit.filters

    @property
    def added(self) -> list[PeakingFilter]:
        """Filters this fit adds (all of them, unless it's incremental)."""
        keep = {id(f) for f in self.fixed}
        return [f for f in self.fit.filters if id(f) not in keep]


def taper(freqs, f_lo, f_hi, width_lo_oct, width_hi_oct) -> np.ndarray:
    """1 inside [f_lo, f_hi], raised-cosine to 0 over the given widths outside
    it (DESIGN.md step 7), 0 beyond. A zero width is a hard edge."""
    x = np.log2(freqs)
    a, b = np.log2(f_lo), np.log2(f_hi)
    up = np.clip((x - a) / width_lo_oct + 1, 0, 1) if width_lo_oct > 0 else (x >= a).astype(float)
    down = np.clip((b - x) / width_hi_oct + 1, 0, 1) if width_hi_oct > 0 else (x <= b).astype(float)
    return 0.5 * (1 - np.cos(np.pi * np.minimum(up, down)))


def build_target(features, R, settings: CorrectionSettings, wanted: bool = False):
    """The correction on the grid; wanted: also what it would be without the
    boost and cut caps."""
    c, w = np.zeros_like(R), np.zeros_like(R)
    for f in features:
        if not f.accepted or (f.kind == BROAD and settings.preserve_tonality):
            continue
        boost = settings.max_boost_broad_db if f.kind == BROAD else settings.max_boost_narrow_db
        strength = settings.broad_strength if f.kind == BROAD else 1.0
        seg = -(R[f.span] if f.residual is None else f.residual) * f.scale * f.weight
        c[f.span] += np.maximum(np.minimum(seg, boost) * strength, -settings.max_cut_db)
        w[f.span] += seg * strength
    return (c, w) if wanted else c


def clipped_spans(g, wanted, applied, f_lo, f_hi, tol_db) -> list[tuple[float, float, float, float]]:
    """Stretches within [f_lo, f_hi] where the caps took more than tol_db off
    the correction: (f_lo, f_hi, wanted, applied) in Hz and dB, at the point
    clipped most."""
    off = np.abs(wanted - applied)
    over = (off > tol_db) & (g >= f_lo) & (g <= f_hi)
    out, i = [], 0
    while i < g.size:
        if not over[i]:
            i += 1
            continue
        j = i
        while j + 1 < g.size and over[j + 1] and np.sign(wanted[j + 1]) == np.sign(wanted[i]):
            j += 1
        k = i + int(np.argmax(off[i:j + 1]))
        out.append((float(g[i]), float(g[j]), float(wanted[k]), float(applied[k])))
        i = j + 1
    return out


def broad_regions(feats: list[Feature], R, R_sd, settings: CorrectionSettings) -> list[list[Feature]]:
    """Broad lobes that aren't corrected as a whole (kept as tonality, or not
    significant), each with the same-sign neighbours it was split from at a
    valley that stays clear of zero. A narrow dip inside a broad excess splits
    it like that, and the flank beside the dip would otherwise pass for a
    narrow feature; a valley that comes back to zero (within k SD) separates
    real neighbours, which keep their own test."""
    out = []
    for run in sorted({f.run for f in feats}):
        parts = sorted((f for f in feats if f.run == run), key=lambda f: f.lo)
        groups = [[parts[0]]]
        for a, b in zip(parts, parts[1:]):
            if abs(R[a.hi]) <= settings.k * R_sd[a.hi]:
                groups.append([b])
            else:
                groups[-1].append(b)
        out += [grp for grp in groups
                if any(f.kind == BROAD and (settings.preserve_tonality or not f.accepted) for f in grp)]
    return out


def inner_features(g, R, cov_R, lo: int, hi: int, settings: CorrectionSettings,
                   groups: list[GroupCurve]) -> list[Feature]:
    """Narrow features inside a broad region [lo, hi] (grid indices) that
    isn't corrected as a whole (it's kept as tonality, or not significant):
    the residual against a local smooth over the region alone, with the
    narrow test on every part. groups: each group's curve, for the seating step."""
    sl = slice(lo, hi + 1)
    gi = g[sl]
    if gi.size < 3:
        return []
    w = np.gradient(np.log2(g))[sl] / np.clip(np.diag(cov_R)[sl], 1e-12, None)
    M = np.eye(gi.size) - local_linear_smoother(gi, INNER_SMOOTH_OCT, w)
    r = M @ R[sl]
    cov = M @ cov_R[sl, sl] @ M.T
    found = [f for f in find_features(gi, r, cov, settings.k, settings.k_broad, np.inf, settings.soft_width) if f.accepted]
    seating_step(found, gi, r, cov, [GroupCurve(M @ c.r[sl], M @ c.cov[sl, sl] @ M.T, M @ c.u_cov[sl, sl] @ M.T)
                                     for c in groups], settings.consistency)
    for f in found:
        f.kind, f.inside_broad, f.residual = NARROW, True, r[f.lo:f.hi + 1].copy()
        f.residual_sd = np.sqrt(np.clip(np.diag(cov)[f.lo:f.hi + 1], 1e-12, None))
        f.shifted(sl.start)
    return found


@dataclass
class _Base:
    values: np.ndarray  # the baseline of D
    J: np.ndarray  # its Jacobian in D: the residual is (I − J) D to first order (exactly, if it's linear)
    sd: np.ndarray | None = None  # posterior SD (joint only)
    err: np.ndarray | None = None  # its SD from the data's error, through J (both ears', for a shared one)
    # Shared with the other ear: the rest of this ear's residual covariance (the
    # other ear's error, and its covariance with this ear's), and of each
    # session's curve, by session id: (shift of the residual, its covariance,
    # its deviation's covariance).
    other_cov: np.ndarray | None = None
    other_groups: dict = field(default_factory=dict)
    # Shared: I − J over both ears' points stacked (the residuals' response to
    # all the data), and each ear's slice of them.
    stack: tuple | None = None

    @property
    def M(self) -> np.ndarray:
        return np.eye(self.J.shape[0]) - self.J

    def cov(self, cov_D: np.ndarray) -> np.ndarray:
        """The residual's covariance."""
        own = self.M @ cov_D @ self.M.T
        return own if self.other_cov is None else own + self.other_cov


def _sd_through(J: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(np.einsum("ij,jk,ik->i", J, cov, J), 0.0, None))


def _baseline(g, D, cov_D, settings: CorrectionSettings) -> _Base:
    """D's baseline, the ear on its own. The robust one and the smooth method's
    are linear smoothers S (J = S), fixed at their final weights; the joint one
    is nonlinear in D."""
    sd_D = np.sqrt(np.clip(np.diag(cov_D), 1e-12, None))
    if settings.method == "match":
        return _Base(np.zeros(g.size), np.zeros((g.size, g.size)))
    if settings.method == "smooth":
        S = local_linear_smoother(g, settings.smooth_oct, np.gradient(np.log2(g)) / sd_D**2)
        return _Base(S @ D, S, err=_sd_through(S, cov_D))
    if settings.baseline == "joint":
        j = fit_joint_baseline(g, D, sd_D, settings.max_width_oct, settings.baseline_penalty)
        J = (averaged_jacobian([g], [D], cov_D, settings.max_width_oct, settings.baseline_penalty)
             if settings.baseline_error == "averaged" else j.jacobian)
        return _Base(j.values, J, j.sd, _sd_through(J, cov_D))
    S = fit_baseline(g, D, sd_D, settings.max_width_oct, settings.baseline_penalty).smoother
    return _Base(S @ D, S, err=_sd_through(S, cov_D))


_SHARED_CACHE: OrderedDict = OrderedDict()
SHARED_CACHE_SIZE = 32  # a comparison asks for each profile's pair once per ear


@dataclass
class EarInput:
    """What an ear's baseline is fitted to."""
    fit: ProbitFit
    D: np.ndarray
    cov_D: np.ndarray

    @property
    def sd(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov_D), 1e-12, None))


def reference_on(g: np.ndarray, settings: CorrectionSettings, consensus: EarConsensus | None = None,
                 anchor: Anchor | None = None) -> np.ndarray:
    """E on the grid: the consensus, or the named reference (anchored at
    threshold if `anchor` is given and it's a built-in one)."""
    return consensus.on(g) if consensus is not None else reference(settings.reference, g, settings.phon, anchor)


def _fixed_cov(cov_L: np.ndarray, g: np.ndarray, settings: CorrectionSettings, anchor: Anchor | None) -> np.ndarray:
    """Cov(L − E) for a fixed reference: an anchored one carries g's error."""
    if anchor is None or settings.reference not in ANCHORED:
        return cov_L
    return cov_L + anchor.cov_on(g)


def ear_input(fit: ProbitFit, settings: CorrectionSettings, consensus: EarConsensus | None = None,
              fixed: list[PeakingFilter] | None = None, anchor: Anchor | None = None) -> EarInput:
    """D and its covariance for an ear (pipeline step 1)."""
    g = fit.grid
    E = reference_on(g, settings, consensus, anchor)
    cov = _fixed_cov(fit.cov, g, settings, anchor) if consensus is None else consensus.difference_cov(fit.cov, g)
    return EarInput(fit, fit.L + response(list(fixed or []), g) - E, cov)


def _own_map(g: np.ndarray, consensus: EarConsensus | None) -> np.ndarray:
    """How D moves with the ear's own curve L: D = L − E, and a consensus member's
    own curve is in E too (E = A Gᵀ L + the rest, with its weights held fixed)."""
    if consensus is None or consensus.G is None:
        return np.eye(g.size)
    return np.eye(g.size) - interp_matrix(consensus.grid, g) @ consensus.G.T


def _shared_reference_cov(grids: dict[str, np.ndarray], settings: CorrectionSettings,
                          consensus: dict[str, EarConsensus] | None, anchor: Anchor | None) -> np.ndarray | None:
    """Cov(E_L, E_R) from what both ears' references share: an anchored
    reference's gap (the same in both), directly or as a consensus's or speaker
    reference's built-in broad part. The members' own errors are left out."""
    if anchor is None:
        return None
    if not consensus:
        if settings.reference not in ANCHORED:
            return None
        return anchor.cross_on(grids["L"], grids["R"])
    if any(consensus[e].broad_source == "measured" for e in ("L", "R")):
        return None
    K = {}
    for e in ("L", "R"):
        cg = consensus[e].grid
        S = local_linear_smoother(cg, SPLIT_OCT, np.gradient(np.log2(cg)))  # as builtin_broad splits it
        K[e] = interp_matrix(cg, grids[e]) @ S @ hats(cg, anchor.knots_hz)
    return K["L"] @ np.asarray(anchor.cov) @ K["R"].T


@dataclass
class EarsData:
    """Both ears' D for one profile, stacked (left first), with their full
    covariance: each ear's own, and between the ears what the two-ear fit
    gives the curves (DESIGN.md, "Channel balance") and what the references
    share. c_cov: Cov(D, c_p) where the fit has c_p (else None)."""
    inputs: dict[str, EarInput]
    cov: np.ndarray
    c_cov: np.ndarray | None

    @property
    def slices(self) -> dict[str, slice]:
        return dict(zip(self.inputs, split([i.fit.grid for i in self.inputs.values()])))


def ears_data(fits: dict[str, ProbitFit], settings: CorrectionSettings,
              consensus: dict[str, EarConsensus] | None = None,
              fixed: dict[str, list[PeakingFilter]] | None = None, anchor: Anchor | None = None) -> EarsData:
    ears = ("L", "R")
    inputs = {e: ear_input(fits[e], settings, (consensus or {}).get(e), (fixed or {}).get(e), anchor) for e in ears}
    grids = {e: fits[e].grid for e in ears}
    maps = {e: _own_map(grids[e], (consensus or {}).get(e)) for e in ears}
    cross = np.zeros((grids["L"].size, grids["R"].size))
    if fits["L"].ear_cross is not None and fits["L"].ear_cross.shape == cross.shape:
        cross += maps["L"] @ fits["L"].ear_cross @ maps["R"].T
    shared = _shared_reference_cov(grids, settings, consensus, anchor)
    if shared is not None:
        cross += shared
    cov = block_diag(inputs["L"].cov_D, inputs["R"].cov_D)
    nL = grids["L"].size
    cov[:nL, nL:], cov[nL:, :nL] = cross, cross.T
    c_cov = None
    if all(fits[e].interaural and fits[e].extra_cross is not None for e in ears):
        c_cov = np.concatenate([maps[e] @ fits[e].extra_cross[:, 0] for e in ears])
    return EarsData(inputs, cov, c_cov)


def shared_bases(inputs: dict[str, EarInput], settings: CorrectionSettings,
                 cov: np.ndarray | None = None) -> dict[str, _Base]:
    """One baseline for the ears (DESIGN.md, "Shared baseline"), split into each
    ear's part. Each ear's residual also moves with the other ear's data, through
    the baseline; that's carried as the rest of its covariance and, session by
    session, the other ear's deviation. cov: both ears' data's covariance,
    stacked in the inputs' order (None: the ears' own, independent). Cached on
    the inputs: a comparison asks for the same pair once per ear."""
    ears = list(inputs)
    grids = [inputs[e].fit.grid for e in ears]
    data, sds = [inputs[e].D for e in ears], [inputs[e].sd for e in ears]
    if cov is None:
        cov = block_diag(*[inputs[e].cov_D for e in ears])
    averaged = settings.baseline == "joint" and settings.baseline_error == "averaged"
    h = hashlib.sha1(repr((settings.baseline, settings.max_width_oct, settings.baseline_penalty, averaged)).encode())
    for a in grids + data + sds + ([cov] if averaged else []):
        h.update(np.ascontiguousarray(a).tobytes())
    key = h.hexdigest()
    if key in _SHARED_CACHE:
        _SHARED_CACHE.move_to_end(key)
        values, J, sd = _SHARED_CACHE[key]
    else:
        if settings.baseline == "joint":
            j = fit_shared_joint_baseline(grids, data, sds, settings.max_width_oct, settings.baseline_penalty)
            values, sd = j.values, j.sd
            J = (averaged_jacobian(grids, data, cov, settings.max_width_oct, settings.baseline_penalty)
                 if averaged else j.jacobian)
        else:
            b = fit_shared_baseline(grids, data, sds, settings.max_width_oct, settings.baseline_penalty)
            values, J, sd = b.values, b.smoother, None
        _SHARED_CACHE[key] = values, J, sd
        while len(_SHARED_CACHE) > SHARED_CACHE_SIZE:
            _SHARED_CACHE.popitem(last=False)
    sl = dict(zip(ears, split(grids)))
    stack = (np.eye(J.shape[0]) - J, sl)
    err = _sd_through(J, cov)
    out = {}
    for e in ears:
        base = _Base(values[sl[e]], J[sl[e], sl[e]], None if sd is None else sd[sl[e]], err[sl[e]],
                     other_cov=np.zeros((grids[ears.index(e)].size,) * 2), stack=stack)
        M = base.M
        for o in ears:
            if o == e:
                continue
            # R_e = M D_e − J_eo D_o: the other ear's error, and its covariance with this ear's.
            Jo, fo, X = J[sl[e], sl[o]], inputs[o].fit, cov[sl[e], sl[o]]
            xc = -M @ X @ Jo.T
            base.other_cov += Jo @ inputs[o].cov_D @ Jo.T + xc + xc.T
            if fo.group_trials is not None:
                for sid, k in zip(_group_ids(fo), np.flatnonzero(fo.group_trials)):
                    if sid is not None:
                        base.other_groups[sid] = (-Jo @ fo.u[k], Jo @ fo.group_cov[k] @ Jo.T + xc + xc.T,
                                                  Jo @ fo.group_u_cov[k] @ Jo.T)
        out[e] = base
    return out


def _found(g, R, cov_R, groups, settings: CorrectionSettings) -> list[Feature]:
    """Features of R (steps 4 and 5). With smooth or match they're only a report
    of what's significant; the target is the whole residual."""
    whole = settings.method != "features"
    sd = np.sqrt(np.clip(np.diag(cov_R), 1e-12, None))
    feats = find_features(g, R, cov_R, settings.k, settings.k_broad, np.inf if whole else settings.narrow_max_oct,
                          settings.soft_width)
    seating_step(feats, g, R, cov_R, groups, settings.consistency)
    if not whole:
        for region in broad_regions(feats, R, sd, settings):
            for f in region:
                if f.kind == NARROW and f.accepted:
                    f.accepted = False
                    f.reason = "part of a broad region (searched inside it instead)"
            feats += inner_features(g, R, cov_R, region[0].lo, region[-1].hi, settings, groups)
    return feats


def _core_reaches(f: Feature, g, R, f_lo: float, f_hi: float) -> bool:
    """Whether any of a feature's half-height core is inside [f_lo, f_hi]. A
    lobe that straddles an end keeps its part inside (the taper fades the rest);
    testing its extreme instead would drop all of a lobe whose peak is beyond
    the range, however much of it is inside."""
    seg = np.abs(R[f.span] if f.residual is None else f.residual)
    core = g[f.span][seg >= 0.5 * seg.max()]
    return bool(core.max() >= f_lo and core.min() <= f_hi)


def _group_ids(fit: ProbitFit) -> list:
    """The session id behind each group with trials, where it's known (None where not)."""
    ks = np.flatnonzero(fit.group_trials)
    if len(fit.groups) == len(fit.group_trials):
        return [fit.groups[k] for k in ks]
    if len(fit.groups) == len(ks):
        return list(fit.groups)
    return [None] * len(ks)


def _group_curves(fit: ProbitFit, R, base: _Base) -> list[GroupCurve]:
    """Each group's residual against the same baseline, linearised: R + M u_k
    (exact when the baseline is linear). With a shared baseline, the other
    ear's deviation in the same session moves it too; for a session the other
    ear doesn't have (or can't be matched), the other ear's average stands in."""
    if fit.group_trials is None:
        return []
    M = base.M
    out = []
    for sid, k in zip(_group_ids(fit), np.flatnonzero(fit.group_trials)):
        r, cov, u_cov = R + M @ fit.u[k], M @ fit.group_cov[k] @ M.T, M @ fit.group_u_cov[k] @ M.T
        if base.other_cov is not None:
            other = base.other_groups.get(sid)
            if other is None:
                cov = cov + base.other_cov
            else:
                r, cov, u_cov = r + other[0], cov + other[1], u_cov + other[2]
        out.append(GroupCurve(r, cov, u_cov))
    return out


def correct_ear(ear: str, fit: ProbitFit, settings: CorrectionSettings = CorrectionSettings(),
                fixed: list[PeakingFilter] | None = None, consensus: EarConsensus | None = None,
                base: _Base | None = None, anchor: Anchor | None = None) -> EarCorrection:
    """fixed: filters already in use (an incremental refit). The pipeline then
    runs on the corrected curve, L + fixed, and only adds filters for what's
    still significant, within the bands left over.
    consensus: the reference, in place of a fixed one, for a consensus or speaker
    reference (settings.reference names it).
    base: this ear's baseline (from correct: shared, or its own). Without it each ear has its own."""
    g = fit.grid
    lo, hi = float(g[0]), float(g[-1])
    if consensus is not None:  # nor beyond what the reference's members cover
        lo, hi = max(lo, float(consensus.grid[0])), min(hi, float(consensus.grid[-1]))
    if settings.f_lo < lo or settings.f_hi > hi:
        # Nothing is corrected beyond what was measured (a narrowed measured range).
        settings = replace(settings, f_lo=max(settings.f_lo, lo), f_hi=min(settings.f_hi, hi))
    fixed = list(fixed or [])
    if settings.listed and consensus is None:
        raise ValueError("this profile's " + ("consensus" if settings.consensus else "speaker")
                         + " reference hasn't been computed")

    E = reference_on(g, settings, consensus, anchor)
    cov_D = _fixed_cov(fit.cov, g, settings, anchor) if consensus is None else consensus.difference_cov(fit.cov, g)
    sd_D = np.sqrt(np.clip(np.diag(cov_D), 1e-12, None))
    H_fixed = response(fixed, g)
    D = fit.L + H_fixed - E
    smooth, match = settings.method == "smooth", settings.method == "match"
    if match:
        # No baseline: only the level is free, aligned robustly over what's corrected.
        inside = (g >= settings.f_lo) & (g <= settings.f_hi)
        E = E + weighted_median(D[inside], (np.gradient(np.log2(g)) / sd_D**2)[inside])
        D = fit.L + H_fixed - E
    if base is None or settings.method != "features":
        base = _baseline(g, D, cov_D, settings)
    R = D - base.values
    cov_R = base.cov(cov_D)
    R_sd = np.sqrt(np.clip(np.diag(cov_R), 1e-12, None))

    groups = _group_curves(fit, R, base)
    session_R = [c.r for c in groups]
    checked = len(groups) if settings.consistency and len(groups) >= 2 else 0
    feats = _found(g, R, cov_R, groups, settings)

    for f in feats:
        if f.accepted and not _core_reaches(f, g, R, settings.f_lo, settings.f_hi):
            f.accepted = False
            f.reason = "outside the correction range"
    if smooth:
        C, C_wanted = np.clip(-R, -settings.max_cut_db, settings.max_boost_narrow_db), -R
    elif match:
        C, C_wanted = np.clip(-R, -settings.max_cut_db, settings.max_boost_broad_db), -R
    else:
        C, C_wanted = build_target(feats, R, settings, wanted=True)
    clipped = clipped_spans(g, C_wanted, C, settings.f_lo, settings.f_hi, settings.fit_tol_db)
    freqs = log_grid(g[0], g[-1], FINE_STEP_OCT)
    m = interp_matrix(g, freqs)
    # Fade out beyond the range, within the measured margin (850 Hz-15 kHz by default).
    w_lo = min(settings.taper_oct, max(np.log2(settings.f_lo / g[0]), 0.0))
    w_hi = min(settings.taper_oct, max(np.log2(g[-1] / settings.f_hi), 0.0))
    target = (m @ C) * taper(freqs, settings.f_lo, settings.f_hi, w_lo, w_hi)
    sd = np.sqrt(np.einsum("ij,jk,ik->i", m, cov_R, m))
    inner = [f for f in feats if f.accepted and f.residual_sd is not None]
    if inner:
        # The target there is the residual against the local smooth, whose
        # error is smaller than R's (the smooth takes the slow part of it).
        sd_g = R_sd.copy()
        for f in inner:
            sd_g[f.span] = f.residual_sd
        sd = np.minimum(sd, m @ sd_g)
    bounds = FilterBounds(settings.f_lo, settings.f_hi, settings.q_min, settings.q_max, settings.max_gain_db)
    # The broad shape comes first: if the budget binds, the narrow corrections
    # give way, smallest first, and never the compensation's bands.
    budget = max(settings.bands - len(fixed), 0)
    compensating = settings.preserve_tonality and not match
    reserve = min(COMP_MAX_BANDS, budget // 2) if compensating else 0
    ff = fit_filters(freqs, target, sd, budget - reserve, bounds, settings.fit_tol_db, settings.min_gain_db)
    unfitted = target - ff.response
    comp: list[PeakingFilter] = []
    if compensating:
        for f in feats:
            if f.accepted and f.kind == BROAD:
                f.accepted = False
                f.reason = "broad: kept as tonality (correct it with --broad-strength)"
        ff, comp = add_tonality_compensation(ff, freqs, settings, w_lo, w_hi, len(fixed))
    if fixed:
        contrib = dict(zip(map(id, ff.filters), ff.contributions))
        allf = sorted(fixed + ff.filters, key=lambda f: f.fc)
        ff = replace(ff, filters=allf, response=ff.response + response(fixed, freqs),
                     contributions=[contrib.get(id(f), 0.0) for f in allf])

    left = []
    if ff.budget_bound:
        over = (np.abs(unfitted) > settings.fit_tol_db) & (freqs >= settings.f_lo) & (freqs <= settings.f_hi)
        i = 0
        while i < freqs.size:
            if over[i]:
                j = i
                while j + 1 < freqs.size and over[j + 1]:
                    j += 1
                left.append((float(freqs[i]), float(freqs[j]), float(np.abs(unfitted[i:j + 1]).max())))
                i = j + 1
            else:
                i += 1
    L_out, E_out, L_sd = fit.L, E, fit.sd
    if anchor is not None:  # DESIGN.md, "Threshold-anchored reference": shown as a change to the measured response
        G = anchor.curve(g)
        L_out, E_out = fit.L - G, E - G
        L_sd = np.sqrt(fit.sd ** 2 + np.clip(np.diag(anchor.cov_on(g)), 0, None))
    return EarCorrection(ear, g, L_out, L_sd, E_out, base.values, R, R_sd, feats, C, freqs, target, sd, ff,
                         left, checked, session_R,
                         [] if fit.group_trials is None else [int(n) for n in fit.group_trials if n],
                         comp, fixed, consensus, base.sd, anchor, clipped, base.err)


def consensus_references(splits: dict[str, SplitConsensus], settings: CorrectionSettings, key: str = "",
                         own: int | None = None, own_grids: dict[str, np.ndarray] | None = None,
                         anchor: Anchor | None = None) -> dict[str, EarConsensus]:
    """The consensus reference per ear for one profile, from the cached split
    consensus and this profile's settings (own: its index among the headphones
    if it's one of them, with its grids). With reference_broad diffuse or free,
    the broad part is that reference's: anchored at threshold with an anchor,
    else at the settings' phon (the caller warns)."""
    sh = shares(splits, prior_scale=settings.consensus_prior, coupling_db=settings.consensus_coupling_db,
                window_oct=settings.speaker_window_oct, colour_db=settings.speaker_colour_db,
                gain_sd=settings.consensus_gain_sd, f_lo=settings.f_lo, f_hi=settings.f_hi)
    name = settings.reference_broad
    out = {e: ear_reference(sc, sh.ears[e], key, None if own is None else own_grids[e], own, sh,
                            None if name == "measured" else builtin_broad(sc.grid, name, settings.phon, anchor),
                            name)
           for e, sc in splits.items()}
    if anchor is not None and name == "measured":
        # The headphones entered less their own δ (fit.run.split_consensuses):
        # this profile's goes back on, so L − E compares the two at threshold.
        for x in out.values():
            d = anchor.delta_on(x.grid)
            x.m, x.broad = x.m + d, x.broad + d
    return out


def smooth_log(freqs, values, fwhm_oct, weights) -> np.ndarray:
    return smoother_matrix(freqs, fwhm_oct, weights) @ values


COMP_Q_MAX = 1.5  # compensation filters stay broad
COMP_TOL_DB = 0.5  # the broad shape is kept to within this
COMP_MAX_BANDS = 4


def _merge_close(filters: list[PeakingFilter], oct_tol: float = 1 / 24) -> list[PeakingFilter]:
    """Fold filters at (nearly) the same frequency and Q into one (gains add)."""
    out: list[PeakingFilter] = []
    for f in sorted(filters, key=lambda f: f.fc):
        if out and abs(np.log2(f.fc / out[-1].fc)) < oct_tol and abs(np.log2(f.q / out[-1].q)) < 0.1:
            p = out.pop()
            f = PeakingFilter(p.fc, p.gain_db + f.gain_db, p.q)
        out.append(f)
    return out


def add_tonality_compensation(ff: FilterFit, freqs, settings: CorrectionSettings, w_lo, w_hi, used: int = 0):
    """Broad filters that cancel the narrow filters' average over ~W, so the
    corrected response keeps the original's broad shape. Fitted to what the
    narrow filters actually do (a noise-free curve), with the bands left over."""
    w = taper(freqs, settings.f_lo, settings.f_hi, w_lo, w_hi)
    h = response(ff.filters, freqs)
    goal = -smooth_log(freqs, h, settings.max_width_oct, w) * w
    room = min(settings.bands - used - len(ff.filters), COMP_MAX_BANDS)
    if room <= 0 or np.max(np.abs(goal)) < COMP_TOL_DB:
        return ff, []
    # Gains no bigger than the curve itself: otherwise the fit chases the
    # range-edge fade with large opposing pairs (seen: −12 dB against +11 dB).
    limit = min(settings.max_gain_db, 1.5 * float(np.max(np.abs(goal))) + 0.5)
    bounds = FilterBounds(settings.f_lo, settings.f_hi, settings.q_min, COMP_Q_MAX, limit)
    cf = fit_filters(freqs, goal, np.full(freqs.size, COMP_TOL_DB / 2), room, bounds, COMP_TOL_DB, 0.2)
    comp = _merge_close(cf.filters)
    contrib = dict(zip(map(id, ff.filters), ff.contributions))
    filters = sorted(ff.filters + comp, key=lambda f: f.fc)
    return replace(ff, filters=filters, response=ff.response + cf.response,
                   contributions=[contrib.get(id(f), 0.0) for f in filters]), comp


@dataclass
class Correction:
    settings: CorrectionSettings
    ears: dict[str, EarCorrection]
    preamp_db: float  # common to both channels, so the L/R balance is kept
    # The tonality's channel balance, left − right (dB, and its SD): c_p less
    # the features' part of it (see tonality_balance). None without c_p.
    balance: tuple[float, float] | None = None

    def summary(self) -> dict:
        """JSON-able summary for profile.json."""
        out = {"settings": asdict(self.settings), "preamp_db": self.preamp_db, "ears": {}}
        for e, c in self.ears.items():
            out["ears"][e] = {
                "filters": [asdict(f) for f in c.filters],
                "compensation": [asdict(f) for f in c.compensation],
                "chi2": c.fit.chi2,
                "budget_bound": c.fit.budget_bound,
                "left_out": c.left_out,
                "clipped": c.clipped,
                "curve": {"freq": c.grid.tolist(), "L": c.L.tolist(), "sd": c.L_sd.tolist()},
                "features": [
                    {"fc": f.fc, "kind": f.kind, "peak_db": f.peak_db, "width_oct": f.width_oct,
                     "z": f.z, "accepted": f.accepted, "reason": f.reason,
                     "level_db": f.level_db, "level_sd": f.level_sd, "seat_spread": f.seat_spread,
                     "inside_broad": f.inside_broad, "scale": f.scale}
                    for f in c.features],
            }
        return out


def correct(fits: dict[str, ProbitFit], settings: CorrectionSettings = CorrectionSettings(),
            fixed: dict[str, list[PeakingFilter]] | None = None,
            consensus: dict[str, EarConsensus] | None = None,
            anchor: Anchor | None = None) -> Correction:
    """anchor: the profile's loudness-threshold gap, with the threshold fit on
    (the built-in references are then anchored at threshold)."""
    data, bases = None, {}
    if settings.method == "features" and set(fits) == {"L", "R"}:
        data = ears_data(fits, settings, consensus, fixed, anchor)
        if settings.shared_baseline:
            bases = shared_bases(data.inputs, settings, data.cov)
        else:
            bases = {e: _baseline(i.fit.grid, i.D, i.cov_D, settings) for e, i in data.inputs.items()}
    ears = {e: correct_ear(e, fits[e], settings, (fixed or {}).get(e), (consensus or {}).get(e),
                           base=bases.get(e), anchor=anchor)
            for e in fits}
    pre = min(preamp_db(c.filters) for c in ears.values())
    return Correction(settings, ears, pre, None if data is None else tonality_balance(fits, ears, bases, data))


def tonality_balance(fits: dict[str, ProbitFit], ears: dict[str, EarCorrection], bases: dict[str, _Base],
                     data: EarsData) -> tuple[float, float] | None:
    """The channel balance of the tonality alone (DESIGN.md, "Using cross-ear
    trials"): c_p, the contours' balance over the reference range, less what
    the features add to it there, m_L·R_L − m_R·R_R (each ear's residual
    averaged as c_p averages its contour). R is taken from the uncorrected
    curve, L − E less the baseline. Its SD is through the residuals' response
    to both ears' data, with their covariance and c_p's."""
    info = fits["L"].interaural
    if not info:
        return None
    lo, hi = info["ref_hz"]
    sl = data.slices
    m = {e: interp_matrix(c.grid, log_grid(lo, hi)).mean(axis=0) for e, c in ears.items()}
    feat = {e: c.L - c.E - c.baseline for e, c in ears.items()}
    value = float(info["c_db"]) - float(m["L"] @ feat["L"] - m["R"] @ feat["R"])
    h = np.zeros(data.cov.shape[0])
    h[sl["L"]], h[sl["R"]] = m["L"], -m["R"]
    stack = bases["L"].stack
    M = stack[0] if stack is not None else block_diag(bases["L"].M, bases["R"].M)
    v = M.T @ h  # m_L·R_L − m_R·R_R = v·D, to first order
    var = float(info["c_sd"]) ** 2 + float(v @ data.cov @ v)
    if data.c_cov is not None:
        var -= 2 * float(v @ data.c_cov)
    return value, float(np.sqrt(max(var, 0.0)))
