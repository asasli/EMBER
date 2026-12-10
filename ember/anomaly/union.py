"""Label-free score combination, two-antenna coincidence, and FAR-budgeted metrics.

EMBER-U1 combines single-antenna detectors without fitted weights: each member
score is converted to an empirical p-value against *held-out* out-of-fold
background scores, and the union statistic is ``-min_m (p_m / w_m)``.

EMBER-U2 requires coincident anomaly evidence across PSP's two orthogonal
electric-field antenna pairs (``dvac12`` and ``dvac34``) via Fisher's combined
probability statistic ``T = -ln p_12 - ln p_34`` using smoothed empirical rank
p-values ``(rank + 0.5) / (N_bg + 1)``, suppressing single-antenna artifacts and
uncorrelated near-perihelion turbulence without fitting any weights to labels.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy.stats import beta


def empirical_pvalues(reference: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """P(reference >= score) estimated from the reference background scores."""

    ref = np.sort(np.asarray(reference, dtype=float))
    x = np.asarray(scores, dtype=float)
    return 1.0 - np.searchsorted(ref, x, side="left") / len(ref)


def smoothed_empirical_pvalues(reference: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Smoothed upper-tail empirical p-values ``(n_ge + 0.5) / (N + 1)``.

    Strictly bounded in ``(0, 1)``, preventing ``-ln(0)`` overflow in Fisher's
    combination while preserving exact rank order.
    """

    ref = np.sort(np.asarray(reference, dtype=float))
    x = np.asarray(scores, dtype=float)
    n_ge = len(ref) - np.searchsorted(ref, x, side="left")
    return (n_ge + 0.5) / (len(ref) + 1.0)


def min_p_union(
    reference: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray],
    *,
    weights: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Union statistic ``-min_m p_m / w_m`` (higher = more anomalous).

    Parameters
    ----------
    reference : {member: (N_bg,) held-out background scores}
    scores : {member: (...,) scores to combine}, same keys
    weights : optional share of the false-alarm budget per member (default equal)
    """

    members = list(reference)
    w = (
        np.ones(len(members))
        if weights is None
        else np.array([weights[m] for m in members], float)
    )
    p = np.stack(
        [
            empirical_pvalues(reference[m], scores[m]) / w[i]
            for i, m in enumerate(members)
        ],
        axis=-1,
    )
    return -p.min(axis=-1)


def fisher_coincidence(
    reference_a: np.ndarray,
    reference_b: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> np.ndarray:
    """Two-antenna Fisher coincidence statistic ``-ln p_a - ln p_b`` (higher = more anomalous).

    Converts scores from antenna pair A (e.g. ``dvac12``) and antenna pair B
    (e.g. ``dvac34``) into smoothed empirical p-values against their respective
    out-of-fold background references and sums ``-ln p``.
    """

    pa = smoothed_empirical_pvalues(reference_a, scores_a)
    pb = smoothed_empirical_pvalues(reference_b, scores_b)
    return -(np.log(pa) + np.log(pb))


def fit_pca_residual_scores(
    x_train: np.ndarray,
    x_query: np.ndarray,
    *,
    n_components: int = 30,
    seed: int = 0,
    min_std: float = 1e-3,
    clip: float = 10.0,
) -> np.ndarray:
    """Deterministic background-only PCA reconstruction residual anomaly scorer."""

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    x_tr = np.asarray(x_train, dtype=np.float64)
    x_q = np.asarray(x_query, dtype=np.float64)
    keep = x_tr.std(axis=0) > min_std
    if not np.any(keep):
        return np.zeros(len(x_q), dtype=np.float64)

    scaler = StandardScaler().fit(x_tr[:, keep])
    z_tr = np.clip(scaler.transform(x_tr[:, keep]), -clip, clip)
    z_q = np.clip(scaler.transform(x_q[:, keep]), -clip, clip)

    k = min(int(n_components), z_tr.shape[0] - 1, z_tr.shape[1] - 1)
    pca = PCA(n_components=max(1, k), random_state=seed).fit(z_tr)
    recon = pca.inverse_transform(pca.transform(z_q))
    return np.mean((z_q - recon) ** 2, axis=1)


def threshold_at_far(background_scores: np.ndarray, far: float) -> float:
    """Largest threshold such that exactly floor(far*N) background scores exceed it.

    Detections are ``score > threshold``.
    """

    s = np.sort(np.asarray(background_scores, dtype=float))[::-1]
    k = int(np.floor(far * len(s)))
    return float(s[k]) if k < len(s) else float(s[-1] - 1e-12)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial confidence interval for k successes out of n."""

    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def recovery_at_far(
    background_scores: np.ndarray,
    event_scores: np.ndarray,
    far: float,
    *,
    event_labels: Sequence[int] | None = None,
) -> dict:
    """Recovery and false-alarm count at a FAR budget with Clopper-Pearson intervals.

    ``event_scores`` may be (N_ev,) or (K, N_ev) for K fold models; in the latter
    case the recovery is averaged over fold models and its spread is reported.
    """

    bg = np.asarray(background_scores, float)
    ev = np.atleast_2d(np.asarray(event_scores, float))
    thr = threshold_at_far(bg, far)
    det = ev > thr
    n_ev = ev.shape[1]
    tp = det.sum(axis=1).mean()
    out = {
        "threshold": thr,
        "tpr": float(det.mean()),
        "tpr_fold_sd": float(det.mean(axis=1).std()),
        "tp": float(tp),
        "tpr_ci": clopper_pearson(int(round(tp)), n_ev),
        "fp": int((bg > thr).sum()),
        "far": float((bg > thr).mean()),
        "far_ci": clopper_pearson(int((bg > thr).sum()), len(bg)),
        "detected": det.mean(axis=0) >= 0.5,
    }
    if event_labels is not None:
        lab = np.asarray(event_labels)
        for value in np.unique(lab):
            out[f"tpr_label{int(value)}"] = float(det[:, lab == value].mean())
    return out
