"""Narrowband-line, persistent-carrier, and cross-antenna feature banks (v2 & v3).

Ion acoustic waves appear in a log-frequency DBM PSD spectrogram as narrowband
carriers (either transient chirps in FDIAWs or modulated/persistent harmonic lines
in TIAWs).  Two complementary continuum-subtraction baselines are computed without
labels:

1. Time-median subtraction (:func:`narrowband_statistics`, 14 features) isolates
   transient narrowband bursts and rapid chirps.
2. Frequency-median continuum subtraction (:func:`persistent_line_statistics`,
   12 features) preserves persistent carriers and sideband ladders that span an
   entire burst window (which time-median subtraction would otherwise cancel).

Dropping the 9 absolute log-power mean columns of the 89-feature v2 bank and
appending the 12 persistent-carrier features yields the 92-dimensional,
level-invariant **v3 feature bank** (:func:`extract_feature_bank_v3`) used by
EMBER-U1 and EMBER-U2.  Optional orthogonal-antenna coherence diagnostics
(:func:`cross_antenna_coherence_statistics`, 6 features) quantify agreement
between ``dvac12`` and ``dvac34``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from ember.anomaly.features import extract_physics_features

NARROWBAND_FEATURE_NAMES = (
    "line_contrast_p90",
    "line_contrast_p99",
    "column_excess_p90",
    "column_excess_p99",
    "active_frac_z6",
    "active_frac_z8",
    "smoothed_column_excess_p99",
    "temporal_std_p99",
    "temporal_std_max",
    "resid_band_power_p99_b0",
    "resid_band_power_p99_b1",
    "resid_band_power_p99_b2",
    "resid_band_power_p99_b3",
    "global_std",
)

PERSISTENT_LINE_FEATURE_NAMES = (
    "persistent_line_max_dex",
    "persistent_line_max_z",
    "persistent_second_peak_dex",
    "persistent_frac_freq_z3",
    "persistent_frac_freq_z4",
    "frame_freq_excess_p50",
    "frame_freq_excess_p90",
    "frame_freq_excess_p99",
    "frame_freq_excess_z_p90",
    "smoothed_freq_excess_p95",
    "carrier_env_std",
    "carrier_env_log_mod_peak",
)

CROSS_ANTENNA_FEATURE_NAMES = (
    "xant_global_resid_corr",
    "xant_loud5pct_corr",
    "xant_coinc_max_p90",
    "xant_coinc_max_p99",
    "xant_profile_corr",
    "xant_profile_coinc_max",
)

# Indices in the 89-dim v2 bank corresponding to absolute log-power means
# (8 band means at indices 0, 5, ..., 35 plus global mean at index 70).
LEVEL_DEPENDENT_V2_INDICES = (0, 5, 10, 15, 20, 25, 30, 35, 70)
LEVEL_INVARIANT_V2_INDICES = tuple(
    i for i in range(89) if i not in set(LEVEL_DEPENDENT_V2_INDICES)
)


def residual_spectrogram(spec: np.ndarray) -> np.ndarray:
    """Subtract the time-median spectrum of the burst from every frame."""

    spec = np.asarray(spec, dtype=np.float32)
    return spec - np.median(spec, axis=1, keepdims=True)


def narrowband_statistics(
    spec: np.ndarray, *, n_bands: int = 4, smooth_frames: int = 5
) -> np.ndarray:
    """Return the 14 narrowband-line statistics of one (F, T) log-power spectrogram."""

    resid = residual_spectrogram(spec)
    mx = resid.max(axis=0)
    med = np.median(resid, axis=0)
    mean = resid.mean(axis=0)
    std = resid.std(axis=0) + 1e-6
    contrast = mx - med
    excess = (mx - mean) / std

    n_freq = resid.shape[0]
    edges = np.linspace(0, n_freq, n_bands + 1, dtype=int)
    band_power = [
        float(np.percentile(resid[edges[b] : edges[b + 1]].mean(axis=0), 99))
        for b in range(n_bands)
    ]

    smoothed = uniform_filter1d(resid, smooth_frames, axis=1)
    smoothed_excess = (smoothed.max(axis=0) - smoothed.mean(axis=0)) / (
        smoothed.std(axis=0) + 1e-6
    )
    temporal_std = resid.std(axis=1)

    values = [
        np.percentile(contrast, 90),
        np.percentile(contrast, 99),
        np.percentile(excess, 90),
        np.percentile(excess, 99),
        (excess > 6).mean(),
        (excess > 8).mean(),
        np.percentile(smoothed_excess, 99),
        np.percentile(temporal_std, 99),
        temporal_std.max(),
        *band_power,
        np.asarray(spec, dtype=np.float32).std(),
    ]
    return np.nan_to_num(np.asarray(values, dtype=np.float32))


def persistent_line_statistics(spec: np.ndarray) -> np.ndarray:
    """Return 12 frequency-detrended persistent-carrier and modulation statistics.

    Subtracting a sliding frequency-median continuum preserves both persistent
    whole-burst carriers (TIAWs) and multi-frame transient packets without
    relying on a burst-wide time median.
    """

    s = np.asarray(spec, dtype=np.float32)
    n_freq = s.shape[0]
    win_f = max(15, (n_freq // 5) | 1)

    med_spec = np.median(s, axis=1)
    smooth_med = median_filter(med_spec, size=win_f, mode="nearest")
    line_prof = med_spec - smooth_med
    lp_std = float(line_prof.std()) + 1e-6
    lp_z = (line_prof - float(np.median(line_prof))) / lp_std

    continuum = median_filter(s, size=(win_f, 1), mode="nearest")
    f_res = s - continuum
    col_max = f_res.max(axis=0)
    col_z = (col_max - f_res.mean(axis=0)) / (f_res.std(axis=0) + 1e-6)

    row_p90 = np.percentile(f_res, 90, axis=1)
    top_row = int(np.argmax(row_p90))
    r0 = max(0, top_row - 2)
    r1 = min(n_freq, top_row + 3)
    env = f_res[r0:r1].mean(axis=0)
    env_centered = env - env.mean()
    if len(env_centered) >= 16 and env_centered.std() > 1e-6:
        psd_env = np.abs(np.fft.rfft(env_centered * np.hanning(len(env_centered)))) ** 2
        psd_env = psd_env[2:]
        mod_peak_ratio = (
            float(psd_env.max() / (np.median(psd_env) + 1e-9)) if len(psd_env) else 0.0
        )
        mod_std = float(env.std())
    else:
        mod_peak_ratio = 0.0
        mod_std = 0.0

    f_res_sm = uniform_filter1d(f_res, size=5, axis=1)
    sm_max = f_res_sm.max(axis=0)

    frac_freq_z3 = float((lp_z > 3.0).mean())
    frac_freq_z4 = float((lp_z > 4.0).mean())

    lp_masked = line_prof.copy()
    pk1 = int(np.argmax(lp_masked))
    lo_m, hi_m = max(0, pk1 - 8), min(n_freq, pk1 + 9)
    lp_masked[lo_m:hi_m] = np.median(line_prof)
    second_peak = float(lp_masked.max())

    vals = [
        float(line_prof.max()),
        float(lp_z.max()),
        second_peak,
        frac_freq_z3,
        frac_freq_z4,
        float(np.percentile(col_max, 50)),
        float(np.percentile(col_max, 90)),
        float(np.percentile(col_max, 99)),
        float(np.percentile(col_z, 90)),
        float(np.percentile(sm_max, 95)),
        mod_std,
        float(np.log1p(mod_peak_ratio)),
    ]
    return np.nan_to_num(
        np.asarray(vals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )


def cross_antenna_coherence_statistics(
    spec_12: np.ndarray, spec_34: np.ndarray
) -> np.ndarray:
    """Return 6 label-free coherence statistics between ``dvac12`` and ``dvac34``."""

    s12 = np.asarray(spec_12, dtype=np.float32)
    s34 = np.asarray(spec_34, dtype=np.float32)
    min_f = min(s12.shape[0], s34.shape[0])
    min_t = min(s12.shape[1], s34.shape[1])
    s12, s34 = s12[:min_f, :min_t], s34[:min_f, :min_t]

    r12 = s12 - np.median(s12, axis=1, keepdims=True)
    r34 = s34 - np.median(s34, axis=1, keepdims=True)

    f1, f2 = r12.ravel(), r34.ravel()
    g_corr = (
        float(np.corrcoef(f1, f2)[0, 1]) if f1.std() > 1e-8 and f2.std() > 1e-8 else 0.0
    )

    e = np.maximum(r12, r34)
    mask = e >= np.percentile(e, 95)
    if mask.sum() > 20 and r12[mask].std() > 1e-8 and r34[mask].std() > 1e-8:
        loud_corr = float(np.corrcoef(r12[mask], r34[mask])[0, 1])
    else:
        loud_corr = 0.0

    coinc_res = np.minimum(r12, r34)
    c_max = coinc_res.max(axis=0)
    c_p90 = float(np.percentile(c_max, 90))
    c_p99 = float(np.percentile(c_max, 99))

    win_f = max(15, (min_f // 5) | 1)
    m12 = np.median(s12, axis=1)
    m34 = np.median(s34, axis=1)
    p12 = m12 - median_filter(m12, size=win_f, mode="nearest")
    p34 = m34 - median_filter(m34, size=win_f, mode="nearest")
    p_corr = (
        float(np.corrcoef(p12, p34)[0, 1])
        if p12.std() > 1e-8 and p34.std() > 1e-8
        else 0.0
    )
    p_coinc_max = float(np.minimum(p12, p34).max())

    return np.nan_to_num(
        np.asarray([g_corr, loud_corr, c_p90, c_p99, p_corr, p_coinc_max], np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def extract_feature_bank_v2(spec: np.ndarray) -> np.ndarray:
    """Spectral-morphology features (75) followed by narrowband statistics (14)."""

    return np.concatenate([extract_physics_features(spec), narrowband_statistics(spec)])


def extract_feature_bank_v2_matrix(specs: Sequence[np.ndarray]) -> np.ndarray:
    """Vectorise :func:`extract_feature_bank_v2` over many spectrograms -> (N, 89)."""

    return np.nan_to_num(
        np.asarray([extract_feature_bank_v2(s) for s in specs], dtype=np.float32)
    )


def extract_feature_bank_v3(
    spec: np.ndarray, *, level_invariant: bool = True
) -> np.ndarray:
    """Level-invariant morphology + narrowband (80) plus persistent-carrier (12) features.

    Returns 92 features when ``level_invariant=True`` (default) or 101 features
    when absolute log-power means are retained.
    """

    v2 = extract_feature_bank_v2(spec)
    base = v2[list(LEVEL_INVARIANT_V2_INDICES)] if level_invariant else v2
    return np.concatenate([base, persistent_line_statistics(spec)])


def extract_feature_bank_v3_matrix(
    specs: Sequence[np.ndarray], *, level_invariant: bool = True
) -> np.ndarray:
    """Vectorise :func:`extract_feature_bank_v3` over many spectrograms -> (N, 92)."""

    return np.nan_to_num(
        np.asarray(
            [
                extract_feature_bank_v3(s, level_invariant=level_invariant)
                for s in specs
            ],
            dtype=np.float32,
        )
    )
