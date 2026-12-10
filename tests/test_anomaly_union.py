import numpy as np
import pytest

from ember.anomaly.crossval import background_folds, out_of_fold_scores
from ember.anomaly.narrowband import (
    CROSS_ANTENNA_FEATURE_NAMES,
    NARROWBAND_FEATURE_NAMES,
    PERSISTENT_LINE_FEATURE_NAMES,
    cross_antenna_coherence_statistics,
    extract_feature_bank_v2,
    extract_feature_bank_v3,
    extract_feature_bank_v3_matrix,
    narrowband_statistics,
    persistent_line_statistics,
)
from ember.anomaly.patchcore import score_patch_embeddings
from ember.anomaly.union import (
    clopper_pearson,
    empirical_pvalues,
    fisher_coincidence,
    fit_pca_residual_scores,
    min_p_union,
    recovery_at_far,
    smoothed_empirical_pvalues,
    threshold_at_far,
)


def test_empirical_pvalues_are_ranks():
    ref = np.arange(10, dtype=float)
    assert empirical_pvalues(ref, [9.5])[0] == pytest.approx(0.0)
    assert empirical_pvalues(ref, [-1.0])[0] == pytest.approx(1.0)
    assert empirical_pvalues(ref, [4.5])[0] == pytest.approx(0.5)


def test_smoothed_empirical_pvalues_strictly_bounded():
    ref = np.arange(10, dtype=float)
    p = smoothed_empirical_pvalues(ref, [-10.0, 4.5, 100.0])
    assert np.all((p > 0.0) & (p < 1.0))
    assert p[2] < p[1] < p[0]
    assert p[2] == pytest.approx(0.5 / 11.0)


def test_threshold_at_far_admits_floor_far_n():
    rng = np.random.default_rng(0)
    bg = rng.normal(size=500)
    thr = threshold_at_far(bg, 0.01)
    assert (bg > thr).sum() == 5


def test_min_p_union_flags_if_any_member_does():
    rng = np.random.default_rng(1)
    ref = {"a": rng.normal(size=1000), "b": rng.normal(size=1000)}
    scores = {"a": np.array([0.0, 10.0]), "b": np.array([10.0, 0.0])}
    u = min_p_union(ref, scores)
    assert u[0] == pytest.approx(u[1])
    assert u[0] > min_p_union(ref, {"a": np.array([0.0]), "b": np.array([0.0])})[0]


def test_fisher_coincidence_rewards_joint_anomaly():
    rng = np.random.default_rng(12)
    ref_a = rng.normal(size=300)
    ref_b = rng.normal(size=300)
    # Coincident anomaly vs single-antenna glitch vs quiet background
    s_a = np.array([5.0, 5.0, 0.0])
    s_b = np.array([5.0, 0.0, 0.0])
    comb = fisher_coincidence(ref_a, ref_b, s_a, s_b)
    assert comb[0] > comb[1] > comb[2]


def test_fit_pca_residual_scores_deterministic_and_sensitive():
    rng = np.random.default_rng(9)
    x_bg = rng.normal(size=(80, 20))
    x_anom = rng.normal(size=(5, 20))
    x_anom[:, -3:] += 15.0
    s1 = fit_pca_residual_scores(x_bg, np.vstack([x_bg[:5], x_anom]), n_components=5)
    s2 = fit_pca_residual_scores(x_bg, np.vstack([x_bg[:5], x_anom]), n_components=5)
    np.testing.assert_allclose(s1, s2)
    assert s1[5:].min() > s1[:5].max()


def test_score_patch_embeddings_matches_exact_euclidean_knn():
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(21)
    tr = rng.normal(size=(15, 4, 32)).astype(np.float32)
    q = rng.normal(size=(6, 4, 32)).astype(np.float32)
    fast = score_patch_embeddings(tr, q, knn_k=5)

    nn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(tr.reshape(-1, 32))
    d, _ = nn.kneighbors(q.reshape(-1, 32))
    ref = d.mean(axis=1).reshape(6, 4).max(axis=1)
    np.testing.assert_allclose(fast, ref, rtol=1e-4, atol=1e-4)


def test_recovery_at_far_with_fold_models():
    rng = np.random.default_rng(2)
    bg = rng.normal(size=496)
    ev = np.stack([rng.normal(loc=4, size=42) for _ in range(5)])
    r = recovery_at_far(bg, ev, 0.01, event_labels=[1] * 19 + [2] * 23)
    assert r["fp"] == 4
    assert 0.9 < r["tpr"] <= 1.0
    lo, hi = r["tpr_ci"]
    assert lo <= r["tpr"] <= hi
    assert "tpr_label1" in r and "tpr_label2" in r


def test_clopper_pearson_edges():
    assert clopper_pearson(0, 10)[0] == 0.0
    assert clopper_pearson(10, 10)[1] == 1.0
    lo, hi = clopper_pearson(31, 42)
    assert 0.57 < lo < 0.60 and 0.85 < hi < 0.88


def test_narrowband_statistics_shape_and_line_sensitivity():
    rng = np.random.default_rng(3)
    quiet = rng.normal(size=(128, 200)).astype(np.float32)
    line = quiet.copy()
    line[60, 90:110] += 12.0  # a narrow line, localised in time
    q, ln = narrowband_statistics(quiet), narrowband_statistics(line)
    assert q.shape == (len(NARROWBAND_FEATURE_NAMES),)
    assert ln[1] > q[1]  # line_contrast_p99
    assert ln[3] > q[3]  # column_excess_p99
    assert extract_feature_bank_v2(quiet).shape[0] == 75 + 14


def test_persistent_line_and_v3_level_invariance():
    rng = np.random.default_rng(4)
    quiet = rng.normal(scale=0.3, size=(128, 120)).astype(np.float32)
    # Whole-burst persistent carrier (time-median subtraction would erase it!)
    carrier = quiet.copy()
    carrier[40, :] += 6.0

    p_q = persistent_line_statistics(quiet)
    p_c = persistent_line_statistics(carrier)
    assert p_q.shape == (len(PERSISTENT_LINE_FEATURE_NAMES),)
    assert p_c[0] > p_q[0] + 4.0  # persistent_line_max_dex

    v3_a = extract_feature_bank_v3(carrier, level_invariant=True)
    v3_b = extract_feature_bank_v3(carrier + 10.0, level_invariant=True)
    assert v3_a.shape == (92,)
    # Spectral-morphology centroid/bandwidth/wavelets depend slightly on absolute sign,
    # while band means and global mean are dropped and narrowband/persistent stats are exact:
    np.testing.assert_allclose(v3_a[-12:], v3_b[-12:], atol=1e-4)
    assert extract_feature_bank_v3_matrix([quiet, carrier]).shape == (2, 92)


def test_cross_antenna_coherence_statistics():
    rng = np.random.default_rng(5)
    n1 = rng.normal(scale=0.3, size=(128, 120)).astype(np.float32)
    n2 = rng.normal(scale=0.3, size=(128, 120)).astype(np.float32)
    w1, w2 = n1.copy(), n2.copy()
    w1[50:53, :] += 5.0
    w2[50:53, :] += 5.0

    x_bg = cross_antenna_coherence_statistics(n1, n2)
    x_wv = cross_antenna_coherence_statistics(w1, w2)
    assert x_bg.shape == (len(CROSS_ANTENNA_FEATURE_NAMES),)
    assert x_wv[4] > x_bg[4] + 0.5  # xant_profile_corr


def test_out_of_fold_scores_cover_every_background_once():
    bg = np.arange(0, 50)
    ev = np.arange(50, 60)

    def fit_and_score(train_idx):
        all_idx = np.arange(60)
        d = (
            np.abs(all_idx[:, None] - np.asarray(train_idx)[None, :])
            .min(1)
            .astype(float)
        )
        return {"toy": d}

    oof = out_of_fold_scores(fit_and_score, bg, ev, k=5, seed=0)
    assert oof.background["toy"].shape == (50,)
    assert oof.events["toy"].shape == (5, 10)
    assert not np.isnan(oof.background["toy"]).any()
    assert all(len(te) == 10 for te in oof.test_folds)
    folds = background_folds(bg, k=5, seed=0)
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == bg.tolist()
