#!/usr/bin/env python
"""Reproduce the class-stratified EMBER-U1 / EMBER-U2 paper benchmark from public data.

The released catalog (``catalog/ember_catalog_v1.csv``) lists, for each of the
536 publicly matched bursts (across 35 FIELDS DBM CDF files), its CDF file name,
burst index, UTC start time, sampling rate, and morphological label. This script:

1. Downloads any missing FIELDS DBM CDF files from NASA CDAWeb (``--download``)
   or reads them from ``--data-dir`` (multiple directories may be passed).
2. Recomputes physical log-frequency PSD spectrograms (2048-point Hann STFT,
   90% overlap, PSD scaling ``V^2 Hz^-1``, 4x frame averaging, 256 log-spaced
   frequency bins) for both opposing antenna pairs (``dvac12`` and ``dvac34``).
3. Extracts the 92-dimensional level-invariant v3 feature bank (80 spectral
   morphology + narrowband statistics + 12 frequency-detrended persistent-carrier
   statistics) and frozen ImageNet WideResNet-50 PatchCore patch features.
4. Within each evaluable sampling-rate class (18.75 kS/s and 150 kS/s), runs the
   strict K-fold out-of-fold background-only protocol: PCA (30 PCs), kNN (k=10),
   and PatchCore (k=5) are fitted on 4/5 of labeled background only and score
   the held-out fold and all class events.
5. Combines PCA and PatchCore per antenna into EMBER-U1 (minimum empirical
   p-value) and combines ``dvac12`` and ``dvac34`` via Fisher's method into
   EMBER-U2. Because every stage is neural-training-free and deterministic,
   results are bit-reproducible across runs.

Usage:
    python scripts/run_paper_cv.py --data-dir data --download
    python scripts/run_paper_cv.py --data-dir data data_ext --k 5 --seed 42 --out results.npz
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ember.anomaly as ad  # noqa: E402
from ember.anomaly.crossval import out_of_fold_scores  # noqa: E402
from ember.anomaly.narrowband import (  # noqa: E402
    cross_antenna_coherence_statistics,
    extract_feature_bank_v3_matrix,
)
from ember.anomaly.patchcore import score_patch_embeddings  # noqa: E402
from ember.anomaly.union import (  # noqa: E402
    fisher_coincidence,
    fit_pca_residual_scores,
    min_p_union,
    recovery_at_far,
)
from ember.spectrograms import (  # noqa: E402
    compute_log_psd_spectrogram,
    load_dual_voltage_bursts,
)

CDAWEB = "https://cdaweb.gsfc.nasa.gov/sp_phys/data/psp/fields/l2/dfb_dbm_{kind}/{year}/{name}"
RATE_NAME = {18750: "18.75 kS/s", 37500: "37.5 kS/s", 150000: "150 kS/s"}


def kind_of(name: str) -> str:
    return "dvac" if "_dvac_" in name else "vac"


def find_cdf(name: str, data_dirs: list[Path]) -> Path | None:
    for d in data_dirs:
        p = d / name
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def download_missing(names: set[str], data_dirs: list[Path]) -> None:
    target_dir = data_dirs[0]
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(names):
        if find_cdf(name, data_dirs) is not None:
            continue
        year = name.split("_")[-2][:4]
        url = CDAWEB.format(kind=kind_of(name), year=year, name=name)
        print(f"downloading {name}", flush=True)
        urllib.request.urlretrieve(url, target_dir / name)


def load_catalog_dual_spectrograms(
    cat: pd.DataFrame,
    data_dirs: list[Path],
    *,
    time_bin: int = 4,
    n_log_bins: int = 256,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    specs12: list[np.ndarray | None] = [None] * len(cat)
    specs34: list[np.ndarray | None] = [None] * len(cat)
    for name, rows in cat.groupby("cdf_file"):
        cdf_path = find_cdf(name, data_dirs)
        if cdf_path is None:
            raise FileNotFoundError(
                f"Missing {name} in {[str(d) for d in data_dirs]}; pass --download to fetch from CDAWeb."
            )
        b12, b34, fs_arr, _ = load_dual_voltage_bursts(cdf_path, kind=kind_of(name))
        for i, r in rows.iterrows():
            bi = int(r.burst_index)
            fs = float(fs_arr[bi])
            _, _, s12 = compute_log_psd_spectrogram(
                b12[bi], fs, time_bin=time_bin, n_log_bins=n_log_bins
            )
            _, _, s34 = compute_log_psd_spectrogram(
                b34[bi], fs, time_bin=time_bin, n_log_bins=n_log_bins
            )
            specs12[i] = s12
            specs34[i] = s34
        print(f"  {name}: {len(rows)} catalog bursts", flush=True)
    return specs12, specs34


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--catalog",
        default=str(
            Path(__file__).resolve().parents[1] / "catalog/ember_catalog_v1.csv"
        ),
    )
    parser.add_argument(
        "--data-dir",
        nargs="+",
        required=True,
        help="one or more directories holding (or receiving) the DBM CDF files",
    )
    parser.add_argument(
        "--download", action="store_true", help="download missing CDF files from CDAWeb"
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time-bin", type=int, default=4)
    parser.add_argument("--log-freq-bins", type=int, default=256)
    parser.add_argument("--pca-components", type=int, default=30)
    parser.add_argument(
        "--min-background",
        type=int,
        default=100,
        help="skip sampling rates with fewer labeled backgrounds",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--out",
        default=None,
        help="optional .npz path to save out-of-fold scores per sampling rate",
    )
    args = parser.parse_args()

    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    cat = pd.read_csv(args.catalog)
    cat = cat[cat.cdf_file.notna() & (cat.cdf_file != "")].reset_index(drop=True)
    data_dirs = [Path(d) for d in args.data_dir]
    if args.download:
        download_missing(set(cat.cdf_file), data_dirs)

    n_files = cat["cdf_file"].nunique()
    print(
        f"{len(cat)} catalog bursts across {n_files} public CDF files; "
        "recomputing dual-antenna log-frequency PSD spectrograms …",
        flush=True,
    )
    specs12, specs34 = load_catalog_dual_spectrograms(
        cat, data_dirs, time_bin=args.time_bin, n_log_bins=args.log_freq_bins
    )

    feats12 = extract_feature_bank_v3_matrix(specs12, level_invariant=True)
    feats34 = extract_feature_bank_v3_matrix(specs34, level_invariant=True)
    xant = np.asarray(
        [cross_antenna_coherence_statistics(a, b) for a, b in zip(specs12, specs34)],
        dtype=np.float32,
    )

    pc_det = ad.PatchCoreDetector(pool_size=4, knn_k=5, device=args.device)
    patches12 = pc_det._extract_patch_features(specs12)
    patches34 = pc_det._extract_patch_features(specs34)

    def fit_and_score(train_idx: np.ndarray) -> dict[str, np.ndarray]:
        pca12 = fit_pca_residual_scores(
            feats12[train_idx], feats12, n_components=args.pca_components, seed=0
        )
        pca34 = fit_pca_residual_scores(
            feats34[train_idx], feats34, n_components=args.pca_components, seed=0
        )
        pc12 = score_patch_embeddings(patches12[train_idx], patches12, knn_k=5)
        pc34 = score_patch_embeddings(patches34[train_idx], patches34, knn_k=5)

        keep = feats12[train_idx].std(axis=0) > 1e-3
        sc = StandardScaler().fit(feats12[train_idx][:, keep])
        xtr = np.clip(sc.transform(feats12[train_idx][:, keep]), -10.0, 10.0)
        xall = np.clip(sc.transform(feats12[:, keep]), -10.0, 10.0)
        d, _ = NearestNeighbors(n_neighbors=10).fit(xtr).kneighbors(xall)
        return {
            "PCA": pca12,
            "PatchCore": pc12,
            "kNN": d.mean(axis=1),
            "PCA_34": pca34,
            "PatchCore_34": pc34,
        }

    saved = {}
    for rate, sub in cat.groupby("sampling_rate_Hz"):
        bg = sub.index[sub.label == 0].to_numpy()
        ev = sub.index[sub.label > 0].to_numpy()
        name = RATE_NAME.get(int(rate), f"{rate} S/s")
        if len(bg) < args.min_background:
            print(
                f"\n{name}: {len(bg)} labeled backgrounds, {len(ev)} events "
                "(skipped; insufficient labeled background)"
            )
            continue

        print(f"\n=== {name}: {len(bg)} backgrounds, {len(ev)} events ===", flush=True)
        oof = out_of_fold_scores(
            fit_and_score, bg, ev, k=args.k, seed=args.seed, verbose=True
        )
        labels = cat.label.to_numpy()[ev]

        # Single-antenna EMBER-U1 (dvac12) and secondary pair (dvac34)
        ref12 = {"PCA": oof.background["PCA"], "PatchCore": oof.background["PatchCore"]}
        u12_bg = min_p_union(ref12, ref12)
        u12_ev = min_p_union(ref12, {m: oof.events[m] for m in ref12})

        ref34 = {
            "PCA": oof.background["PCA_34"],
            "PatchCore": oof.background["PatchCore_34"],
        }
        u34_bg = min_p_union(ref34, ref34)
        u34_ev = min_p_union(
            ref34,
            {"PCA": oof.events["PCA_34"], "PatchCore": oof.events["PatchCore_34"]},
        )

        # Two-antenna Fisher coincidence EMBER-U2
        u2_bg = fisher_coincidence(u12_bg, u34_bg, u12_bg, u34_bg)
        u2_ev = fisher_coincidence(u12_bg, u34_bg, u12_ev, u34_ev)

        all_bg = {**oof.background, "EMBER-U1": u12_bg, "EMBER-U2": u2_bg}
        all_ev = {**oof.events, "EMBER-U1": u12_ev, "EMBER-U2": u2_ev}

        for det in ("EMBER-U2", "EMBER-U1", "PCA", "PatchCore", "kNN"):
            r1 = recovery_at_far(all_bg[det], all_ev[det], 0.01, event_labels=labels)
            r5 = recovery_at_far(all_bg[det], all_ev[det], 0.05, event_labels=labels)
            auc = roc_auc_score(
                np.concatenate([np.zeros(len(bg)), np.ones(len(ev))]),
                np.concatenate([all_bg[det], all_ev[det].mean(axis=0)]),
            )
            per_lab = "  ".join(
                f"L{lab}={100 * r1[f'tpr_label{lab}']:5.1f}%"
                for lab in (1, 2)
                if f"tpr_label{lab}" in r1
            )
            print(
                f"  {det:10s} | @1%: {100 * r1['tpr']:5.1f}% "
                f"[{100 * r1['tpr_ci'][0]:4.1f}, {100 * r1['tpr_ci'][1]:5.1f}] "
                f"({per_lab}) | @5%: {100 * r5['tpr']:5.1f}% | AUC={auc:.3f}"
            )

        print(
            f"  Cross-antenna prof_corr medians: "
            f"bg={np.median(xant[bg, 4]):.3f}, "
            f"L1={np.median(xant[ev[labels == 1], 4]):.3f}, "
            f"L2={np.median(xant[ev[labels == 2], 4]):.3f}"
        )
        saved[int(rate)] = (oof, all_bg, all_ev)

    if args.out:
        arrays = {}
        for rate, (oof, all_bg, all_ev) in saved.items():
            for det in ("EMBER-U2", "EMBER-U1", "PCA", "PatchCore", "kNN"):
                arrays[f"{rate}_bg_{det}"] = all_bg[det]
                arrays[f"{rate}_ev_{det}"] = all_ev[det]
            arrays[f"{rate}_bg_ids"] = cat.catalog_id.to_numpy()[oof.background_idx]
            arrays[f"{rate}_ev_ids"] = cat.catalog_id.to_numpy()[oof.event_idx]
        np.savez(args.out, **arrays)
        print("saved", args.out)


if __name__ == "__main__":
    main()
