# EMBER

**E**lectron heating from **M**odulated **B**urst-mode **E**vent **R**ecognition

An open-source, background-only machine-learning pipeline for detecting modulated ion acoustic waves (IAWs), including triggered IAWs (TIAWs) and frequency-dispersed IAWs (FDIAWs), in Parker Solar Probe (PSP) FIELDS Digital Burst Memory (DBM) data, and quantifying their plasma context in the inner heliosphere.

Paper: [arXiv:2605.00162](https://arxiv.org/abs/2605.00162) — Sasli, Seebaluck, Colpitts, & Coughlin (2026)

---

## Overview

EMBER converts Level-2 NASA Parker Solar Probe (PSP) FIELDS DBM electric-field voltage bursts into physical **log-frequency power spectral density (PSD)** spectrograms ($\mathrm{V^2\,Hz^{-1}}$) on both opposing antenna pairs (`dvac12` and `dvac34`), extracts a 92-dimensional level-invariant spectral-morphology and persistent-carrier feature bank alongside frozen ImageNet WideResNet-50 patch embeddings (`PatchCore`), and flags wave candidates using **strictly background-only, label-free anomaly detection**:

- **EMBER-U1 (single antenna):** minimum empirical $p$-value union of deterministic PCA reconstruction residual (30 PCs on the 92-feature v3 bank) and PatchCore ($4\times4$ patches, $k=5$), calibrated strictly on held-out out-of-fold (OOF) background scores.
- **EMBER-U2 (two-antenna coincidence):** combines independent single-antenna EMBER-U1 evidence across PSP's orthogonal boom pairs (`dvac12` and `dvac34`) via Fisher's combined probability statistic $T = -\ln p_{12} - \ln p_{34}$, suppressing single-antenna artifacts and uncorrelated near-perihelion turbulence without fitting any weights to labeled events.

Because every stage of EMBER-U1 and EMBER-U2 is neural-training-free and deterministic, paper results are **bit-reproducible** from the public NASA CDAWeb CDF files.

![EMBER Pipeline](figures/pipeline.png)

## Benchmark Results

Evaluated on the publicly archived catalog [`catalog/ember_catalog_v1.csv`](catalog/ember_catalog_v1.csv) (536 publicly matched bursts across 35 FIELDS DBM CDF files from PSP Encounters 6, 7, 9, 17, and 21: 494 labeled background bursts and 42 event bursts in Label 1 = modulated/TIAW-like and Label 2 = FDIAW). Because DBM sampling rates (18.75, 37.5, and 150 kS/s) change physical frequency coverage and burst duration by factors of 2–8, evaluation is performed **strictly within each sampling-rate class** under 5-fold out-of-fold background scoring (seed 42; 5-seed averages in parentheses):

| Sampling rate | Background / Events | Detector | TPR @ 1% FAR [95% CI] | L1 / L2 @ 1% | TPR @ 5% FAR | ROC AUC |
|---|---|---|---|---|---|---|
| 18.75 kS/s (E9) | 283 / 8 | **EMBER-U2 (2-ant)** | **100.0%** [63.1, 100.0] (5-seed: 100.0 ± 0.0%) | 100% / 100% | **100.0%** | **1.000** |
| 18.75 kS/s (E9) | 283 / 8 | EMBER-U1 (1-ant) | 92.5% [47.3, 99.7] (5-seed: 91.0 ± 4.1%) | 97% / 60% | 100.0% | 0.999 |
| 150 kS/s (E7/17/21) | 211 / 18 | **EMBER-U2 (2-ant)** | **76.7%** [52.4, 93.6] (5-seed: 68.2 ± 6.2%) | 80% / 71% | **88.9%** | **0.989** |
| 150 kS/s (E7/17/21) | 211 / 18 | EMBER-U1 (1-ant) | 65.6% [41.0, 86.7] (5-seed: 64.7 ± 7.2%) | 66% / 66% | 95.6% | 0.987 |

- **Perihelion-only zero-confound control (E9, $R < 26\,R_\odot$: 60 bg, 8 ev):** restricting E9 strictly to near-perihelion removes the radial-distance separation between aphelion ($67\,R_\odot$) and perihelion ($16\text{--}21\,R_\odot$) bursts. Single-antenna EMBER-U1 drops to 35% @ 1.7% FAR (AUC 0.965), whereas two-antenna **EMBER-U2 maintains 100.0% recovery (8/8, AUC 1.000)**.
- **Cross-encounter and cross-rate generalization (LOEO, shared 75–9,000 Hz, 3.5-s physical grid):** training strictly on E17 (150 kS/s) transfers to unseen E9 (18.75 kS/s) with **AUC = 0.991** (100% TPR @ 5% FAR) and to unseen E6/E7 (37.5 kS/s, 16 events) with **PatchCore AUC = 0.950**.

![Recovery vs FAR](figures/F_tpr_vs_far.png)

### Per-event detection map

For each catalog event (column; Label 1 left, Label 2 right) and detector (row), the color gives the out-of-fold labeled-background false-alarm rate at which the event is first flagged (dark = $<1\%$, white = $\ge 10\%$). All seven modulated events missed at 1% FAR by the earlier linear-frequency single-antenna baseline (`#259, #260, #6, #7, #8, #413, #536`) drop to `0%` mean-score FAR under EMBER-U2.

![Detection map](figures/F_detection_map.png)

### Reproducing the paper results

```bash
python scripts/run_paper_cv.py --data-dir data --download
```

This downloads the 35 public FIELDS DBM CDF files referenced in `catalog/ember_catalog_v1.csv` from NASA CDAWeb, recomputes every dual-antenna log-frequency PSD spectrogram, extracts the 92-feature v3 bank and WideResNet-50 PatchCore patch features, runs the 5-fold out-of-fold protocol within each evaluable sampling-rate class, and reproduces the EMBER-U1 and EMBER-U2 table above bit-for-bit.

Note on preprint history: version 1 of the preprint (`arXiv:2605.00162v1`) reported 93% recovery from a pooled-rate evaluation calibrated on 100 background bursts; that result is superseded by the strictly stratified, out-of-fold evaluation above.

## Installation

```bash
pip install -e .
```

For development (testing and linting):

```bash
pip install -e .[dev]
```

For anomaly detection (PyTorch, torchvision, scikit-learn, PyWavelets, Zuko):

```bash
pip install -e .[anomaly]
```

## Data Sources

EMBER ingests public NASA Parker Solar Probe Level-2 FIELDS DBM burst products:

- **DVAC** (`PSP_FLD_L2_DFB_DBM_DVAC`, DOI `10.48322/6rwq-2e67`, default version `v02`): differential voltage between opposing antennas (`dvac12`, `dvac34`).
- **VAC** (`PSP_FLD_L2_DFB_DBM_VAC`, DOI `10.48322/qvh5-g747`, default version `v03`): single-ended probe voltages differenced as `dvac12 = vac1 - vac2` and `dvac34 = vac3 - vac4`.

Each 6-hour CDF file contains multiple bursts of 524,288 samples. Data are hosted at NASA CDAWeb (`https://cdaweb.gsfc.nasa.gov/sp_phys/data/psp/fields/l2/`) and Berkeley SSL (`https://research.ssl.berkeley.edu/data/psp/data/sci/fields/l2/`).

## Package API

### 1. Dual-antenna log-frequency PSD spectrograms

```python
from ember.spectrograms import (
    load_dual_voltage_bursts,
    compute_log_psd_spectrogram,
    resample_log_frequency,
)

b12, b34, fs_arr, starts = load_dual_voltage_bursts("data/psp_fld_l2_dfb_dbm_vac_2021080818_v03.cdf")
f_hz, t_s, spec12 = compute_log_psd_spectrogram(b12[0], fs_arr[0], nperseg=2048, noverlap=1844, time_bin=4, n_log_bins=256)
_, _, spec34 = compute_log_psd_spectrogram(b34[0], fs_arr[0], nperseg=2048, noverlap=1844, time_bin=4, n_log_bins=256)
```

### 2. Feature banks, PatchCore, and EMBER-U1 / EMBER-U2

```python
import ember.anomaly as ad

# 92-dim level-invariant v3 feature bank (80 morphology+narrowband + 12 persistent-carrier)
X12 = ad.extract_feature_bank_v3_matrix(specs12, level_invariant=True)
X34 = ad.extract_feature_bank_v3_matrix(specs34, level_invariant=True)

# Cross-antenna coherence diagnostic (index 4 = continuum-detrended profile correlation)
xant = [ad.cross_antenna_coherence_statistics(a, b) for a, b in zip(specs12, specs34)]

# Frozen WideResNet-50 PatchCore embeddings + fast exact BLAS GEMM k-NN scoring
pc = ad.PatchCoreDetector(pool_size=4, knn_k=5)
P12 = pc._extract_patch_features(specs12)
scores_pc = ad.score_patch_embeddings(P12[train_idx], P12, knn_k=5)

# Deterministic PCA residual + label-free min-p union + two-antenna Fisher coincidence
scores_pca = ad.fit_pca_residual_scores(X12[train_idx], X12, n_components=30)
u1 = ad.min_p_union({"PCA": oof_pca12, "PC": oof_pc12}, {"PCA": scores_pca, "PC": scores_pc})
u2 = ad.fisher_coincidence(oof_u1_12, oof_u1_34, u1_12, u1_34)
```

### Module overview

| Module | Contents |
|---|---|
| `ember.download` | CDAWeb downloader (`download_products`, `build_url`, `v02`/`v03`/`auto` version handling) |
| `ember.spectrograms` | Fast DVAC/VAC loaders, `load_dual_voltage_bursts`, `compute_log_psd_spectrogram`, `resample_log_frequency` |
| `ember.anomaly.narrowband` | `extract_feature_bank_v2`, `extract_feature_bank_v3`, `persistent_line_statistics`, `cross_antenna_coherence_statistics` |
| `ember.anomaly.patchcore` | `PatchCoreDetector` (frozen WideResNet-50) and exact BLAS GEMM `score_patch_embeddings` |
| `ember.anomaly.union` | `min_p_union`, `fisher_coincidence`, `fit_pca_residual_scores`, `threshold_at_far`, `recovery_at_far`, `clopper_pearson` |
| `ember.anomaly.crossval` | `background_folds`, `out_of_fold_scores`, `OutOfFoldScores` |
| `ember.anomaly.features` | Base 75-feature spectral-morphology bank and `PhysicsAugmenter` |
| `ember.anomaly.classical` / `neural` / `detectors` | Additional benchmark detectors (MAF, kNN, IForest, LOF, Mahalanobis, AE, VAE, BandDeviation, LocalPatch) |
| `ember.anomaly.pipeline` / `ensemble` | Legacy experimental pipeline helpers (superseded by the label-free EMBER-U1/U2 protocol above) |
| `ember.mhd` | MHD & Alfvénic plasma diagnostics (`compute_mhd_diagnostics`, `compute_hcs_distance_hr`, `ballistic_launch_longitude`, `summarize_mhd_comparison`, `plot_mhd_context`) |

### Frontside SDO-visible manifest and MHD context

[`catalog/frontside_dbm_manifest.csv`](catalog/frontside_dbm_manifest.csv) indexes 141 near-Sun ($R \le 40\,R_\odot$), frontside SDO-visible ($|\phi_{\mathrm{launch}}| \le 75^\circ$) 6-hour PSP FIELDS DBM blocks (including 55 matched-$R \le 26\,R_\odot$ core blocks across Encounters 7–22) for linking in-situ wave detections to solar-disk observations. Given a burst-level CSV containing EMBER flags and MAG/SPAN-Ai/SQTN columns, `scripts/run_mhd_context.py` reproduces the MHD comparison table and 4-panel figure (`figures/F_mhd_context.png`):

```bash
python scripts/run_mhd_context.py --input-csv path/to/frontside_ember_bursts.csv --r-max 26 --output-figure figures/F_mhd_context.png
```

## Command-Line Entry Points

```bash
# Download DVAC (defaults to v02) or VAC (defaults to v03; --version auto tries fallback)
ember-download --kind dvac --date 2020-09-25 --hour 06
ember-download --kind vac --date 2021-08-08 --all-hours

# Generate log-frequency PSD spectrograms
ember-spectrograms-dvac data/psp_fld_l2_dfb_dbm_dvac_2020092506_v02.cdf --output output/dvac/ --nperseg 2048 --noverlap 1844 --log-freq-bins 256 --time-bin 4
ember-spectrograms-vac data/psp_fld_l2_dfb_dbm_vac_2021080818_v03.cdf --output output/vac/ --nperseg 2048 --noverlap 1844 --log-freq-bins 256 --time-bin 4

# Legacy anomaly detection demo
python scripts/anomaly_api_demo.py path/to/dataset.pkl --quick
```

## License

MIT License — see [`LICENSE`](LICENSE).

## Citation

Machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff). If you use EMBER or the released catalog, please cite:

```bibtex
@article{sasli2026ember,
  title   = {EMBER: Background-Only Two-Antenna Machine-Learning Detection of Modulated and Frequency-Dispersed Ion Acoustic Waves in Parker Solar Probe FIELDS Burst Data},
  author  = {Sasli, Argyro and Seebaluck, Karish and Colpitts, Chris and Coughlin, Michael W.},
  journal = {arXiv preprint arXiv:2605.00162},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.00162}
}
```
