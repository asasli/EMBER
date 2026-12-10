"""Spectrogram utilities shared by the EMBER CLI, notebooks, and paper reproduction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cdflib
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


@dataclass
class SpectrogramRecord:
    """In-memory spectrogram representation for one burst."""

    name: str
    f_log: np.ndarray
    sxx_log: np.ndarray
    t: np.ndarray
    fs: float
    timestamp: str


def _tt2000_to_utc_grid(
    time_tt2000: np.ndarray, *, endpoints_only: bool = True
) -> list[np.ndarray]:
    if endpoints_only and time_tt2000.ndim == 2 and time_tt2000.shape[1] >= 2:
        # Converting only the first two samples per burst preserves the exact UTC
        # start timestamp and sampling interval dt while avoiding 524k conversions/burst.
        return [cdflib.cdfepoch.to_datetime(t[:2]) for t in time_tt2000]
    return [cdflib.cdfepoch.to_datetime(t) for t in time_tt2000]


def _time_delta_ns(delta) -> float:
    if hasattr(delta, "total_seconds"):
        return float(delta.total_seconds()) * 1e9
    try:
        return float(np.asarray(delta, dtype="timedelta64[ns]").astype(np.int64))
    except Exception:
        return float(delta.astype(float))


def _sampling_frequency(burst_time: np.ndarray) -> float:
    return 1.0 / (_time_delta_ns(burst_time[1] - burst_time[0]) * 1e-9)


def load_voltage_bursts(
    cdf_path: str | Path,
    *,
    kind: str = "dvac",
    probes: str = "12",
    fast_timestamps: bool = True,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load burst voltage traces and timestamps from a DVAC or VAC CDF file."""

    cdf_path = Path(cdf_path)
    data = cdflib.CDF(str(cdf_path))

    if kind == "dvac":
        var_name = f"psp_fld_l2_dfb_dbm_dvac{probes}"
        bursts = np.array(data.varget(var_name))
        time_tt2000 = np.array(
            data.varget("psp_fld_l2_dfb_dbm_dvac_time_series_TT2000")
        )
    elif kind == "vac":
        if probes == "12":
            vac_a = np.array(data.varget("psp_fld_l2_dfb_dbm_vac1"))
            vac_b = np.array(data.varget("psp_fld_l2_dfb_dbm_vac2"))
        else:
            vac_a = np.array(data.varget("psp_fld_l2_dfb_dbm_vac3"))
            vac_b = np.array(data.varget("psp_fld_l2_dfb_dbm_vac4"))
        bursts = vac_a - vac_b
        time_tt2000 = np.array(data.varget("psp_fld_l2_dfb_dbm_vac_time_series_TT2000"))
    else:
        raise ValueError("kind must be either 'dvac' or 'vac'")

    return bursts, _tt2000_to_utc_grid(time_tt2000, endpoints_only=fast_timestamps)


def load_dual_voltage_bursts(
    cdf_path: str | Path,
    *,
    kind: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load both opposing antenna pairs (12 and 34), sampling rates, and UTC starts.

    Computes ``fs`` directly from raw int64 TT2000 sample spacing and converts only
    the start sample of each burst to UTC for fast archive processing.
    """

    cdf_path = Path(cdf_path)
    if kind is None:
        kind = "dvac" if "_dvac_" in cdf_path.name.lower() else "vac"

    data = cdflib.CDF(str(cdf_path))
    if kind == "dvac":
        b12 = np.asarray(data.varget("psp_fld_l2_dfb_dbm_dvac12"), dtype=np.float64)
        b34 = np.asarray(data.varget("psp_fld_l2_dfb_dbm_dvac34"), dtype=np.float64)
        tt = np.asarray(
            data.varget("psp_fld_l2_dfb_dbm_dvac_time_series_TT2000"), dtype=np.int64
        )
    elif kind == "vac":
        v1 = np.asarray(data.varget("psp_fld_l2_dfb_dbm_vac1"), dtype=np.float64)
        v2 = np.asarray(data.varget("psp_fld_l2_dfb_dbm_vac2"), dtype=np.float64)
        b12 = v1 - v2
        del v1, v2
        v3 = np.asarray(data.varget("psp_fld_l2_dfb_dbm_vac3"), dtype=np.float64)
        v4 = np.asarray(data.varget("psp_fld_l2_dfb_dbm_vac4"), dtype=np.float64)
        b34 = v3 - v4
        del v3, v4
        tt = np.asarray(
            data.varget("psp_fld_l2_dfb_dbm_vac_time_series_TT2000"), dtype=np.int64
        )
    else:
        raise ValueError("kind must be either 'dvac' or 'vac'")

    dt_ns = (tt[:, 1] - tt[:, 0]).astype(np.float64)
    fs_arr = 1e9 / dt_ns
    starts = [str(cdflib.cdfepoch.to_datetime(t0)[0]) for t0 in tt[:, :1]]
    return b12, b34, fs_arr, starts


def resample_log_frequency(
    f_lin: np.ndarray,
    s_lin_log10: np.ndarray,
    *,
    n_log_bins: int = 256,
    f_min: float | None = None,
    f_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a linear-frequency log10-power spectrogram onto a logarithmic frequency grid.

    Uses log10-frequency linear interpolation where the log grid is finer than the
    linear STFT spacing and bin-averaging where the log grid is coarser.
    """

    f_lin = np.asarray(f_lin, dtype=np.float64)
    s_lin = np.asarray(s_lin_log10, dtype=np.float32)
    f_lo = float(f_lin[0]) if f_min is None else float(f_min)
    f_hi = float(f_lin[-1]) if f_max is None else float(f_max)

    log_edges = np.linspace(np.log10(f_lo), np.log10(f_hi), n_log_bins + 1)
    edges = 10.0**log_edges
    centers = 10.0 ** (0.5 * (log_edges[:-1] + log_edges[1:]))
    log_f_lin = np.log10(f_lin)

    out = np.empty((n_log_bins, s_lin.shape[1]), dtype=np.float32)
    left = np.searchsorted(f_lin, edges[:-1], side="left")
    right = np.searchsorted(f_lin, edges[1:], side="right")

    for i in range(n_log_bins):
        l_idx, r_idx = int(left[i]), int(right[i])
        if r_idx - l_idx >= 2:
            out[i] = s_lin[l_idx:r_idx].mean(axis=0)
        else:
            lc = 0.5 * (log_edges[i] + log_edges[i + 1])
            pos = int(np.searchsorted(log_f_lin, lc))
            if pos <= 0:
                out[i] = s_lin[0]
            elif pos >= len(log_f_lin):
                out[i] = s_lin[-1]
            else:
                w = (lc - log_f_lin[pos - 1]) / (
                    log_f_lin[pos] - log_f_lin[pos - 1] + 1e-12
                )
                out[i] = (1.0 - w) * s_lin[pos - 1] + w * s_lin[pos]

    return centers.astype(np.float32), out


def compute_log_psd_spectrogram(
    burst_data: np.ndarray,
    fs: float,
    *,
    nperseg: int = 2048,
    noverlap: int | None = 1844,
    time_bin: int = 4,
    n_log_bins: int = 256,
    f_min: float | None = None,
    f_max: float | None = None,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a log-frequency, log10-PSD spectrogram (V^2 Hz^-1) for one burst.

    Returns ``(f_centers_hz, t_binned_s, sxx_log10_psd)``.
    """

    f, t, sxx = signal.spectrogram(
        np.asarray(burst_data, dtype=np.float64),
        float(fs),
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
        axis=0,
    )
    sp = np.log10(np.maximum(sxx[1:], np.finfo(float).tiny)).astype(np.float32)
    if time_bin > 1 and sp.shape[1] >= time_bin:
        t_cut = (sp.shape[1] // time_bin) * time_bin
        sp = sp[:, :t_cut].reshape(sp.shape[0], -1, time_bin).mean(axis=-1)
        t_out = t[:t_cut].reshape(-1, time_bin).mean(axis=-1)
    else:
        t_out = t

    f_centers, sp_log = resample_log_frequency(
        f[1:], sp, n_log_bins=n_log_bins, f_min=f_min, f_max=f_max
    )
    return f_centers, t_out, sp_log


def compute_spectrogram_record(
    burst_data: np.ndarray,
    burst_time: np.ndarray,
    *,
    name: str,
    nperseg: int = 1024,
    noverlap: int | None = None,
    window: str = "hann",
    scaling: str = "density",
    n_log_bins: int | None = None,
    time_bin: int = 1,
) -> SpectrogramRecord:
    """Compute the EMBER spectrogram record for one burst."""

    fs = _sampling_frequency(burst_time)
    f, t, sxx = signal.spectrogram(
        burst_data,
        fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling=scaling,
        axis=0,
    )
    sxx_log = np.log10(np.maximum(sxx[1:, :], np.finfo(float).tiny)).astype(np.float32)
    if time_bin > 1 and sxx_log.shape[1] >= time_bin:
        t_cut = (sxx_log.shape[1] // time_bin) * time_bin
        sxx_log = sxx_log[:, :t_cut].reshape(sxx_log.shape[0], -1, time_bin).mean(-1)
        t = t[:t_cut].reshape(-1, time_bin).mean(-1)

    if n_log_bins is not None:
        f_centers, sxx_log = resample_log_frequency(
            f[1:], sxx_log, n_log_bins=n_log_bins
        )
        f_log = np.log10(f_centers)
    else:
        f_log = np.log10(f[1:])

    return SpectrogramRecord(
        name=name,
        f_log=f_log,
        sxx_log=sxx_log,
        t=t,
        fs=float(fs),
        timestamp=str(burst_time[0]),
    )


def iter_spectrogram_records(
    cdf_path: str | Path,
    *,
    kind: str = "dvac",
    probes: str = "12",
    nperseg: int = 1024,
    noverlap: int | None = None,
    window: str = "hann",
    scaling: str = "density",
    n_log_bins: int | None = None,
    time_bin: int = 1,
) -> Iterable[SpectrogramRecord]:
    """Yield one spectrogram record per burst from a CDF file."""

    bursts, times = load_voltage_bursts(cdf_path, kind=kind, probes=probes)
    for burst_index, (burst_data, burst_time) in enumerate(zip(bursts, times)):
        name = f"{kind}{probes}_burst_{burst_index:03d}"
        yield compute_spectrogram_record(
            burst_data,
            burst_time,
            name=name,
            nperseg=nperseg,
            noverlap=noverlap,
            window=window,
            scaling=scaling,
            n_log_bins=n_log_bins,
            time_bin=time_bin,
        )


def plot_spectrogram(
    record: SpectrogramRecord,
    *,
    ax=None,
    cmap: str = "inferno",
    title: str | None = None,
):
    """Plot a spectrogram record and return the matplotlib axis."""

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    ax.pcolormesh(
        record.t,
        record.f_log,
        record.sxx_log,
        cmap=cmap,
        shading="auto",
    )
    ax.set_ylabel("log10 Frequency [Hz]")
    ax.set_xlabel("Time [s]")
    ax.set_title(title or record.name.replace("_", " "))
    return ax


def save_spectrogram_record(
    record: SpectrogramRecord,
    output_dir: str | Path,
    *,
    fmt: str = "both",
    cmap: str = "inferno",
) -> list[Path]:
    """Save a spectrogram record to disk as PNG and/or NPZ."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / record.name
    saved_paths: list[Path] = []

    if fmt in ("npz", "both"):
        np.savez_compressed(
            base.with_suffix(".npz"),
            f_log=record.f_log,
            Sxx_log=record.sxx_log,
            t=record.t,
            fs=np.array(record.fs),
            timestamp=record.timestamp,
        )
        saved_paths.append(base.with_suffix(".npz"))

    if fmt in ("png", "both"):
        fig, ax = plt.subplots(figsize=(12, 4.5))
        plot_spectrogram(
            record, ax=ax, cmap=cmap, title=f"{record.name} — {record.timestamp}"
        )
        fig.savefig(base.with_suffix(".png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(base.with_suffix(".png"))

    return saved_paths


def create_spectrograms(
    cdf_path: str | Path,
    output_dir: str | Path,
    *,
    kind: str = "dvac",
    probes: str = "12",
    fmt: str = "both",
    nperseg: int = 1024,
    noverlap: int | None = None,
    window: str = "hann",
    scaling: str = "density",
    n_log_bins: int | None = None,
    time_bin: int = 1,
) -> list[Path]:
    """Create and save spectrograms for every burst in a CDF file."""

    saved_paths: list[Path] = []
    for record in iter_spectrogram_records(
        cdf_path,
        kind=kind,
        probes=probes,
        nperseg=nperseg,
        noverlap=noverlap,
        window=window,
        scaling=scaling,
        n_log_bins=n_log_bins,
        time_bin=time_bin,
    ):
        saved_paths.extend(save_spectrogram_record(record, output_dir, fmt=fmt))
    return saved_paths


def create_dvac_spectrograms(
    cdf_path: str | Path,
    output_dir: str | Path,
    *,
    probes: str = "12",
    fmt: str = "both",
    nperseg: int = 1024,
    noverlap: int | None = None,
    scaling: str = "density",
    n_log_bins: int | None = None,
    time_bin: int = 1,
) -> list[Path]:
    """Save spectrograms for a DVAC CDF file."""

    return create_spectrograms(
        cdf_path,
        output_dir,
        kind="dvac",
        probes=probes,
        fmt=fmt,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling=scaling,
        n_log_bins=n_log_bins,
        time_bin=time_bin,
    )


def create_vac_spectrograms(
    cdf_path: str | Path,
    output_dir: str | Path,
    *,
    probes: str = "12",
    fmt: str = "both",
    nperseg: int = 1024,
    noverlap: int | None = None,
    scaling: str = "density",
    n_log_bins: int | None = None,
    time_bin: int = 1,
) -> list[Path]:
    """Save spectrograms for a VAC CDF file."""

    return create_spectrograms(
        cdf_path,
        output_dir,
        kind="vac",
        probes=probes,
        fmt=fmt,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling=scaling,
        n_log_bins=n_log_bins,
        time_bin=time_bin,
    )


def load_saved_spectrogram(npz_path: str | Path) -> SpectrogramRecord:
    """Load a saved spectrogram NPZ file."""

    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=True) as data:
        return SpectrogramRecord(
            name=npz_path.stem,
            f_log=np.array(data["f_log"]),
            sxx_log=np.array(data["Sxx_log"]),
            t=np.array(data["t"]),
            fs=float(np.array(data["fs"]).item()),
            timestamp=str(np.array(data["timestamp"]).item()),
        )
