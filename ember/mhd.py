"""MHD, sub-Alfvénic, and SDO frontside ballistic-mapping diagnostics for EMBER."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

MU0 = 4.0e-7 * np.pi  # Vacuum permeability [H m^-1]
PROTON_MASS = 1.67262192369e-27  # Proton mass [kg]
E_CHARGE = 1.602176634e-19  # Elementary charge [C = J eV^-1]
R_SUN_KM = 695_700.0  # Solar radius [km]
OMEGA_EARTH_DEG_PER_DAY = 360.0 / 365.25636  # Earth orbital rate [deg day^-1]

DEFAULT_SUMMARY_COLUMNS = (
    "ti_ev",
    "vr_kms",
    "te_ev",
    "te_ti_ratio",
    "bmag_nt",
    "b_norm_20rs",
    "alfven_mach",
    "beta_e",
    "beta_i",
    "sb_deflection_deg",
    "hcs_dist_hr",
)


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Cliff's delta effect size in [-1, 1] from two samples.

    Positive values indicate that sample ``x`` tends to be larger than ``y``.
    """

    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    xa = xa[np.isfinite(xa)]
    ya = ya[np.isfinite(ya)]
    if xa.size == 0 or ya.size == 0:
        return float("nan")
    u_stat, _ = mannwhitneyu(xa, ya, alternative="two-sided")
    return float(2.0 * u_stat / (xa.size * ya.size) - 1.0)


def ballistic_launch_longitude(
    r_rsun: np.ndarray | float,
    hgs_lon_deg: np.ndarray | float,
    vr_kms: np.ndarray | float = 350.0,
    *,
    r_ss_rsun: float = 2.5,
    vr_clip_kms: tuple[float, float] = (150.0, 900.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Map PSP heliographic Stonyhurst coordinates back to solar-source launch.

    Parameters
    ----------
    r_rsun:
        Heliocentric distance in solar radii.
    hgs_lon_deg:
        Spacecraft Stonyhurst heliographic longitude in degrees (Earth = 0 deg,
        West limb = +90 deg, East limb = -90 deg).
    vr_kms:
        Radial solar-wind speed in km/s used for ballistic propagation from the
        source surface ``r_ss_rsun``.
    r_ss_rsun:
        Assumed source-surface radius in solar radii (default 2.5 R_sun).
    vr_clip_kms:
        Min/max speed bounds in km/s to guard against unphysical wind speeds.

    Returns
    -------
    dt_hr:
        Ballistic transit time in hours from ``r_ss_rsun`` to ``r_rsun``.
    lon_launch_deg:
        Stonyhurst longitude in [-180, 180) degrees at parcel launch time
        ``t_0 = t - dt_hr``.
    """

    r_arr = np.asarray(r_rsun, dtype=float)
    lon_arr = np.asarray(hgs_lon_deg, dtype=float)
    vr_arr = np.broadcast_to(
        np.asarray(vr_kms, dtype=float), np.broadcast(r_arr, lon_arr).shape
    )
    vr_safe = np.clip(
        np.where(np.isfinite(vr_arr), vr_arr, 350.0), vr_clip_kms[0], vr_clip_kms[1]
    )

    dist_km = np.maximum(r_arr - float(r_ss_rsun), 0.0) * R_SUN_KM
    dt_hr = (dist_km / vr_safe) / 3600.0
    lon_launch = (
        (lon_arr + OMEGA_EARTH_DEG_PER_DAY * (dt_hr / 24.0) + 180.0) % 360.0
    ) - 180.0
    return dt_hr, lon_launch


def compute_hcs_distance_hr(
    times_utc: Sequence[pd.Timestamp] | pd.Series,
    br_nt: Sequence[float] | np.ndarray,
    *,
    min_run_samples: int = 15,
) -> np.ndarray:
    """Compute distance in hours to the nearest sustained B_R polarity reversal.

    Brief magnetic switchbacks shorter than ``min_run_samples`` consecutive
    samples are ignored by requiring sustained opposite-sign runs on both sides
    of a candidate heliospheric current sheet (HCS) crossing.
    """

    ts = pd.to_datetime(times_utc, utc=True)
    br = np.asarray(br_nt, dtype=float)
    n = len(br)
    if n == 0:
        return np.array([], dtype=float)

    valid = np.isfinite(br) & (br != 0.0)
    if valid.sum() < 2 * min_run_samples:
        return np.full(n, np.nan, dtype=float)

    t_sec = (
        (ts - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
    ).to_numpy(dtype=float)
    sign = np.where(valid, np.sign(br), 0.0)

    # Collapse consecutive identical signs into runs (ignoring NaN/zero gaps)
    valid_idx = np.flatnonzero(valid)
    v_sign = sign[valid_idx]
    change_pos = np.flatnonzero(np.diff(v_sign) != 0) + 1
    run_starts = np.concatenate([[0], change_pos])
    run_ends = np.concatenate([change_pos, [len(v_sign)]])
    run_lengths = run_ends - run_starts
    run_signs = v_sign[run_starts]

    sustained = np.flatnonzero(run_lengths >= int(min_run_samples))
    crossing_times: list[float] = []
    for k in range(len(sustained) - 1):
        r1, r2 = sustained[k], sustained[k + 1]
        if run_signs[r1] != run_signs[r2]:
            idx_before = valid_idx[run_ends[r1] - 1]
            idx_after = valid_idx[run_starts[r2]]
            crossing_times.append(0.5 * (t_sec[idx_before] + t_sec[idx_after]))

    if not crossing_times:
        return np.full(n, np.nan, dtype=float)

    c_arr = np.asarray(crossing_times, dtype=float)
    dist_sec = np.min(np.abs(t_sec[:, None] - c_arr[None, :]), axis=1)
    return dist_sec / 3600.0


def compute_mhd_diagnostics(
    df: pd.DataFrame,
    *,
    bmag_col: str = "bmag_nt",
    br_col: str = "br_nt",
    bt_col: str = "bt_nt",
    bn_col: str = "bn_nt",
    ni_col: str = "ni_cm3",
    ne_col: str = "ne_cm3",
    vr_col: str = "vr_kms",
    te_col: str = "te_ev",
    ti_col: str = "ti_ev",
    r_col: str = "r_rsun",
    r_ref_rsun: float = 20.0,
    polarity_sign: np.ndarray | float | None = None,
    polarity_window: int = 121,
) -> pd.DataFrame:
    """Compute derived MHD and solar-wind plasma diagnostics for burst tables.

    Adds or updates ``bmag_nt`` (if only RTN components are given), ``va_kms``,
    ``alfven_mach``, ``beta_e``, ``beta_i``, ``te_ti_ratio``, ``b_norm_20rs``,
    ``br_over_b``, and ``sb_deflection_deg`` on a copy of ``df``.
    """

    out = df.copy()

    # Magnetic field magnitude [nT]
    if bmag_col in out.columns:
        b_nt = pd.to_numeric(out[bmag_col], errors="coerce").to_numpy(dtype=float)
    elif all(c in out.columns for c in (br_col, bt_col, bn_col)):
        br_v = pd.to_numeric(out[br_col], errors="coerce").to_numpy(dtype=float)
        bt_v = pd.to_numeric(out[bt_col], errors="coerce").to_numpy(dtype=float)
        bn_v = pd.to_numeric(out[bn_col], errors="coerce").to_numpy(dtype=float)
        b_nt = np.sqrt(br_v**2 + bt_v**2 + bn_v**2)
        out[bmag_col] = b_nt
    else:
        b_nt = np.full(len(out), np.nan, dtype=float)

    b_t = np.where(np.isfinite(b_nt) & (b_nt > 0.0), b_nt * 1e-9, np.nan)

    # Number densities [cm^-3 -> m^-3]; prefer proton density ni, fall back to ne
    ni_cm3 = (
        pd.to_numeric(out[ni_col], errors="coerce").to_numpy(dtype=float)
        if ni_col in out.columns
        else np.full(len(out), np.nan, dtype=float)
    )
    ne_cm3 = (
        pd.to_numeric(out[ne_col], errors="coerce").to_numpy(dtype=float)
        if ne_col in out.columns
        else np.full(len(out), np.nan, dtype=float)
    )
    ni_valid = np.where(np.isfinite(ni_cm3) & (ni_cm3 > 0.0), ni_cm3, np.nan)
    ne_valid = np.where(np.isfinite(ne_cm3) & (ne_cm3 > 0.0), ne_cm3, np.nan)
    n_alfven_m3 = np.where(np.isfinite(ni_valid), ni_valid, ne_valid) * 1e6
    ni_m3 = ni_valid * 1e6
    ne_m3 = ne_valid * 1e6

    # Alfvén speed [km/s] and Alfvén Mach number M_A = |v_r| / v_A
    with np.errstate(divide="ignore", invalid="ignore"):
        va_kms = (b_t / np.sqrt(MU0 * n_alfven_m3 * PROTON_MASS)) / 1e3
    out["va_kms"] = va_kms

    if vr_col in out.columns:
        vr_kms = pd.to_numeric(out[vr_col], errors="coerce").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["alfven_mach"] = np.where(
                np.isfinite(vr_kms) & np.isfinite(va_kms) & (va_kms > 0.0),
                np.abs(vr_kms) / va_kms,
                np.nan,
            )

    # Electron and ion plasma beta: beta_s = 2 * mu_0 * n_s * k_B * T_s / B^2
    b2 = b_t**2
    if te_col in out.columns:
        te_ev = pd.to_numeric(out[te_col], errors="coerce").to_numpy(dtype=float)
        te_ev = np.where(np.isfinite(te_ev) & (te_ev > 0.0), te_ev, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["beta_e"] = (2.0 * MU0 * ne_m3 * te_ev * E_CHARGE) / b2
    else:
        te_ev = np.full(len(out), np.nan, dtype=float)

    if ti_col in out.columns:
        ti_ev = pd.to_numeric(out[ti_col], errors="coerce").to_numpy(dtype=float)
        ti_ev = np.where(np.isfinite(ti_ev) & (ti_ev > 0.0), ti_ev, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["beta_i"] = (2.0 * MU0 * ni_m3 * ti_ev * E_CHARGE) / b2
    else:
        ti_ev = np.full(len(out), np.nan, dtype=float)

    if te_col in out.columns and ti_col in out.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["te_ti_ratio"] = te_ev / ti_ev

    # Radial-normalized magnetic field |B| * (R / R_ref)^2 [nT]
    if r_col in out.columns:
        r_arr = pd.to_numeric(out[r_col], errors="coerce").to_numpy(dtype=float)
        out["b_norm_20rs"] = b_nt * (r_arr / float(r_ref_rsun)) ** 2

    # Switchback deflection angle relative to dominant B_R polarity
    if br_col in out.columns:
        br_nt = pd.to_numeric(out[br_col], errors="coerce").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            br_over_b = np.where(
                np.isfinite(br_nt) & np.isfinite(b_nt) & (b_nt > 0.0),
                np.clip(br_nt / b_nt, -1.0, 1.0),
                np.nan,
            )
        out["br_over_b"] = br_over_b

        if polarity_sign is not None:
            dom_sign = np.broadcast_to(
                np.asarray(polarity_sign, dtype=float), br_nt.shape
            )
        else:
            win = max(1, int(polarity_window))
            med_br = (
                pd.Series(br_nt)
                .rolling(window=win, min_periods=1, center=True)
                .median()
                .to_numpy(dtype=float)
            )
            dom_sign = np.where(med_br >= 0.0, 1.0, -1.0)
        out["sb_deflection_deg"] = np.degrees(
            np.arccos(np.clip(dom_sign * br_over_b, -1.0, 1.0))
        )

    return out


def summarize_mhd_comparison(
    df: pd.DataFrame,
    flag_col: str = "flag_1pct",
    *,
    r_min: float | None = None,
    r_max: float | None = 26.0,
    fs_min_hz: float | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compare MHD and plasma context between flagged and unflagged bursts.

    Runs two-sided Mann-Whitney U tests with Cliff's delta effect size on each
    continuous plasma diagnostic, plus a two-sided Fisher exact test on the
    sub-Alfvénic (``alfven_mach < 1``) burst fraction when ``alfven_mach`` is
    present.
    """

    sub = df.copy()
    if "b_norm_20rs" not in sub.columns and {"bmag_nt", "r_rsun"}.issubset(sub.columns):
        sub["b_norm_20rs"] = sub["bmag_nt"] * (sub["r_rsun"] / 20.0) ** 2

    if r_min is not None and "r_rsun" in sub.columns:
        sub = sub[sub["r_rsun"] >= float(r_min)]
    if r_max is not None and "r_rsun" in sub.columns:
        sub = sub[sub["r_rsun"] <= float(r_max)]
    if fs_min_hz is not None and "fs_hz" in sub.columns:
        sub = sub[sub["fs_hz"] >= float(fs_min_hz)]

    flags = sub[flag_col].astype(bool)
    ev = sub[flags]
    bg = sub[~flags]

    cols = (
        list(columns)
        if columns is not None
        else [c for c in DEFAULT_SUMMARY_COLUMNS if c in sub.columns]
    )
    rows: list[dict[str, object]] = []

    for col in cols:
        if col not in sub.columns:
            continue
        x = pd.to_numeric(ev[col], errors="coerce").dropna().to_numpy(dtype=float)
        y = pd.to_numeric(bg[col], errors="coerce").dropna().to_numpy(dtype=float)
        if x.size == 0 or y.size == 0:
            continue
        _, p_val = mannwhitneyu(x, y, alternative="two-sided")
        rows.append(
            {
                "variable": col,
                "n_flagged": int(x.size),
                "median_flagged": float(np.median(x)),
                "n_unflagged": int(y.size),
                "median_unflagged": float(np.median(y)),
                "cliffs_delta": cliffs_delta(x, y),
                "p_value": float(p_val),
                "test": "mannwhitneyu",
            }
        )

    if "alfven_mach" in sub.columns:
        xe = (
            pd.to_numeric(ev["alfven_mach"], errors="coerce")
            .dropna()
            .to_numpy(dtype=float)
        )
        xb = (
            pd.to_numeric(bg["alfven_mach"], errors="coerce")
            .dropna()
            .to_numpy(dtype=float)
        )
        if xe.size > 0 and xb.size > 0:
            ev_sub = int(np.sum(xe < 1.0))
            ev_sup = int(np.sum(xe >= 1.0))
            bg_sub = int(np.sum(xb < 1.0))
            bg_sup = int(np.sum(xb >= 1.0))
            _, p_fisher = fisher_exact([[ev_sub, ev_sup], [bg_sub, bg_sup]])
            rows.append(
                {
                    "variable": "sub_alfvenic_frac",
                    "n_flagged": int(xe.size),
                    "median_flagged": float(ev_sub / xe.size),
                    "n_unflagged": int(xb.size),
                    "median_unflagged": float(bg_sub / xb.size),
                    "cliffs_delta": float("nan"),
                    "p_value": float(p_fisher),
                    "test": "fisher_exact",
                }
            )

    return pd.DataFrame(rows)


def _format_p(p: float) -> str:
    if not np.isfinite(p):
        return "p = n/a"
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0**exp)
        return rf"$p = {mant:.1f}\times 10^{{{exp}}}$"
    return rf"$p = {p:.3f}$"


def plot_mhd_context(
    df: pd.DataFrame,
    flag_col: str = "flag_1pct",
    *,
    output_path: str | Path | None = None,
    r_min: float | None = None,
    r_max: float | None = 26.0,
    fs_min_hz: float | None = None,
    title: str | None = None,
):
    """Plot 4-panel MHD and Alfvénic context comparing flagged vs unflagged bursts."""

    sub = df.copy()
    if "b_norm_20rs" not in sub.columns and {"bmag_nt", "r_rsun"}.issubset(sub.columns):
        sub["b_norm_20rs"] = sub["bmag_nt"] * (sub["r_rsun"] / 20.0) ** 2

    if r_min is not None and "r_rsun" in sub.columns:
        sub = sub[sub["r_rsun"] >= float(r_min)]
    if r_max is not None and "r_rsun" in sub.columns:
        sub = sub[sub["r_rsun"] <= float(r_max)]
    if fs_min_hz is not None and "fs_hz" in sub.columns:
        sub = sub[sub["fs_hz"] >= float(fs_min_hz)]

    flags = sub[flag_col].astype(bool)
    ev = sub[flags]
    bg = sub[~flags]

    panels = [
        (
            "alfven_mach",
            r"Alfvén Mach number $M_A = |v_r| / v_A$",
            True,
            "(a) Sub-Alfvénic depletion",
        ),
        (
            "beta_e",
            r"Electron plasma beta $\beta_e$",
            True,
            r"(b) Elevated electron $\beta_e$",
        ),
        (
            "b_norm_20rs",
            r"$|B|\,(R / 20\,R_\odot)^2$ [nT]",
            False,
            "(c) Radial-normalized magnetic field",
        ),
        (
            "sb_deflection_deg",
            r"Switchback deflection $\theta_{BR}$ [deg]",
            False,
            "(d) Switchback deflection (null control)",
        ),
    ]

    color_bg = "#CBD5E1"
    edge_bg = "#475569"
    color_ev = "#7C3AED"
    edge_ev = "#4C1D95"

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), constrained_layout=True)
    rng = np.random.default_rng(42)

    for ax, (col, ylabel, use_log, panel_title) in zip(axes.flat, panels):
        if col not in sub.columns:
            ax.set_visible(False)
            continue

        yb = pd.to_numeric(bg[col], errors="coerce").dropna().to_numpy(dtype=float)
        ye = pd.to_numeric(ev[col], errors="coerce").dropna().to_numpy(dtype=float)
        if use_log:
            yb = yb[yb > 0]
            ye = ye[ye > 0]

        if yb.size == 0 or ye.size == 0:
            ax.text(
                0.5,
                0.5,
                "Insufficient data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(panel_title, fontsize=11, fontweight="bold")
            continue

        bp = ax.boxplot(
            [yb, ye],
            positions=[0, 1],
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0F172A", "linewidth": 2.0},
            whiskerprops={"color": "#475569", "linewidth": 1.2},
            capprops={"color": "#475569", "linewidth": 1.2},
        )
        bp["boxes"][0].set(
            facecolor=color_bg, edgecolor=edge_bg, alpha=0.85, linewidth=1.2
        )
        bp["boxes"][1].set(
            facecolor=color_ev, edgecolor=edge_ev, alpha=0.65, linewidth=1.2
        )

        # Jittered strip overlay
        for pos, vals, col_pt in ((0, yb, "#64748B"), (1, ye, "#6D28D9")):
            jitter = rng.uniform(-0.15, 0.15, size=vals.size)
            ax.scatter(
                pos + jitter,
                vals,
                s=11,
                alpha=0.35 if pos == 0 else 0.55,
                color=col_pt,
                edgecolors="none",
                zorder=3,
            )

        if use_log:
            ax.set_yscale("log")

        _, p_val = mannwhitneyu(ye, yb, alternative="two-sided")
        delta = cliffs_delta(ye, yb)
        med_b, med_e = float(np.median(yb)), float(np.median(ye))

        if col == "alfven_mach":
            ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.3, zorder=4)
            y_lo = min(float(np.min(yb)), float(np.min(ye)), 0.15) * 0.7
            ax.axhspan(y_lo, 1.0, color="#FEE2E2", alpha=0.45, zorder=0)
            ax.set_ylim(bottom=y_lo)
            ev_sub = int(np.sum(ye < 1.0))
            bg_sub = int(np.sum(yb < 1.0))
            _, p_fish = fisher_exact(
                [[ev_sub, ye.size - ev_sub], [bg_sub, yb.size - bg_sub]]
            )
            stats_txt = (
                f"Med: {med_b:.2f} vs {med_e:.2f}\n"
                rf"$\delta = {delta:+.2f}$, {_format_p(p_val)}" + "\n"
                f"$M_A<1$: {100 * bg_sub / yb.size:.1f}% vs {100 * ev_sub / ye.size:.1f}% "
                f"({_format_p(p_fish)})"
            )
            ax.text(
                0.97,
                0.04,
                "Sub-Alfvénic ($M_A < 1$)",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                color="#991B1B",
                fontweight="bold",
            )
        else:
            fmt = ".1f" if col in ("b_norm_20rs", "sb_deflection_deg") else ".2f"
            stats_txt = (
                f"Med: {med_b:{fmt}} vs {med_e:{fmt}}\n"
                rf"$\delta = {delta:+.2f}$, {_format_p(p_val)}"
            )

        # Ensure headroom for stats annotation box
        y_min, y_max = ax.get_ylim()
        if use_log:
            ax.set_ylim(y_min, y_max * (5.5 if col == "alfven_mach" else 3.2))
        elif col == "sb_deflection_deg":
            ax.set_ylim(-6.0, 220.0)
            ax.set_yticks([0, 45, 90, 135, 180])
        else:
            span = y_max - y_min
            ax.set_ylim(y_min - 0.04 * span, y_max + 0.30 * span)

        ax.text(
            0.03,
            0.96,
            stats_txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.8,
            bbox={
                "facecolor": "white",
                "edgecolor": "#CBD5E1",
                "alpha": 0.92,
                "pad": 3.5,
            },
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(
            [f"Unflagged\n(n={yb.size})", f"EMBER-U2 flagged\n(n={ye.size})"],
            fontsize=9.5,
        )
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(panel_title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if title is None:
        r_label = f"$R \\leq {r_max:g}\\,R_\\odot$" if r_max is not None else "all $R$"
        if r_min is not None and r_max is not None:
            r_label = f"${r_min:g} \\leq R \\leq {r_max:g}\\,R_\\odot$"
        title = (
            f"MHD & Alfvénic context of EMBER-U2 bursts "
            f"({r_label}, $N={len(sub)}$: {int(flags.sum())} flagged, {int((~flags).sum())} unflagged)"
        )
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")

    return fig, axes
