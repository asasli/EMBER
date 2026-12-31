from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ember.mhd import (
    E_CHARGE,
    MU0,
    PROTON_MASS,
    R_SUN_KM,
    ballistic_launch_longitude,
    cliffs_delta,
    compute_hcs_distance_hr,
    compute_mhd_diagnostics,
    plot_mhd_context,
    summarize_mhd_comparison,
)


def test_compute_mhd_diagnostics_analytical_values():
    df = pd.DataFrame(
        {
            "br_nt": [200.0, 200.0, 0.0],
            "bt_nt": [0.0, 0.0, 200.0],
            "bn_nt": [0.0, 0.0, 0.0],
            "ni_cm3": [1000.0, np.nan, 1000.0],
            "ne_cm3": [1000.0, 1000.0, 1000.0],
            "vr_kms": [300.0, 300.0, 300.0],
            "te_ev": [40.0, 40.0, 40.0],
            "ti_ev": [20.0, 20.0, 20.0],
            "r_rsun": [20.0, 10.0, 20.0],
        }
    )
    out = compute_mhd_diagnostics(df, polarity_sign=1.0)

    b_t = 200e-9
    n_m3 = 1000.0 * 1e6
    va_expected = (b_t / np.sqrt(MU0 * n_m3 * PROTON_MASS)) / 1e3
    beta_e_expected = (2.0 * MU0 * n_m3 * 40.0 * E_CHARGE) / (b_t**2)
    beta_i_expected = (2.0 * MU0 * n_m3 * 20.0 * E_CHARGE) / (b_t**2)

    np.testing.assert_allclose(out["bmag_nt"], [200.0, 200.0, 200.0])
    # Row 1 has NaN ni_cm3 so va_kms falls back to ne_cm3
    np.testing.assert_allclose(out["va_kms"], [va_expected] * 3, rtol=1e-6)
    np.testing.assert_allclose(out["alfven_mach"], [300.0 / va_expected] * 3, rtol=1e-6)
    np.testing.assert_allclose(out["beta_e"], [beta_e_expected] * 3, rtol=1e-6)
    assert out["beta_i"].iloc[0] == pytest.approx(beta_i_expected, rel=1e-6)
    assert np.isnan(out["beta_i"].iloc[1])
    np.testing.assert_allclose(out["te_ti_ratio"], [2.0, 2.0, 2.0])
    np.testing.assert_allclose(out["b_norm_20rs"], [200.0, 50.0, 200.0])
    np.testing.assert_allclose(out["sb_deflection_deg"], [0.0, 0.0, 90.0], atol=1e-6)


def test_compute_hcs_distance_ignores_short_switchbacks():
    times = pd.date_range("2024-03-30 00:00", periods=120, freq="1min", tz="UTC")
    br = np.full(120, 100.0)
    # Brief 3-minute switchback spike that should not trigger an HCS crossing
    br[20:23] = -80.0
    # Sustained sector boundary crossing at minute 60 (60 positive -> 60 negative)
    br[60:] = -100.0

    dist_hr = compute_hcs_distance_hr(times, br, min_run_samples=15)
    assert dist_hr[59] == pytest.approx(0.5 / 60.0, abs=1e-6)
    assert dist_hr[60] == pytest.approx(0.5 / 60.0, abs=1e-6)
    # Minute 0 is 59.5 minutes before the midpoint crossing at 59.5 min
    assert dist_hr[0] == pytest.approx(59.5 / 60.0, abs=1e-6)

    # Also verify resolution independence (pandas 3 defaults to microsecond resolution)
    dist_hr_us = compute_hcs_distance_hr(times.as_unit("us"), br, min_run_samples=15)
    np.testing.assert_allclose(dist_hr_us, dist_hr, atol=1e-9)


def test_ballistic_launch_longitude_transit_and_wrapping():
    dt_hr, lon = ballistic_launch_longitude(
        r_rsun=np.array([22.5, 22.5]),
        hgs_lon_deg=np.array([0.0, 179.8]),
        vr_kms=np.array([350.0, 350.0]),
        r_ss_rsun=2.5,
    )
    expected_dt = (20.0 * R_SUN_KM / 350.0) / 3600.0
    np.testing.assert_allclose(dt_hr, [expected_dt, expected_dt], rtol=1e-6)
    assert 0.0 < lon[0] < 1.0
    # Wrapping across +180 deg moves into (-180, -179)
    assert -180.0 <= lon[1] < -179.0


def test_cliffs_delta_extremes_and_nans():
    assert cliffs_delta([10, 11, 12], [1, 2, 3]) == pytest.approx(1.0)
    assert cliffs_delta([1, 2, 3], [10, 11, 12]) == pytest.approx(-1.0)
    assert cliffs_delta([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)
    assert cliffs_delta([10, np.nan, 12], [1, 2]) == pytest.approx(1.0)
    assert np.isnan(cliffs_delta([np.nan], [1, 2]))


def test_summarize_mhd_comparison_and_plot(tmp_path):
    rng = np.random.default_rng(7)
    n_bg, n_ev = 80, 25
    df = pd.DataFrame(
        {
            "flag_1pct": [False] * n_bg + [True] * n_ev,
            "r_rsun": np.concatenate(
                [rng.uniform(14, 24, n_bg), rng.uniform(14, 24, n_ev)]
            ),
            "fs_hz": np.full(n_bg + n_ev, 150_000.0),
            "ti_ev": np.concatenate([rng.normal(50, 8, n_bg), rng.normal(22, 5, n_ev)]),
            "vr_kms": np.concatenate(
                [rng.normal(300, 30, n_bg), rng.normal(210, 20, n_ev)]
            ),
            "te_ev": np.concatenate([rng.normal(45, 5, n_bg), rng.normal(44, 5, n_ev)]),
            "bmag_nt": np.concatenate(
                [rng.normal(350, 40, n_bg), rng.normal(240, 30, n_ev)]
            ),
            "alfven_mach": np.concatenate(
                [rng.uniform(0.6, 1.5, n_bg), rng.uniform(1.1, 2.2, n_ev)]
            ),
            "beta_e": np.concatenate(
                [rng.uniform(0.08, 0.25, n_bg), rng.uniform(0.20, 0.55, n_ev)]
            ),
            "sb_deflection_deg": rng.uniform(5, 35, n_bg + n_ev),
        }
    )

    summary = summarize_mhd_comparison(df, flag_col="flag_1pct", r_max=26.0)
    by_var = summary.set_index("variable")
    assert by_var.loc["alfven_mach", "cliffs_delta"] > 0.3
    assert by_var.loc["alfven_mach", "p_value"] < 1e-3
    assert by_var.loc["sub_alfvenic_frac", "test"] == "fisher_exact"
    assert (
        by_var.loc["sub_alfvenic_frac", "median_flagged"]
        < by_var.loc["sub_alfvenic_frac", "median_unflagged"]
    )

    fig_path = tmp_path / "mhd_context.png"
    fig, axes = plot_mhd_context(df, flag_col="flag_1pct", output_path=fig_path)
    plt.close(fig)
    assert fig_path.exists() and fig_path.stat().st_size > 10_000
    assert axes.shape == (2, 2)


def test_frontside_dbm_manifest_schema():
    manifest_path = (
        Path(__file__).resolve().parents[1] / "catalog" / "frontside_dbm_manifest.csv"
    )
    df = pd.read_csv(manifest_path)
    expected_cols = {
        "year",
        "kind",
        "date",
        "hour",
        "file",
        "r_rsun",
        "hgs_lon_deg",
        "lon_launch_t0",
        "encounter",
        "tier_core_r26",
    }
    assert expected_cols.issubset(df.columns)
    assert len(df) == 141
    assert int(df["tier_core_r26"].sum()) == 55
    assert (df.loc[df["tier_core_r26"], "r_rsun"] <= 26.0).all()
