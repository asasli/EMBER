"""Compute MHD/Alfvénic context tables and 4-panel figure from a burst CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ember.mhd import (
    compute_mhd_diagnostics,
    plot_mhd_context,
    summarize_mhd_comparison,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute MHD plasma diagnostics (Alfvén Mach number, electron/ion beta, "
            "radial-normalized |B|, switchback deflection) and compare EMBER-flagged "
            "vs unflagged bursts."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Path to a burst-level CSV containing EMBER flags and MAG/SPAN/SQTN columns.",
    )
    parser.add_argument(
        "--flag-col",
        type=str,
        default="flag_1pct",
        help="Boolean flag column distinguishing wave candidates from background.",
    )
    parser.add_argument(
        "--r-min",
        type=float,
        default=None,
        help="Optional minimum heliocentric distance in R_sun.",
    )
    parser.add_argument(
        "--r-max",
        type=float,
        default=26.0,
        help="Maximum heliocentric distance in R_sun (default: 26.0).",
    )
    parser.add_argument(
        "--fs-min-hz",
        type=float,
        default=None,
        help="Optional minimum DBM sampling rate in Hz (e.g., 100000 for 150 kS/s only).",
    )
    parser.add_argument(
        "--recompute-mhd",
        action="store_true",
        help="Recompute va_kms, alfven_mach, beta_e, beta_i, and b_norm_20rs from raw columns.",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=None,
        help="Optional path to save the summary statistics CSV.",
    )
    parser.add_argument(
        "--output-figure",
        type=Path,
        default=None,
        help="Optional path to save the 4-panel MHD context figure (PNG or PDF).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    df = pd.read_csv(args.input_csv)

    if args.recompute_mhd or "alfven_mach" not in df.columns:
        df = compute_mhd_diagnostics(df)

    summary = summarize_mhd_comparison(
        df,
        flag_col=args.flag_col,
        r_min=args.r_min,
        r_max=args.r_max,
        fs_min_hz=args.fs_min_hz,
    )
    print(summary.to_string(index=False))

    if args.output_table is not None:
        args.output_table.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output_table, index=False)

    if args.output_figure is not None:
        fig, _ = plot_mhd_context(
            df,
            flag_col=args.flag_col,
            output_path=args.output_figure,
            r_min=args.r_min,
            r_max=args.r_max,
            fs_min_hz=args.fs_min_hz,
        )
        plt.close(fig)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
