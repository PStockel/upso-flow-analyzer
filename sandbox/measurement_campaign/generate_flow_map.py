#!/usr/bin/env python3
"""
gaslift_flow_map_T2.py

Generate the full flow map for the Task 2 gas-lift test matrix
(all measurement points, all flow regimes including stratified smooth).

Required CSV columns (minimum):
- Vsl_m_per_s            : superficial liquid velocity [m/s]
- Vsg_m_per_s            : superficial gas velocity [m/s]
- flow_regime / regime   : text label for flow regime
  (e.g. 'stratified_smooth', 'stratified_wavy', 'slug',
        'elongated_bubble', 'dispersed_bubble', 'annular', ...)

Optional (used only for hover info if present):
- Ql_m3ph, Qg_m3ph, oil_rate_m3ph, water_rate_m3ph,
  water_cut, step_id, block_id, etc.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Generate flow map for Task 2 gas-lift test matrix."
    )
    parser.add_argument(
        "--csv",
        type=str,
        required=False,
        # >>> CHANGE THIS to the actual Task-2 CSV filename <<<
        default="sandbox/measurement_campaign/measurement_plan_all_points.csv",
        help="Path to Task 2 test-matrix CSV.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=False,
        default=None,
        help="Output filename prefix (default: same name as CSV)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    df = pd.read_csv(csv_path)

    # Identify regime column
    regime_col_candidates = ["flow_regime", "regime", "Regime"]
    regime_col = None
    for c in regime_col_candidates:
        if c in df.columns:
            regime_col = c
            break
    if regime_col is None:
        raise ValueError(
            f"Could not find any regime column in {regime_col_candidates}. "
            "Please add one with regime labels such as 'stratified_smooth', "
            "'stratified_wavy', 'slug', 'elongated_bubble', 'dispersed_bubble', 'annular'."
        )

    # Identify superficial velocity columns
    if "Vsl_m_s" not in df.columns or "Vsg_m_s" not in df.columns:
        raise ValueError(
            "CSV must contain 'Vsl_m_s' and 'Vsg_m_s'. "
            "If you only have Ql_m3ph and Qg_m3ph, velocities must be "
            "pre-computed based on the pipe ID and added as columns."
        )

    vsl_col = "Vsl_m_s"
    vsg_col = "Vsg_m_s"

    # ------------------------------------------------------------------
    # 2. Get unique regimes and assign colors/markers
    # ------------------------------------------------------------------
    regimes = df[regime_col].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(regimes)))
    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
    regime_styles = {
        regime: {"color": colors[i], "marker": markers[i % len(markers)]}
        for i, regime in enumerate(regimes)
    }

    # Determine output paths
    if args.output:
        output_prefix = Path(args.output)
    else:
        output_prefix = csv_path.with_suffix("")



    # ------------------------------------------------------------------
    # 3. Create main flow map (all regimes)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 7))

    for regime in regimes:
        regime_df = df[df[regime_col] == regime]
        ax.scatter(
            regime_df[vsl_col],
            regime_df[vsg_col],
            c=[regime_styles[regime]["color"]],
            marker=regime_styles[regime]["marker"],
            label=regime,
            s=80,
            alpha=0.7,
            edgecolors="black",
            linewidths=0.5,
        )

    ax.set_xlabel("Superficial liquid velocity Vsl [m/s]", fontsize=12)
    ax.set_ylabel("Superficial gas velocity Vsg [m/s]", fontsize=12)
    ax.set_title("Test Matrix Flow Loop", fontsize=14, fontweight="bold")
    ax.legend(title="Flow regime", bbox_to_anchor=(1.05, 1), loc="upper left", frameon=True)
    ax.grid(True, alpha=0.3, which="both")
    
    # Set logarithmic scaling for both axes
    ax.set_xscale('log')
    ax.set_yscale('log')

    # Optionally, adjust axis ranges if you want a fixed frame
    # ax.set_xlim(0, 2.5)
    # ax.set_ylim(0, 15)

    plt.tight_layout()

    plt.show()

    # ------------------------------------------------------------------
    # 4. Optional: per-regime faceted view
    # ------------------------------------------------------------------
    n_regimes = len(regimes)
    n_cols = 3
    n_rows = int(np.ceil(n_regimes / n_cols))

    fig_facet, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten() if n_regimes > 1 else [axes]

    for i, regime in enumerate(regimes):
        regime_df = df[df[regime_col] == regime]
        ax = axes[i]

        ax.scatter(
            regime_df[vsl_col],
            regime_df[vsg_col],
            c=[regime_styles[regime]["color"]],
            marker=regime_styles[regime]["marker"],
            s=80,
            alpha=0.7,
            edgecolors="black",
            linewidths=0.5,
        )

        ax.set_xlabel("Vsl [m/s]", fontsize=10)
        ax.set_ylabel("Vsg [m/s]", fontsize=10)
        ax.set_title(regime, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for i in range(n_regimes, len(axes)):
        axes[i].axis("off")

    fig_facet.suptitle("Task 2 Gas-lift Flow Map (Faceted by Regime)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    # main_png = output_prefix.with_name(f"{output_prefix.stem}_flow_map.png")
    # facet_png = output_prefix.with_name(f"{output_prefix.stem}_flow_map_faceted.png")
    # fig.savefig(main_png, dpi=300, bbox_inches="tight")
    # plt.close(fig)
    # fig_facet.savefig(facet_png, dpi=300, bbox_inches="tight")
    # plt.close(fig_facet)
    plt.show()


if __name__ == "__main__":
    main()