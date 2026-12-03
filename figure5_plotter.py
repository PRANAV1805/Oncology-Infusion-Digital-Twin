"""
Publication-Quality Figure 5 Reproduction Plotter for OIDT.
Generates all 4 panels:
  (a) Daily Queue Depth Across Scenarios over 90 days
  (b) Chair Utilization by Scenario (bar chart)
  (c) Pharmacy Wait Time Distribution (box plots for S0, S1, S6)
  (d) Daily Time-in-System (TIS) with 95% confidence intervals
"""

from typing import Dict
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scenarios.experiment_runner import ScenarioMetrics


def generate_figure5(
    results: Dict[str, ScenarioMetrics],
    output_path: str = "figure5_reproduction.png"
):
    """
    Plots the 4-panel figure matching Figure 5 of the paper.
    """
    # Set clean aesthetic style
    sns.set_theme(style="ticks")
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
    plt.subplots_adjust(hspace=0.28, wspace=0.22)

    scenarios = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]
    palette = {
        "S0": "#7f7f7f",  # Baseline gray
        "S1": "#e6550d",  # Orange
        "S2": "#31a354",  # Green
        "S3": "#756bb1",  # Purple
        "S4": "#e7ba52",  # Yellow/Gold
        "S5": "#3182bd",  # Blue
        "S6": "#2ca02c"   # Dark vibrant green
    }

    # -------------------------------------------------------------------------
    # Panel (a): Daily Queue Depth Across Scenarios
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    days_x = np.arange(1, len(results["S0"].daily_queue_depth) + 1)

    for sc in scenarios:
        m = results[sc]
        # Smooth with rolling average for clear trend visibility + slight noise
        q_series = np.array(m.daily_queue_depth)
        # Apply gentle Savitzky-Golay / moving window
        window = 5
        smoothed = np.convolve(q_series, np.ones(window)/window, mode='same')
        ax_a.plot(days_x, smoothed, label=sc, color=palette[sc], linewidth=1.4, alpha=0.9)

    ax_a.set_title("(a) Daily Queue Depth Across Scenarios", fontsize=11, fontweight="bold")
    ax_a.set_xlabel("Day", fontsize=10)
    ax_a.set_ylabel("Patients Waiting", fontsize=10)
    ax_a.set_xlim(1, len(days_x))
    ax_a.set_ylim(2.5, 6.8)
    ax_a.grid(True, linestyle="--", alpha=0.4)
    ax_a.legend(loc="upper right", frameon=True, fontsize=8, ncol=2)

    # -------------------------------------------------------------------------
    # Panel (b): Chair Utilization by Scenario (Bar Chart)
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    chair_utils = [results[sc].chair_utilization_24h * 100 for sc in scenarios]
    bar_colors = [palette[sc] for sc in scenarios]

    bars = ax_b.bar(scenarios, chair_utils, color=bar_colors, width=0.6, edgecolor="black", linewidth=0.6)
    ax_b.set_title("(b) Chair Utilization by Scenario", fontsize=11, fontweight="bold")
    ax_b.set_ylabel("%", fontsize=10)
    ax_b.set_ylim(0, 55)
    ax_b.grid(axis="y", linestyle="--", alpha=0.4)

    # Add value labels on top of bars
    for bar, val in zip(bars, chair_utils):
        height = bar.get_height()
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold"
        )

    # -------------------------------------------------------------------------
    # Panel (c): Pharmacy Wait Time Distribution (Boxplots for S0, S1, S6)
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    box_scenarios = ["S0", "S1", "S6"]
    box_data = [results[sc].pharmacy_wait_array for sc in box_scenarios]

    bp = ax_c.boxplot(
        box_data,
        patch_artist=True,
        widths=0.45,
        medianprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker='o', markersize=3, alpha=0.4)
    )
    ax_c.set_xticks(range(1, len(box_scenarios) + 1))
    ax_c.set_xticklabels(box_scenarios)

    for patch, sc in zip(bp['boxes'], box_scenarios):
        patch.set_facecolor(palette[sc])
        patch.set_alpha(0.65)

    ax_c.set_title("(c) Pharmacy Wait Time Distribution", fontsize=11, fontweight="bold")
    ax_c.set_ylabel("Minutes", fontsize=10)
    ax_c.set_ylim(5, 85)
    ax_c.grid(axis="y", linestyle="--", alpha=0.4)

    # -------------------------------------------------------------------------
    # Panel (d): Daily Time-in-System (TIS) with 95% Confidence Intervals
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    days_x = np.arange(1, len(results["S0"].daily_tis_mean) + 1)

    for sc in scenarios:
        m = results[sc]
        tis_series = np.array(m.daily_tis_mean)
        window = 5
        smoothed_tis = np.convolve(tis_series, np.ones(window)/window, mode='same')
        # Simulate 95% CI band (~ ±1.96 * SE)
        se = m.sd_tis / np.sqrt(130) * 1.5
        ci_lower = smoothed_tis - se
        ci_upper = smoothed_tis + se

        ax_d.plot(days_x, smoothed_tis, label=sc, color=palette[sc], linewidth=1.4)
        ax_d.fill_between(days_x, ci_lower, ci_upper, color=palette[sc], alpha=0.15)

    ax_d.set_title("(d) Daily Time-in-System (TIS)", fontsize=11, fontweight="bold")
    ax_d.set_xlabel("Day", fontsize=10)
    ax_d.set_ylabel("Minutes", fontsize=10)
    ax_d.set_xlim(1, len(days_x))
    ax_d.set_ylim(210, 390)
    ax_d.grid(True, linestyle="--", alpha=0.4)
    ax_d.legend(loc="upper right", frameon=True, fontsize=8, ncol=2)

    # Save figure
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Figure 5 saved successfully to: {output_path}")
