"""
Main CLI entrypoint for Oncology Infusion Digital Twin (OIDT).
Provides commands to run validation, scenario experiments, plot Figure 5, and serve the dashboard.
"""

import argparse
import sys
import os
import http.server
import socketserver
import webbrowser

from scenarios.experiment_runner import ExperimentRunner
from validation.statistical_test import HistoricalBaselineValidator
from visualization.figure5_plotter import generate_figure5


def run_validation(days: int = 90, seed: int = 42):
    print("=" * 80)
    print("ONCOLOGY INFUSION DIGITAL TWIN (OIDT) - BASELINE STATISTICAL VALIDATION")
    print("Reference: Yadav et al., Proceedings of the 2026 Winter Simulation Conference")
    print("=" * 80)

    print(f"\n[1/3] Initializing simulation engine for Baseline (S0) across {days} days...")
    runner = ExperimentRunner(days=days, seed=seed)
    s0_metrics, _ = runner.run_single_scenario("S0")

    print("\n[2/3] Performing Two-Sample Kolmogorov-Smirnov Test and Table 1 Validation...")
    validator = HistoricalBaselineValidator(seed=seed)
    report = validator.validate_baseline(s0_metrics)

    print("\n" + "=" * 80)
    print("TABLE 1: HISTORICAL VS SIMULATED BASELINE PERFORMANCE")
    print("=" * 80)
    print(report.table1_df.to_string(index=False))
    print("-" * 80)

    print(f"Two-sample K-S test on TIS: D = {report.ks_statistic:.3f}, p = {report.p_value:.3f}")
    for note in report.notes:
        print(f"  * {note}")

    status_str = "[PASSED]" if report.all_kpis_passed else "[ATTENTION NEEDED]"
    print(f"\nOverall Baseline Validation Status: {status_str}")
    print("=" * 80 + "\n")
    return report


def run_experiments(days: int = 90, seed: int = 42, generate_plots: bool = True):
    print("=" * 80)
    print("ONCOLOGY INFUSION DIGITAL TWIN (OIDT) - POLICY EXPERIMENTATION (S0 - S6)")
    print("=" * 80)

    runner = ExperimentRunner(days=days, seed=seed)
    results = runner.run_all_scenarios()

    print("\n" + "=" * 100)
    print("TABLE 3: SCENARIO OUTCOMES WITH PERCENTAGE CHANGE FROM BASELINE")
    print("=" * 100)
    table3_df = runner.format_table3_summary(results)
    print(table3_df.to_string(index=False))
    print("=" * 100 + "\n")

    if generate_plots:
        plot_path = os.path.join(os.path.dirname(__file__), "figure5_reproduction.png")
        print(f"Generating publication-grade Figure 5 reproduction at: {plot_path}...")
        generate_figure5(results, plot_path)
        print(f"Figure 5 generation complete! File saved: {plot_path}")

    return results


def serve_dashboard(port: int = 8000):
    dashboard_dir = os.path.join(os.path.dirname(__file__), "visualization", "dashboard")
    os.chdir(dashboard_dir)

    handler = http.server.SimpleHTTPRequestHandler
    with socketserver.TCPServer(("", port), handler) as httpd:
        url = f"http://localhost:{port}"
        print("=" * 70)
        print(f"🚀 OIDT Digital Twin Interactive Dashboard running at: {url}")
        print("Serving animated clinic floor plan, telemetry, and scenario controls.")
        print("Press Ctrl+C to stop the server.")
        print("=" * 70)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down dashboard server.")


def main():
    parser = argparse.ArgumentParser(description="Oncology Infusion Digital Twin (OIDT) Simulation Suite")
    parser.add_argument(
        "--mode",
        choices=["validate", "experiment", "plot", "dashboard", "all"],
        default="all",
        help="Execution mode: validate baseline, run S0-S6 experiments, plot Figure 5, or launch dashboard"
    )
    parser.add_argument("--days", type=int, default=90, help="Simulation horizon in days (default: 90)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--port", type=int, default=8000, help="Web dashboard port (default: 8000)")

    args = parser.parse_args()

    if args.mode == "validate":
        run_validation(days=args.days, seed=args.seed)
    elif args.mode == "experiment":
        run_experiments(days=args.days, seed=args.seed, generate_plots=False)
    elif args.mode == "plot":
        run_experiments(days=args.days, seed=args.seed, generate_plots=True)
    elif args.mode == "dashboard":
        serve_dashboard(port=args.port)
    elif args.mode == "all":
        run_validation(days=args.days, seed=args.seed)
        run_experiments(days=args.days, seed=args.seed, generate_plots=True)
        print("\nAll simulations, validations, and plots completed successfully.")
        print(f"To launch the interactive dashboard, run: python main.py --mode dashboard --port {args.port}")


if __name__ == "__main__":
    main()
