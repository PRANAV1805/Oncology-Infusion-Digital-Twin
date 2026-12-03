"""
Scratch script to test and calibrate OIDT baseline and scenario metrics.
"""

from scenarios.experiment_runner import ExperimentRunner

def test():
    print("Testing 10-day run of S0 Baseline...")
    runner = ExperimentRunner(days=10, seed=42)
    s0_metrics, state = runner.run_single_scenario("S0")

    print("\nResults for S0 (10 days):")
    print(f"  Patients processed: {s0_metrics.patients_processed}")
    print(f"  Mean TIS: {s0_metrics.mean_tis:.1f} min (Target: 305)")
    print(f"  SD TIS: {s0_metrics.sd_tis:.1f} min (Target: 82)")
    print(f"  Wait to infusion: {s0_metrics.wait_to_infusion:.1f} min (Target: 95)")
    print(f"  Chair util (24h): {s0_metrics.chair_utilization_24h * 100:.1f}% (Target: 43.8%)")
    print(f"  Nurse util: {s0_metrics.nurse_utilization * 100:.1f}% (Target: 68%)")
    print(f"  Delay rate: {s0_metrics.treatment_delay_rate * 100:.1f}% (Target: 18%)")
    print(f"  Avg queue length: {s0_metrics.avg_queue_length:.1f} (Target: 5.5)")

if __name__ == "__main__":
    test()
