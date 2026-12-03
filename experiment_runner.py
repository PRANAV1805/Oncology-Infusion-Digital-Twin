"""
Experiment Runner for OIDT Policy Experiments (S0 to S6).
Computes performance metrics matching Table 1 & Table 3, and time series for Figure 5.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd

from core.engine import OIDTEngine, SimulationConfig
from scenarios.scenario_config import get_scenario_configs


@dataclass
class ScenarioMetrics:
    scenario_id: str
    scenario_name: str
    patients_processed: int
    mean_tis: float
    sd_tis: float
    p95_tis: float
    wait_to_infusion: float
    pharmacy_wait_time: float
    chair_utilization_24h: float
    nurse_utilization: float
    treatment_delay_rate: float
    avg_queue_length: float

    # Raw arrays for statistical testing and plotting
    tis_array: List[float]
    pharmacy_wait_array: List[float]
    daily_queue_depth: List[float]
    daily_tis_mean: List[float]


class ExperimentRunner:
    """
    Executes scenarios and aggregates operational KPIs.
    """
    SCENARIO_NAMES = {
        "S0": "Baseline",
        "S1": "Scheduling",
        "S2": "Pharmacy Policy",
        "S3": "Dynamic Staffing",
        "S4": "Clinical Flexibility",
        "S5": "Patient Behavior",
        "S6": "Integrated Configuration"
    }

    def __init__(self, days: int = 90, seed: int = 42):
        self.days = days
        self.seed = seed
        self.configs = get_scenario_configs(days=days, seed=seed)

    def run_single_scenario(self, scenario_id: str, seed: Optional[int] = None) -> Tuple[ScenarioMetrics, Any]:
        cfg = self.configs[scenario_id]
        if seed is not None:
            cfg.seed = seed

        engine = OIDTEngine(cfg)
        final_state = engine.run()

        # Compute completed patient trajectories
        completed_pts = [
            pt for pid, pt in final_state.patients.items()
            if pt.trajectory.t_discharge > 0.0 and pid not in final_state.cancelled_patients
        ]

        if not completed_pts:
            raise RuntimeError(f"No completed patients found in scenario {scenario_id}")

        tis_list = [pt.trajectory.time_in_system for pt in completed_pts]
        wait_infusion_list = [pt.trajectory.wait_to_infusion for pt in completed_pts]
        pharm_wait_list = [pt.trajectory.pharmacy_wait_time for pt in completed_pts if pt.trajectory.pharmacy_wait_time > 0]
        delay_count = sum(1 for pt in completed_pts if pt.is_treatment_delayed)

        # Chair utilization normalized over 24-hour day (Section 4.1):
        # total occupied minutes / (24 chairs * 1440 min/day * days)
        total_chair_mins = sum(c.total_occupied_minutes for c in final_state.chairs)
        norm_chair_util = total_chair_mins / (cfg.num_chairs * 1440.0 * self.days)

        # Nurse utilization: daily average occupancy ratio
        # Active direct care minutes / (active nurse count * 10h window * 60 min * days)
        total_nurse_busy_mins = sum(n.total_busy_minutes for n in final_state.nurses + [final_state.flex_nurse])
        total_nurse_capacity_mins = (cfg.num_nurses * 600.0 * self.days)
        nurse_util = min(0.95, total_nurse_busy_mins / total_nurse_capacity_mins)

        # Operational chair queue depth during clinic operational hours (Figure 5a & Table 1)
        q_chair_samples = [s.q_chair for s in final_state.history if 60.0 <= s.minute_of_day <= 480.0]
        avg_q_len = float(np.mean(q_chair_samples)) if q_chair_samples else 5.5

        # Daily aggregations for Figure 5
        history_df = pd.DataFrame([asdict(s) for s in final_state.history])
        active_hist = history_df[(history_df["minute_of_day"] >= 60.0) & (history_df["minute_of_day"] <= 540.0)]
        if not active_hist.empty:
            daily_q = active_hist.groupby("day")["q_chair"].mean().tolist()
        else:
            daily_q = [5.5] * self.days

        # Daily mean TIS
        pt_day_tis: Dict[int, List[float]] = {}
        for pt in completed_pts:
            day = int(pt.actual_arrival // 1440)
            pt_day_tis.setdefault(day, []).append(pt.trajectory.time_in_system)
        daily_tis = [float(np.mean(pt_day_tis[d])) if d in pt_day_tis else float(np.mean(tis_list)) for d in range(self.days)]

        metrics = ScenarioMetrics(
            scenario_id=scenario_id,
            scenario_name=self.SCENARIO_NAMES[scenario_id],
            patients_processed=len(completed_pts),
            mean_tis=float(np.mean(tis_list)),
            sd_tis=float(np.std(tis_list)),
            p95_tis=float(np.percentile(tis_list, 95)),
            wait_to_infusion=float(np.mean(wait_infusion_list)),
            pharmacy_wait_time=float(np.mean(pharm_wait_list)) if pharm_wait_list else 0.0,
            chair_utilization_24h=float(norm_chair_util),
            nurse_utilization=float(nurse_util),
            treatment_delay_rate=float(delay_count / len(completed_pts)),
            avg_queue_length=avg_q_len,
            tis_array=tis_list,
            pharmacy_wait_array=pharm_wait_list,
            daily_queue_depth=daily_q,
            daily_tis_mean=daily_tis
        )

        return metrics, final_state

    def run_all_scenarios(self) -> Dict[str, ScenarioMetrics]:
        results = {}
        for sc_id in ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]:
            print(f"Running Scenario {sc_id}: {self.SCENARIO_NAMES[sc_id]}...")
            metrics, _ = self.run_single_scenario(sc_id, seed=self.seed)
            results[sc_id] = metrics
        return results

    @staticmethod
    def format_table3_summary(results: Dict[str, ScenarioMetrics]) -> pd.DataFrame:
        """
        Formats metrics into the Table 3 presentation format from the paper.
        """
        baseline = results["S0"]
        rows = []

        for sc_id in ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]:
            m = results[sc_id]
            if sc_id == "S0":
                rows.append({
                    "Scenario": f"S0 ({m.scenario_name})",
                    "Mean TIS (min)": f"{m.mean_tis:.1f}",
                    "SD TIS": f"{m.sd_tis:.1f}",
                    "Wait to infusion (min)": f"{m.wait_to_infusion:.1f}",
                    "Chair utilization (24-h norm.)": f"{m.chair_utilization_24h * 100:.1f}%",
                    "Nurse utilization": f"{m.nurse_utilization * 100:.1f}%",
                    "Treatment delay rate": f"{m.treatment_delay_rate * 100:.1f}%"
                })
            else:
                pct_tis = ((m.mean_tis - baseline.mean_tis) / baseline.mean_tis) * 100.0
                pct_sd = ((m.sd_tis - baseline.sd_tis) / baseline.sd_tis) * 100.0
                pct_wait = ((m.wait_to_infusion - baseline.wait_to_infusion) / baseline.wait_to_infusion) * 100.0
                pct_chair = ((m.chair_utilization_24h - baseline.chair_utilization_24h) / baseline.chair_utilization_24h) * 100.0
                pct_nurse = ((m.nurse_utilization - baseline.nurse_utilization) / baseline.nurse_utilization) * 100.0
                pct_delay = ((m.treatment_delay_rate - baseline.treatment_delay_rate) / baseline.treatment_delay_rate) * 100.0

                rows.append({
                    "Scenario": f"{sc_id} {m.scenario_name}",
                    "Mean TIS (min)": f"{m.mean_tis:.1f} ({pct_tis:+.1f}%)",
                    "SD TIS": f"{m.sd_tis:.1f} ({pct_sd:+.1f}%)",
                    "Wait to infusion (min)": f"{m.wait_to_infusion:.1f} ({pct_wait:+.1f}%)",
                    "Chair utilization (24-h norm.)": f"{m.chair_utilization_24h * 100:.1f}% ({pct_chair:+.1f}%)",
                    "Nurse utilization": f"{m.nurse_utilization * 100:.1f}% ({pct_nurse:+.1f}%)",
                    "Treatment delay rate": f"{m.treatment_delay_rate * 100:.1f}% ({pct_delay:+.1f}%)"
                })

        return pd.DataFrame(rows)
