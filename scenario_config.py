"""
Scenario configurations for OIDT policy experiments (Table 2).
"""

from typing import Dict
from core.engine import SimulationConfig


def get_scenario_configs(days: int = 90, seed: int = 42) -> Dict[str, SimulationConfig]:
    """
    Returns the parameter configurations for all 7 scenarios (S0 to S6)
    specified in Table 2 of the paper.
    """
    configs = {}

    # S0: Baseline
    configs["S0"] = SimulationConfig(
        days=days,
        is_uniform_schedule=False,
        enable_advance_batching=False,
        enable_dynamic_staffing=False,
        clinical_threshold_factor=1.0,
        arrival_variance_factor=1.0,
        symptom_report_multiplier=1.0,
        seed=seed
    )

    # S1: Scheduling (Uniform 13 visits/hour)
    configs["S1"] = SimulationConfig(
        days=days,
        is_uniform_schedule=True,
        enable_advance_batching=False,
        enable_dynamic_staffing=False,
        clinical_threshold_factor=1.0,
        arrival_variance_factor=1.0,
        symptom_report_multiplier=1.0,
        seed=seed
    )

    # S2: Pharmacy Policy (Hybrid advance premixing & 30-min batching)
    configs["S2"] = SimulationConfig(
        days=days,
        is_uniform_schedule=False,
        enable_advance_batching=True,
        pharmacy_batch_interval=30.0,
        enable_dynamic_staffing=False,
        clinical_threshold_factor=1.0,
        arrival_variance_factor=1.0,
        symptom_report_multiplier=1.0,
        seed=seed
    )

    # S3: Dynamic Staffing (Activate flex nurse if q_chair > 4 or u_nurse > 0.85)
    configs["S3"] = SimulationConfig(
        days=days,
        is_uniform_schedule=False,
        enable_advance_batching=False,
        enable_dynamic_staffing=True,
        clinical_threshold_factor=1.0,
        arrival_variance_factor=1.0,
        symptom_report_multiplier=1.0,
        seed=seed
    )

    # S4: Clinical Flexibility (theta_doc = 0.9 * theta_doc,0)
    configs["S4"] = SimulationConfig(
        days=days,
        is_uniform_schedule=False,
        enable_advance_batching=False,
        enable_dynamic_staffing=False,
        clinical_threshold_factor=0.9,
        arrival_variance_factor=1.0,
        symptom_report_multiplier=1.0,
        seed=seed
    )

    # S5: Patient Behavior (sigma_arr^2 = 0.5 * sigma_arr,0^2; p_report = min(1, 1.25 * p_report,0))
    configs["S5"] = SimulationConfig(
        days=days,
        is_uniform_schedule=False,
        enable_advance_batching=False,
        enable_dynamic_staffing=False,
        clinical_threshold_factor=1.0,
        arrival_variance_factor=0.5,
        symptom_report_multiplier=1.25,
        seed=seed
    )

    # S6: Integrated Configuration (S1 - S5 simultaneously)
    configs["S6"] = SimulationConfig(
        days=days,
        is_uniform_schedule=True,
        enable_advance_batching=True,
        pharmacy_batch_interval=30.0,
        enable_dynamic_staffing=True,
        clinical_threshold_factor=0.9,
        arrival_variance_factor=0.5,
        symptom_report_multiplier=1.25,
        seed=seed
    )

    return configs
