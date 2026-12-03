"""
Patient Agent for Oncology Infusion Digital Twin (OIDT).
Encapsulates individual patient heterogeneity, clinical attributes, behavioral traits,
and trajectory logging as described in Section 3.4 and 4.1.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional
import numpy as np

from clinical_rules.rule_engine import PatientClinicalState, ClinicalDecision


class InfusionDurationClass(Enum):
    SHORT = auto()   # <= 1 hour (30% of visits)
    MEDIUM = auto()  # 1 to 3 hours (40% of visits)
    LONG = auto()    # >= 3 hours (30% of visits)


@dataclass
class PatientTrajectory:
    t_scheduled: float = 0.0
    t_arrival: float = 0.0
    t_checkin_complete: float = 0.0
    t_lab_collected: float = 0.0
    t_lab_ready: float = 0.0
    t_consult_start: float = 0.0
    t_consult_end: float = 0.0
    t_pharmacy_order: float = 0.0
    t_pharmacy_ready: float = 0.0
    t_chair_assigned: float = 0.0
    t_premed_start: float = 0.0
    t_premed_ready: float = 0.0
    t_infusion_start: float = 0.0
    t_infusion_complete: float = 0.0
    t_observation_complete: float = 0.0
    t_discharge: float = 0.0

    @property
    def time_in_system(self) -> float:
        return max(0.0, self.t_discharge - self.t_arrival)

    @property
    def wait_to_infusion(self) -> float:
        if self.t_infusion_start > 0.0:
            return max(0.0, self.t_infusion_start - self.t_arrival)
        return max(0.0, self.t_discharge - self.t_arrival)

    @property
    def pharmacy_wait_time(self) -> float:
        if self.t_pharmacy_ready > 0.0 and self.t_pharmacy_order > 0.0:
            return max(0.0, self.t_pharmacy_ready - self.t_pharmacy_order)
        return 0.0


class PatientAgent:
    """
    Individual patient agent with stochastic attributes and decision-making behavior.
    """
    def __init__(
        self,
        patient_id: str,
        scheduled_arrival: float,
        duration_class: InfusionDurationClass,
        arrival_std: float = 12.0,            # sigma_arr
        symptom_report_prob: float = 0.60,    # p_report
        rng: Optional[np.random.RandomState] = None
    ):
        self.patient_id = patient_id
        self.scheduled_arrival = scheduled_arrival
        self.duration_class = duration_class
        self.rng = rng or np.random.RandomState()

        # Arrival deviation (stochastic arrival time around scheduled template)
        arrival_dev = self.rng.normal(0.0, arrival_std)
        self.actual_arrival = max(0.0, scheduled_arrival + arrival_dev)

        # Regimen duration calibration (Section 4.1: 30% short, 40% med, 30% long)
        if duration_class == InfusionDurationClass.SHORT:
            # <= 1 hour (mean ~36 min)
            self.base_infusion_duration = float(np.clip(self.rng.normal(36.0, 5.0), 20.0, 55.0))
            self.is_hazardous = bool(self.rng.random() < 0.35)
        elif duration_class == InfusionDurationClass.MEDIUM:
            # 1 to 3 hours (mean ~102 min)
            self.base_infusion_duration = float(np.clip(self.rng.normal(102.0, 16.0), 60.0, 165.0))
            self.is_hazardous = bool(self.rng.random() < 0.60)
        else:
            # >= 3 hours (mean ~182 min)
            self.base_infusion_duration = float(np.clip(self.rng.normal(182.0, 22.0), 170.0, 250.0))
            self.is_hazardous = bool(self.rng.random() < 0.75)

        self.actual_infusion_duration = self.base_infusion_duration

        # Clinical attributes & toxicity profile
        # Calibrated so baseline treatment delay rate is ~18%
        clinical_roll = self.rng.random()
        if clinical_roll < 0.035:
            # Severe toxicity or cytopenia triggering hard hold
            self.anc = float(self.rng.uniform(600.0, 950.0))      # ANC < 1000
            self.platelets = float(self.rng.uniform(40000.0, 72000.0))
            self.ast_alt_ratio = float(self.rng.uniform(1.0, 3.5))
            self.toxicity_grade = 3
        elif clinical_roll < 0.32:
            # Borderline values (ANC 1000-1480 or platelets 76k-98k or Grade 1/2)
            self.anc = float(self.rng.uniform(1050.0, 1480.0))
            self.platelets = float(self.rng.uniform(76000.0, 120000.0))
            self.ast_alt_ratio = float(self.rng.uniform(1.2, 2.3))
            self.toxicity_grade = int(self.rng.choice([1, 2]))
        else:
            # Healthy treatment eligibility
            self.anc = float(self.rng.uniform(1600.0, 5500.0))
            self.platelets = float(self.rng.uniform(150000.0, 350000.0))
            self.ast_alt_ratio = float(self.rng.uniform(0.8, 1.4))
            self.toxicity_grade = 0

        # Behavioral symptom reporting
        has_symptoms = self.toxicity_grade > 0
        self.reported_symptoms = bool(has_symptoms and (self.rng.random() < symptom_report_prob))

        # Regimen constraints
        self.requires_premed = True
        self.premed_wait_target = 30.0  # minutes

        # Infusion reaction propensity (~3% of visits)
        self.reaction_prob = 0.032
        self.reaction_severity = 0
        if self.rng.random() < self.reaction_prob:
            self.reaction_severity = int(self.rng.choice([1, 2, 3], p=[0.70, 0.25, 0.05]))

        # State tracking
        self.clinical_decision = ClinicalDecision.PROCEED
        self.decision_reason = "Pending evaluation"
        self.clinical_delay_minutes = 0.0
        self.assigned_chair_id: Optional[int] = None
        self.assigned_nurse_id: Optional[int] = None
        self.is_treatment_delayed: bool = False
        self.is_treatment_held: bool = False
        self.reaction_handled: bool = False

        # Trajectory
        self.trajectory = PatientTrajectory(
            t_scheduled=scheduled_arrival,
            t_arrival=self.actual_arrival
        )

    def to_clinical_state(self) -> PatientClinicalState:
        return PatientClinicalState(
            anc=self.anc,
            platelets=self.platelets,
            ast_alt_ratio=self.ast_alt_ratio,
            toxicity_grade=self.toxicity_grade,
            reported_symptoms=self.reported_symptoms,
            regimen_requires_premed=self.requires_premed,
            is_hazardous=self.is_hazardous
        )
