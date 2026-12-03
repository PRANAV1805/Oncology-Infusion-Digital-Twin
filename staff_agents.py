"""
Staff Agents for Oncology Infusion Digital Twin (OIDT).
Includes Oncologist, Infusion Nurse, Pharmacist, and Front Desk Agents with ECA logic.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from core.state import SystemState, NurseState
from core.events import Event, EventType
from clinical_rules.rule_engine import ClinicalRuleEngine, ClinicalDecision
from abm.patient_agent import PatientAgent, InfusionDurationClass


class OncologistAgent:
    """
    Evaluates patient labs, symptoms, and clinical status against R_clinical and theta_doc.
    """
    def __init__(self, rule_engine: ClinicalRuleEngine, rng: Optional[np.random.RandomState] = None):
        self.rule_engine = rule_engine
        self.rng = rng or np.random.RandomState()

    def evaluate_patient(self, patient: PatientAgent) -> Tuple[ClinicalDecision, str, float]:
        decision, reason, delay_min = self.rule_engine.evaluate_eligibility(patient.to_clinical_state())
        patient.clinical_decision = decision
        patient.decision_reason = reason
        patient.clinical_delay_minutes = delay_min

        if decision == ClinicalDecision.DELAY:
            patient.is_treatment_delayed = True
        elif decision == ClinicalDecision.CANCEL_HOLD:
            patient.is_treatment_held = True

        return decision, reason, delay_min

    def get_consult_duration(self, patient: PatientAgent) -> float:
        # Consult takes ~10-15 mins base + stochastic variation
        base = float(self.rng.normal(12.0, 2.5))
        return max(5.0, base)


class NurseAgent:
    """
    Infusion nurse agent managing pre-meds, monitoring, reaction escalation, and discharge.
    """
    def __init__(self, rng: Optional[np.random.RandomState] = None):
        self.rng = rng or np.random.RandomState()

    def get_premed_admin_duration(self) -> float:
        """Nurse direct time to administer pre-medications."""
        return float(np.clip(self.rng.normal(10.0, 2.0), 6.0, 15.0))

    def get_infusion_setup_duration(self) -> float:
        """Nurse direct time to connect IV, program pump, and start infusion."""
        return float(np.clip(self.rng.normal(8.0, 1.5), 5.0, 12.0))

    def get_monitoring_duration(self) -> float:
        """Nurse periodic vitals, pump checks, and monitoring during active infusion."""
        return float(np.clip(self.rng.normal(8.0, 1.5), 5.0, 12.0))

    def get_discharge_duration(self) -> float:
        """Nurse direct time to disconnect line, take final vitals, and provide education."""
        return float(np.clip(self.rng.normal(8.0, 1.5), 5.0, 14.0))

    def handle_reaction(
        self, patient: PatientAgent, rule_engine: ClinicalRuleEngine
    ) -> Tuple[bool, float, float, str]:
        """
        Escalates and manages an adverse infusion reaction.
        Returns (can_resume, resumption_rate_factor, management_pause_minutes, description).
        """
        can_resume, rate_factor, desc = rule_engine.evaluate_infusion_reaction(patient.reaction_severity)
        pause_min = 25.0 if patient.reaction_severity == 2 else 12.0
        patient.reaction_handled = True
        return can_resume, rate_factor, pause_min, desc


class PharmacistAgent:
    """
    Centralized pharmacy agent managing on-demand compounding vs. advance batching.
    """
    def __init__(
        self,
        enable_advance_batching: bool = False,
        batch_interval: float = 30.0,
        rng: Optional[np.random.RandomState] = None
    ):
        self.enable_advance_batching = enable_advance_batching
        self.batch_interval = batch_interval
        self.rng = rng or np.random.RandomState()

    def is_eligible_for_premixing(self, patient: PatientAgent) -> bool:
        """
        S2/S6 Policy: Non-hazardous, lab-cleared regimens are eligible for advance batching.
        Hazardous or delayed regimens remain strictly on-demand.
        """
        if not self.enable_advance_batching:
            return False
        return (not patient.is_hazardous) and (patient.clinical_decision == ClinicalDecision.PROCEED)

    def get_compounding_duration(self, patient: PatientAgent) -> float:
        """
        Compounding duration at pharmacy station:
        Short regimens: ~8 min
        Medium regimens: ~11 min
        Long regimens: ~15 min
        Weighted mean ~11.3 min, allowing 3 stations to process 130 visits
        with baseline median pharmacy wait ~45 min (matching Figure 5c).
        """
        if patient.duration_class == InfusionDurationClass.SHORT:
            dur = self.rng.normal(8.0, 1.5)
        elif patient.duration_class == InfusionDurationClass.MEDIUM:
            dur = self.rng.normal(11.0, 2.0)
        else:
            dur = self.rng.normal(15.0, 2.5)
        return float(np.clip(dur, 5.0, 25.0))


class FrontDeskAgent:
    """
    Front desk agent handling patient reception, registration, and queue routing.
    """
    def __init__(self, rng: Optional[np.random.RandomState] = None):
        self.rng = rng or np.random.RandomState()

    def get_checkin_duration(self) -> float:
        return float(np.clip(self.rng.normal(3.0, 0.8), 1.5, 6.0))

    def get_lab_draw_duration(self) -> float:
        return float(np.clip(self.rng.normal(4.0, 1.0), 2.0, 7.0))

    def get_lab_turnaround_duration(self) -> float:
        """Turnaround time from phlebotomy to analyzer result availability (mean ~20 min)."""
        return float(np.clip(self.rng.normal(20.0, 3.5), 12.0, 32.0))
