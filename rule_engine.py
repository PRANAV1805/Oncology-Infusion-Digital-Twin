"""
Clinical Rule Engine (Constraint Layer) for Oncology Infusion Digital Twin (OIDT).
Implements R_clinical (hard constraints) and theta_doc (physician decision thresholds).
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Tuple, Dict, Any, Optional


class ClinicalDecision(Enum):
    PROCEED = auto()
    DELAY = auto()
    DOSE_MODIFY = auto()
    CANCEL_HOLD = auto()


@dataclass
class PatientClinicalState:
    anc: float                # Absolute Neutrophil Count (/uL), normal ~1500-8000
    platelets: float          # Platelets (/uL), normal ~150,000-450,000
    ast_alt_ratio: float      # Liver function ratio (relative to ULN)
    toxicity_grade: int       # 0 (none), 1 (mild), 2 (moderate), 3 (severe), 4 (life-threatening)
    reported_symptoms: bool   # Whether patient reported symptoms during consult/triage
    regimen_requires_premed: bool = True
    is_hazardous: bool = True


class ClinicalRuleEngine:
    """
    Enforces R_clinical hard rules and evaluates physician soft thresholds theta_doc.
    """
    def __init__(self, threshold_factor: float = 1.0):
        # threshold_factor = 1.0 in S0-S3, S5
        # threshold_factor = 0.9 in S4, S6 (10% relaxation of soft thresholds)
        self.threshold_factor = threshold_factor

        # Hard rules R_clinical (never relaxed)
        self.hard_anc_cutoff = 1000.0        # ANC < 1000/uL -> mandatory hold
        self.hard_platelet_cutoff = 75000.0  # Platelets < 75,000/uL -> mandatory hold
        self.hard_toxicity_cutoff = 3        # Grade 3/4 -> mandatory hold
        self.min_premed_wait_min = 30.0      # Mandatory 30-min pre-infusion hold

        # Soft physician thresholds theta_doc,0
        self.base_soft_anc = 1500.0
        self.base_soft_platelets = 100000.0
        self.base_soft_liver = 2.0           # 2.0x ULN

    @property
    def soft_anc_threshold(self) -> float:
        # Relaxing means lower threshold required to proceed: e.g. 1500 * (1 - 0.1*(1 - 1000/1500))
        # 10% relaxation moves threshold closer to hard limit:
        # e.g. 1500 * 0.9 = 1350 /uL
        return max(self.hard_anc_cutoff, self.base_soft_anc * self.threshold_factor)

    @property
    def soft_platelet_threshold(self) -> float:
        return max(self.hard_platelet_cutoff, self.base_soft_platelets * self.threshold_factor)

    @property
    def soft_liver_threshold(self) -> float:
        # For toxicity/liver, relaxation allows up to 2.0 / 0.9 = 2.22x ULN
        return self.base_soft_liver / self.threshold_factor

    def evaluate_eligibility(self, clinical_state: PatientClinicalState) -> Tuple[ClinicalDecision, str, float]:
        """
        Evaluates patient clinical state against R_clinical and theta_doc.
        Returns (ClinicalDecision, reason, delay_minutes_if_delayed).
        """
        # --- 1. R_clinical Hard Constraints ---
        if clinical_state.anc < self.hard_anc_cutoff:
            return ClinicalDecision.CANCEL_HOLD, f"Severe neutropenia (ANC {clinical_state.anc:.0f} < 1000)", 0.0

        if clinical_state.platelets < self.hard_platelet_cutoff:
            return ClinicalDecision.CANCEL_HOLD, f"Severe thrombocytopenia (Platelets {clinical_state.platelets:.0f} < 75k)", 0.0

        if clinical_state.toxicity_grade >= self.hard_toxicity_cutoff:
            return ClinicalDecision.CANCEL_HOLD, f"Severe grade {clinical_state.toxicity_grade} toxicity", 0.0

        # --- 2. Physician Soft Thresholds theta_doc ---
        # Borderline ANC
        if clinical_state.anc < self.soft_anc_threshold:
            # Physician discretion: if reported symptoms, hold/delay; otherwise dose modify
            if clinical_state.reported_symptoms:
                return ClinicalDecision.DELAY, f"Borderline ANC ({clinical_state.anc:.0f}) with reported symptoms", 45.0
            else:
                return ClinicalDecision.DOSE_MODIFY, f"Borderline ANC ({clinical_state.anc:.0f}), 20% dose reduction", 0.0

        # Borderline Platelets
        if clinical_state.platelets < self.soft_platelet_threshold:
            if clinical_state.reported_symptoms:
                return ClinicalDecision.DELAY, f"Borderline platelets ({clinical_state.platelets:.0f}) with symptoms", 40.0
            else:
                return ClinicalDecision.DOSE_MODIFY, f"Borderline platelets ({clinical_state.platelets:.0f}), dose reduction", 0.0

        # Elevated liver enzymes
        if clinical_state.ast_alt_ratio > self.soft_liver_threshold:
            return ClinicalDecision.DELAY, f"Elevated liver enzymes ({clinical_state.ast_alt_ratio:.1f}x ULN) - hydration hold", 60.0

        # Grade 2 Toxicity
        if clinical_state.toxicity_grade == 2:
            if clinical_state.reported_symptoms and self.threshold_factor >= 1.0:
                return ClinicalDecision.DELAY, "Grade 2 toxicity with active symptoms - supportive care delay", 30.0
            else:
                return ClinicalDecision.DOSE_MODIFY, "Grade 2 toxicity - dose modified by oncologist", 0.0

        # Grade 1 Toxicity
        if clinical_state.toxicity_grade == 1:
            if clinical_state.reported_symptoms and self.threshold_factor >= 1.0:
                # Standard threshold delays for clinical counseling
                return ClinicalDecision.DELAY, "Grade 1 symptoms reported - clinician counseling", 15.0
            else:
                # Relaxed threshold (theta_doc = 0.9 * theta_doc,0) clears to proceed
                return ClinicalDecision.PROCEED, "Grade 1 symptoms noted, oncologist clears to proceed", 0.0

        return ClinicalDecision.PROCEED, "Clinical criteria and labs met, full clearance", 0.0

    def evaluate_infusion_reaction(self, reaction_severity: int) -> Tuple[bool, float, str]:
        """
        Evaluates reaction management protocol.
        Returns: (can_resume, resumption_rate_factor, description)
        """
        if reaction_severity >= 3:
            # Grade 3/4 reaction: mandatory abort
            return False, 0.0, "Severe infusion reaction (Grade 3/4) - Infusion permanently aborted"
        elif reaction_severity == 2:
            # Moderate reaction: pause 20 min, resume at 50% titration rate
            return True, 0.5, "Moderate reaction (Grade 2) - Managed with IV steroids, resumed at 50% rate"
        else:
            # Mild reaction (Grade 1): pause 10 min, resume at 80% rate
            return True, 0.8, "Mild reaction (Grade 1) - Antihistamine given, resumed at 80% rate"
