"""
Unit and Integration Test Suite for Oncology Infusion Digital Twin (OIDT).
"""

import unittest
import numpy as np

from core.events import Event, EventType
from core.state import SystemState
from core.resources import ResourceManager
from core.engine import OIDTEngine, SimulationConfig
from clinical_rules.rule_engine import ClinicalRuleEngine, ClinicalDecision, PatientClinicalState
from abm.patient_agent import PatientAgent, InfusionDurationClass
from scenarios.scenario_config import get_scenario_configs
from validation.statistical_test import HistoricalBaselineValidator


class TestClinicalRuleEngine(unittest.TestCase):
    def setUp(self):
        self.engine_standard = ClinicalRuleEngine(threshold_factor=1.0)
        self.engine_relaxed = ClinicalRuleEngine(threshold_factor=0.9)

    def test_mandatory_anc_hold(self):
        state = PatientClinicalState(anc=950.0, platelets=200000.0, ast_alt_ratio=1.0, toxicity_grade=0, reported_symptoms=False)
        decision, reason, _ = self.engine_standard.evaluate_eligibility(state)
        self.assertEqual(decision, ClinicalDecision.CANCEL_HOLD)
        self.assertIn("neutropenia", reason.lower())

    def test_mandatory_platelet_hold(self):
        state = PatientClinicalState(anc=2500.0, platelets=65000.0, ast_alt_ratio=1.0, toxicity_grade=0, reported_symptoms=False)
        decision, reason, _ = self.engine_standard.evaluate_eligibility(state)
        self.assertEqual(decision, ClinicalDecision.CANCEL_HOLD)
        self.assertIn("thrombocytopenia", reason.lower())

    def test_borderline_anc_delay_vs_modify(self):
        # ANC = 1400 (between 1000 and 1500)
        # Without symptoms: DOSE_MODIFY
        state_no_sym = PatientClinicalState(anc=1400.0, platelets=200000.0, ast_alt_ratio=1.0, toxicity_grade=0, reported_symptoms=False)
        decision, _, _ = self.engine_standard.evaluate_eligibility(state_no_sym)
        self.assertEqual(decision, ClinicalDecision.DOSE_MODIFY)

        # With symptoms: DELAY
        state_sym = PatientClinicalState(anc=1400.0, platelets=200000.0, ast_alt_ratio=1.0, toxicity_grade=1, reported_symptoms=True)
        decision, _, delay = self.engine_standard.evaluate_eligibility(state_sym)
        self.assertEqual(decision, ClinicalDecision.DELAY)
        self.assertGreater(delay, 0)

    def test_relaxed_threshold_allows_proceed(self):
        # Under standard threshold (1500), ANC=1400 with symptoms delays.
        # Under relaxed threshold (0.9 * 1500 = 1350), ANC=1400 is above 1350, so eligible to proceed!
        state = PatientClinicalState(anc=1400.0, platelets=200000.0, ast_alt_ratio=1.0, toxicity_grade=0, reported_symptoms=False)
        decision_std, _, _ = self.engine_standard.evaluate_eligibility(state)
        decision_rel, _, _ = self.engine_relaxed.evaluate_eligibility(state)
        self.assertEqual(decision_std, ClinicalDecision.DOSE_MODIFY)
        self.assertEqual(decision_rel, ClinicalDecision.PROCEED)

    def test_infusion_reaction_protocols(self):
        # Severe reaction (Grade 3)
        can_resume, rate, desc = self.engine_standard.evaluate_infusion_reaction(3)
        self.assertFalse(can_resume)
        self.assertEqual(rate, 0.0)

        # Moderate reaction (Grade 2)
        can_resume, rate, desc = self.engine_standard.evaluate_infusion_reaction(2)
        self.assertTrue(can_resume)
        self.assertEqual(rate, 0.5)


class TestResourceManagerAndFlexNurse(unittest.TestCase):
    def setUp(self):
        self.state = SystemState(num_chairs=24, num_nurses=7, num_pharmacy_stations=3)
        self.rm = ResourceManager(self.state)

    def test_chair_allocation_and_release(self):
        chair_id = self.rm.allocate_chair("PT_01")
        self.assertIsNotNone(chair_id)
        self.assertEqual(self.state.occupied_chair_count, 1)

        self.state.clock = 60.0
        self.rm.release_chair(chair_id)
        self.assertEqual(self.state.occupied_chair_count, 0)
        self.assertEqual(self.state.chairs[chair_id].total_occupied_minutes, 60.0)

    def test_dynamic_flex_nurse_trigger(self):
        # Condition 1: q_chair <= 4 and u_nurse <= 0.85 -> flex nurse inactive
        changed, msg = self.rm.evaluate_flex_nurse(enable_dynamic_staffing=True)
        self.assertFalse(self.state.flex_nurse.is_active)

        # Trigger condition: q_chair > 4
        self.state.q_chair_waiting = ["P1", "P2", "P3", "P4", "P5"]
        changed, msg = self.rm.evaluate_flex_nurse(enable_dynamic_staffing=True)
        self.assertTrue(changed)
        self.assertTrue(self.state.flex_nurse.is_active)
        self.assertIn("activated", msg)

        # Release condition: q_chair < 2 and u_nurse < 0.75
        self.state.q_chair_waiting = ["P1"]
        changed, msg = self.rm.evaluate_flex_nurse(enable_dynamic_staffing=True)
        self.assertTrue(changed)
        self.assertFalse(self.state.flex_nurse.is_active)
        self.assertIn("released", msg)


class TestShortSimulationRun(unittest.TestCase):
    def test_short_simulation_execution(self):
        # Test 2 days simulation
        config = SimulationConfig(
            days=2,
            patients_per_day=30,
            num_chairs=24,
            num_nurses=7,
            num_pharmacy_stations=3,
            seed=123
        )
        engine = OIDTEngine(config)
        final_state = engine.run()

        self.assertGreater(final_state.total_patients_arrived, 0)
        self.assertGreater(len(final_state.completed_patients), 0)
        self.assertGreater(len(final_state.history), 0)

        # Check completed patient trajectory metrics
        completed = [pt for pid, pt in final_state.patients.items() if pid in final_state.completed_patients]
        for pt in completed:
            self.assertGreaterEqual(pt.trajectory.time_in_system, 0.0)


if __name__ == "__main__":
    unittest.main()
