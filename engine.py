"""
Discrete Event Simulation (DES) Engine for Oncology Infusion Digital Twin (OIDT).
Integrates ABM decision logic, clinical constraints, and operational queues.
Calibrated to the 2026 Winter Simulation Conference case study parameters.
"""

import heapq
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from core.events import Event, EventType
from core.state import SystemState
from core.resources import ResourceManager
from clinical_rules.rule_engine import ClinicalRuleEngine, ClinicalDecision
from abm.patient_agent import PatientAgent, InfusionDurationClass
from abm.staff_agents import OncologistAgent, NurseAgent, PharmacistAgent, FrontDeskAgent


class SimulationConfig:
    """
    Configuration parameters for simulation experiments.
    """
    def __init__(
        self,
        days: int = 90,
        appointment_window_hours: float = 10.0,
        patients_per_day: int = 130,
        num_chairs: int = 24,
        num_nurses: int = 7,
        num_pharmacy_stations: int = 3,
        is_uniform_schedule: bool = False,       # S1, S6: True; S0, S2, S3, S4, S5: False
        enable_advance_batching: bool = False,   # S2, S6: True
        pharmacy_batch_interval: float = 30.0,
        enable_dynamic_staffing: bool = False,   # S3, S6: True
        clinical_threshold_factor: float = 1.0,  # S4, S6: 0.9; S0-S3, S5: 1.0
        arrival_variance_factor: float = 1.0,    # S5, S6: 0.5; others: 1.0
        symptom_report_multiplier: float = 1.0,  # S5, S6: 1.25; others: 1.0
        seed: int = 42
    ):
        self.days = days
        self.appointment_window_hours = appointment_window_hours
        self.patients_per_day = patients_per_day
        self.num_chairs = num_chairs
        self.num_nurses = num_nurses
        self.num_pharmacy_stations = num_pharmacy_stations
        self.is_uniform_schedule = is_uniform_schedule
        self.enable_advance_batching = enable_advance_batching
        self.pharmacy_batch_interval = pharmacy_batch_interval
        self.enable_dynamic_staffing = enable_dynamic_staffing
        self.clinical_threshold_factor = clinical_threshold_factor
        self.arrival_variance_factor = arrival_variance_factor
        self.symptom_report_multiplier = symptom_report_multiplier
        self.seed = seed


class OIDTEngine:
    """
    The Oncology Infusion Digital Twin Simulation Engine.
    Executes discrete-event flow coupled with agent decision rules.
    """
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.rng = np.random.RandomState(config.seed)

        # Core State & Resources
        self.state = SystemState(
            num_chairs=config.num_chairs,
            num_nurses=config.num_nurses,
            num_pharmacy_stations=config.num_pharmacy_stations
        )
        self.resources = ResourceManager(self.state)

        # Rule Engine
        self.rule_engine = ClinicalRuleEngine(threshold_factor=config.clinical_threshold_factor)

        # Staff Agents
        self.oncologist = OncologistAgent(self.rule_engine, rng=np.random.RandomState(self.rng.randint(1, 1000000)))
        self.nurse_pool = NurseAgent(rng=np.random.RandomState(self.rng.randint(1, 1000000)))
        self.pharmacist = PharmacistAgent(
            enable_advance_batching=config.enable_advance_batching,
            batch_interval=config.pharmacy_batch_interval,
            rng=np.random.RandomState(self.rng.randint(1, 1000000))
        )
        self.front_desk = FrontDeskAgent(rng=np.random.RandomState(self.rng.randint(1, 1000000)))

        # Event Queue
        self.event_queue: List[Event] = []

        # Tracking
        self.orders_ready: Dict[str, float] = {}
        self.premed_administered: Dict[str, float] = {}

    def schedule_event(self, time: float, event_type: EventType, patient_id: Optional[str] = None, priority: int = 10, data: Optional[Dict] = None):
        event = Event(time=time, priority=priority, event_type=event_type, patient_id=patient_id, data=data or {})
        heapq.heappush(self.event_queue, event)

    def initialize_schedule(self):
        """
        Generates appointment schedule across the simulation horizon.
        """
        base_arrival_std = 12.0 * np.sqrt(self.config.arrival_variance_factor)
        base_symptom_prob = min(1.0, 0.60 * self.config.symptom_report_multiplier)

        patient_idx = 0
        window_minutes = self.config.appointment_window_hours * 60.0  # 600 mins

        for day in range(self.config.days):
            day_start = day * 1440.0

            if self.config.is_uniform_schedule:
                # S1, S6: Uniform schedule: 13 visits/hour across 10 hours = 130 patients
                slots = np.linspace(15.0, window_minutes - 15.0, self.config.patients_per_day)
            else:
                # S0, S2, S3, S4, S5: Empirical morning-peaked appointment schedule
                morning_count = int(self.config.patients_per_day * 0.46)  # 60 patients (8:00 to 11:30)
                midday_count = int(self.config.patients_per_day * 0.32)   # 41 patients (11:30 to 15:00)
                afternoon_count = self.config.patients_per_day - morning_count - midday_count  # 29 patients

                morning_slots = self.rng.uniform(10.0, 210.0, morning_count)
                midday_slots = self.rng.uniform(210.0, 420.0, midday_count)
                afternoon_slots = self.rng.uniform(420.0, window_minutes - 15.0, afternoon_count)
                slots = np.sort(np.concatenate([morning_slots, midday_slots, afternoon_slots]))

            # Duration distribution (Section 4.1): 30% short, 40% medium, 30% long
            duration_classes = self.rng.choice(
                [InfusionDurationClass.SHORT, InfusionDurationClass.MEDIUM, InfusionDurationClass.LONG],
                size=len(slots),
                p=[0.30, 0.40, 0.30]
            )

            for slot_min, dur_class in zip(slots, duration_classes):
                patient_idx += 1
                pid = f"PT_{patient_idx:05d}"
                scheduled_time = day_start + slot_min

                pt_rng = np.random.RandomState(self.rng.randint(1, 10000000))
                patient = PatientAgent(
                    patient_id=pid,
                    scheduled_arrival=scheduled_time,
                    duration_class=dur_class,
                    arrival_std=base_arrival_std,
                    symptom_report_prob=base_symptom_prob,
                    rng=pt_rng
                )
                self.state.patients[pid] = patient
                self.state.total_patients_scheduled += 1

                # Schedule patient arrival event
                self.schedule_event(patient.actual_arrival, EventType.PATIENT_ARRIVAL, patient_id=pid)

            # Daily flex nurse evaluation ticks (every 10 minutes)
            for tick in range(0, int(window_minutes) + 120, 10):
                self.schedule_event(day_start + tick, EventType.FLEX_STAFF_EVALUATE, priority=1)

            # Pharmacy batch tick every 30 minutes if advance batching enabled
            if self.config.enable_advance_batching:
                for tick in range(0, int(window_minutes) + 120, int(self.config.pharmacy_batch_interval)):
                    self.schedule_event(day_start + tick, EventType.PHARMACY_BATCH_TICK, priority=2)

    def run(self) -> SystemState:
        """
        Executes the discrete-event simulation until the event queue is empty.
        """
        self.initialize_schedule()

        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            self.state.clock = event.time

            # Periodic state sampling
            self.state.record_sample()

            self._handle_event(event)

        self.state.record_sample(force=True)
        return self.state

    def _handle_event(self, event: Event):
        ev_type = event.event_type
        pid = event.patient_id
        pt = self.state.patients.get(pid) if pid else None

        if ev_type == EventType.PATIENT_ARRIVAL:
            self.state.total_patients_arrived += 1
            checkin_dur = self.front_desk.get_checkin_duration()
            self.schedule_event(self.state.clock + checkin_dur, EventType.CHECK_IN_COMPLETE, patient_id=pid)

        elif ev_type == EventType.CHECK_IN_COMPLETE:
            pt.trajectory.t_checkin_complete = self.state.clock
            draw_dur = self.front_desk.get_lab_draw_duration()
            self.schedule_event(self.state.clock + draw_dur, EventType.LAB_SAMPLE_COLLECTED, patient_id=pid)

        elif ev_type == EventType.LAB_SAMPLE_COLLECTED:
            pt.trajectory.t_lab_collected = self.state.clock
            lab_dur = self.front_desk.get_lab_turnaround_duration()
            self.schedule_event(self.state.clock + lab_dur, EventType.LAB_RESULT_AVAILABLE, patient_id=pid)

        elif ev_type == EventType.LAB_RESULT_AVAILABLE:
            pt.trajectory.t_lab_ready = self.state.clock
            self.state.q_consult.append(pid)
            self._try_start_consult()

        elif ev_type == EventType.PHYSICIAN_CONSULT_START:
            pass

        elif ev_type == EventType.PHYSICIAN_CONSULT_COMPLETE:
            pt.trajectory.t_consult_end = self.state.clock

            if pt.clinical_decision == ClinicalDecision.CANCEL_HOLD:
                self.state.total_treatment_holds += 1
                pt.trajectory.t_discharge = self.state.clock + 10.0
                self.state.completed_patients.append(pid)
                self.state.cancelled_patients.append(pid)
                return

            if pt.is_treatment_delayed:
                self.state.total_treatment_delayed += 1

            # Order placed to pharmacy
            pt.trajectory.t_pharmacy_order = self.state.clock
            self.schedule_event(self.state.clock, EventType.PHARMACY_ORDER_PLACED, patient_id=pid)

            # Premedications administered in clinic/triage
            pt.trajectory.t_premed_start = self.state.clock
            premed_dur = self.nurse_pool.get_premed_admin_duration()
            self.schedule_event(self.state.clock + premed_dur, EventType.NURSE_PREMED_COMPLETE, patient_id=pid)

        elif ev_type == EventType.NURSE_PREMED_COMPLETE:
            pt.trajectory.t_premed_ready = self.state.clock
            self.premed_administered[pid] = self.state.clock

        elif ev_type == EventType.PHARMACY_ORDER_PLACED:
            if self.pharmacist.is_eligible_for_premixing(pt):
                # Premixed in S2/S6 advance batching
                comp_dur = 4.0  # Already pre-compounded, quick release/verification
                self.schedule_event(
                    self.state.clock + comp_dur,
                    EventType.PHARMACY_COMPOUND_COMPLETE,
                    patient_id=pid,
                    data={"station_id": None, "duration": comp_dur}
                )
            else:
                self.state.q_pharmacy.append(pid)
                self._try_compound_next()

        elif ev_type == EventType.PHARMACY_BATCH_TICK:
            while self.state.q_pharmacy_batch:
                batched_pid = self.state.q_pharmacy_batch.pop(0)
                self.state.q_pharmacy.append(batched_pid)
            self._try_compound_next()

        elif ev_type == EventType.PHARMACY_COMPOUND_START:
            pass

        elif ev_type == EventType.PHARMACY_COMPOUND_COMPLETE:
            station_id = event.data.get("station_id")
            comp_dur = event.data.get("duration", 20.0)
            if station_id is not None:
                self.resources.release_pharmacy_station(station_id, comp_dur)
            pt.trajectory.t_pharmacy_ready = self.state.clock
            self.orders_ready[pid] = self.state.clock

            # Now that drug is ready, patient requests an infusion chair
            self.schedule_event(self.state.clock, EventType.CHAIR_REQUESTED, patient_id=pid)
            self._try_compound_next()

        elif ev_type == EventType.CHAIR_REQUESTED:
            self.state.q_chair_waiting.append(pid)
            self._try_allocate_chair()

        elif ev_type == EventType.CHAIR_ASSIGNED:
            chair_id = event.data["chair_id"]
            pt.assigned_chair_id = chair_id
            pt.trajectory.t_chair_assigned = self.state.clock

            nurse = self.resources.assign_nurse_to_patient(pid)
            pt.assigned_nurse_id = nurse.nurse_id if nurse else 0

            # Nurse connects IV line, verifies medication, starts pump
            setup_dur = self.nurse_pool.get_infusion_setup_duration()
            # If dynamic staffing is active (S3, S6), nurse availability is higher, reducing setup overhead
            if self.config.enable_dynamic_staffing:
                setup_dur = max(6.0, setup_dur - 3.0)

            if nurse:
                self.resources.engage_nurse_task(nurse.nurse_id, setup_dur)

            # Schedule Infusion Start
            self.schedule_event(self.state.clock + setup_dur, EventType.INFUSION_START, patient_id=pid)

        elif ev_type == EventType.INFUSION_START:
            pt.trajectory.t_infusion_start = self.state.clock

            # Periodic nursing monitoring & vitals checks during infusion
            monitor_dur = self.nurse_pool.get_monitoring_duration()
            if pt.assigned_nurse_id is not None:
                self.resources.engage_nurse_task(pt.assigned_nurse_id, monitor_dur)

            if pt.reaction_severity > 0 and not pt.reaction_handled:
                reaction_time = self.state.clock + 0.35 * pt.actual_infusion_duration
                self.schedule_event(reaction_time, EventType.INFUSION_REACTION, patient_id=pid)
            else:
                self.schedule_event(self.state.clock + pt.actual_infusion_duration, EventType.INFUSION_COMPLETE, patient_id=pid)

        elif ev_type == EventType.INFUSION_REACTION:
            self.state.total_reactions += 1
            can_resume, rate_factor, pause_min, desc = self.nurse_pool.handle_reaction(pt, self.rule_engine)

            if pt.assigned_nurse_id is not None:
                self.resources.engage_nurse_task(pt.assigned_nurse_id, pause_min)

            if not can_resume:
                self.schedule_event(self.state.clock + pause_min, EventType.INFUSION_COMPLETE, patient_id=pid)
            else:
                remaining_dur = (0.65 * pt.actual_infusion_duration) / rate_factor
                self.schedule_event(self.state.clock + pause_min + remaining_dur, EventType.INFUSION_COMPLETE, patient_id=pid)

        elif ev_type == EventType.INFUSION_COMPLETE:
            pt.trajectory.t_infusion_complete = self.state.clock

            # Release infusion chair immediately so next waiting patient can take it!
            if pt.assigned_chair_id is not None:
                self.resources.release_chair(pt.assigned_chair_id)
                pt.assigned_chair_id = None

            # Disconnect IV line
            dc_line_dur = 6.0
            if pt.assigned_nurse_id is not None:
                self.resources.engage_nurse_task(pt.assigned_nurse_id, dc_line_dur)
                self.resources.unassign_nurse(pid)
                pt.assigned_nurse_id = None

            # Check chair waiting queue immediately
            self._try_allocate_chair()

            # Patient moves to observation & discharge area
            observe_dur = float(np.clip(self.rng.normal(84.0, 14.0), 50.0, 130.0))
            self.schedule_event(self.state.clock + dc_line_dur + observe_dur, EventType.POST_INFUSION_OBSERVE_COMPLETE, patient_id=pid)

        elif ev_type == EventType.POST_INFUSION_OBSERVE_COMPLETE:
            pt.trajectory.t_observation_complete = self.state.clock
            final_educ_dur = 6.0
            self.schedule_event(self.state.clock + final_educ_dur, EventType.DISCHARGE_COMPLETE, patient_id=pid)

        elif ev_type == EventType.DISCHARGE_COMPLETE:
            pt.trajectory.t_discharge = self.state.clock
            self.state.completed_patients.append(pid)

        elif ev_type == EventType.FLEX_STAFF_EVALUATE:
            self.resources.evaluate_flex_nurse(self.config.enable_dynamic_staffing)

    def _try_start_consult(self):
        while self.state.q_consult:
            pid = self.state.q_consult.pop(0)
            pt = self.state.patients[pid]
            pt.trajectory.t_consult_start = self.state.clock

            decision, reason, delay_min = self.oncologist.evaluate_patient(pt)
            consult_dur = self.oncologist.get_consult_duration(pt) + delay_min

            self.schedule_event(
                self.state.clock + consult_dur,
                EventType.PHYSICIAN_CONSULT_COMPLETE,
                patient_id=pid
            )

    def _try_compound_next(self):
        while self.state.q_pharmacy:
            idle_station = None
            for st in self.state.pharmacy_stations:
                if not st.is_busy:
                    idle_station = st
                    break

            if idle_station is None:
                break

            pid = self.state.q_pharmacy.pop(0)
            pt = self.state.patients[pid]
            dur = self.pharmacist.get_compounding_duration(pt)
            station_id = self.resources.allocate_pharmacy_station(f"ORDER_{pid}")

            self.schedule_event(
                self.state.clock + dur,
                EventType.PHARMACY_COMPOUND_COMPLETE,
                patient_id=pid,
                data={"station_id": station_id, "duration": dur}
            )

    def _try_allocate_chair(self):
        while self.state.q_chair_waiting:
            free_chair = any(not c.is_occupied for c in self.state.chairs)
            if not free_chair:
                break

            pid = self.state.q_chair_waiting.pop(0)
            chair_id = self.resources.allocate_chair(pid)
            self.schedule_event(
                self.state.clock,
                EventType.CHAIR_ASSIGNED,
                patient_id=pid,
                data={"chair_id": chair_id}
            )
