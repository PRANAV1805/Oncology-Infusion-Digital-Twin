"""
Shared System State and Telemetry for Oncology Infusion Digital Twin (OIDT).
Bridges DES, ABM, and Clinical Rule Engine as specified in Section 3.3 & Figure 4.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set
import numpy as np


@dataclass
class ChairState:
    chair_id: int
    is_occupied: bool = False
    patient_id: Optional[str] = None
    occupied_since: float = 0.0
    total_occupied_minutes: float = 0.0


@dataclass
class NurseState:
    nurse_id: int
    is_flex: bool = False
    is_active: bool = True
    assigned_patients: Set[str] = field(default_factory=set)
    current_busy_until: float = 0.0
    total_busy_minutes: float = 0.0


@dataclass
class PharmacyStationState:
    station_id: int
    is_busy: bool = False
    current_order_id: Optional[str] = None
    busy_until: float = 0.0
    total_busy_minutes: float = 0.0


@dataclass
class TimeSeriesSample:
    time: float
    day: int
    minute_of_day: float
    q_chair: int
    q_lab: int
    q_pharmacy: int
    q_consult: int
    chair_occupancy_count: int
    chair_utilization_ratio: float
    nurse_utilization_ratio: float
    active_nurse_count: int


class SystemState:
    """
    Central shared state of the Digital Twin.
    """
    def __init__(self, num_chairs: int = 24, num_nurses: int = 7, num_pharmacy_stations: int = 3):
        self.num_chairs = num_chairs
        self.base_nurses = num_nurses
        self.num_pharmacy_stations = num_pharmacy_stations

        # Simulation clock in simulation minutes
        self.clock: float = 0.0

        # Resources
        self.chairs: List[ChairState] = [ChairState(chair_id=i) for i in range(num_chairs)]
        self.nurses: List[NurseState] = [NurseState(nurse_id=i, is_flex=False, is_active=True) for i in range(num_nurses)]
        self.flex_nurse: NurseState = NurseState(nurse_id=num_nurses, is_flex=True, is_active=False)
        self.pharmacy_stations: List[PharmacyStationState] = [
            PharmacyStationState(station_id=i) for i in range(num_pharmacy_stations)
        ]

        # Operational Queues (store patient_id)
        self.q_checkin: List[str] = []
        self.q_lab_draw: List[str] = []
        self.q_lab_testing: List[str] = []
        self.q_consult: List[str] = []
        self.q_pharmacy: List[str] = []
        self.q_pharmacy_batch: List[str] = []  # For S2/S6 batching
        self.q_chair_waiting: List[str] = []   # q_chair(t)

        # Completed and Active Patients
        self.patients: Dict[str, Any] = {}     # patient_id -> PatientAgent
        self.completed_patients: List[str] = []
        self.cancelled_patients: List[str] = []

        # Time series history for statistical reporting and Figure 5
        self.history: List[TimeSeriesSample] = []
        self.last_sample_time: float = -1.0

        # Telemetry metrics tracking
        self.total_patients_scheduled: int = 0
        self.total_patients_arrived: int = 0
        self.total_treatment_delayed: int = 0
        self.total_treatment_holds: int = 0
        self.total_reactions: int = 0

    @property
    def q_chair_len(self) -> int:
        return len(self.q_chair_waiting)

    @property
    def occupied_chair_count(self) -> int:
        return sum(1 for c in self.chairs if c.is_occupied)

    @property
    def active_nurses(self) -> List[NurseState]:
        active = [n for n in self.nurses if n.is_active]
        if self.flex_nurse.is_active:
            active.append(self.flex_nurse)
        return active

    def nurse_utilization(self) -> float:
        """
        Instantaneous / short-window nurse utilization u_nurse(t).
        Proportion of active nurses currently engaged in tasks.
        """
        active = self.active_nurses
        if not active:
            return 0.0
        busy = sum(1 for n in active if n.current_busy_until > self.clock or len(n.assigned_patients) > 0)
        return busy / len(active)

    def record_sample(self, force: bool = False):
        """
        Record state snapshot for time-series analysis (e.g. every 15 mins).
        """
        if not force and (self.clock - self.last_sample_time < 15.0):
            return
        self.last_sample_time = self.clock
        day = int(self.clock // 1440)
        min_of_day = self.clock % 1440

        sample = TimeSeriesSample(
            time=self.clock,
            day=day,
            minute_of_day=min_of_day,
            q_chair=len(self.q_chair_waiting),
            q_lab=len(self.q_lab_draw) + len(self.q_lab_testing),
            q_pharmacy=len(self.q_pharmacy) + len(self.q_pharmacy_batch),
            q_consult=len(self.q_consult),
            chair_occupancy_count=self.occupied_chair_count,
            chair_utilization_ratio=self.occupied_chair_count / self.num_chairs,
            nurse_utilization_ratio=self.nurse_utilization(),
            active_nurse_count=len(self.active_nurses)
        )
        self.history.append(sample)
