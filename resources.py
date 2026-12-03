"""
Resource management for Infusion Chairs, Nursing Staff, and Pharmacy Compounding Stations.
"""

from typing import Optional, List, Tuple
from core.state import SystemState, ChairState, NurseState, PharmacyStationState


class ResourceManager:
    """
    Coordinates access to shared physical and human resources in the infusion center.
    """
    def __init__(self, state: SystemState):
        self.state = state

    # --- Chair Management ---
    def allocate_chair(self, patient_id: str) -> Optional[int]:
        """
        Finds the first available infusion chair and marks it occupied.
        """
        for chair in self.state.chairs:
            if not chair.is_occupied:
                chair.is_occupied = True
                chair.patient_id = patient_id
                chair.occupied_since = self.state.clock
                return chair.chair_id
        return None

    def release_chair(self, chair_id: int) -> None:
        """
        Releases an infusion chair and accumulates occupied time.
        """
        chair = self.state.chairs[chair_id]
        if chair.is_occupied:
            occupied_duration = self.state.clock - chair.occupied_since
            chair.total_occupied_minutes += occupied_duration
            chair.is_occupied = False
            chair.patient_id = None

    # --- Nurse Management ---
    def assign_nurse_to_patient(self, patient_id: str) -> Optional[NurseState]:
        """
        Assigns the least loaded active nurse to the patient.
        """
        active = self.state.active_nurses
        if not active:
            return None
        # Pick nurse with smallest number of assigned patients
        active.sort(key=lambda n: len(n.assigned_patients))
        nurse = active[0]
        nurse.assigned_patients.add(patient_id)
        return nurse

    def unassign_nurse(self, patient_id: str) -> None:
        for nurse in self.state.active_nurses:
            if patient_id in nurse.assigned_patients:
                nurse.assigned_patients.remove(patient_id)

    def engage_nurse_task(self, nurse_id: int, duration: float) -> None:
        """
        Engages a nurse in an active direct-care task (e.g. premed, hookup, reaction management).
        """
        all_nurses = self.state.nurses + [self.state.flex_nurse]
        for nurse in all_nurses:
            if nurse.nurse_id == nurse_id:
                start_time = max(self.state.clock, nurse.current_busy_until)
                nurse.current_busy_until = start_time + duration
                nurse.total_busy_minutes += duration
                break

    def evaluate_flex_nurse(self, enable_dynamic_staffing: bool) -> Tuple[bool, str]:
        """
        Evaluates S3 dynamic staffing policy:
        Activate flex nurse when q_chair(t) > 4 or u_nurse(t) > 0.85
        Release flex nurse when q_chair(t) < 2 and u_nurse(t) < 0.75
        """
        if not enable_dynamic_staffing:
            return False, "disabled"

        q_len = self.state.q_chair_len
        u_nurse = self.state.nurse_utilization()

        if not self.state.flex_nurse.is_active:
            if q_len > 4 or u_nurse > 0.85:
                self.state.flex_nurse.is_active = True
                return True, f"activated (q_chair={q_len}, u_nurse={u_nurse:.2f})"
        else:
            if q_len < 2 and u_nurse < 0.75:
                # only release if not currently handling critical task
                if len(self.state.flex_nurse.assigned_patients) == 0:
                    self.state.flex_nurse.is_active = False
                    return True, f"released (q_chair={q_len}, u_nurse={u_nurse:.2f})"
        return False, "no_change"

    # --- Pharmacy Management ---
    def allocate_pharmacy_station(self, order_id: str) -> Optional[int]:
        """
        Finds an idle compounding station.
        """
        for station in self.state.pharmacy_stations:
            if not station.is_busy:
                station.is_busy = True
                station.current_order_id = order_id
                return station.station_id
        return None

    def release_pharmacy_station(self, station_id: int, duration: float) -> None:
        station = self.state.pharmacy_stations[station_id]
        station.is_busy = False
        station.current_order_id = None
        station.total_busy_minutes += duration
