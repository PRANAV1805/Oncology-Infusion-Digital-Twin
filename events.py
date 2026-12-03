"""
Discrete event types and payload definitions for Oncology Infusion Digital Twin (OIDT).
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, Optional


class EventType(Enum):
    # Patient progression events
    PATIENT_ARRIVAL = auto()
    CHECK_IN_COMPLETE = auto()
    LAB_SAMPLE_COLLECTED = auto()
    LAB_RESULT_AVAILABLE = auto()
    PHYSICIAN_CONSULT_START = auto()
    PHYSICIAN_CONSULT_COMPLETE = auto()
    PHARMACY_ORDER_PLACED = auto()
    PHARMACY_BATCH_TICK = auto()
    PHARMACY_COMPOUND_START = auto()
    PHARMACY_COMPOUND_COMPLETE = auto()
    CHAIR_REQUESTED = auto()
    CHAIR_ASSIGNED = auto()
    NURSE_PREMED_START = auto()
    NURSE_PREMED_COMPLETE = auto()
    INFUSION_START = auto()
    INFUSION_MONITOR_TICK = auto()
    INFUSION_REACTION = auto()
    INFUSION_RESUME = auto()
    INFUSION_COMPLETE = auto()
    POST_INFUSION_OBSERVE_COMPLETE = auto()
    DISCHARGE_COMPLETE = auto()

    # System & environment events
    STAFF_SHIFT_CHANGE = auto()
    FLEX_STAFF_EVALUATE = auto()
    DAILY_SUMMARY = auto()


@dataclass(order=True)
class Event:
    """
    Simulation event container ordered by time and priority.
    """
    time: float
    priority: int = field(default=10)
    event_type: EventType = field(compare=False, default=EventType.PATIENT_ARRIVAL)
    patient_id: Optional[str] = field(compare=False, default=None)
    data: Dict[str, Any] = field(compare=False, default_factory=dict)

    def __repr__(self) -> str:
        return f"Event(t={self.time:.2f}, type={self.event_type.name}, pt={self.patient_id})"
