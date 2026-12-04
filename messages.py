"""Plain data passed between the layers. No robot code here."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class Detection:
    """Perception output: what was seen, in robot coordinates (metres, radians)."""
    found: bool
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    shape: Optional[str] = None
    color: Optional[str] = None
    detect_s: float = 0.0
    note: str = ""          # free text, e.g. the candidate log
    camera: Optional[str] = None   # which camera the position came from ("wrist", "bolt"); per-camera offsets


@dataclass
class PickPlan:
    """Task logic output: what the execution layer should do."""
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    note: str = ""