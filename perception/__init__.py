"""PERCEPTION layer: camera view -> Detection. Never moves the arm."""
from .detector import Perception
from .local_detector import LocalPerception

__all__ = ["Perception", "LocalPerception"]
