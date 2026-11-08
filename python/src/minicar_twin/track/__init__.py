"""Track definition (``track.json`` layouts and styles) and mat texture baking."""

from .geometry import Pose2D, Road, Segment
from .labels import MatLabel, Paint
from .schema import Layout, Style, TrackFormatError, load_layout, load_style

__all__ = [
    "Layout",
    "MatLabel",
    "Paint",
    "Pose2D",
    "Road",
    "Segment",
    "Style",
    "TrackFormatError",
    "load_layout",
    "load_style",
]
