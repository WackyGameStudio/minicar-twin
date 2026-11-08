"""Label and paint identifiers for the track mat.

``MatLabel`` values are written into the label texture and are the ground truth for lane
segmentation. ``Paint`` says which ink the printer used on a pixel; a style maps paints to
colours. Several paints can share a label (white edge line and yellow centre line are both
``LANE_SOLID`` where solid).
"""

from enum import IntEnum


class MatLabel(IntEnum):
    OFF_ROAD = 0
    ROAD = 1
    LANE_SOLID = 2
    LANE_DASHED = 3
    STOP_LINE = 4
    CROSSWALK = 5


class Paint(IntEnum):
    GROUND = 0
    ROAD = 1
    EDGE = 2
    CENTER = 3
    STOP_LINE = 4
    CROSSWALK = 5


# Colours for the human-readable label preview only (not used for training).
LABEL_PREVIEW_COLORS = {
    MatLabel.OFF_ROAD: (40, 40, 40),
    MatLabel.ROAD: (90, 90, 160),
    MatLabel.LANE_SOLID: (255, 255, 255),
    MatLabel.LANE_DASHED: (255, 200, 0),
    MatLabel.STOP_LINE: (255, 60, 60),
    MatLabel.CROSSWALK: (60, 220, 120),
}
