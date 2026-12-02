"""Synthetic dataset projection and generation utilities for MiniCarTwin."""

from .projector import (
    CLASS_NAMES,
    CLASS_TO_ID,
    CameraIntrinsics,
    YoloBox,
    project_props_to_yolo,
    prop_world_corners,
)

__all__ = [
    "CLASS_NAMES",
    "CLASS_TO_ID",
    "CameraIntrinsics",
    "YoloBox",
    "project_props_to_yolo",
    "prop_world_corners",
]
