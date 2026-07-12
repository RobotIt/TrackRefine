"""Public API compatible with the original single-file implementation."""

from .mask_ops import compute_iou, refine_mask_boundaries
from .networks import MultiScaleMaskEncoder, MemoryEncoder, HybridFusionModule
from .components import (
    OcclusionHandler,
    MemoryBankEnhanced,
    SimpleKalmanFilter,
    CameraMotionCompensation,
)
from .trajectory import (
    warp_mask_with_flow,
    shift_rle_mask,
    interpolate_tracks,
    compute_bad_track_ids,
    filter_by_track_ids,
    stitch_tracks_geometry,
)
from .tracker import Seg2Track_YOLOSeg_Memory
from .visualization import resolve_mask_overlaps, generate_color_map, add_mask_to_output_image
from .runner import run_memory_tracking, run_memory_tracking_multi_sequences

__all__ = [
    "compute_iou",
    "refine_mask_boundaries",
    "MultiScaleMaskEncoder",
    "MemoryEncoder",
    "HybridFusionModule",
    "OcclusionHandler",
    "MemoryBankEnhanced",
    "SimpleKalmanFilter",
    "CameraMotionCompensation",
    "warp_mask_with_flow",
    "shift_rle_mask",
    "interpolate_tracks",
    "compute_bad_track_ids",
    "filter_by_track_ids",
    "stitch_tracks_geometry",
    "Seg2Track_YOLOSeg_Memory",
    "resolve_mask_overlaps",
    "generate_color_map",
    "add_mask_to_output_image",
    "run_memory_tracking",
    "run_memory_tracking_multi_sequences",
]
