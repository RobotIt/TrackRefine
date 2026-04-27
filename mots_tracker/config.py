from dataclasses import dataclass, field
from typing import Dict


@dataclass
class TrackerConfig:
    # model
    yolo_model_path: str = "yolo11x-seg.pt"
    reid_model_name: str = "osnet_x1_0"
    reid_model_path: str = "/home/robotit/.torchreid/cache/osnet_x1_0.pth"
    d_model: int = 256
    device: str = "cuda"

    # detection / track birth
    det_thresh: float = 0.15
    new_track_thresh: float = 0.30
    tentative_confirm_thresh: float = 0.40
    max_lost_frames: int = 20
    max_tentative_age: int = 2
    score_history_len: int = 10

    # YOLO image size
    default_imgsz: int = 640
    imgsz_special: Dict[str, int] = field(default_factory=lambda: {"0007": 1280})

    # memory
    memory_max_short: int = 7
    memory_max_long: int = 50
    max_prototypes_per_track: int = 5

    # occlusion
    occ_iou: float = 0.3
    occ_history_len: int = 5

    # postprocess
    interpolate_max_gap: int = 15
    interpolate_flow_gap: int = 3
    bad_track_min_len: int = 5
    bad_track_min_avg_score: float = 0.4
    stitch_max_time_gap: int = 40
    stitch_dist_thresh: float = 150.0

    # visualization / export
    color_map_size: int = 200
    mots_class_id: int = 2
