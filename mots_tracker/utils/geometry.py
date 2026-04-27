import numpy as np


def compute_iou(box1, box2) -> float:
    """Box IoU for xyxy boxes."""
    x_a = max(box1[0], box2[0])
    y_a = max(box1[1], box2[1])
    x_b = min(box1[2], box2[2])
    y_b = min(box1[3], box2[3])

    inter_w = max(0, x_b - x_a)
    inter_h = max(0, y_b - y_a)
    inter = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-6)


def xyxy_to_cxcywh(box):
    return np.array(
        [
            (box[0] + box[2]) / 2,
            (box[1] + box[3]) / 2,
            box[2] - box[0],
            box[3] - box[1],
        ],
        dtype=np.float32,
    )


def cxcywh_state_to_xyxy(state):
    cx, cy, w, h = state[:4]
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
