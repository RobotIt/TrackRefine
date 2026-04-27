from collections import deque
import numpy as np
from mots_tracker.utils.geometry import compute_iou


class OcclusionHandler:
    def __init__(self, iou_threshold=0.3, history_len=5):
        self.iou_threshold = iou_threshold
        self.history_len = history_len
        self.area_history = {}

    def update_history(self, tracked_objects):
        active_ids = set(tracked_objects.keys())
        for tid in list(self.area_history.keys()):
            if tid not in active_ids:
                del self.area_history[tid]

        for tid, info in tracked_objects.items():
            if tid not in self.area_history:
                self.area_history[tid] = deque(maxlen=self.history_len)
            mask_area = info["mask"].sum() if info.get("mask") is not None else 0
            self.area_history[tid].append(mask_area)

    def detect_detailed_occlusion(self, curr_ids, curr_boxes, tracked_objects):
        if not curr_ids:
            return {}

        occlusion_states = {tid: 0 for tid in curr_ids}
        n = len(curr_ids)

        overlap_pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                iou = compute_iou(curr_boxes[i], curr_boxes[j])
                if iou > self.iou_threshold:
                    overlap_pairs.append((curr_ids[i], curr_ids[j]))

        for tid in curr_ids:
            history = self.area_history.get(tid, [])
            if len(history) < 3:
                continue

            recent_avg = np.mean(list(history)[-2:])
            past_avg = np.mean(list(history)[:-2])
            is_shrinking = recent_avg < (past_avg * 0.85)
            has_overlap = any(tid in pair for pair in overlap_pairs)

            if has_overlap:
                occlusion_states[tid] = 1 if is_shrinking else 2
            elif is_shrinking:
                occlusion_states[tid] = 3

        return occlusion_states
