import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from mots_tracker.utils.geometry import compute_iou
from mots_tracker.utils.mask import mask_iou


class ThreeStageMatcher:
    def __init__(self, memory_bank, fusion_module, tracked_objects, object_id_map, device="cuda"):
        self.memory_bank = memory_bank
        self.fusion_module = fusion_module
        self.tracked_objects = tracked_objects
        self.object_id_map = object_id_map
        self.device = device

    @staticmethod
    def saf_normalize(A):
        A_min = A.min()
        A_max = A.max()
        if A_max - A_min < 1e-6:
            return np.zeros_like(A)
        return (A - A_min) / (A_max - A_min)

    @torch.no_grad()
    def match(
        self,
        curr_features,
        curr_shapes,
        curr_boxes,
        curr_masks,
        curr_reid,
        frame_idx,
        active_tracks,
        lost_tracks,
        tentative_tracks,
    ):
        N_d = len(curr_boxes)
        unmatched_dets = set(range(N_d))
        all_matches = {}
        active_ids = list(active_tracks.keys())

        # Phase 1: geometry/mask IoU
        if active_ids and N_d > 0:
            iou_mat = np.zeros((len(active_ids), N_d), dtype=np.float32)
            mask_iou_mat = np.zeros((len(active_ids), N_d), dtype=np.float32)

            for i, tid in enumerate(active_ids):
                ref_box = active_tracks[tid].get("pred_box") or active_tracks[tid]["box"]
                ref_mask = active_tracks[tid]["mask"]
                for j in range(N_d):
                    box_iou = compute_iou(ref_box, curr_boxes[j])
                    miou = mask_iou(ref_mask, curr_masks[j]) if j < len(curr_masks) else box_iou
                    iou_mat[i, j] = box_iou
                    mask_iou_mat[i, j] = miou

            pos_affinity = 0.3 * self.saf_normalize(iou_mat) + 0.7 * self.saf_normalize(mask_iou_mat)
            row_indices, col_indices = linear_sum_assignment(1.0 - pos_affinity)

            for r, c in zip(row_indices, col_indices):
                if iou_mat[r, c] >= 0.5:
                    tid = active_ids[r]
                    if c in unmatched_dets:
                        all_matches[tid] = c
                        unmatched_dets.discard(c)

        # Phase 2: appearance + memory
        rem_active_ids = [tid for tid in active_ids if tid not in all_matches]
        tentative_ids = list(tentative_tracks.keys())
        rem_tracks = rem_active_ids + tentative_ids
        rem_dets = list(unmatched_dets)

        if rem_tracks and rem_dets:
            cost = np.ones((len(rem_tracks), len(rem_dets)), dtype=np.float32)

            for i, tid in enumerate(rem_tracks):
                mem_proto_feat, mem_proto_reid, mem_proto_shape = self.memory_bank.query_prototype(tid, self.object_id_map)
                hist_feat, _, _, hist_q = self.memory_bank.query_object(tid, self.object_id_map)

                ref_box = self.tracked_objects[tid].get("pred_box") or self.tracked_objects[tid]["box"]
                lost_age = frame_idx - self.tracked_objects[tid]["last_seen"]

                if lost_age <= 1:
                    w_iou, w_reid, w_shape, w_mem = 0.45, 0.30, 0.10, 0.15
                elif lost_age <= 5:
                    w_iou, w_reid, w_shape, w_mem = 0.30, 0.30, 0.25, 0.15
                else:
                    w_iou, w_reid, w_shape, w_mem = 0.15, 0.35, 0.35, 0.15

                for j, dj in enumerate(rem_dets):
                    box_iou = compute_iou(ref_box, curr_boxes[dj])
                    ref_mask = self.tracked_objects[tid].get("mask")
                    miou = mask_iou(ref_mask, curr_masks[dj]) if ref_mask is not None and dj < len(curr_masks) else box_iou
                    iou = 0.5 * box_iou + 0.5 * miou

                    app = F.cosine_similarity(curr_reid[dj], mem_proto_reid.squeeze(0), dim=0).item()
                    shape_proto = F.cosine_similarity(curr_shapes[dj], mem_proto_shape.squeeze(0), dim=0).item()
                    shape_feat = F.cosine_similarity(curr_shapes[dj], mem_proto_feat.squeeze(0), dim=0).item()
                    shape_sim = 0.5 * shape_proto + 0.5 * shape_feat

                    curr_f = curr_features[dj].unsqueeze(0)
                    mem_f = hist_feat.unsqueeze(0) if hist_feat.numel() > 0 else curr_f
                    fused = self.fusion_module(curr_f, mem_f, quality_weights=hist_q.mean(0), use_deep=False).squeeze(0)
                    mem_sim = F.cosine_similarity(curr_features[dj], fused, dim=0).item()

                    score = w_iou * iou + w_reid * app + w_mem * mem_sim + w_shape * shape_sim
                    if (iou > 0.15) or (app > 0.35) or (shape_sim > 0.45):
                        cost[i, j] = 1 - score

            row, col = linear_sum_assignment(cost)
            for r, c in zip(row, col):
                if cost[r, c] < 0.65:
                    tid = rem_tracks[r]
                    det_idx = rem_dets[c]
                    if det_idx in unmatched_dets:
                        all_matches[tid] = det_idx
                        unmatched_dets.discard(det_idx)

        # Phase 3: rescue lost tracks
        lost_ids = list(lost_tracks.keys())
        if lost_ids and unmatched_dets:
            for tid in lost_ids:
                _, mem_proto_reid, _ = self.memory_bank.query_prototype(tid, self.object_id_map)
                hist_feat, _, _, _ = self.memory_bank.query_object(tid, self.object_id_map)
                if mem_proto_reid is None or mem_proto_reid.numel() == 0:
                    continue
                if hist_feat is None or hist_feat.numel() == 0:
                    hist_feat = curr_features.new_zeros((1, curr_features.shape[-1]))

                lost_age = lost_tracks[tid]["lost_frames"]
                pred_box = lost_tracks[tid].get("pred_box") or self.tracked_objects[tid]["box"]
                best_det, best_sim = -1, 0.35

                for dj in list(unmatched_dets):
                    iou_gate = compute_iou(pred_box, curr_boxes[dj])
                    if lost_age <= 5 and iou_gate < 0.03:
                        continue
                    if lost_age > 5 and iou_gate < 0.01:
                        continue

                    curr_f = curr_features[dj].unsqueeze(0)
                    fused, _ = self.fusion_module(curr_f, hist_feat.unsqueeze(0), use_deep=True)
                    deep_sim = F.cosine_similarity(curr_features[dj], fused.squeeze(0), dim=0).item()
                    reid_sim = F.cosine_similarity(curr_reid[dj], mem_proto_reid.squeeze(0), dim=0).item()

                    if lost_age <= 5:
                        w_reid = 0.75
                    elif lost_age <= 15:
                        w_reid = 0.90
                    else:
                        w_reid = 0.97

                    final_sim = w_reid * reid_sim + (1 - w_reid) * deep_sim
                    if final_sim > best_sim:
                        best_sim, best_det = final_sim, dj

                if best_det != -1:
                    all_matches[tid] = best_det
                    unmatched_dets.discard(best_det)

        return all_matches, unmatched_dets
