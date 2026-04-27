from collections import deque

import numpy as np
import torch

from mots_tracker.config import TrackerConfig
from mots_tracker.detectors.yolo_seg import YOLOSegDetector
from mots_tracker.features.extractor import FeatureManager
from mots_tracker.matching.fusion import HybridFusionModule
from mots_tracker.matching.matcher import ThreeStageMatcher
from mots_tracker.memory.bank import MemoryBankEnhanced
from mots_tracker.motion.camera import CameraMotionCompensation
from mots_tracker.motion.kalman import SimpleKalmanFilter
from mots_tracker.occlusion.handler import OcclusionHandler
from mots_tracker.utils.geometry import compute_iou
from mots_tracker.utils.mask import mask_iou


class Seg2TrackYOLOSegMemory:
    def __init__(self, config: TrackerConfig, sequence_name="default"):
        self.cfg = config
        self.device = config.device
        self.sequence_name = sequence_name

        self.detector = YOLOSegDetector(config.yolo_model_path, config.device, config.det_thresh)
        self.feature_manager = FeatureManager(self.detector.yolo_model, config)

        self.hybrid_fusion = HybridFusionModule(dim=config.d_model).to(config.device)
        self.memory_bank = MemoryBankEnhanced(
            max_short=config.memory_max_short,
            max_long=config.memory_max_long,
            d_model=config.d_model,
            device=config.device,
            max_prototypes_per_track=config.max_prototypes_per_track,
        )
        self.occlusion_handler = OcclusionHandler(iou_threshold=config.occ_iou, history_len=config.occ_history_len)
        self.cmc = CameraMotionCompensation()

        self.tracked_objects = {}
        self.object_id_map = {}
        self.next_obj_id = 0
        self.kalman_dict = {}

        self.hybrid_fusion.eval()

    def _mask_merge_duplicates(self, curr_boxes, curr_scores, curr_masks_list, frame_idx):
        if len(curr_boxes) <= 1 or len(curr_masks_list) <= 1:
            return curr_boxes, curr_scores, curr_masks_list

        keep = []
        used = np.zeros(len(curr_boxes), dtype=bool)

        for i in range(len(curr_boxes)):
            if used[i]:
                continue

            best_idx = i
            best_score = curr_scores[i]

            for j in range(i + 1, len(curr_boxes)):
                if used[j]:
                    continue

                iou = mask_iou(curr_masks_list[i], curr_masks_list[j])
                if iou > 0.7:
                    if curr_scores[j] > best_score:
                        best_idx = j
                        best_score = curr_scores[j]
                    used[j] = True

            keep.append(best_idx)
            used[best_idx] = True

        if len(keep) < len(curr_boxes):
            curr_boxes = curr_boxes[keep]
            curr_scores = curr_scores[keep]
            curr_masks_list = [curr_masks_list[k] for k in keep]
            if frame_idx % 100 == 0:
                print(f"[INFO] Frame {frame_idx}: Mask merging reduced {len(used)} detections to {len(keep)}")

        return curr_boxes, curr_scores, curr_masks_list

    def _split_tracks_by_state(self, frame_idx):
        active_tracks, lost_tracks, tentative_tracks = {}, {}, {}

        for tid, info in self.tracked_objects.items():
            kf = self.kalman_dict[tid]
            info["pred_box"] = kf.predict()
            lost_age = frame_idx - info["last_seen"]

            if lost_age == 1:
                if info["state"] == "confirmed":
                    active_tracks[tid] = info
                else:
                    tentative_tracks[tid] = info
            elif 1 < lost_age <= self.cfg.max_lost_frames:
                info["pred_box"] = kf.predict_lost()
                lost_tracks[tid] = {"lost_frames": lost_age, "pred_box": info["pred_box"]}

        return active_tracks, lost_tracks, tentative_tracks

    def _update_matched_tracks(self, all_matches, curr_boxes, curr_masks, curr_scores, frame_idx, occluded_ids):
        id2local = {}

        for tid, det_idx in all_matches.items():
            self.kalman_dict[tid].update(curr_boxes[det_idx])
            info = self.tracked_objects[tid]
            info["score_history"].append(curr_scores[det_idx])

            info.update(
                {
                    "box": curr_boxes[det_idx],
                    "pred_box": None,
                    "mask": curr_masks[det_idx],
                    "score": curr_scores[det_idx],
                    "last_seen": frame_idx,
                    "time_since_update": 0,
                    "hit_streak": info.get("hit_streak", 0) + 1,
                    "is_occluded": tid in occluded_ids,
                }
            )

            if info["state"] == "tentative" and info["hit_streak"] >= self.cfg.max_tentative_age:
                info["state"] = "confirmed"

            id2local[tid] = det_idx

        return id2local

    def _create_new_tracks(self, unmatched_dets, curr_boxes, curr_masks, curr_scores, curr_reid, frame_idx, image_shape, all_matches):
        H, W = image_shape[:2]
        id2local = {}

        for det_idx in list(unmatched_dets):
            score = curr_scores[det_idx]
            if score < self.cfg.new_track_thresh:
                continue

            x1, y1, x2, y2 = curr_boxes[det_idx]
            margin = 10
            if x1 < margin or y1 < margin or x2 > W - margin or y2 > H - margin:
                if score < 0.4:
                    continue

            box_area = (x2 - x1) * (y2 - y1)
            if box_area < 300 or box_area > H * W * 0.7:
                continue

            best_tid, best_sim = None, 0.4
            det_reid = curr_reid[det_idx].unsqueeze(0)

            for tid_exist, info in self.tracked_objects.items():
                if frame_idx - info["last_seen"] > 5:
                    continue
                _, proto_reid, _ = self.memory_bank.query_prototype(tid_exist, self.object_id_map)
                sim = torch.nn.functional.cosine_similarity(det_reid, proto_reid, dim=1).item()
                if sim > best_sim:
                    best_sim, best_tid = sim, tid_exist

            if best_tid is not None:
                all_matches[best_tid] = det_idx
                unmatched_dets.discard(det_idx)
                self.tracked_objects[best_tid]["score_history"].append(score)
                continue

            tid = self.next_obj_id
            self.next_obj_id += 1

            self.kalman_dict[tid] = SimpleKalmanFilter()
            self.kalman_dict[tid].update(curr_boxes[det_idx])

            self.tracked_objects[tid] = {
                "box": curr_boxes[det_idx],
                "mask": curr_masks[det_idx],
                "score": score,
                "last_seen": frame_idx,
                "time_since_update": 0,
                "hit_streak": 1,
                "age": 1,
                "state": "tentative",
                "is_occluded": False,
                "birth_score": score,
                "score_history": deque([score], maxlen=self.cfg.score_history_len),
            }
            id2local[tid] = det_idx

        return id2local

    def _cleanup_tracks(self, frame_idx):
        for tid in list(self.tracked_objects.keys()):
            info = self.tracked_objects[tid]

            if info["last_seen"] < frame_idx:
                info["time_since_update"] += 1
                info["hit_streak"] = 0
                info["is_occluded"] = False

            should_remove = info["time_since_update"] > self.cfg.max_lost_frames
            should_remove |= info["state"] == "tentative" and info["time_since_update"] > self.cfg.max_tentative_age

            if should_remove:
                self.tracked_objects.pop(tid, None)
                self.kalman_dict.pop(tid, None)

    def _save_to_memory(self, curr_features, curr_reid, curr_shapes, curr_masks, curr_scores, id2local, frame_idx):
        if len(curr_scores) == 0 or not id2local:
            return

        indices_to_save = []
        track_ids_to_save = []

        for tid, det_idx in id2local.items():
            track_info = self.tracked_objects.get(tid)
            if (
                track_info
                and track_info["state"] == "confirmed"
                and (not track_info["is_occluded"] or frame_idx % 5 == 0)
            ):
                indices_to_save.append(det_idx)
                track_ids_to_save.append(tid)

        if not indices_to_save:
            return

        features_to_save = curr_features[indices_to_save]
        reid_to_save = curr_reid[indices_to_save]
        masks_to_save = [curr_masks[i] for i in indices_to_save]
        shapes_to_save = curr_shapes[indices_to_save]
        quality_to_save = torch.from_numpy(curr_scores[indices_to_save]).to(self.device).float()

        if frame_idx % 50 == 0:
            print(f"[DEBUG] Frame {frame_idx}: Storing {len(track_ids_to_save)} tracks to memory bank")

        self.memory_bank.add(
            features_to_save,
            reid_to_save,
            masks_to_save,
            frame_idx,
            frame_shape=shapes_to_save,
            track_ids=track_ids_to_save,
            quality=quality_to_save,
        )

    def resolve_occlusion_smart(self, active_tracks):
        priorities = {tid: info["score"] for tid, info in active_tracks.items()}
        tids = list(active_tracks.keys())

        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                tid_a = tids[i]
                tid_b = tids[j]

                mask_a = active_tracks[tid_a]["mask"]
                mask_b = active_tracks[tid_b]["mask"]

                miou = mask_iou(mask_a, mask_b)
                if miou <= 0.5:
                    continue

                hist_a = list(active_tracks[tid_a]["score_history"])
                hist_b = list(active_tracks[tid_b]["score_history"])

                if len(hist_a) > 2 and len(hist_b) > 2:
                    var_a = np.var(hist_a)
                    var_b = np.var(hist_b)

                    if var_a > var_b:
                        if priorities[tid_b] <= priorities[tid_a]:
                            priorities[tid_b] = priorities[tid_a] + 0.05
                    else:
                        if priorities[tid_a] <= priorities[tid_b]:
                            priorities[tid_a] = priorities[tid_b] + 0.05

        return priorities

    @torch.no_grad()
    def process_frame(self, frame, frame_idx):
        warp_matrix = self.cmc.apply(frame, self.tracked_objects)
        for kf in self.kalman_dict.values():
            CameraMotionCompensation.apply_to_kalman(kf, warp_matrix)

        imgsz = self.cfg.imgsz_special.get(self.sequence_name, self.cfg.default_imgsz)
        curr_boxes, curr_scores, curr_masks, _ = self.detector.detect_persons(frame, imgsz=imgsz)

        curr_boxes, curr_scores, curr_masks = self._mask_merge_duplicates(
            curr_boxes, curr_scores, curr_masks, frame_idx
        )

        if len(curr_boxes) > 0:
            curr_features, curr_reid, curr_shapes = self.feature_manager.batch_extract_features(frame, curr_boxes, curr_masks)
        else:
            curr_features = torch.empty(0, self.cfg.d_model, device=self.device)
            curr_reid = torch.empty(0, 512, device=self.device)
            curr_shapes = torch.empty(0, self.cfg.d_model, device=self.device)

        active_tracks, lost_tracks, tentative_tracks = self._split_tracks_by_state(frame_idx)

        self.occlusion_handler.update_history(self.tracked_objects)

        matcher = ThreeStageMatcher(
            self.memory_bank,
            self.hybrid_fusion,
            self.tracked_objects,
            self.object_id_map,
            self.device,
        )

        all_matches, unmatched_dets = matcher.match(
            curr_features,
            curr_shapes,
            curr_boxes,
            curr_masks,
            curr_reid,
            frame_idx,
            active_tracks,
            lost_tracks,
            tentative_tracks,
        )

        current_match_ids = list(all_matches.keys())
        current_match_boxes = [curr_boxes[all_matches[tid]] for tid in current_match_ids]
        occlusion_states = self.occlusion_handler.detect_detailed_occlusion(
            current_match_ids,
            current_match_boxes,
            self.tracked_objects,
        )
        occluded_ids = {tid for tid, state in occlusion_states.items() if state != 0}

        id2local = self._update_matched_tracks(
            all_matches,
            curr_boxes,
            curr_masks,
            curr_scores,
            frame_idx,
            occluded_ids,
        )

        new_id2local = self._create_new_tracks(
            unmatched_dets,
            curr_boxes,
            curr_masks,
            curr_scores,
            curr_reid,
            frame_idx,
            frame.shape,
            all_matches,
        )
        id2local.update(new_id2local)

        self._cleanup_tracks(frame_idx)
        self._save_to_memory(curr_features, curr_reid, curr_shapes, curr_masks, curr_scores, id2local, frame_idx)

        tracked_objs, xyxy_dict, scores_dict = {}, {}, {}
        active_tracks_for_occlusion = {}

        for tid, info in self.tracked_objects.items():
            if info["state"] == "confirmed" and info["last_seen"] == frame_idx:
                tracked_objs[tid] = info["mask"]
                xyxy_dict[tid] = info["box"]
                scores_dict[tid] = info["score"]
                active_tracks_for_occlusion[tid] = info

        priorities = self.resolve_occlusion_smart(active_tracks_for_occlusion)
        self.object_id_map[frame_idx] = id2local

        if frame_idx % 100 == 0:
            print(
                f"[INFO] Frame {frame_idx}: {len(tracked_objs)} active tracks, "
                f"Memory bank has {len(self.memory_bank.long_term_prototypes)} track prototypes"
            )

        return tracked_objs, xyxy_dict, scores_dict, priorities
