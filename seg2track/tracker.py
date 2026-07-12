"""Core YOLO segmentation and memory-enhanced tracker."""

import cv2
import numpy as np
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
from collections import deque
import sys
import torchvision.transforms as T
from torchvision.ops import roi_align

# Keep the original working-directory-based dependency resolution unchanged.
sys.path.insert(0, './torchreid_add')
from reid_extractor import FeatureExtractor

from .mask_ops import refine_mask_boundaries
from .networks import MultiScaleMaskEncoder, MemoryEncoder, HybridFusionModule
from .components import (
    OcclusionHandler,
    MemoryBankEnhanced,
    SimpleKalmanFilter,
    CameraMotionCompensation,
)

class Seg2Track_YOLOSeg_Memory:
    def __init__(self, yolo_model_path='yolo11x-seg.pt', d_model=256, device='cuda', occ_iou=0.7, occ_patience=30,sequence_name='default'):
        self.device = device
        self.det_thresh = 0.15      
        self.new_track_thresh = 0.30 # 较高的分数阈值，用于创建新轨迹，保证精度
        self.tentative_confirm_thresh = 0.40  # 暂定轨迹转正阈值
        self.tracked_xyxy = {}
        self.tracked_scores = {}
        
        self.yolo = YOLO(yolo_model_path)
        self.yolo_model = self.yolo.model.to(device)
        self.yolo_model.eval()

        self.sequence_name = sequence_name
        
        self.memory_encoder = MemoryEncoder(input_dim=768, d_model=256).to(device)
        
        self.hybrid_fusion = HybridFusionModule(dim=d_model).to(device)
        self.memory_bank = MemoryBankEnhanced(max_short=7, max_long=50, d_model=d_model, device=device)
        self.occlusion_handler = OcclusionHandler(iou_threshold=0.3, history_len=5)
        self.tracked_objects = {}
        self.object_id_map = {}
        self.next_obj_id = 0
        self.kalman_dict = {}
        self.max_lost_frames = 20
        self.max_tentative_age = 2
        
        self.score_history_len = 10 
        
        self.backbone_features = {}
        self.feature_hooks = []
        self._register_feature_hooks()
        
        self.mask_encoder = MultiScaleMaskEncoder(embed_dim=256).to(device)
        self.reid_model = FeatureExtractor(
            model_name='osnet_x1_0',
            model_path='/home/robotit/.torchreid/cache/osnet_x1_0.pth'
        )
        self.memory_encoder.eval()
        self.hybrid_fusion.eval()
        self.cmc = CameraMotionCompensation()
        
        # GPU Transforms
        self.reid_transforms = T.Compose([
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 新增：SAF归一化函数
        self.saf_normalize = lambda A: self._saf_normalize(A)

    def _box_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / (union + 1e-6)

    def _mask_iou(self, mask1, mask2):
        m1 = mask1.astype(bool)
        m2 = mask2.astype(bool)
        inter = np.logical_and(m1, m2).sum()
        union = np.logical_or(m1, m2).sum()
        if union == 0: return 0.0
        return inter / (union + 1e-6)
    
    def _saf_normalize(self, A):
        """SAF归一化函数，类似GMPHD_SAF论文中的Eq.(5)"""
        A_min = A.min()
        A_max = A.max()
        if A_max - A_min < 1e-6:
            return np.zeros_like(A)
        return (A - A_min) / (A_max - A_min)

    def _register_feature_hooks(self):
        target_layers = {'P3': 4, 'P4': 6, 'P5': 10}
        for name, layer_idx in target_layers.items():
            def make_hook(layer_name):
                def hook_fn(module, input, output):
                    self.backbone_features[layer_name] = output
                return hook_fn
            if layer_idx < len(self.yolo_model.model):
                layer = self.yolo_model.model[layer_idx]
                hook = layer.register_forward_hook(make_hook(name))
                self.feature_hooks.append(hook)
    def _batch_extract_features(self, frame, boxes, masks):
        """
        批量特征提取
        """
        N = len(boxes)
        if N == 0:
            return torch.empty(0, 256, device=self.device), torch.empty(0, 512, device=self.device), torch.empty(0, 256, device=self.device)

        # 1. 准备ROIs
        box_tensor = torch.tensor(boxes, dtype=torch.float32, device=self.device)
        batch_indices = torch.zeros((N, 1), device=self.device)
        rois = torch.cat([batch_indices, box_tensor], dim=1) 

        # 获取Feature Maps
        p3_map = self.backbone_features.get('P3')
        p4_map = self.backbone_features.get('P4')
        
        if p3_map is None or p4_map is None:
            print("[WARNING] Feature maps missing, returning zeros.")
            return torch.zeros(N, 256, device=self.device), torch.zeros(N, 512, device=self.device), torch.zeros(N, 256, device=self.device)

        # RoI Align
        p3_rois = roi_align(p3_map, rois, output_size=(7, 7), spatial_scale=1.0/8, sampling_ratio=2)
        p4_rois = roi_align(p4_map, rois, output_size=(7, 7), spatial_scale=1.0/16, sampling_ratio=2)
        
        # GAP -> Flatten
        p3_feat = F.adaptive_avg_pool2d(p3_rois, (1, 1)).flatten(1) # [N, C_p3]
        p4_feat = F.adaptive_avg_pool2d(p4_rois, (1, 1)).flatten(1) # [N, C_p4]
        
        target_dim = 512
        
        def align_channel(feat, target_c):
            """将特征通道插值/投影到目标维度，确保输出为2D"""
            b, c = feat.shape
            if c == target_c:
                return feat

            # 1. unsqueeze(1) -> [N, 1, C] (把通道C看作空间宽度)
            # 2. interpolate size=target_c -> [N, 1, target_c]
            # 3. squeeze(1) -> [N, target_c]
            return F.interpolate(feat.unsqueeze(1), size=target_c, mode='linear', align_corners=False).squeeze(1)

        p3_aligned = align_channel(p3_feat, target_dim)
        p4_aligned = align_channel(p4_feat, target_dim)
        
        # 融合
        semantic = (p3_aligned + p4_aligned) * 0.5

        # 2. 形状特征
        if len(masks) > 0:
            masks_np = np.stack(masks) 
            masks_tensor = torch.from_numpy(masks_np).float().to(self.device).unsqueeze(1) 
            masks_resized = F.interpolate(masks_tensor, size=(256, 256), mode='nearest')
            with torch.no_grad():
                shape_vecs = self.mask_encoder(masks_resized)
        else:
            shape_vecs = torch.zeros((N, 256), device=self.device)

        # 内存特征融合
        # semantic: [N, 512], shape_vecs: [N, 256] -> cat: [N, 768] -> unsqueeze: [N, 1, 768]
        fused_in = torch.cat([semantic, shape_vecs], dim=1).unsqueeze(1) 
        with torch.no_grad():
            fused_feats = self.memory_encoder(fused_in).squeeze(1)

        # 3. 外观特征
        reid_vecs = torch.zeros((N, 512), dtype=torch.float32, device=self.device)
        if hasattr(self.reid_model, 'forward'):
            roi_tensors = []
            valid_idx = []
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                roi = frame[y1:y2, x1:x2].copy()
                if roi.size == 0: continue
                
                if i < len(masks):
                    full_mask = masks[i].astype(np.uint8)
                    roi_mask = full_mask[y1:y2, x1:x2]
                    if roi_mask.size > 0 and roi_mask.sum() > 10:
                        if roi_mask.shape[:2] != roi.shape[:2]:
                            roi_mask = cv2.resize(roi_mask, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
                        roi_mask = (roi_mask > 0).astype(np.uint8)
                        for c in range(3): roi[:, :, c] *= roi_mask
                
                roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                roi_resized = cv2.resize(roi_rgb, (128, 256))
                roi_t = torch.from_numpy(roi_resized).permute(2, 0, 1).float() / 255.0
                roi_tensors.append(roi_t)
                valid_idx.append(i)
            
            if roi_tensors:
                roi_batch = torch.stack(roi_tensors).to(self.device)
                roi_batch = self.reid_transforms(roi_batch)
                with torch.no_grad():
                    reid_out = self.reid_model(roi_batch)
                reid_out = F.normalize(reid_out, p=2, dim=1)
                for k, original_idx in enumerate(valid_idx):
                    reid_vecs[original_idx] = reid_out[k]

        return fused_feats, reid_vecs, shape_vecs


    @torch.no_grad()
    def enhanced_matching(self, 
        curr_features, curr_shapes, 
        curr_boxes, curr_masks, curr_reid, 
        frame_idx, active_tracks, lost_tracks, tentative_tracks):
        """
        增强匹配逻辑 - 使用SAF归一化改进
        """
        N_d = len(curr_boxes)
        unmatched_dets = set(range(N_d))
        all_matches = {}
        active_ids = [tid for tid in active_tracks.keys()]
        
        # Phase 1: High IoU Matching (几何为主)
        if active_ids and N_d > 0:
            iou_mat = np.zeros((len(active_ids), N_d), dtype=np.float32)
            mask_iou_mat = np.zeros((len(active_ids), N_d), dtype=np.float32)
            
            for i, tid in enumerate(active_ids):
                ref_box = active_tracks[tid].get('pred_box')
                if ref_box is None: ref_box = active_tracks[tid]['box']
                ref_mask = active_tracks[tid]['mask']
                
                for j in range(N_d):
                    # 计算Box IoU和Mask IoU
                    box_iou = self._box_iou(ref_box, curr_boxes[j])
                    if j < len(curr_masks):
                        mask_iou = self._mask_iou(ref_mask, curr_masks[j])
                    else:
                        mask_iou = box_iou
                    
                    iou_mat[i, j] = box_iou
                    mask_iou_mat[i, j] = mask_iou

            # 使用SAF归一化
            iou_norm = self.saf_normalize(iou_mat)
            mask_iou_norm = self.saf_normalize(mask_iou_mat)
            
            # 组合位置相似度 (Box IoU和Mask IoU的加权)
            pos_affinity = 0.3 * iou_norm + 0.7 * mask_iou_norm
            
            # 进行匹配
            cost_matrix = 1.0 - pos_affinity
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            phase1_iou_threshold = 0.5
            
            for r, c in zip(row_indices, col_indices):
                if iou_mat[r, c] >= phase1_iou_threshold:
                    tid = active_ids[r]
                    det_idx = c
                    if det_idx in unmatched_dets:
                        all_matches[tid] = det_idx
                        unmatched_dets.discard(det_idx)

        # Phase 2: Appearance + Motion with SAF
        rem_active_ids = [tid for tid in active_ids if tid not in all_matches]
        tentative_ids = [tid for tid in tentative_tracks.keys()]
        rem_tracks = rem_active_ids + tentative_ids
        rem_dets = list(unmatched_dets)
        if rem_tracks and rem_dets:
            cost = np.ones((len(rem_tracks), len(rem_dets)), dtype=np.float32)
            for i, tid in enumerate(rem_tracks):
                # 长期原型（EMA） + 短期历史
                mem_proto_feat, mem_proto_reid, mem_proto_shape = \
                  self.memory_bank.query_prototype(tid, self.object_id_map)

                hist_feat, hist_reid, hist_shape, hist_q = \
                    self.memory_bank.query_object(tid, self.object_id_map)

                # 没有历史就设个默认质量
                if hist_q is None or hist_q.numel() == 0:
                    hist_q = torch.ones(1, device=self.device)
                ref_box = self.tracked_objects[tid].get('pred_box') or self.tracked_objects[tid]['box']
                # 轨迹状态影响权重（基于丢失时长）
                lost_age = frame_idx - self.tracked_objects[tid]['last_seen']
                if lost_age <= 1:
                    w_iou, w_reid, w_shape, w_mem = 0.45, 0.30, 0.10, 0.15
                elif lost_age <= 5:
                    w_iou, w_reid, w_shape, w_mem = 0.30, 0.30, 0.25, 0.15
                else:
                    w_iou, w_reid, w_shape, w_mem = 0.15, 0.35, 0.35, 0.15

                for j, dj in enumerate(rem_dets):
                    # IoU
                    box_iou = self._box_iou(ref_box, curr_boxes[dj])
                    ref_mask = self.tracked_objects[tid].get('mask', None)
                    if ref_mask is not None and dj < len(curr_masks):
                        mask_iou = self._mask_iou(ref_mask, curr_masks[dj])
                    else:
                        mask_iou = box_iou
                    iou = 0.5 * box_iou + 0.5 * mask_iou
                    # prototype ReID 相似
                    app = F.cosine_similarity(
                        curr_reid[dj],
                        mem_proto_reid.squeeze(0),
                        dim=0
                    ).item()
                    # shape similarity（Mask 形状）
                    # shape similarity（弱 prototype 融合，方案 2）
                    shape_sim_proto = F.cosine_similarity(
                        curr_shapes[dj],
                        mem_proto_shape.squeeze(0),
                        dim=0
                    ).item()

                    shape_sim_feat = F.cosine_similarity(
                        curr_shapes[dj],
                        mem_proto_feat.squeeze(0),
                        dim=0
                    ).item()

                    shape_sim = 0.5 * shape_sim_proto + 0.5 * shape_sim_feat

                    # 轻量 memory 融合（短期历史）
                    curr_f = curr_features[dj].unsqueeze(0)  # [1, D]
                    mem_f = hist_feat.unsqueeze(0) if hist_feat.numel() > 0 else curr_f
                    fused = self.hybrid_fusion(
                        curr_f,
                        mem_f,
                        quality_weights=hist_q.mean(0),   # 简单质量门控
                        use_deep=False
                    ).squeeze(0)
                    mem_sim = F.cosine_similarity(curr_features[dj], fused, dim=0).item()
                    score = w_iou * iou + w_reid * app + w_mem * mem_sim + w_shape * shape_sim
                    # gate：IoU 或 ReID 至少一个过线，否则认为完全不匹配
                    if (iou > 0.15) or (app > 0.35) or (shape_sim > 0.45):
                        cost[i, j] = 1 - score
                    else:
                        cost[i, j] = 1.0
            row, col = linear_sum_assignment(cost)
            for r, c in zip(row, col):
                if cost[r, c] < 0.65:   # 比原来 0.7 略放宽，配合更严格 gate
                    tid_to_match = rem_tracks[r]
                    det_idx = rem_dets[c]
                    if det_idx in unmatched_dets:
                        all_matches[tid_to_match] = det_idx
                        unmatched_dets.discard(det_idx)

        # Phase 3: Rescue Matching for lost tracks
        lost_ids = [tid for tid in lost_tracks.keys()]
        if lost_ids and unmatched_dets:
            for tid in lost_ids:
                # prototype + 历史
                mem_proto_feat, mem_proto_reid, mem_proto_shape = self.memory_bank.query_prototype(tid, self.object_id_map)
                hist_feat, hist_reid, hist_shape, hist_q = \
                    self.memory_bank.query_object(tid, self.object_id_map)

                # 没有任何历史就跳过
                if mem_proto_reid is None or mem_proto_reid.numel() == 0:
                    continue
                if hist_feat is None or hist_feat.numel() == 0:
                    hist_feat = curr_features.new_zeros((1, curr_features.shape[-1]))
                lost_age = lost_tracks[tid]['lost_frames']
                pred_box = lost_tracks[tid].get('pred_box') or self.tracked_objects[tid]['box']
                best_det, best_sim = -1, 0.35  # 起始门限略高，减少误恢复
                for dj in list(unmatched_dets):
                    # 分层 IoU gate
                    iou_gate = self._box_iou(pred_box, curr_boxes[dj])
                    if lost_age <= 5 and iou_gate < 0.03:
                        continue
                    if lost_age > 5 and iou_gate < 0.01:
                        continue
                    # 深度 memory 融合
                    curr_f = curr_features[dj].unsqueeze(0)
                    mem_f = hist_feat.unsqueeze(0)
                    fused, _ = self.hybrid_fusion(
                        curr_f,
                        mem_f,
                        use_deep=True
                    )
                    deep_sim = F.cosine_similarity(
                        curr_features[dj],
                        fused.squeeze(0),
                        dim=0
                    ).item()
                    # prototype ReID 相似
                    reid_sim = F.cosine_similarity(
                        curr_reid[dj],
                        mem_proto_reid.squeeze(0),
                        dim=0
                    ).item()
                    # 根据 lost_age 动态调整 ReID 权重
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
        
    def resolve_occlusion_smart(self, active_tracks):
        """智能解决遮挡问题"""
        priorities = {tid: info['score'] for tid, info in active_tracks.items()}
        tids = list(active_tracks.keys())
        
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                tid_a = tids[i]
                tid_b = tids[j]
                
                mask_a = active_tracks[tid_a]['mask']
                mask_b = active_tracks[tid_b]['mask']
                
                miou = self._mask_iou(mask_a, mask_b)
                if miou > 0.5: 
                    hist_a = list(active_tracks[tid_a]['score_history'])
                    hist_b = list(active_tracks[tid_b]['score_history'])
                    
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
    def process_frame_with_boxes(self, frame, frame_idx, prev_mask_dict=None):
        """处理单帧的核心函数"""
        H, W = frame.shape[:2]
        
        # 相机运动补偿
        warp_matrix = self.cmc.apply(frame, self.tracked_objects)
        for tid, kf in self.kalman_dict.items():
            CameraMotionCompensation.apply_to_kalman(kf, warp_matrix)
        
        # YOLO检测
        # results = self.yolo(frame, conf=self.det_thresh, verbose=False, retina_masks=True, device=self.device)[0]

        imgsz = 1280 if self.sequence_name == '0007' else 640
        results = self.yolo(frame, conf=self.det_thresh, verbose=False, 
                            retina_masks=True, device=self.device, imgsz=imgsz)[0]

        if results.boxes is None or len(results.boxes) == 0: 
            detections = []
        else:
            boxes, scores, classes = results.boxes.xyxy.cpu().numpy(), results.boxes.conf.cpu().numpy(), results.boxes.cls.cpu().numpy().astype(int)
            person_mask = classes == 0
            detections = [(boxes[i], scores[i]) for i in range(len(boxes)) if person_mask[i]]
        
        curr_boxes = np.array([d[0] for d in detections]) if detections else np.empty((0, 4))
        curr_scores = np.array([d[1] for d in detections]) if detections else np.empty(0)
        curr_masks_list = []
        
        # 处理mask
        if len(curr_boxes) > 0 and results.masks is not None:
            cls_mask = results.boxes.cls.cpu().numpy().astype(int) == 0
            all_masks = results.masks.data.cpu().numpy()[cls_mask]
            for i, (box, m) in enumerate(zip(curr_boxes, all_masks)):
                raw_mask = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
                refined = refine_mask_boundaries(raw_mask, box, frame)
                curr_masks_list.append(refined)
        # =========== Mask Merging (参考GMPHD_SAF) ===========
        # 在特征提取之前进行mask合并，减少同一目标被分成多个实例的情况
        if len(curr_boxes) > 1 and len(curr_masks_list) > 1:
            keep = []
            used = np.zeros(len(curr_boxes), dtype=bool)
            
            for i in range(len(curr_boxes)):
                if used[i]: 
                    continue
                    
                best_idx = i
                best_score = curr_scores[i]
                
                # 寻找与当前框高度重叠的其他框
                for j in range(i+1, len(curr_boxes)):
                    if used[j]: 
                        continue
                    
                    # 计算mask IoU
                    iou = self._mask_iou(curr_masks_list[i], curr_masks_list[j])
                    if iou > 0.7:  # 阈值可调，参考GMPHD_SAF
                        # 选择得分更高的实例
                        if curr_scores[j] > best_score:
                            best_idx = j
                            best_score = curr_scores[j]
                        used[j] = True
                
                keep.append(best_idx)
                used[best_idx] = True
            
            # 更新检测结果
            if len(keep) < len(curr_boxes):
                curr_boxes = curr_boxes[keep]
                curr_scores = curr_scores[keep]
                curr_masks_list = [curr_masks_list[k] for k in keep]
                if frame_idx % 100 == 0:
                    print(f"[INFO] Frame {frame_idx}: Mask merging reduced {len(used)} detections to {len(keep)}")
        
        # 特征提取
        if len(curr_boxes) > 0:
            curr_features, curr_reid, curr_shapes = self._batch_extract_features(frame, curr_boxes, curr_masks_list)
        else:
            curr_features = torch.empty(0, 256, device=self.device)
            curr_reid = torch.empty(0, 512, device=self.device)
            curr_reid = torch.empty(0, 512, device=self.device)
        
        # 更新track状态
        active_tracks, lost_tracks, tentative_tracks = {}, {}, {}
        for tid, info in self.tracked_objects.items():
            kf = self.kalman_dict[tid]
            info['pred_box'] = kf.predict() 
            lost_age = frame_idx - info['last_seen']
            if lost_age == 1: 
                if info['state'] == 'confirmed': 
                    active_tracks[tid] = info
                else: 
                    tentative_tracks[tid] = info
            elif 1 < lost_age <= self.max_lost_frames:
                info['pred_box'] = kf.predict_lost()
                lost_tracks[tid] = {'lost_frames': lost_age, 'pred_box': info['pred_box']}
        
        # 更新遮挡历史
        self.occlusion_handler.update_history(self.tracked_objects)
        
        # 匹配
        all_matches, unmatched_dets = self.enhanced_matching(
            curr_features, curr_shapes, curr_boxes, curr_masks_list, curr_reid, frame_idx,
            active_tracks, lost_tracks, tentative_tracks
        )
        
        # 检测遮挡状态
        current_match_ids = list(all_matches.keys())
        current_match_boxes = [curr_boxes[all_matches[tid]] for tid in current_match_ids]
        occlusion_states = self.occlusion_handler.detect_detailed_occlusion(
            current_match_ids, current_match_boxes, self.tracked_objects
        )
        # 只将状态不为0的视为遮挡
        occluded_ids_this_frame = {tid for tid, st in occlusion_states.items() if st != 0}

        # 更新匹配到的track
        id2local = {}
        for tid, dj in all_matches.items():
            self.kalman_dict[tid].update(curr_boxes[dj])
            info = self.tracked_objects[tid]
            info['score_history'].append(curr_scores[dj])
            
            info.update({
                'box': curr_boxes[dj], 
                'pred_box': None, 
                'mask': curr_masks_list[dj],
                'score': curr_scores[dj], 
                'last_seen': frame_idx, 
                'time_since_update': 0,
                'hit_streak': info.get('hit_streak', 0) + 1,
                'is_occluded': tid in occluded_ids_this_frame
            })
            if info['state'] == 'tentative' and info['hit_streak'] >= self.max_tentative_age:
                info['state'] = 'confirmed'
            id2local[tid] = dj

        # 创建新track
        for dj in list(unmatched_dets):
            score = curr_scores[dj]
            
            # 降低阈值以提高召回率
            if score < self.new_track_thresh: 
                continue
                
            x1, y1, x2, y2 = curr_boxes[dj]
            margin = 10
            if x1 < margin or y1 < margin or x2 > W-margin or y2 > H-margin:
                if score < 0.4:  # 降低边缘阈值
                    continue
                    
            box_area = (x2 - x1) * (y2 - y1)
            if box_area < 300 or box_area > H*W*0.7:  # 放宽面积限制
                continue
            
            # 检查是否与已有track相似
            best_tid, best_sim = None, 0.4
            det_reid = curr_reid[dj].unsqueeze(0) 
            
            for tid_exist, info in self.tracked_objects.items():
                if frame_idx - info['last_seen'] > 5:  # 只检查最近出现的track
                    continue
                proto_feat, proto_reid, _ = self.memory_bank.query_prototype(tid_exist, self.object_id_map)
                sim = F.cosine_similarity(det_reid, proto_reid, dim=1).item()
                if sim > best_sim: 
                    best_sim, best_tid = sim, tid_exist
            
            if best_tid is not None:
                all_matches[best_tid] = dj
                unmatched_dets.discard(dj)
                self.tracked_objects[best_tid]['score_history'].append(score)
                continue
                
            # 创建新track
            tid = self.next_obj_id
            self.next_obj_id += 1
            self.kalman_dict[tid] = SimpleKalmanFilter()
            self.kalman_dict[tid].update(curr_boxes[dj])
            self.tracked_objects[tid] = {
                'box': curr_boxes[dj], 
                'mask': curr_masks_list[dj], 
                'score': score,
                'last_seen': frame_idx, 
                'time_since_update': 0, 
                'hit_streak': 1,
                'age': 1, 
                'state': 'tentative', 
                'is_occluded': False, 
                'birth_score': score,
                'score_history': deque([score], maxlen=self.score_history_len)
            }
            id2local[tid] = dj

        # 清理丢失的track
        current_tids = list(self.tracked_objects.keys())
        for tid in current_tids:
            info = self.tracked_objects[tid]
            if info['last_seen'] < frame_idx:
                info['time_since_update'] += 1
                info['hit_streak'] = 0
                info['is_occluded'] = False
            if info['time_since_update'] > self.max_lost_frames or \
               (info['state'] == 'tentative' and info['time_since_update'] > self.max_tentative_age):
                self.tracked_objects.pop(tid)
                self.kalman_dict.pop(tid)

        # 存储特征到内存银行
        N_d = len(curr_boxes)
        if N_d > 0 and id2local:
            indices_to_save = []
            track_ids_to_save = [] 
            
            for tid, dj in id2local.items():
                track_info = self.tracked_objects.get(tid)
                if track_info and \
                   track_info['state'] == 'confirmed' and \
                   (not track_info['is_occluded'] or frame_idx % 5 == 0):
                   
                    indices_to_save.append(dj)
                    track_ids_to_save.append(tid)

            if indices_to_save:
                features_to_save = curr_features[indices_to_save]
                reid_to_save = curr_reid[indices_to_save]
                masks_to_save = [curr_masks_list[i] for i in indices_to_save]
                shapes_to_save = curr_shapes[indices_to_save]
                quality_to_save = torch.from_numpy(curr_scores[indices_to_save]).to(self.device).float()
                
                # 打印调试信息
                if frame_idx % 50 == 0:
                    print(f"[DEBUG] Frame {frame_idx}: Storing {len(track_ids_to_save)} tracks to memory bank")
                
                self.memory_bank.add(
                    features_to_save, 
                    reid_to_save, 
                    masks_to_save, 
                    frame_idx, 
                    frame_shape=shapes_to_save,
                    track_ids=track_ids_to_save,
                    quality=quality_to_save
                )

        # 准备输出
        tracked_objs, xyxy_dict, scores_dict = {}, {}, {}
        active_tracks_for_occlusion = {}
        for tid, info in self.tracked_objects.items():
            if info['state'] == 'confirmed' and info['last_seen'] == frame_idx:
                 tracked_objs[tid] = info['mask']
                 xyxy_dict[tid] = info['box']
                 scores_dict[tid] = info['score']
                 active_tracks_for_occlusion[tid] = info
        
        priorities = self.resolve_occlusion_smart(active_tracks_for_occlusion)
        
        self.object_id_map[frame_idx] = id2local
        
        # 打印内存状态
        if frame_idx % 100 == 0:
            print(f"[INFO] Frame {frame_idx}: {len(tracked_objs)} active tracks, "
                  f"Memory bank has {len(self.memory_bank.long_term_prototypes)} track prototypes")
        
        return tracked_objs, xyxy_dict, scores_dict, priorities
