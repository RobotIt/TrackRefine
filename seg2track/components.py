"""State, memory, motion, and occlusion tracking components."""

import cv2
import numpy as np
import torch
from collections import deque

class OcclusionHandler:
    def __init__(self, iou_threshold=0.3, history_len=5):
        self.iou_threshold = iou_threshold
        self.history_len = history_len
        self.area_history = {} 

    def update_history(self, tracked_objects):
        """更新每个track的面积历史"""
        active_ids = set(tracked_objects.keys())
        # 清理已经不存在的track
        for tid in list(self.area_history.keys()):
            if tid not in active_ids:
                del self.area_history[tid]

        # 更新存在的track
        for tid, info in tracked_objects.items():
            if tid not in self.area_history:
                self.area_history[tid] = deque(maxlen=self.history_len)
            mask_area = info['mask'].sum() if info['mask'] is not None else 0
            self.area_history[tid].append(mask_area)

    def detect_detailed_occlusion(self, curr_ids, curr_boxes, tracked_objects):
        """检测遮挡状态，返回每个track的遮挡状态字典"""
        if not curr_ids:
            return {}
            
        occlusion_states = {tid: 0 for tid in curr_ids}
        n = len(curr_ids)
        
        # 1. 找出有重叠的track对
        overlap_pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                iou = self._box_iou(curr_boxes[i], curr_boxes[j])
                if iou > self.iou_threshold:
                    overlap_pairs.append((curr_ids[i], curr_ids[j]))

        # 2. 分析每个track的遮挡状态
        for tid in curr_ids:
            history = self.area_history.get(tid, [])
            if len(history) < 3: 
                continue  # 历史数据不足，不判断遮挡
            
            # 计算最近帧和之前帧的平均面积
            recent_avg = np.mean(list(history)[-2:]) if len(history) >= 2 else history[-1]
            past_avg = np.mean(list(history)[:-2]) if len(history) >= 3 else recent_avg
            
            # 判断是否在缩小（可能被遮挡）
            is_shrinking = recent_avg < (past_avg * 0.85)  # 面积缩小15%以上

            # 判断是否有重叠
            has_overlap = any(tid in pair for pair in overlap_pairs)

            if has_overlap:
                if is_shrinking:
                    occlusion_states[tid] = 1  # Victim - 被遮挡者
                else:
                    occlusion_states[tid] = 2  # Aggressor - 遮挡者
            else:
                if is_shrinking:
                    occlusion_states[tid] = 3  # Background occlusion - 被背景遮挡
        
        return occlusion_states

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

class MemoryBankEnhanced:
    def __init__(self, max_short=7, max_long=50, d_model=256, device='cuda'):
        self.max_short = max_short
        self.max_long  = max_long
        self.d_model   = d_model
        self.device    = device
        self.short_term = deque(maxlen=max_short)
        self.long_term  = []
        self.long_term_prototypes = {} 
        self.max_prototypes_per_track = 5
        self.object_id_map = {}
    def add(self, frame_features, frame_reid, masks, frame_idx,
            frame_shape=None,
            track_ids=None, importance_score=None, quality=None, velocity=None):
        """
        添加特征到内存银行
        """
        if importance_score is None:
            importance_score = self._compute_importance(masks)
        
        # 质量过滤
        if quality is not None:
            quality_mask = quality > 0.3
            if not quality_mask.any(): 
                return
            
            frame_features = frame_features[quality_mask]
            frame_reid = frame_reid[quality_mask]
            masks = [m for i, m in enumerate(masks) if quality_mask[i].item()] 
            quality = quality[quality_mask]
            if track_ids is not None:
                track_ids = [tid for i, tid in enumerate(track_ids) if quality_mask[i].item()]
        # 速度门控: 过滤运动异常的特征
        if velocity is not None:
            velocity_norm = torch.norm(velocity, dim=1)
            velocity_mask = velocity_norm < 50.0  # 速度阈值可调
            frame_features = frame_features[velocity_mask]
            frame_reid = frame_reid[velocity_mask]
            masks = [m for i, m in enumerate(masks) if velocity_mask[i]]
            quality = quality[velocity_mask] if quality is not None else None
            if track_ids is not None:
                track_ids = [tid for i, tid in enumerate(track_ids) if velocity_mask[i]]

        if len(frame_features) == 0: 
            return

        # 存储特征
        memory_item = {
            'features': frame_features.detach(),
            'reid':     frame_reid.detach(),
            'shape':    frame_shape.clone().detach() if frame_shape is not None else None,  # <<< 新增
            'masks':    masks,
            'frame_idx': frame_idx,
            'importance': importance_score,
            'quality': quality.detach() if quality is not None else
                       torch.ones(len(frame_features), device=self.device),
            'track_ids': track_ids
        }
        self.short_term.append(memory_item)

        # 更新原型
        if track_ids is not None and quality is not None:
            for i, tid in enumerate(track_ids):
                curr_shp = frame_shape[i] if frame_shape is not None else torch.zeros(self.d_model, device=self.device)
                self._update_prototype(tid, frame_features[i], frame_reid[i], curr_shp, quality[i])
        # 关键帧处理
        if self._is_keyframe(memory_item):
            self.long_term.append(memory_item)
            if len(self.long_term) > self.max_long:
                self.long_term = sorted(
                    self.long_term, key=lambda x: x['importance'], reverse=True
                )[:self.max_long]
                
    def _update_prototype(self, track_id, feature, reid, shape, quality, ema=0.9):
        """
        更新track的原型特征
        """
        if track_id not in self.long_term_prototypes:
            self.long_term_prototypes[track_id] = {
                'features': [],
                'reid': [], 
                'quality': [], 
                'ema_feat': None, 
                'ema_reid': None,
                'ema_shape': None,
                'shape': []
            }
        proto = self.long_term_prototypes[track_id]
        
        # 添加新特征
        f_gpu = feature.detach()
        r_gpu = reid.detach()
        q_gpu = quality.detach()
        s_cpu = shape.detach().cpu()
        if proto['ema_feat'] is None:
            proto['ema_feat'] = f_gpu.clone()
            proto['ema_reid'] = r_gpu.clone()
        else:
            proto['ema_feat'] = ema * proto['ema_feat'] + (1-ema) * f_gpu
            proto['ema_reid'] = ema * proto['ema_reid'] + (1-ema) * r_gpu
        if proto['ema_shape'] is None:
            proto['ema_shape'] = s_cpu.clone()
        else:
            proto['ema_shape'] = ema * proto['ema_shape'] + (1-ema) * s_cpu

        proto['features'].append(f_gpu)
        proto['reid'].append(r_gpu)
        proto['quality'].append(q_gpu)
        
        # 保持最大数量
        if len(proto['features']) > self.max_prototypes_per_track:
            qualities = torch.stack(proto['quality'])
            top_k = torch.topk(qualities, self.max_prototypes_per_track).indices
            proto['features'] = [proto['features'][i] for i in top_k]
            proto['reid'] = [proto['reid'][i] for i in top_k]
            proto['quality'] = [proto['quality'][i] for i in top_k]
            
    def query_object(self, obj_id, object_id_map):
        """
        查询某个track的所有历史特征
        """
        feats, feats_reid, feats_shape, qualities = [], [], [], []
        
        for mem in list(self.short_term) + self.long_term:
            if mem['frame_idx'] not in object_id_map:
                continue
            id2local = object_id_map[mem['frame_idx']]
            if obj_id not in id2local:
                continue
            local_idx = id2local[obj_id]
            if local_idx < mem['features'].shape[0]:
                feats.append(mem['features'][local_idx])
                feats_reid.append(mem['reid'][local_idx])

                if mem.get('shape') is not None:
                    feats_shape.append(mem['shape'][local_idx])

                qualities.append(mem['quality'][local_idx])

        if not feats:
            zero_feat = torch.zeros(1, self.d_model, device=self.device)
            zero_reid = torch.zeros(1, 512, device=self.device)
            zero_shape = torch.zeros(1, self.d_model, device=self.device)
            zero_q     = torch.ones(1, device=self.device)
            return zero_feat, zero_reid, zero_shape, zero_q
        
        # 如果历史里没有 shape，就补零 shape（注意：补成 list）
        if len(feats_shape) == 0:
            feats_shape = [
                torch.zeros(self.d_model, device=self.device)
                for _ in range(len(feats))
            ]

        return (
            torch.stack(feats),         # list -> Tensor
            torch.stack(feats_reid),    # list -> Tensor
            torch.stack(feats_shape),   # list -> Tensor ✅
            torch.stack(qualities)
        )
    
    def query_prototype(self, obj_id, object_id_map=None): # 1. 增加参数
        """
        查询track的原型特征（EMA或加权平均）
        """
        if obj_id not in self.long_term_prototypes:
            # 如果没有原型，尝试从历史中创建一个
            # 2. 检查 map 是否存在
            if object_id_map is None:
                zero_feat = torch.zeros(1, self.d_model, device=self.device)
                zero_reid = torch.zeros(1, 512, device=self.device)
                zero_shape = torch.zeros(1, self.d_model, device=self.device)
                return zero_feat, zero_reid, zero_shape

            # 3. 传入 map 并修正解包 (接收 4 个值)
            hist_feat, hist_reid, hist_shape, hist_q = self.query_object(obj_id, object_id_map)
            
            if hist_feat.shape[0] > 0:
                # 使用质量加权平均创建原型
                weights = hist_q / (hist_q.sum() + 1e-6)
                avg_feat = (hist_feat * weights.unsqueeze(1)).sum(0, keepdim=True)
                avg_reid = (hist_reid * weights.unsqueeze(1)).sum(0, keepdim=True)
                # 计算 shape 的加权平均
                avg_shape = (hist_shape * weights.unsqueeze(1)).sum(0, keepdim=True)
                return avg_feat, avg_reid, avg_shape
            else:
                zero_feat = torch.zeros(1, self.d_model, device=self.device)
                zero_reid = torch.zeros(1, 512, device=self.device)
                zero_shape = torch.zeros(1, self.d_model, device=self.device)
                return zero_feat, zero_reid, zero_shape
        
        proto = self.long_term_prototypes[obj_id]
        
        # 返回EMA特征
        if proto.get('ema_feat') is not None:
            # 确保 shape 在正确的设备上
            ema_shape = proto['ema_shape'].to(self.device) if proto.get('ema_shape') is not None else torch.zeros(1, self.d_model, device=self.device)
            return proto['ema_feat'].unsqueeze(0), proto['ema_reid'].unsqueeze(0), ema_shape.unsqueeze(0)
            
        # 回退到加权平均
        feats = torch.stack(proto['features'])
        reid = torch.stack(proto['reid'])
        weights = torch.stack(proto['quality'])
        weights = weights / (weights.sum() + 1e-6)
        
        avg_feat = (feats * weights.unsqueeze(1)).sum(0, keepdim=True)
        avg_reid = (reid * weights.unsqueeze(1)).sum(0, keepdim=True)
        
        # 处理 Shape 回退
        if proto.get('ema_shape') is not None:
            avg_shape = proto['ema_shape'].to(self.device).unsqueeze(0)
        else:
            avg_shape = torch.zeros(1, self.d_model, device=self.device)

        return avg_feat, avg_reid, avg_shape

        
    def _compute_importance(self, masks):
        """计算重要性分数"""
        if isinstance(masks, list):
            total_area = sum(m.sum() for m in masks)
            return float(total_area) / (masks[0].size + 1e-6) + len(masks) * 0.1
        else:
            return float(masks.sum()) / (masks.size + 1e-6)
            
    def _is_keyframe(self, mem):
        """判断是否为关键帧"""
        if not self.long_term: 
            return True
        gap = mem['frame_idx'] - self.long_term[-1]['frame_idx']
        return (mem['importance'] > 0.5) or (gap > 10)
        
    def clear(self):
        """清空内存"""
        self.short_term.clear()
        self.long_term.clear()
        self.long_term_prototypes.clear()

class SimpleKalmanFilter:
    def __init__(self):
        self.x = None
        self.P = np.eye(8, dtype=np.float32) * 1000
        self.F = np.eye(8, dtype=np.float32)
        for i in range(4): self.F[i, i+4] = 1.0
        self._base_Q = np.eye(8, dtype=np.float32)
        self._base_Q[4:, 4:] *= 10  # 速度分量有更高的基础不确定性
        self._base_Q[:4, :4] *= 1   # 位置分量基础不确定性较低
        self.Q = self._base_Q.copy()
        self.R = np.eye(4, dtype=np.float32) * 0.1 
        self.H = np.eye(4, 8, dtype=np.float32)
        
    def increase_process_noise(self, factor=2.0):
        self.Q = self._base_Q * factor
        
    def restore_process_noise(self):
        self.Q = self._base_Q.copy()
        
    def predict(self):
        if self.x is None: return None
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self._to_xyxy(self.x)
        
    def update(self, bbox):
        self.restore_process_noise()
        z = self._to_cxcywh(bbox)
        if self.x is None:
            self.x = np.array([*z, 0, 0, 0, 0], dtype=np.float32)
            return bbox
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        return self._to_xyxy(self.x)
        
    def predict_lost(self, steps=1):
        if self.x is None: return None
        self.increase_process_noise() 
        x_pred = self.x.copy()
        x_pred = self.F @ x_pred
        return self._to_xyxy(x_pred)
        
    @staticmethod
    def _to_cxcywh(b):
        return np.array([(b[0]+b[2])/2, (b[1]+b[3])/2, b[2]-b[0], b[3]-b[1]], dtype=np.float32)
        
    @staticmethod
    def _to_xyxy(x):
        cx, cy, w, h = x[:4]
        return [cx-w/2, cy-h/2, cx+w/2, cy+h/2]

class CameraMotionCompensation:
    def __init__(self):
        self.prev_frame_gray = None
        self.warp_mode = cv2.MOTION_EUCLIDEAN
        self.min_features = 100
        
    def apply(self, curr_frame, tracks):
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        if self.prev_frame_gray is None:
            self.prev_frame_gray = curr_gray
            return None
            
        mask = np.ones_like(self.prev_frame_gray, dtype=np.uint8) * 255
        for t in tracks.values():
            x1, y1, x2, y2 = map(int, t['box'])
            h, w = mask.shape
            x1, y1 = max(0, x1-5), max(0, y1-5)
            x2, y2 = min(w, x2+5), min(h, y2+5)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)
            
        p0 = cv2.goodFeaturesToTrack(self.prev_frame_gray, maxCorners=3000, 
                                     qualityLevel=0.01, minDistance=10, mask=mask)
        warp_matrix = None
        if p0 is not None and len(p0) > self.min_features:
            p1, st, err = cv2.calcOpticalFlowPyrLK(self.prev_frame_gray, curr_gray, p0, None)
            good_old = p0[st == 1]
            good_new = p1[st == 1]
            if len(good_new) > self.min_features:
                warp_matrix, _ = cv2.estimateAffinePartial2D(good_old, good_new)
        self.prev_frame_gray = curr_gray
        return warp_matrix
        
    @staticmethod
    def apply_to_kalman(kf, warp_matrix):
        if warp_matrix is None or kf.x is None: return
        R = warp_matrix[:, :2]
        T = warp_matrix[:, 2]
        pos = kf.x[:2]
        kf.x[:2] = R @ pos + T
        vel = kf.x[4:6]
        kf.x[4:6] = R @ vel
