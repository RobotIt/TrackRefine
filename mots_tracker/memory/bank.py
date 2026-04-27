from collections import deque
import torch


class MemoryBankEnhanced:
    def __init__(self, max_short=7, max_long=50, d_model=256, device="cuda", max_prototypes_per_track=5):
        self.max_short = max_short
        self.max_long = max_long
        self.d_model = d_model
        self.device = device
        self.short_term = deque(maxlen=max_short)
        self.long_term = []
        self.long_term_prototypes = {}
        self.max_prototypes_per_track = max_prototypes_per_track

    def add(
        self,
        frame_features,
        frame_reid,
        masks,
        frame_idx,
        frame_shape=None,
        track_ids=None,
        importance_score=None,
        quality=None,
        velocity=None,
    ):
        if importance_score is None:
            importance_score = self._compute_importance(masks)

        if quality is not None:
            quality_mask = quality > 0.3
            if not quality_mask.any():
                return

            frame_features = frame_features[quality_mask]
            frame_reid = frame_reid[quality_mask]
            masks = [m for i, m in enumerate(masks) if quality_mask[i].item()]
            quality = quality[quality_mask]
            if frame_shape is not None:
                frame_shape = frame_shape[quality_mask]
            if track_ids is not None:
                track_ids = [tid for i, tid in enumerate(track_ids) if quality_mask[i].item()]

        if velocity is not None:
            velocity_norm = torch.norm(velocity, dim=1)
            velocity_mask = velocity_norm < 50.0
            frame_features = frame_features[velocity_mask]
            frame_reid = frame_reid[velocity_mask]
            masks = [m for i, m in enumerate(masks) if velocity_mask[i]]
            quality = quality[velocity_mask] if quality is not None else None
            if frame_shape is not None:
                frame_shape = frame_shape[velocity_mask]
            if track_ids is not None:
                track_ids = [tid for i, tid in enumerate(track_ids) if velocity_mask[i]]

        if len(frame_features) == 0:
            return

        memory_item = {
            "features": frame_features.detach(),
            "reid": frame_reid.detach(),
            "shape": frame_shape.clone().detach() if frame_shape is not None else None,
            "masks": masks,
            "frame_idx": frame_idx,
            "importance": importance_score,
            "quality": quality.detach() if quality is not None else torch.ones(len(frame_features), device=self.device),
            "track_ids": track_ids,
        }
        self.short_term.append(memory_item)

        if track_ids is not None and quality is not None:
            for i, tid in enumerate(track_ids):
                curr_shape = frame_shape[i] if frame_shape is not None else torch.zeros(self.d_model, device=self.device)
                self._update_prototype(tid, frame_features[i], frame_reid[i], curr_shape, quality[i])

        if self._is_keyframe(memory_item):
            self.long_term.append(memory_item)
            if len(self.long_term) > self.max_long:
                self.long_term = sorted(self.long_term, key=lambda x: x["importance"], reverse=True)[: self.max_long]

    def _update_prototype(self, track_id, feature, reid, shape, quality, ema=0.9):
        if track_id not in self.long_term_prototypes:
            self.long_term_prototypes[track_id] = {
                "features": [],
                "reid": [],
                "quality": [],
                "ema_feat": None,
                "ema_reid": None,
                "ema_shape": None,
            }

        proto = self.long_term_prototypes[track_id]

        f_gpu = feature.detach()
        r_gpu = reid.detach()
        q_gpu = quality.detach()
        s_cpu = shape.detach().cpu()

        if proto["ema_feat"] is None:
            proto["ema_feat"] = f_gpu.clone()
            proto["ema_reid"] = r_gpu.clone()
        else:
            proto["ema_feat"] = ema * proto["ema_feat"] + (1 - ema) * f_gpu
            proto["ema_reid"] = ema * proto["ema_reid"] + (1 - ema) * r_gpu

        if proto["ema_shape"] is None:
            proto["ema_shape"] = s_cpu.clone()
        else:
            proto["ema_shape"] = ema * proto["ema_shape"] + (1 - ema) * s_cpu

        proto["features"].append(f_gpu)
        proto["reid"].append(r_gpu)
        proto["quality"].append(q_gpu)

        if len(proto["features"]) > self.max_prototypes_per_track:
            qualities = torch.stack(proto["quality"])
            top_k = torch.topk(qualities, self.max_prototypes_per_track).indices
            proto["features"] = [proto["features"][i] for i in top_k]
            proto["reid"] = [proto["reid"][i] for i in top_k]
            proto["quality"] = [proto["quality"][i] for i in top_k]

    def query_object(self, obj_id, object_id_map):
        feats, feats_reid, feats_shape, qualities = [], [], [], []

        for mem in list(self.short_term) + self.long_term:
            if mem["frame_idx"] not in object_id_map:
                continue

            id2local = object_id_map[mem["frame_idx"]]
            if obj_id not in id2local:
                continue

            local_idx = id2local[obj_id]
            if local_idx < mem["features"].shape[0]:
                feats.append(mem["features"][local_idx])
                feats_reid.append(mem["reid"][local_idx])
                if mem.get("shape") is not None:
                    feats_shape.append(mem["shape"][local_idx])
                qualities.append(mem["quality"][local_idx])

        if not feats:
            zero_feat = torch.zeros(1, self.d_model, device=self.device)
            zero_reid = torch.zeros(1, 512, device=self.device)
            zero_shape = torch.zeros(1, self.d_model, device=self.device)
            zero_q = torch.ones(1, device=self.device)
            return zero_feat, zero_reid, zero_shape, zero_q

        if len(feats_shape) == 0:
            feats_shape = [torch.zeros(self.d_model, device=self.device) for _ in range(len(feats))]

        return torch.stack(feats), torch.stack(feats_reid), torch.stack(feats_shape), torch.stack(qualities)

    def query_prototype(self, obj_id, object_id_map=None):
        if obj_id not in self.long_term_prototypes:
            if object_id_map is None:
                return self._zero_proto()

            hist_feat, hist_reid, hist_shape, hist_q = self.query_object(obj_id, object_id_map)
            if hist_feat.shape[0] > 0:
                weights = hist_q / (hist_q.sum() + 1e-6)
                avg_feat = (hist_feat * weights.unsqueeze(1)).sum(0, keepdim=True)
                avg_reid = (hist_reid * weights.unsqueeze(1)).sum(0, keepdim=True)
                avg_shape = (hist_shape * weights.unsqueeze(1)).sum(0, keepdim=True)
                return avg_feat, avg_reid, avg_shape

            return self._zero_proto()

        proto = self.long_term_prototypes[obj_id]
        if proto.get("ema_feat") is not None:
            ema_shape = (
                proto["ema_shape"].to(self.device)
                if proto.get("ema_shape") is not None
                else torch.zeros(self.d_model, device=self.device)
            )
            return proto["ema_feat"].unsqueeze(0), proto["ema_reid"].unsqueeze(0), ema_shape.unsqueeze(0)

        feats = torch.stack(proto["features"])
        reid = torch.stack(proto["reid"])
        weights = torch.stack(proto["quality"])
        weights = weights / (weights.sum() + 1e-6)

        avg_feat = (feats * weights.unsqueeze(1)).sum(0, keepdim=True)
        avg_reid = (reid * weights.unsqueeze(1)).sum(0, keepdim=True)
        avg_shape = torch.zeros(1, self.d_model, device=self.device)
        return avg_feat, avg_reid, avg_shape

    def _zero_proto(self):
        zero_feat = torch.zeros(1, self.d_model, device=self.device)
        zero_reid = torch.zeros(1, 512, device=self.device)
        zero_shape = torch.zeros(1, self.d_model, device=self.device)
        return zero_feat, zero_reid, zero_shape

    def _compute_importance(self, masks):
        if isinstance(masks, list):
            if len(masks) == 0:
                return 0.0
            total_area = sum(m.sum() for m in masks)
            return float(total_area) / (masks[0].size + 1e-6) + len(masks) * 0.1
        return float(masks.sum()) / (masks.size + 1e-6)

    def _is_keyframe(self, mem):
        if not self.long_term:
            return True
        gap = mem["frame_idx"] - self.long_term[-1]["frame_idx"]
        return (mem["importance"] > 0.5) or (gap > 10)

    def clear(self):
        self.short_term.clear()
        self.long_term.clear()
        self.long_term_prototypes.clear()
