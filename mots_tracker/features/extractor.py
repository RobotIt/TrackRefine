import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.ops import roi_align

from mots_tracker.features.encoders import MultiScaleMaskEncoder, MemoryEncoder

try:
    sys.path.insert(0, "./torchreid_add")
    from reid_extractor import FeatureExtractor
except Exception:
    FeatureExtractor = None


class FeatureManager:
    def __init__(self, yolo_model, config):
        self.device = config.device
        self.d_model = config.d_model
        self.backbone_features = {}
        self.feature_hooks = []

        self.mask_encoder = MultiScaleMaskEncoder(embed_dim=config.d_model).to(config.device)
        self.memory_encoder = MemoryEncoder(input_dim=768, d_model=config.d_model).to(config.device)

        self.reid_model = None
        if FeatureExtractor is not None:
            self.reid_model = FeatureExtractor(
                model_name=config.reid_model_name,
                model_path=config.reid_model_path,
            )

        self.reid_transforms = T.Compose(
            [T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
        )

        self._register_feature_hooks(yolo_model)
        self.mask_encoder.eval()
        self.memory_encoder.eval()

    def _register_feature_hooks(self, yolo_model):
        target_layers = {"P3": 4, "P4": 6, "P5": 10}

        for name, layer_idx in target_layers.items():
            def make_hook(layer_name):
                def hook_fn(module, input, output):
                    self.backbone_features[layer_name] = output
                return hook_fn

            if layer_idx < len(yolo_model.model):
                layer = yolo_model.model[layer_idx]
                hook = layer.register_forward_hook(make_hook(name))
                self.feature_hooks.append(hook)

    @torch.no_grad()
    def batch_extract_features(self, frame, boxes, masks):
        N = len(boxes)
        if N == 0:
            return (
                torch.empty(0, self.d_model, device=self.device),
                torch.empty(0, 512, device=self.device),
                torch.empty(0, self.d_model, device=self.device),
            )

        box_tensor = torch.tensor(boxes, dtype=torch.float32, device=self.device)
        batch_indices = torch.zeros((N, 1), device=self.device)
        rois = torch.cat([batch_indices, box_tensor], dim=1)

        p3_map = self.backbone_features.get("P3")
        p4_map = self.backbone_features.get("P4")

        if p3_map is None or p4_map is None:
            print("[WARNING] Feature maps missing, returning zeros.")
            return (
                torch.zeros(N, self.d_model, device=self.device),
                torch.zeros(N, 512, device=self.device),
                torch.zeros(N, self.d_model, device=self.device),
            )

        p3_rois = roi_align(p3_map, rois, output_size=(7, 7), spatial_scale=1.0 / 8, sampling_ratio=2)
        p4_rois = roi_align(p4_map, rois, output_size=(7, 7), spatial_scale=1.0 / 16, sampling_ratio=2)

        p3_feat = F.adaptive_avg_pool2d(p3_rois, (1, 1)).flatten(1)
        p4_feat = F.adaptive_avg_pool2d(p4_rois, (1, 1)).flatten(1)

        target_dim = 512
        p3_aligned = self._align_channel(p3_feat, target_dim)
        p4_aligned = self._align_channel(p4_feat, target_dim)
        semantic = (p3_aligned + p4_aligned) * 0.5

        if len(masks) > 0:
            masks_np = np.stack(masks)
            masks_tensor = torch.from_numpy(masks_np).float().to(self.device).unsqueeze(1)
            masks_resized = F.interpolate(masks_tensor, size=(256, 256), mode="nearest")
            shape_vecs = self.mask_encoder(masks_resized)
        else:
            shape_vecs = torch.zeros((N, self.d_model), device=self.device)

        fused_in = torch.cat([semantic, shape_vecs], dim=1).unsqueeze(1)
        fused_feats = self.memory_encoder(fused_in).squeeze(1)

        reid_vecs = self._extract_reid(frame, boxes, masks, N)
        return fused_feats, reid_vecs, shape_vecs

    @staticmethod
    def _align_channel(feat, target_c):
        b, c = feat.shape
        if c == target_c:
            return feat
        return F.interpolate(feat.unsqueeze(1), size=target_c, mode="linear", align_corners=False).squeeze(1)

    @torch.no_grad()
    def _extract_reid(self, frame, boxes, masks, N):
        reid_vecs = torch.zeros((N, 512), dtype=torch.float32, device=self.device)
        if self.reid_model is None or not hasattr(self.reid_model, "forward"):
            return reid_vecs

        roi_tensors = []
        valid_idx = []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            roi = frame[y1:y2, x1:x2].copy()
            if roi.size == 0:
                continue

            if i < len(masks):
                full_mask = masks[i].astype(np.uint8)
                roi_mask = full_mask[y1:y2, x1:x2]
                if roi_mask.size > 0 and roi_mask.sum() > 10:
                    if roi_mask.shape[:2] != roi.shape[:2]:
                        roi_mask = cv2.resize(roi_mask, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
                    roi_mask = (roi_mask > 0).astype(np.uint8)
                    for c in range(3):
                        roi[:, :, c] *= roi_mask

            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            roi_resized = cv2.resize(roi_rgb, (128, 256))
            roi_t = torch.from_numpy(roi_resized).permute(2, 0, 1).float() / 255.0
            roi_tensors.append(roi_t)
            valid_idx.append(i)

        if roi_tensors:
            roi_batch = torch.stack(roi_tensors).to(self.device)
            roi_batch = self.reid_transforms(roi_batch)
            reid_out = self.reid_model(roi_batch)
            reid_out = F.normalize(reid_out, p=2, dim=1)
            for k, original_idx in enumerate(valid_idx):
                reid_vecs[original_idx] = reid_out[k]

        return reid_vecs
