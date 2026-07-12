"""Mask overlap resolution and result visualization."""

import cv2
import numpy as np

def resolve_mask_overlaps(masks, scores):
    """解决mask重叠问题"""
    if not masks: return []
    sorted_indices = np.argsort(scores)[::-1]
    h, w = masks[0].shape
    occupied = np.zeros((h, w), dtype=bool)
    original_order_masks = [None] * len(masks)
    for idx in sorted_indices:
        mask = masks[idx].astype(bool)
        resolved_mask = mask & ~occupied
        occupied |= mask
        original_order_masks[idx] = resolved_mask.astype(np.uint8)
    return original_order_masks

def generate_color_map(n=200):
    """生成颜色映射"""
    np.random.seed(42)
    return [tuple(np.random.randint(0, 200, 3).tolist()) for _ in range(n)]

def add_mask_to_output_image(image, mask, obj_id, color_map, xyxy=None, score=None, priority=None):
    """将mask添加到输出图像"""
    color = color_map[obj_id % len(color_map)]
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    canvas = image.copy()
    overlay = canvas.copy()
    overlay[mask > 0.5] = color
    canvas = cv2.addWeighted(canvas, 0.6, overlay, 0.4, 0)
    contours, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, color, 2)
    if xyxy is None and len(contours) > 0:
        x, y, w, h = cv2.boundingRect(contours[0])
        xyxy = [x, y, x+w, y+h]
    if xyxy is not None:
        x1, y1, x2, y2 = map(int, xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        label = f"ID:{obj_id}"
        if priority is not None:
            label += f" P:{priority:.2f}"
        font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        label_y = max(y1 - 10, text_h + 10)
        cv2.rectangle(canvas, (x1, label_y - text_h - baseline - 5), (x1 + text_w + 10, label_y + baseline), color, -1)
        cv2.putText(canvas, label, (x1 + 5, label_y - 5), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas
