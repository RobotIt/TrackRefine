import cv2
import numpy as np
from pycocotools import mask as mask_utils


def mask_iou(mask1, mask2) -> float:
    m1 = mask1.astype(bool)
    m2 = mask2.astype(bool)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    if union == 0:
        return 0.0
    return float(inter) / (float(union) + 1e-6)


def encode_binary_mask(mask):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def decode_rle(rle):
    return mask_utils.decode(rle)


def refine_mask_boundaries(mask, box=None, image=None, max_size=256, iter_count=1):
    """Fast GrabCut refinement.

    If box/image are unavailable, falls back to a tiny morphology cleanup.
    This makes the function safe for interpolation code paths.
    """
    if box is None or image is None:
        m = mask.astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
        return m.astype(bool)

    H, W = mask.shape[:2]
    x1, y1, x2, y2 = map(int, box)

    pad = 20
    x1_p = max(0, x1 - pad)
    y1_p = max(0, y1 - pad)
    x2_p = min(W, x2 + pad)
    y2_p = min(H, y2 + pad)

    img_roi = image[y1_p:y2_p, x1_p:x2_p]
    mask_roi = mask[y1_p:y2_p, x1_p:x2_p].astype(np.uint8) * 255

    if img_roi.size == 0 or mask_roi.size == 0:
        return mask

    roi_h, roi_w = img_roi.shape[:2]
    scale = 1.0
    if max(roi_h, roi_w) > max_size:
        scale = max_size / float(max(roi_h, roi_w))
        new_size = (int(roi_w * scale), int(roi_h * scale))
        img_proc = cv2.resize(img_roi, new_size, interpolation=cv2.INTER_AREA)
        mask_proc = cv2.resize(mask_roi, new_size, interpolation=cv2.INTER_NEAREST)
    else:
        img_proc = img_roi
        mask_proc = mask_roi

    m_roi_u8 = (mask_proc > 0).astype(np.uint8)
    k_size = max(3, int(min(img_proc.shape[:2]) * 0.05))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))

    sure_fg = cv2.erode(m_roi_u8, kernel, iterations=1)
    sure_bg = 1 - cv2.dilate(m_roi_u8, kernel, iterations=1)

    gc_mask = np.ones_like(m_roi_u8, dtype=np.uint8) * cv2.GC_PR_FGD
    gc_mask[sure_bg == 1] = cv2.GC_BGD
    gc_mask[sure_fg == 1] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(img_proc, gc_mask, None, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_MASK)
    except Exception:
        return mask

    refined_small = np.where((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD), 0, 1).astype("uint8")
    if scale != 1.0:
        refined_bin = cv2.resize(refined_small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
    else:
        refined_bin = refined_small

    refined_mask = mask.copy()
    if refined_bin.sum() > 0:
        refined_mask[y1_p:y2_p, x1_p:x2_p] = refined_bin > 0
    return refined_mask


def warp_mask_with_flow(mask_u8, flow, alpha=1.0):
    h, w = mask_u8.shape[:2]
    flow_scaled = flow * float(alpha)

    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow_scaled[..., 0]).astype(np.float32)
    map_y = (grid_y + flow_scaled[..., 1]).astype(np.float32)

    warped = cv2.remap(
        mask_u8.astype(np.uint8),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped


def shift_rle_mask(rle, old_box, new_box, img_h, img_w):
    mask = mask_utils.decode(rle)
    cx_old, cy_old = (old_box[0] + old_box[2]) / 2, (old_box[1] + old_box[3]) / 2
    cx_new, cy_new = (new_box[0] + new_box[2]) / 2, (new_box[1] + new_box[3]) / 2
    dx, dy = int(cx_new - cx_old), int(cy_new - cy_old)

    if dx == 0 and dy == 0:
        return rle

    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted_mask = cv2.warpAffine(mask, M, (img_w, img_h), flags=cv2.INTER_NEAREST)
    return encode_binary_mask(shifted_mask)
