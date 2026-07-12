"""Mask and bounding-box helper functions.

The implementation bodies are copied verbatim from the original single-file
program so numerical behavior is unchanged.
"""

import cv2
import numpy as np

def compute_iou(box1, box2):
    """
    box: [x1, y1, x2, y2]
    """
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    box1Area = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    box2Area = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = box1Area + box2Area - interArea + 1e-6
    return interArea / union

def refine_mask_boundaries(mask, box, image, max_size=256, iter_count=1):
    """ Fast GrabCut: 通过降采样和减少迭代次数来加速。
    保持了 GraphCut 对边缘的硬性吸附能力，但速度大幅提升。
    """
    H, W = mask.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    # 1. 扩大 ROI
    pad = 20
    x1_p = max(0, x1 - pad)
    y1_p = max(0, y1 - pad)
    x2_p = min(W, x2 + pad)
    y2_p = min(H, y2 + pad)
    img_roi = image[y1_p:y2_p, x1_p:x2_p]
    mask_roi = mask[y1_p:y2_p, x1_p:x2_p]
    
    # =========== 关键修复 ===========
    # 将bool类型的mask转换为uint8二值图像 (0/255)
    mask_roi = mask_roi.astype(np.uint8) * 255
    
    if img_roi.size == 0 or mask_roi.size == 0:
        return mask

    # 2. 降采样 (关键加速步骤)
    # 如果 ROI 很大，强行缩小到 max_size 以内计算 GrabCut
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

    # 3. 生成 Trimap (与之前逻辑相同，但在小图上操作)
    m_roi_u8 = (mask_proc > 0).astype(np.uint8)
    # 核大小随尺寸自适应，小图上核要小
    k_size = max(3, int(min(img_proc.shape[:2]) * 0.05))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    sure_fg = cv2.erode(m_roi_u8, kernel, iterations=1)
    sure_bg = 1 - cv2.dilate(m_roi_u8, kernel, iterations=1)
    gc_mask = np.ones_like(m_roi_u8, dtype=np.uint8) * cv2.GC_PR_FGD
    gc_mask[sure_bg == 1] = cv2.GC_BGD
    gc_mask[sure_fg == 1] = cv2.GC_FGD
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    try:
        # iter_count=1 通常足够，因为我们有很好的初始化 mask
        cv2.grabCut(img_proc, gc_mask, None, bgdModel, fgdModel, iter_count, cv2.GC_INIT_WITH_MASK)
    except:
        return mask

    # 4. 提取结果并恢复尺寸
    refined_small = np.where((gc_mask == 2) | (gc_mask == 0), 0, 1).astype('uint8')
    if scale != 1.0:
        # 恢复到原始 ROI 大小
        refined_bin = cv2.resize(refined_small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
    else:
        refined_bin = refined_small

    # 5. 贴回原 Mask
    refined_mask = mask.copy()
    if refined_bin.sum() > 0:
        refined_mask[y1_p:y2_p, x1_p:x2_p] = (refined_bin > 0)
    return refined_mask
