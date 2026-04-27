import numpy as np


def resolve_mask_overlaps(masks, scores):
    if not masks:
        return []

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
