import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from mots_tracker.postprocess.overlaps import resolve_mask_overlaps


def save_json_results(json_results, output_dir, filename="results_memory_rle.json"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / filename
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_results, f)

    print(f"[INFO] Saved results -> {json_path}")
    return json_path


def save_mots_txt(json_results, image_paths, output_dir, class_id=2, filename="results.txt"):
    output_dir = Path(output_dir)
    txt_path = output_dir / filename

    if len(image_paths) == 0:
        txt_path.write_text("", encoding="utf-8")
        return txt_path

    first_img = cv2.imread(image_paths[0])
    img_h, img_w = first_img.shape[:2]

    frame_data = {}
    for res in json_results:
        frame_id = res["image_id"]
        frame_data.setdefault(frame_id, []).append(res)

    with txt_path.open("w", encoding="utf-8") as f:
        for frame_id in sorted(frame_data.keys()):
            results_in_frame = frame_data[frame_id]

            masks, priorities, valid_results = [], [], []
            for res in results_in_frame:
                mask = mask_utils.decode(res["segmentation"])
                masks.append(mask)
                priorities.append(res.get("priority", res["score"]))
                valid_results.append(res)

            if len(masks) == 0:
                continue

            resolved_masks = resolve_mask_overlaps(masks, priorities)
            for res, resolved_mask in zip(valid_results, resolved_masks):
                if resolved_mask is None or resolved_mask.sum() == 0:
                    continue

                frame_num = res["image_id"] + 1
                tid = res["track_id"]

                rle_new = mask_utils.encode(np.asfortranarray(resolved_mask.astype(np.uint8)))
                rle_string = rle_new["counts"].decode("utf-8")

                obj_id = class_id * 1000 + tid
                f.write(f"{frame_num} {obj_id} {class_id} {img_h} {img_w} {rle_string}\n")

    print(f"[INFO] Saved MOTS txt -> {txt_path}")
    return txt_path
