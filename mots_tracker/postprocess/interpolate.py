import cv2
import numpy as np
from pycocotools import mask as mask_utils

from mots_tracker.utils.mask import encode_binary_mask, refine_mask_boundaries, shift_rle_mask, warp_mask_with_flow


def compute_bad_track_ids(json_results, min_len=5, min_avg_score=0.4):
    tracks = {}
    for r in json_results:
        tid = r["track_id"]
        tracks.setdefault(tid, []).append(r["score"])

    bad_ids = set()
    for tid, scores in tracks.items():
        if len(scores) < min_len and (sum(scores) / (len(scores) + 1e-12)) < min_avg_score:
            bad_ids.add(tid)
    return bad_ids


def filter_by_track_ids(json_results, bad_ids):
    if not bad_ids:
        return json_results
    return [r for r in json_results if r["track_id"] not in bad_ids]


def interpolate_tracks(json_results, image_paths, max_gap=20, flow_gap=3):
    print("[INFO] Applying Trajectory Interpolation...")

    tracks = {}
    for res in json_results:
        tid = res["track_id"]
        tracks.setdefault(tid, []).append(res)

    added_count = 0
    interpolated_results = []

    for tid, track_data in tracks.items():
        track_data.sort(key=lambda x: x["image_id"])
        interpolated_results.extend(track_data)

        for i in range(1, len(track_data)):
            prev = track_data[i - 1]
            curr = track_data[i]
            frame_gap = curr["image_id"] - prev["image_id"]

            if not (1 < frame_gap <= max_gap):
                continue

            bbox_prev = np.array(prev["bbox"])
            bbox_curr = np.array(curr["bbox"])

            cx_prev = bbox_prev[0] + bbox_prev[2] / 2
            cy_prev = bbox_prev[1] + bbox_prev[3] / 2
            cx_curr = bbox_curr[0] + bbox_curr[2] / 2
            cy_curr = bbox_curr[1] + bbox_curr[3] / 2

            dist = np.hypot(cx_curr - cx_prev, cy_curr - cy_prev)
            if dist > 50 * frame_gap:
                continue

            img_h, img_w = prev["segmentation"]["size"]
            use_flow = frame_gap <= flow_gap
            flow = None
            prev_img = None

            if use_flow:
                prev_img = cv2.imread(image_paths[prev["image_id"]])
                curr_img = cv2.imread(image_paths[curr["image_id"]])
                if prev_img is None or curr_img is None:
                    use_flow = False
                else:
                    prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
                    curr_gray = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray,
                        curr_gray,
                        None,
                        pyr_scale=0.5,
                        levels=3,
                        winsize=25,
                        iterations=3,
                        poly_n=5,
                        poly_sigma=1.2,
                        flags=0,
                    )

            for step in range(1, frame_gap):
                interp_idx = prev["image_id"] + step
                alpha = step / frame_gap
                interp_bbox = bbox_prev * (1 - alpha) + bbox_curr * alpha

                if use_flow and flow is not None:
                    ref_mask = mask_utils.decode(prev["segmentation"]).astype(np.uint8)
                    warped = warp_mask_with_flow(ref_mask, flow, alpha=alpha)
                    warped = (warped > 0).astype(np.uint8)

                    # Safe refinement. Uses GrabCut only when image/box are available.
                    warped_bool = refine_mask_boundaries(warped.astype(bool), interp_bbox, prev_img)
                    interp_rle = encode_binary_mask(warped_bool.astype(np.uint8))
                else:
                    if alpha < 0.5:
                        ref_rle = prev["segmentation"]
                        ref_box = bbox_prev
                    else:
                        ref_rle = curr["segmentation"]
                        ref_box = bbox_curr
                    interp_rle = shift_rle_mask(ref_rle, ref_box, interp_bbox, img_h, img_w)

                interp_score = (prev["score"] * (1 - alpha) + curr["score"] * alpha) * 0.95

                interpolated_results.append(
                    {
                        "image_id": interp_idx,
                        "track_id": tid,
                        "category_id": prev["category_id"],
                        "bbox": interp_bbox.tolist(),
                        "segmentation": interp_rle,
                        "score": float(interp_score),
                        "priority": float(prev.get("priority", prev["score"]) * (1 - alpha) + curr.get("priority", curr["score"]) * alpha),
                    }
                )
                added_count += 1

    interpolated_results.sort(key=lambda x: (x["image_id"], x["track_id"]))
    print(f"[INFO] Interpolated {added_count} frames.")
    return interpolated_results
