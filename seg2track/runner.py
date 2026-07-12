"""Single-sequence and multi-sequence execution pipelines."""

import os
import cv2
import json
import numpy as np
from glob import glob
from pycocotools import mask as mask_utils
from tqdm import tqdm

from .tracker import Seg2Track_YOLOSeg_Memory
from .trajectory import (
    interpolate_tracks,
    compute_bad_track_ids,
    filter_by_track_ids,
    stitch_tracks_geometry,
)
from .visualization import (
    resolve_mask_overlaps,
    generate_color_map,
    add_mask_to_output_image,
)

def run_memory_tracking(frames_dir, output_dir, weights='yolo11x-seg.pt', device='cuda', sequence_name='default'):
    """运行跟踪主函数"""
    os.makedirs(output_dir, exist_ok=True)
    image_paths = sorted(glob(os.path.join(frames_dir, "*.jpg")) + glob(os.path.join(frames_dir, "*.png")))
    print(f"[INFO] Found {len(image_paths)} frames in {frames_dir}")
    tracker = Seg2Track_YOLOSeg_Memory(yolo_model_path=weights, d_model=256, device=device, sequence_name=sequence_name)
    color_map = generate_color_map(200)
    json_results = []
    prev_masks_dict = None
    
    print(f"[INFO] Processing {len(image_paths)} frames...")
    
    # 1. 正常Tracking Loop
    for frame_idx, img_path in enumerate(tqdm(image_paths, desc="Tracking")):
        frame = cv2.imread(img_path)
        
        # 关键修复：接收4个返回值
        tracked_objs, xyxy_dict, scores_dict, priorities = tracker.process_frame_with_boxes(frame, frame_idx, prev_masks_dict)
        
        # 根据优先级排序
        sorted_objs = sorted(tracked_objs.keys(), key=lambda k: priorities.get(k, scores_dict.get(k, 0)))
        
        out_img = frame.copy()
        for obj_id in sorted_objs:
             mask = tracked_objs[obj_id]
             xyxy = xyxy_dict.get(obj_id)
             score = scores_dict.get(obj_id)
             priority = priorities.get(obj_id, score)
             
             out_img = add_mask_to_output_image(out_img, mask, obj_id, color_map, xyxy, score, priority)
             
             rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
             rle["counts"] = rle["counts"].decode("utf-8")
             bbox = xyxy if xyxy is not None else [0, 0, 0, 0]
             
             json_results.append({
                 "image_id": frame_idx, 
                 "track_id": int(obj_id), 
                 "category_id": 1,
                 "bbox": [float(x) for x in bbox], 
                 "segmentation": rle, 
                 "score": float(score) if score else 1.0,
                 "priority": float(priority)
             })
        
        cv2.imwrite(os.path.join(output_dir, f"frame_{frame_idx:04d}.png"), out_img)
        prev_masks_dict = tracked_objs.copy()
    bad_ids = compute_bad_track_ids(json_results, min_len=5, min_avg_score=0.4)

    # 2. 插值处理
    json_results = interpolate_tracks(json_results, image_paths, max_gap=15)       
    json_results = filter_by_track_ids(json_results, bad_ids)
    # 3. 轨迹缝合
    json_results = stitch_tracks_geometry(json_results, max_time_gap=40, dist_thresh=150)

    # 4. 保存JSON结果
    json_path = os.path.join(output_dir, "results_memory_rle.json")
    with open(json_path, "w") as f: 
        json.dump(json_results, f)
    print(f"[INFO] Saved results -> {json_path}")

    # 5. 生成提交格式txt
    txt_path = os.path.join(output_dir, "results.txt")
    if len(image_paths) > 0:
        first_img = cv2.imread(image_paths[0])
        img_h, img_w = first_img.shape[:2]
        frame_data = {}
        for res in json_results:
            frame_id = res["image_id"]
            if frame_id not in frame_data: 
                frame_data[frame_id] = []
            frame_data[frame_id].append(res)
            
        with open(txt_path, "w") as f:
            for frame_id in sorted(frame_data.keys()):
                results_in_frame = frame_data[frame_id]
                masks, priorities_list, valid_results = [], [], []
                for res in results_in_frame:
                    rle = res["segmentation"]
                    mask = mask_utils.decode(rle)
                    masks.append(mask)
                    priorities_list.append(res.get("priority", res["score"]))
                    valid_results.append(res)
                
                if len(masks) > 0:
                    resolved_masks = resolve_mask_overlaps(masks, priorities_list)
                    for res, resolved_mask in zip(valid_results, resolved_masks):
                        if resolved_mask is None or resolved_mask.sum() == 0: 
                            continue
                        frame_num = res["image_id"] + 1
                        tid = res["track_id"]
                        class_id = 2 
                        rle_new = mask_utils.encode(np.asfortranarray(resolved_mask))
                        rle_string = rle_new["counts"].decode('utf-8')
                        obj_id = class_id * 1000 + tid
                        f.write(f"{frame_num} {obj_id} {class_id} {img_h} {img_w} {rle_string}\n")

    print(f"[INFO] Saved MOTS txt -> {txt_path}")

def run_memory_tracking_multi_sequences(sequences_dir, output_base_dir, weights='yolo11x-seg.pt', device='cuda'):
    """处理多个序列"""
    sequence_folders = sorted([d for d in os.listdir(sequences_dir) if os.path.isdir(os.path.join(sequences_dir, d))])
    print(f"[INFO] Found {len(sequence_folders)} sequences: {sequence_folders}")
    for seq_name in sequence_folders:
        print(f"\n{'='*60}\n[INFO] Processing sequence: {seq_name}\n{'='*60}")
        frames_dir = os.path.join(sequences_dir, seq_name, "img1")
        output_dir = os.path.join(output_base_dir, seq_name)
        if not os.path.exists(frames_dir):
            print(f"[WARNING] Frame directory not found: {frames_dir}, skipping...")
            continue
        run_memory_tracking(frames_dir, output_dir, weights, device, sequence_name=seq_name)
    print(f"\n{'='*60}\n[INFO] All sequences processed. Results saved to: {output_base_dir}\n{'='*60}")
