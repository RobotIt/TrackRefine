"""Trajectory interpolation, filtering, and stitching."""

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from .mask_ops import refine_mask_boundaries

def warp_mask_with_flow(mask_u8, flow, alpha=1.0):
    """
    用光流把 mask 从 prev warp 到 curr（或中间帧）。
    mask_u8: uint8 (0/1 或 0/255 都行，建议 0/1)
    flow: HxWx2 float32，表示 prev->curr 的像素位移 (dx, dy)
    alpha: 0~1，插值帧比例；中间帧用 flow*alpha
    """
    h, w = mask_u8.shape[:2]
    flow_scaled = flow * float(alpha)

    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow_scaled[..., 0]).astype(np.float32)
    map_y = (grid_y + flow_scaled[..., 1]).astype(np.float32)

    warped = cv2.remap(mask_u8.astype(np.uint8), map_x, map_y,
                       interpolation=cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped

def shift_rle_mask(rle, old_box, new_box, img_h, img_w):
    mask = mask_utils.decode(rle)
    cx_old, cy_old = (old_box[0]+old_box[2])/2, (old_box[1]+old_box[3])/2
    cx_new, cy_new = (new_box[0]+new_box[2])/2, (new_box[1]+new_box[3])/2
    dx, dy = int(cx_new - cx_old), int(cy_new - cy_old)
    if dx == 0 and dy == 0: return rle
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted_mask = cv2.warpAffine(mask, M, (img_w, img_h), flags=cv2.INTER_NEAREST)
    new_rle = mask_utils.encode(np.asfortranarray(shifted_mask))
    new_rle["counts"] = new_rle["counts"].decode("utf-8")
    return new_rle

def interpolate_tracks(json_results, image_paths, max_gap=20, flow_gap=3):
    """线性插值填补漏检帧"""
    print("[INFO] Applying Trajectory Interpolation...")
    tracks = {}
    for res in json_results:
        tid = res['track_id']
        if tid not in tracks: tracks[tid] = []
        tracks[tid].append(res)
    added_count = 0
    interpolated_results = []
    for tid, track_data in tracks.items():
        track_data.sort(key=lambda x: x['image_id'])
        interpolated_results.extend(track_data)
        for i in range(1, len(track_data)):
            prev = track_data[i-1]
            curr = track_data[i]
            frame_gap = curr['image_id'] - prev['image_id']
            # 如果断裂在允许范围内 (插值条件)
            if 1 < frame_gap <= max_gap:
                bbox_prev = np.array(prev['bbox'])
                bbox_curr = np.array(curr['bbox'])
                # 如果两帧运动过于离谱，直接不要插值
                cx_prev = bbox_prev[0] + bbox_prev[2] / 2
                cy_prev = bbox_prev[1] + bbox_prev[3] / 2
                cx_curr = bbox_curr[0] + bbox_curr[2] / 2
                cy_curr = bbox_curr[1] + bbox_curr[3] / 2
                dist = np.hypot(cx_curr - cx_prev, cy_curr - cy_prev)
                if dist > 50 * frame_gap:      # 每帧超过 50 像素可认为不稳定，可调
                    continue
                img_h, img_w = prev['segmentation']['size']
                # --- 为短 gap 准备光流（只算一次 prev->curr） ---
                use_flow = (frame_gap <= flow_gap)
                flow = None
                prev_gray = None
                if use_flow:
                    # 读 prev/curr 帧
                    prev_img = cv2.imread(image_paths[prev['image_id']])
                    curr_img = cv2.imread(image_paths[curr['image_id']])
                    if prev_img is None or curr_img is None:
                        use_flow = False
                    else:
                        prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
                        curr_gray = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)
                        flow = cv2.calcOpticalFlowFarneback(
                            prev_gray, curr_gray,
                            None,
                            pyr_scale=0.5, levels=3, winsize=25,
                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                        )

                for step in range(1, frame_gap):
                    interp_idx = prev['image_id'] + step
                    alpha = step / frame_gap

                    # 1) BBox 插值：先保留你原来的线性（最稳），后续你要更强再升级
                    interp_bbox = bbox_prev * (1 - alpha) + bbox_curr * alpha

                    # 2) Mask 插值：短 gap 用光流 warp；长 gap 回退到 shift
                    if use_flow and flow is not None:
                        # 始终用 prev mask 向前 warp（避免来回切 ref 帧引入抖动）
                        ref_mask = mask_utils.decode(prev['segmentation']).astype(np.uint8)
                        warped = warp_mask_with_flow(ref_mask, flow, alpha=alpha)
                        warped = (warped > 0).astype(np.uint8)

                        # 轻量修复
                        warped_bool = refine_mask_boundaries(warped.astype(bool))
                        warped_u8 = warped_bool.astype(np.uint8)

                        interp_rle = mask_utils.encode(np.asfortranarray(warped_u8))
                        interp_rle["counts"] = interp_rle["counts"].decode("utf-8")
                    else:
                        # 回退：平移 rle
                        # 仍然用“最近帧”的 ref_rle/ref_box 以减少漂移
                        if alpha < 0.5:
                            ref_rle = prev['segmentation']
                            ref_box = bbox_prev
                        else:
                            ref_rle = curr['segmentation']
                            ref_box = bbox_curr
                        interp_rle = shift_rle_mask(ref_rle, ref_box, interp_bbox, img_h, img_w)

                    # 3) 插值 Score
                    interp_score = (prev['score'] * (1-alpha) + curr['score'] * alpha) * 0.95

                    interpolated_results.append({
                        "image_id": interp_idx,
                        "track_id": tid,
                        "category_id": prev['category_id'],
                        "bbox": interp_bbox.tolist(),
                        "segmentation": interp_rle,
                        "score": float(interp_score)
                    })
                    added_count += 1

    interpolated_results.sort(key=lambda x: (x['image_id'], x['track_id']))
    print(f"[INFO] Interpolated {added_count} frames.")
    return interpolated_results

def compute_bad_track_ids(json_results, min_len=5, min_avg_score=0.4):
    """
    在插值前的原始输出上统计：总帧数 < min_len 且 平均置信度 < min_avg_score 的轨迹视为碎片轨迹。
    返回 bad_ids: set(track_id)
    """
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
    """从结果中过滤掉 bad_ids 对应的所有检测/插值帧。"""
    if not bad_ids:
        return json_results
    return [r for r in json_results if r["track_id"] not in bad_ids]

def stitch_tracks_geometry(json_results, max_time_gap=30, dist_thresh=100):
    """
    基于几何位置和运动预测的轨迹缝合。
    """
    print(f"[INFO] Running Trajectory Stitching (Max Gap: {max_time_gap})...")
    
    # 1. 按 Track ID 整理数据
    tracks = {}
    for res in json_results:
        tid = res['track_id']
        if tid not in tracks: tracks[tid] = []
        tracks[tid].append(res)
    
    # 2. 提取每个轨迹的元数据
    track_summaries = []
    for tid, data in tracks.items():
        data.sort(key=lambda x: x['image_id'])
        
        start_frame = data[0]['image_id']
        end_frame = data[-1]['image_id']
        start_bbox = np.array(data[0]['bbox'])
        end_bbox = np.array(data[-1]['bbox'])
        
        start_c = np.array([(start_bbox[0]+start_bbox[2])/2, (start_bbox[1]+start_bbox[3])/2])
        end_c = np.array([(end_bbox[0]+end_bbox[2])/2, (end_bbox[1]+end_bbox[3])/2])
        
        duration = end_frame - start_frame
        if duration > 0:
            velocity = (end_c - start_c) / duration
        else:
            velocity = np.array([0.0, 0.0])
            
        track_summaries.append({
            'tid': tid,
            'start_frame': start_frame,
            'end_frame': end_frame,
            'end_center': end_c,
            'start_center': start_c,
            'velocity': velocity,
            'duration': duration
        })
    
    # 3. 贪心匹配
    track_summaries.sort(key=lambda x: x['end_frame'])
    id_map = {t['tid']: t['tid'] for t in track_summaries}
    matched_set = set()
    stitch_count = 0
    
    for i in range(len(track_summaries)):
        track_a = track_summaries[i]
        tid_a = track_a['tid']
        
        if tid_a in matched_set: 
            continue
            
        best_dist = float('inf')
        best_match_idx = -1
        
        for j in range(i + 1, len(track_summaries)):
            track_b = track_summaries[j]
            tid_b = track_b['tid']
            
            if tid_b in matched_set: 
                continue
            
            time_gap = track_b['start_frame'] - track_a['end_frame']
            if time_gap <= 0 or time_gap > max_time_gap: 
                continue
            
            # 运动预测
            pred_pos_a = track_a['end_center'] + track_a['velocity'] * time_gap
            actual_pos_b = track_b['start_center']
            dist = np.linalg.norm(pred_pos_a - actual_pos_b)
            
            threshold = dist_thresh + (time_gap * 5)
            if dist < threshold and dist < best_dist:
                best_dist = dist
                best_match_idx = j
        
        # 执行缝合
        if best_match_idx != -1:
            track_b = track_summaries[best_match_idx]
            tid_b = track_b['tid']
            
            final_id = id_map[tid_a]
            id_map[tid_b] = final_id
            matched_set.add(tid_b)
            stitch_count += 1
            
            # 更新A的信息以便链式缝合
            track_a['end_frame'] = track_b['end_frame']
            track_a['end_center'] = track_b['end_center']
            track_a['velocity'] = track_b['velocity']
            
    # 4. 应用ID映射
    if stitch_count > 0:
        print(f"[INFO] Stitched {stitch_count} fragmented tracks.")
        for res in json_results:
            old_id = res['track_id']
            if old_id in id_map and id_map[old_id] != old_id:
                res['track_id'] = int(id_map[old_id])
    else:
        print("[INFO] No tracks eligible for stitching.")
        
    return json_results
