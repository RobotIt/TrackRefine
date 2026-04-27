import numpy as np


def stitch_tracks_geometry(json_results, max_time_gap=30, dist_thresh=100):
    print(f"[INFO] Running Trajectory Stitching (Max Gap: {max_time_gap})...")

    tracks = {}
    for res in json_results:
        tid = res["track_id"]
        tracks.setdefault(tid, []).append(res)

    track_summaries = []
    for tid, data in tracks.items():
        data.sort(key=lambda x: x["image_id"])
        start_frame = data[0]["image_id"]
        end_frame = data[-1]["image_id"]
        start_bbox = np.array(data[0]["bbox"])
        end_bbox = np.array(data[-1]["bbox"])

        start_c = np.array([(start_bbox[0] + start_bbox[2]) / 2, (start_bbox[1] + start_bbox[3]) / 2])
        end_c = np.array([(end_bbox[0] + end_bbox[2]) / 2, (end_bbox[1] + end_bbox[3]) / 2])

        duration = end_frame - start_frame
        velocity = (end_c - start_c) / duration if duration > 0 else np.array([0.0, 0.0])

        track_summaries.append(
            {
                "tid": tid,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "end_center": end_c,
                "start_center": start_c,
                "velocity": velocity,
                "duration": duration,
            }
        )

    track_summaries.sort(key=lambda x: x["end_frame"])
    id_map = {t["tid"]: t["tid"] for t in track_summaries}
    matched_set = set()
    stitch_count = 0

    for i, track_a in enumerate(track_summaries):
        tid_a = track_a["tid"]
        if tid_a in matched_set:
            continue

        best_dist = float("inf")
        best_match_idx = -1

        for j in range(i + 1, len(track_summaries)):
            track_b = track_summaries[j]
            tid_b = track_b["tid"]

            if tid_b in matched_set:
                continue

            time_gap = track_b["start_frame"] - track_a["end_frame"]
            if time_gap <= 0 or time_gap > max_time_gap:
                continue

            pred_pos_a = track_a["end_center"] + track_a["velocity"] * time_gap
            actual_pos_b = track_b["start_center"]
            dist = np.linalg.norm(pred_pos_a - actual_pos_b)
            threshold = dist_thresh + (time_gap * 5)

            if dist < threshold and dist < best_dist:
                best_dist = dist
                best_match_idx = j

        if best_match_idx != -1:
            track_b = track_summaries[best_match_idx]
            tid_b = track_b["tid"]
            final_id = id_map[tid_a]
            id_map[tid_b] = final_id
            matched_set.add(tid_b)
            stitch_count += 1

            track_a["end_frame"] = track_b["end_frame"]
            track_a["end_center"] = track_b["end_center"]
            track_a["velocity"] = track_b["velocity"]

    if stitch_count > 0:
        print(f"[INFO] Stitched {stitch_count} fragmented tracks.")
        for res in json_results:
            old_id = res["track_id"]
            if old_id in id_map and id_map[old_id] != old_id:
                res["track_id"] = int(id_map[old_id])
    else:
        print("[INFO] No tracks eligible for stitching.")

    return json_results
