import argparse
import os
from glob import glob
from pathlib import Path

import cv2
from tqdm import tqdm

from mots_tracker.builder import build_tracker
from mots_tracker.config import TrackerConfig
from mots_tracker.io.mots import save_json_results, save_mots_txt
from mots_tracker.postprocess.interpolate import (
    compute_bad_track_ids,
    filter_by_track_ids,
    interpolate_tracks,
)
from mots_tracker.postprocess.stitch import stitch_tracks_geometry
from mots_tracker.utils.mask import encode_binary_mask
from mots_tracker.utils.visualize import add_mask_to_output_image, generate_color_map


def run_memory_tracking(frames_dir, output_dir, config: TrackerConfig, sequence_name="default"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(glob(os.path.join(frames_dir, "*.jpg")) + glob(os.path.join(frames_dir, "*.png")))
    print(f"[INFO] Found {len(image_paths)} frames in {frames_dir}")

    tracker = build_tracker(config, sequence_name=sequence_name)
    color_map = generate_color_map(config.color_map_size)

    json_results = []
    print(f"[INFO] Processing {len(image_paths)} frames...")

    for frame_idx, img_path in enumerate(tqdm(image_paths, desc="Tracking")):
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[WARNING] Failed to read frame: {img_path}")
            continue

        tracked_objs, xyxy_dict, scores_dict, priorities = tracker.process_frame(frame, frame_idx)

        sorted_objs = sorted(tracked_objs.keys(), key=lambda k: priorities.get(k, scores_dict.get(k, 0)))
        out_img = frame.copy()

        for obj_id in sorted_objs:
            mask = tracked_objs[obj_id]
            xyxy = xyxy_dict.get(obj_id)
            score = scores_dict.get(obj_id)
            priority = priorities.get(obj_id, score)

            out_img = add_mask_to_output_image(out_img, mask, obj_id, color_map, xyxy, score, priority)

            bbox = xyxy if xyxy is not None else [0, 0, 0, 0]
            json_results.append(
                {
                    "image_id": frame_idx,
                    "track_id": int(obj_id),
                    "category_id": 1,
                    "bbox": [float(x) for x in bbox],
                    "segmentation": encode_binary_mask(mask),
                    "score": float(score) if score is not None else 1.0,
                    "priority": float(priority),
                }
            )

        cv2.imwrite(str(output_dir / f"frame_{frame_idx:04d}.png"), out_img)

    bad_ids = compute_bad_track_ids(
        json_results,
        min_len=config.bad_track_min_len,
        min_avg_score=config.bad_track_min_avg_score,
    )

    json_results = interpolate_tracks(
        json_results,
        image_paths,
        max_gap=config.interpolate_max_gap,
        flow_gap=config.interpolate_flow_gap,
    )
    json_results = filter_by_track_ids(json_results, bad_ids)
    json_results = stitch_tracks_geometry(
        json_results,
        max_time_gap=config.stitch_max_time_gap,
        dist_thresh=config.stitch_dist_thresh,
    )

    save_json_results(json_results, output_dir)
    save_mots_txt(json_results, image_paths, output_dir, class_id=config.mots_class_id)


def run_memory_tracking_multi_sequences(sequences_dir, output_base_dir, config: TrackerConfig):
    sequence_folders = sorted(
        [d for d in os.listdir(sequences_dir) if os.path.isdir(os.path.join(sequences_dir, d))]
    )
    print(f"[INFO] Found {len(sequence_folders)} sequences: {sequence_folders}")

    for seq_name in sequence_folders:
        print(f"\n{'=' * 60}\n[INFO] Processing sequence: {seq_name}\n{'=' * 60}")
        frames_dir = os.path.join(sequences_dir, seq_name, "img1")
        output_dir = os.path.join(output_base_dir, seq_name)

        if not os.path.exists(frames_dir):
            print(f"[WARNING] Frame directory not found: {frames_dir}, skipping...")
            continue

        run_memory_tracking(frames_dir, output_dir, config, sequence_name=seq_name)

    print(f"\n{'=' * 60}\n[INFO] All sequences processed. Results saved to: {output_base_dir}\n{'=' * 60}")


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-sequence Video Tracking")
    parser.add_argument("--frames", "-i", help="Single sequence frame directory")
    parser.add_argument("--sequences", "-s", help="Root directory containing multiple sequences")
    parser.add_argument("--output", "-o", required=True, help="Output root directory")
    parser.add_argument("--weights", "-w", default="yolo11x-seg.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reid-weights", default="/home/robotit/.torchreid/cache/osnet_x1_0.pth")
    return parser.parse_args()


def main():
    args = parse_args()
    config = TrackerConfig(
        yolo_model_path=args.weights,
        device=args.device,
        reid_model_path=args.reid_weights,
    )

    if args.sequences:
        run_memory_tracking_multi_sequences(args.sequences, args.output, config)
    elif args.frames:
        run_memory_tracking(args.frames, args.output, config)
    else:
        raise SystemExit("Must specify one of --frames or --sequences")
