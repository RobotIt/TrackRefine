"""Command-line entry point; flags and dispatch match the original script."""

from seg2track.runner import run_memory_tracking, run_memory_tracking_multi_sequences


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Multi-sequence Video Tracking")
    parser.add_argument("--frames", "-i", help="单个序列的帧目录")
    parser.add_argument("--sequences", "-s", help="包含多个序列的根目录")
    parser.add_argument("--output", "-o", required=True, help="输出根目录")
    parser.add_argument("--weights", "-w", default="yolo11x-seg.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.sequences:
        run_memory_tracking_multi_sequences(args.sequences, args.output, args.weights, args.device)
    elif args.frames:
        run_memory_tracking(args.frames, args.output, args.weights, args.device)
    else:
        parser.error("必须指定 --frames 或 --sequences 参数之一")


if __name__ == "__main__":
    main()
