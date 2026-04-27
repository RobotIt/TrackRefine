# v2-mots-tracker-refactor

A refactored YOLO-Seg + memory-enhanced MOTS tracker.

The original single-file tracker has been split into a small Python package so it is easier to debug, tune, test, and publish on GitHub.

## Features

- YOLO segmentation detector wrapper
- Mask boundary refinement with fast GrabCut
- ROI + mask + ReID feature extraction
- Short/long-term memory bank with EMA prototypes
- Three-stage matching:
  1. high-IoU geometry matching
  2. appearance + shape + memory matching
  3. lost-track rescue matching
- Kalman filter motion prediction
- camera motion compensation
- occlusion state estimation
- trajectory interpolation and stitching
- MOTS-style `results.txt` export
- visualization frame output

## Project layout

```text
v2-mots_tracker_refactor/
├── main.py
├── requirements.txt
├── README.md
└── mots_tracker/
    ├── builder.py
    ├── config.py
    ├── runner.py
    ├── tracker.py
    ├── detectors/
    │   └── yolo_seg.py
    ├── features/
    │   ├── encoders.py
    │   └── extractor.py
    ├── matching/
    │   ├── fusion.py
    │   └── matcher.py
    ├── memory/
    │   └── bank.py
    ├── motion/
    │   ├── camera.py
    │   └── kalman.py
    ├── occlusion/
    │   └── handler.py
    ├── postprocess/
    │   ├── interpolate.py
    │   ├── overlaps.py
    │   └── stitch.py
    ├── io/
    │   └── mots.py
    └── utils/
        ├── geometry.py
        ├── mask.py
        └── visualize.py
```

## Installation

```bash
git clone <your-repo-url>
cd v2-mots_tracker_refactor

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

If you use the custom ReID extractor from your current environment, keep this path available:

```text
./torchreid_add/reid_extractor.py
```

The default OSNet weight path in the config is:

```text
/home/robotit/.torchreid/cache/osnet_x1_0.pth
```

You can change it with `--reid-weights`.

## Usage

### Single sequence

The input folder should contain image frames directly:

```bash
python main.py \
  --frames /path/to/sequence/img1 \
  --output runs/seq001 \
  --weights yolo11x-seg.pt \
  --device cuda
```

### Multiple sequences

The expected structure is:

```text
/path/to/sequences/
├── 0001/
│   └── img1/
├── 0002/
│   └── img1/
└── ...
```

Run:

```bash
python main.py \
  --sequences /path/to/sequences \
  --output runs/all_sequences \
  --weights yolo11x-seg.pt \
  --device cuda
```

## Outputs

For each sequence output directory:

```text
output_dir/
├── frame_0000.png
├── frame_0001.png
├── ...
├── results_memory_rle.json
└── results.txt
```

`results.txt` uses MOTS-style lines:

```text
frame object_id class_id height width rle_counts
```

This code currently writes:

```python
class_id = 2
object_id = class_id * 1000 + track_id
```

Change this in `mots_tracker/io/mots.py` if your benchmark expects a different class id.

## Important configuration

Most tuning parameters live in `mots_tracker/config.py`.

Common values to tune:

```python
det_thresh = 0.15
new_track_thresh = 0.30
tentative_confirm_thresh = 0.40
max_lost_frames = 20
max_tentative_age = 2
interpolate_max_gap = 15
stitch_max_time_gap = 40
stitch_dist_thresh = 150
```

For sequence `0007`, the original script used a larger YOLO image size:

```python
imgsz_special = {"0007": 1280}
default_imgsz = 640
```

## Notes before publishing

1. Do not commit model weights or datasets to GitHub.
2. Keep large files in Git LFS or document download steps.
3. Add your benchmark-specific evaluation instructions.
4. Add a license if this repository will be public.
5. If `torchreid_add` is private/custom, document how to install it or vendor only the necessary wrapper.

## Known implementation note

The original single-file code called `refine_mask_boundaries(warped.astype(bool))` during optical-flow interpolation, but the function requires `mask, box, image`. In this refactor, interpolation only applies GrabCut refinement when a frame image and bounding box are available; otherwise it falls back to a lightweight morphology cleanup.
