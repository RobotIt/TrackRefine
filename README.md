# TrackRefine

A refactored YOLO-Seg + memory-enhanced MOTS tracker.

The original single-file tracker has been split into a small Python package so it is easier to debug, tune, test, and publish on GitHub.

## Features

* YOLO segmentation detector wrapper
* Mask boundary refinement with fast GrabCut
* ROI + mask + ReID feature extraction
* Short/long-term memory bank with EMA prototypes
* Three-stage matching:

  1. high-IoU geometry matching
  2. appearance + shape + memory matching
  3. lost-track rescue matching
* Kalman filter motion prediction
* camera motion compensation
* occlusion state estimation
* trajectory interpolation and stitching
* MOTS-style `results.txt` export
* visualization frame output

## Project layout

```text
v2-mots\_tracker\_refactor/
├── main.py
├── requirements.txt
├── README.md
└── mots\_tracker/
    ├── builder.py
    ├── config.py
    ├── runner.py
    ├── tracker.py
    ├── detectors/
    │   └── yolo\_seg.py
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
cd v2-mots\_tracker\_refactor

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

If you use the custom ReID extractor from your current environment, keep this path available:

```text
./torchreid\_add/reid\_extractor.py
```

The default OSNet weight path in the config is:

```text
/home/robotit/.torchreid/cache/osnet\_x1\_0.pth
```

You can change it with `--reid-weights`.

## Usage

### Single sequence

The input folder should contain image frames directly:

```bash
python main.py \\
  --frames /path/to/sequence/img1 \\
  --output runs/seq001 \\
  --weights yolo11x-seg.pt \\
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
python main.py \\
  --sequences /path/to/sequences \\
  --output runs/all\_sequences \\
  --weights yolo11x-seg.pt \\
  --device cuda
```

## Outputs

For each sequence output directory:

```text
output\_dir/
├── frame\_0000.png
├── frame\_0001.png
├── ...
├── results\_memory\_rle.json
└── results.txt
```

`results.txt` uses MOTS-style lines:

```text
frame object\_id class\_id height width rle\_counts
```

This code currently writes:

```python
class\_id = 2
object\_id = class\_id \* 1000 + track\_id
```

Change this in `mots\_tracker/io/mots.py` if your benchmark expects a different class id.

## Important configuration

Most tuning parameters live in `mots\_tracker/config.py`.

Common values to tune:

```python
det\_thresh = 0.15
new\_track\_thresh = 0.30
tentative\_confirm\_thresh = 0.40
max\_lost\_frames = 20
max\_tentative\_age = 2
interpolate\_max\_gap = 15
stitch\_max\_time\_gap = 40
stitch\_dist\_thresh = 150
```

For sequence `0007`, the original script used a larger YOLO image size:

```python
imgsz\_special = {"0007": 1280}
default\_imgsz = 640
```

## Notes before publishing

1. Do not commit model weights or datasets to GitHub.
2. Keep large files in Git LFS or document download steps.
3. Add your benchmark-specific evaluation instructions.
4. Add a license if this repository will be public.
5. If `torchreid\_add` is private/custom, document how to install it or vendor only the necessary wrapper.

## Known implementation note

The original single-file code called `refine\_mask\_boundaries(warped.astype(bool))` during optical-flow interpolation, but the function requires `mask, box, image`. In this refactor, interpolation only applies GrabCut refinement when a frame image and bounding box are available; otherwise it falls back to a lightweight morphology cleanup.

