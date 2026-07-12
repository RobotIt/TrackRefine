# Seg2Track modular project

This directory is a folder-based refactor of the supplied 1,718-line Python
script. Algorithm bodies, thresholds, default arguments, processing order,
output field construction, and CLI behavior are retained.

Original source SHA-256: `53a67c35a55ff3e74818af8c921d5a75d5f9bf55bca665fedd04e7d284d74ad6`

## Directory structure

```text
seg2track_modular_exact/
├── main.py                  # CLI entry point
├── legacy_api.py            # one-module import compatibility facade
├── requirements.txt
└── seg2track/
    ├── __init__.py
    ├── mask_ops.py          # IoU and GrabCut mask refinement
    ├── networks.py          # mask/memory/fusion neural modules
    ├── components.py        # memory bank, Kalman, CMC, occlusion
    ├── trajectory.py        # interpolation, filtering, stitching
    ├── tracker.py           # Seg2Track_YOLOSeg_Memory
    ├── visualization.py     # overlap handling and rendering
    └── runner.py            # single/multi-sequence pipelines
```

## Run

The command-line arguments are unchanged:

```bash
python main.py --frames /path/to/sequence/img1 --output /path/to/output \
  --weights yolo11x-seg.pt --device cuda
```

or:

```bash
python main.py --sequences /path/to/sequences --output /path/to/output \
  --weights yolo11x-seg.pt --device cuda
```

## External dependency layout

The original program uses:

```python
sys.path.insert(0, './torchreid_add')
from reid_extractor import FeatureExtractor
```

That behavior is intentionally retained. Run from a working directory that
contains `torchreid_add/reid_extractor.py`, just as with the original script.
The original absolute OSNet weight path is also retained inside `tracker.py`.

## Equivalence scope

No bug fixes or algorithmic improvements were applied. This is intentional:
changing such behavior could change outputs. Exact numerical reproducibility
still requires the same input images, model files, dependency versions,
hardware/backend, working directory, and process random state as the original.
