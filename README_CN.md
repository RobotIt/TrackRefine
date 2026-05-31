# TrackRefine

这是一个基于 **YOLO-Seg + Memory Bank + ReID + Kalman Filter** 的 MOTS 多目标分割跟踪项目。

## 功能特点

* YOLO 实例分割检测
* Fast GrabCut mask 边界细化
* ROI 特征、Mask 形状特征、ReID 外观特征提取
* 短期 / 长期记忆库
* 基于 EMA 的 track prototype
* 三阶段匹配策略：

  1. 高 IoU 几何匹配
  2. 外观 + 形状 + memory 融合匹配
  3. lost track rescue 匹配
* Kalman Filter 运动预测
* Camera Motion Compensation，相机运动补偿
* 遮挡状态检测
* 轨迹插值
* 轨迹碎片缝合
* MOTS 格式 `results.txt` 输出
* 可视化结果帧输出

## 项目结构

```text
v2-mots\_tracker\_refactor/
├── main.py
├── requirements.txt
├── README.md
├── README\_CN.md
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

## 安装环境

```bash
git clone <your-repo-url>
cd v2-mots\_tracker\_refactor

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## 运行方式

1. 单个序列运行
如果你的帧图片直接放在某个目录下，例如：
/path/to/sequence/img1/
├── 000001.jpg
├── 000002.jpg
├── 000003.jpg
└── ...
运行：
python main.py   
  --frames /path/to/sequence/img1   
  --output runs/seq001   
  --weights yolo26x-seg.pt   
  --device cuda
如果使用 CPU：
python main.py   
  --frames /path/to/sequence/img1   
  --output runs/seq001   
  --weights yolo26x-seg.pt   
  --device cpu
2. 多个序列批量运行
输入目录需要是这种结构：
/path/to/sequences/
├── 0001/
│   └── img1/
│       ├── 000001.jpg
│       └── ...
├── 0002/
│   └── img1/
│       ├── 000001.jpg
│       └── ...
└── ...
运行：
python main.py   
  --sequences /path/to/sequences   
  --output runs/all\_sequences   
  --weights yolo26x-seg.pt   
  --device cuda
指定 ReID 权重：
python main.py   
  --sequences /path/to/sequences   
  --output runs/all\_sequences   
  --weights yolo26x-seg.pt   
  --device cuda   
  --reid-weights /path/to/osnet\_x1\_0.pth



## 输出结果

1. 单序列输出目录示例：
runs/seq001/
├── frame\_0000.png
├── frame\_0001.png
├── frame\_0002.png
├── ...
├── results\_memory\_rle.json
└── results.txt

其中：

frame\_XXXX.png：可视化跟踪结果

results\_memory\_rle.json：包含 track id、bbox、mask RLE、score 等信息

results.txt：MOTS 提交格式

results.txt 每行格式为：

frame object\_id class\_id height width rle\_counts

当前默认：

class\_id = 2
object\_id = class\_id \* 1000 + track\_id

如果你的 benchmark 使用不同的类别编号，可以修改：

mots\_tracker/io/mots.py

或在配置里修改：

mots\_tracker/config.py
主要参数配置

大部分参数都在：

mots\_tracker/config.py

## 常用参数：

det\_thresh = 0.15
new\_track\_thresh = 0.30
tentative\_confirm\_thresh = 0.40
max\_lost\_frames = 20
max\_tentative\_age = 2

interpolate\_max\_gap = 15
interpolate\_flow\_gap = 3

stitch\_max\_time\_gap = 40
stitch\_dist\_thresh = 150

YOLO 输入尺寸：

default\_imgsz = 640
imgsz\_special = {"0007": 1280}

## 注意事项

本项目默认检测类别为 person，即 YOLO class id 为 0。
ReID 模块依赖你的 torchreid\_add/reid\_extractor.py。
如果没有 ReID 模块，代码会返回零 ReID 特征，但跟踪性能会下降。
插值阶段已经修复原始代码中 refine\_mask\_boundaries 参数不匹配的问题。
如果显存不足，可以降低 YOLO 输入尺寸或换成较小的 YOLO-seg 权重。



## 代码修改指南

* 参数调优优先修改 `mots\_tracker/config.py`
* 跟踪状态机修改 `mots\_tracker/tracker.py`
* 匹配策略修改 `mots\_tracker/matching/matcher.py`
* 检测类别和 YOLO 输出处理修改 `mots\_tracker/detectors/yolo\_seg.py`
* 特征提取和 ReID 修改 `mots\_tracker/features/extractor.py`
* Memory Bank 修改 `mots\_tracker/memory/bank.py`
* Kalman 和相机运动补偿修改 `mots\_tracker/motion/`
* 插值、轨迹缝合等后处理修改 `mots\_tracker/postprocess/`
* MOTS 提交格式修改 `mots\_tracker/io/mots.py`
* 可视化样式修改 `mots\_tracker/utils/visualize.py`

