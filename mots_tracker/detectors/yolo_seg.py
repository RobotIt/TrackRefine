import cv2
import numpy as np
from ultralytics import YOLO
from mots_tracker.utils.mask import refine_mask_boundaries


class YOLOSegDetector:
    def __init__(self, model_path, device="cuda", det_thresh=0.15):
        self.device = device
        self.det_thresh = det_thresh
        self.yolo = YOLO(model_path)
        self.yolo_model = self.yolo.model.to(device)
        self.yolo_model.eval()

    def register_hooks(self, hook_callback):
        return hook_callback(self.yolo_model)

    def detect_persons(self, frame, imgsz=640):
        H, W = frame.shape[:2]
        results = self.yolo(
            frame,
            conf=self.det_thresh,
            verbose=False,
            retina_masks=True,
            device=self.device,
            imgsz=imgsz,
        )[0]

        if results.boxes is None or len(results.boxes) == 0:
            return np.empty((0, 4)), np.empty(0), [], results

        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)

        person_mask = classes == 0
        curr_boxes = boxes[person_mask]
        curr_scores = scores[person_mask]
        curr_masks = []

        if len(curr_boxes) > 0 and results.masks is not None:
            all_masks = results.masks.data.cpu().numpy()[person_mask]
            for box, m in zip(curr_boxes, all_masks):
                raw_mask = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
                curr_masks.append(refine_mask_boundaries(raw_mask, box, frame))

        return curr_boxes, curr_scores, curr_masks, results
