import cv2
import numpy as np


class CameraMotionCompensation:
    def __init__(self, min_features=100):
        self.prev_frame_gray = None
        self.min_features = min_features

    def apply(self, curr_frame, tracks):
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        if self.prev_frame_gray is None:
            self.prev_frame_gray = curr_gray
            return None

        mask = np.ones_like(self.prev_frame_gray, dtype=np.uint8) * 255
        for t in tracks.values():
            x1, y1, x2, y2 = map(int, t["box"])
            h, w = mask.shape
            x1, y1 = max(0, x1 - 5), max(0, y1 - 5)
            x2, y2 = min(w, x2 + 5), min(h, y2 + 5)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)

        p0 = cv2.goodFeaturesToTrack(
            self.prev_frame_gray,
            maxCorners=3000,
            qualityLevel=0.01,
            minDistance=10,
            mask=mask,
        )

        warp_matrix = None
        if p0 is not None and len(p0) > self.min_features:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_frame_gray, curr_gray, p0, None)
            good_old = p0[st == 1]
            good_new = p1[st == 1]
            if len(good_new) > self.min_features:
                warp_matrix, _ = cv2.estimateAffinePartial2D(good_old, good_new)

        self.prev_frame_gray = curr_gray
        return warp_matrix

    @staticmethod
    def apply_to_kalman(kf, warp_matrix):
        if warp_matrix is None or kf.x is None:
            return

        R = warp_matrix[:, :2]
        T = warp_matrix[:, 2]

        kf.x[:2] = R @ kf.x[:2] + T
        kf.x[4:6] = R @ kf.x[4:6]
