import numpy as np
from mots_tracker.utils.geometry import xyxy_to_cxcywh, cxcywh_state_to_xyxy


class SimpleKalmanFilter:
    def __init__(self):
        self.x = None
        self.P = np.eye(8, dtype=np.float32) * 1000

        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self._base_Q = np.eye(8, dtype=np.float32)
        self._base_Q[4:, 4:] *= 10
        self._base_Q[:4, :4] *= 1
        self.Q = self._base_Q.copy()

        self.R = np.eye(4, dtype=np.float32) * 0.1
        self.H = np.eye(4, 8, dtype=np.float32)

    def increase_process_noise(self, factor=2.0):
        self.Q = self._base_Q * factor

    def restore_process_noise(self):
        self.Q = self._base_Q.copy()

    def predict(self):
        if self.x is None:
            return None
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return cxcywh_state_to_xyxy(self.x)

    def update(self, bbox):
        self.restore_process_noise()
        z = xyxy_to_cxcywh(bbox)
        if self.x is None:
            self.x = np.array([*z, 0, 0, 0, 0], dtype=np.float32)
            return bbox

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        return cxcywh_state_to_xyxy(self.x)

    def predict_lost(self, steps=1):
        if self.x is None:
            return None
        self.increase_process_noise()
        x_pred = self.x.copy()
        for _ in range(steps):
            x_pred = self.F @ x_pred
        return cxcywh_state_to_xyxy(x_pred)
