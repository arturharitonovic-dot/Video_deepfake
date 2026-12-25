from collections import deque
from typing import Dict, Any
import numpy as np

import config


class TemporalAnalyzer:
    """
    Модуль оценки временной согласованности (Temporal Consistency Analysis).
    Реализует скользящее окно, экспоненциальное сглаживание (EMA) и детекцию мерцания (flickering).
    """

    def __init__(
        self,
        window_size: int = config.WINDOW_SIZE,
        alpha: float = config.EMA_ALPHA,
        prob_threshold: float = config.PROB_THRESHOLD,
        variance_threshold: float = config.VARIANCE_THRESHOLD
    ):
        self.window_size = window_size
        self.alpha = alpha
        self.prob_threshold = prob_threshold
        self.variance_threshold = variance_threshold

        self.history: deque = deque(maxlen=window_size)
        self.smoothed_prob: float = 0.0
        self.total_frames: int = 0
        self.fake_frames: int = 0

    def update(self, current_prob: float) -> Dict[str, Any]:
        self.history.append(current_prob)
        self.total_frames += 1

        if len(self.history) == 1:
            self.smoothed_prob = current_prob
        else:
            self.smoothed_prob = self.alpha * current_prob + (1.0 - self.alpha) * self.smoothed_prob

        history_list = list(self.history)
        if len(history_list) > 1:
            diffs = [abs(history_list[i] - history_list[i - 1]) for i in range(1, len(history_list))]
            variance = float(np.var(diffs))
            mean_diff = float(np.mean(diffs))
        else:
            variance = 0.0
            mean_diff = 0.0

        is_flickering = variance > self.variance_threshold
        is_fake = (self.smoothed_prob >= self.prob_threshold) or is_flickering
        decision = "FAKE" if is_fake else "REAL"

        if is_fake:
            self.fake_frames += 1

        return {
            "raw_probability": current_prob,
            "smoothed_probability": self.smoothed_prob,
            "variance": variance,
            "mean_diff": mean_diff,
            "is_flickering": is_flickering,
            "decision": decision,
            "total_frames": self.total_frames,
            "fake_ratio": self.fake_frames / self.total_frames if self.total_frames > 0 else 0.0
        }

    def get_summary(self) -> Dict[str, Any]:
        fake_ratio = self.fake_frames / self.total_frames if self.total_frames > 0 else 0.0
        overall_decision = "FAKE" if fake_ratio >= 0.45 else "REAL"
        return {
            "total_frames": self.total_frames,
            "fake_frames": self.fake_frames,
            "fake_ratio": fake_ratio,
            "final_smoothed_prob": self.smoothed_prob,
            "overall_decision": overall_decision
        }

    def reset(self) -> None:
        self.history.clear()
        self.smoothed_prob = 0.0
        self.total_frames = 0
        self.fake_frames = 0
