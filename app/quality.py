from dataclasses import dataclass
from typing import Literal

import numpy as np


QualityLabel = Literal["good", "degraded", "insufficient"]


@dataclass(frozen=True)
class QualityReport:
    label: QualityLabel
    rms: float
    clipping_ratio: float
    speech_like_ratio: float
    duration_seconds: float


def analyze_quality(samples: np.ndarray, sample_rate: int) -> QualityReport:
    duration = float(samples.size / sample_rate) if sample_rate else 0.0
    if duration < 1.0:
        return QualityReport("insufficient", 0.0, 0.0, 0.0, duration)

    frame_size = max(1, int(sample_rate * 0.03))
    frames = _frame_audio(samples, frame_size)
    rms_by_frame = np.sqrt(np.mean(np.square(frames), axis=1))

    rms = float(np.sqrt(np.mean(np.square(samples))))
    clipping_ratio = float(np.mean(np.abs(samples) > 0.98))
    active_threshold = max(0.015, float(np.percentile(rms_by_frame, 65)) * 0.45)
    speech_like_ratio = float(np.mean(rms_by_frame > active_threshold))

    if rms < 0.012 or speech_like_ratio < 0.18:
        label: QualityLabel = "insufficient"
    elif clipping_ratio > 0.08 or speech_like_ratio < 0.35 or duration < 2.0:
        label = "degraded"
    else:
        label = "good"

    return QualityReport(label, rms, clipping_ratio, speech_like_ratio, duration)


def confidence_multiplier(report: QualityReport) -> float:
    if report.label == "good":
        return 1.0
    if report.label == "degraded":
        return 0.65
    return 0.0


def _frame_audio(samples: np.ndarray, frame_size: int) -> np.ndarray:
    frame_count = max(1, int(np.ceil(samples.size / frame_size)))
    padded_size = frame_count * frame_size
    padded = np.pad(samples, (0, padded_size - samples.size))
    return padded.reshape(frame_count, frame_size)
