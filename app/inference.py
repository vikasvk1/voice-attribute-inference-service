from dataclasses import dataclass

import numpy as np

from app.quality import QualityReport, confidence_multiplier


@dataclass(frozen=True)
class Prediction:
    prediction: str
    confidence: float


@dataclass(frozen=True)
class InferenceResult:
    gender: Prediction
    age_bracket: Prediction


def infer_attributes(samples: np.ndarray, sample_rate: int, quality: QualityReport) -> InferenceResult:
    if quality.label == "insufficient":
        return InferenceResult(
            gender=Prediction("unknown", 0.0),
            age_bracket=Prediction("unknown", 0.0),
        )

    voiced = _select_voiced_region(samples, sample_rate)
    pitch_hz = _estimate_pitch_hz(voiced, sample_rate)
    spectral_centroid = _spectral_centroid(voiced, sample_rate)
    multiplier = confidence_multiplier(quality)

    gender = _predict_gender(pitch_hz, multiplier)
    age = _predict_age_bracket(pitch_hz, spectral_centroid, quality.duration_seconds, multiplier)

    return InferenceResult(gender=gender, age_bracket=age)


def _select_voiced_region(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    frame_size = int(sample_rate * 0.04)
    if samples.size <= frame_size:
        return samples

    frame_count = samples.size // frame_size
    trimmed = samples[: frame_count * frame_size].reshape(frame_count, frame_size)
    energies = np.sqrt(np.mean(np.square(trimmed), axis=1))
    threshold = max(0.02, float(np.percentile(energies, 60)) * 0.5)
    voiced = trimmed[energies >= threshold].reshape(-1)
    return voiced if voiced.size >= frame_size else samples


def _estimate_pitch_hz(samples: np.ndarray, sample_rate: int) -> float | None:
    if samples.size < sample_rate // 2:
        return None

    segment = samples[: min(samples.size, sample_rate * 3)]
    segment = segment - float(np.mean(segment))
    if float(np.max(np.abs(segment))) < 1e-4:
        return None

    autocorr = np.correlate(segment, segment, mode="full")[segment.size - 1 :]
    min_lag = int(sample_rate / 300)
    max_lag = int(sample_rate / 70)
    if autocorr.size <= max_lag:
        return None

    search = autocorr[min_lag:max_lag]
    lag = int(np.argmax(search) + min_lag)
    if lag <= 0:
        return None

    pitch = sample_rate / lag
    if 70 <= pitch <= 300:
        return float(pitch)
    return None


def _spectral_centroid(samples: np.ndarray, sample_rate: int) -> float:
    if samples.size == 0:
        return 0.0
    windowed = samples[: min(samples.size, sample_rate * 3)]
    spectrum = np.abs(np.fft.rfft(windowed))
    if float(np.sum(spectrum)) <= 1e-8:
        return 0.0
    freqs = np.fft.rfftfreq(windowed.size, d=1.0 / sample_rate)
    return float(np.sum(freqs * spectrum) / np.sum(spectrum))


def _predict_gender(pitch_hz: float | None, quality_multiplier: float) -> Prediction:
    if pitch_hz is None:
        return Prediction("unknown", 0.15 * quality_multiplier)

    if pitch_hz < 145:
        confidence = _scaled_distance(pitch_hz, center=115, span=55)
        return Prediction("male", round(confidence * quality_multiplier, 2))
    if pitch_hz > 175:
        confidence = _scaled_distance(pitch_hz, center=215, span=75)
        return Prediction("female", round(confidence * quality_multiplier, 2))
    return Prediction("unknown", round(0.35 * quality_multiplier, 2))


def _predict_age_bracket(
    pitch_hz: float | None,
    spectral_centroid: float,
    duration_seconds: float,
    quality_multiplier: float,
) -> Prediction:
    if duration_seconds < 2.0 or pitch_hz is None:
        return Prediction("unknown", round(0.1 * quality_multiplier, 2))

    if spectral_centroid > 2500 and pitch_hz > 180:
        return Prediction("18-30", round(0.42 * quality_multiplier, 2))
    if spectral_centroid > 1800:
        return Prediction("31-45", round(0.38 * quality_multiplier, 2))
    if spectral_centroid > 1200:
        return Prediction("46-60", round(0.34 * quality_multiplier, 2))
    return Prediction("60+", round(0.3 * quality_multiplier, 2))


def _scaled_distance(value: float, center: float, span: float) -> float:
    distance = min(abs(value - center) / span, 1.0)
    return max(0.5, 0.9 - 0.35 * distance)
