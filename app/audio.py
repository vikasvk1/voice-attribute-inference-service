import io
import subprocess
import wave
from dataclasses import dataclass

import numpy as np


TARGET_SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 10


class AudioDecodeError(ValueError):
    pass


@dataclass(frozen=True)
class AudioData:
    samples: np.ndarray
    sample_rate: int
    duration_seconds: float


def load_audio(audio_bytes: bytes, content_type: str | None = None) -> AudioData:
    if not audio_bytes:
        raise AudioDecodeError("audio payload is empty")

    try:
        samples, sample_rate = _decode_wav(audio_bytes)
    except AudioDecodeError:
        samples, sample_rate = _decode_with_ffmpeg(audio_bytes, content_type)

    if samples.size == 0:
        raise AudioDecodeError("decoded audio contains no samples")

    samples = _resample_if_needed(samples, sample_rate, TARGET_SAMPLE_RATE)
    sample_rate = TARGET_SAMPLE_RATE
    samples = _trim_to_max_duration(samples, sample_rate, MAX_AUDIO_SECONDS)
    samples = _normalize(samples)

    return AudioData(
        samples=samples.astype(np.float32, copy=False),
        sample_rate=sample_rate,
        duration_seconds=float(samples.size / sample_rate),
    )


def _decode_wav(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioDecodeError("payload is not a readable WAV file") from exc

    if sample_width == 1:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AudioDecodeError(f"unsupported WAV sample width: {sample_width}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    return data, sample_rate


def _decode_with_ffmpeg(audio_bytes: bytes, content_type: str | None) -> tuple[np.ndarray, int]:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=8,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise AudioDecodeError(
            f"unsupported or invalid audio format: {content_type or 'unknown'}"
        ) from exc

    if completed.returncode != 0 or not completed.stdout:
        raise AudioDecodeError("ffmpeg could not decode the audio payload")

    return np.frombuffer(completed.stdout, dtype=np.float32), TARGET_SAMPLE_RATE


def _resample_if_needed(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return samples
    if source_rate <= 0:
        raise AudioDecodeError("invalid sample rate")

    old_positions = np.linspace(0, samples.size - 1, num=samples.size)
    new_size = max(1, int(round(samples.size * target_rate / source_rate)))
    new_positions = np.linspace(0, samples.size - 1, num=new_size)
    return np.interp(new_positions, old_positions, samples).astype(np.float32)


def _trim_to_max_duration(samples: np.ndarray, sample_rate: int, max_seconds: int) -> np.ndarray:
    max_samples = sample_rate * max_seconds
    return samples[:max_samples]


def _normalize(samples: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak < 1e-6:
        return samples
    return np.clip(samples / peak * 0.95, -1.0, 1.0)
