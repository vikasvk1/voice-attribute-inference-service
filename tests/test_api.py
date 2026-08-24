import io
import wave

import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analyze_wav_returns_contract():
    audio = _sine_wav_bytes(frequency=130, seconds=2.5)

    response = client.post(
        "/analyze",
        data={"contact_id": "test-contact"},
        files={"file": ("sample.wav", audio, "audio/wav")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["contact_id"] == "test-contact"
    assert payload["gender"]["prediction"] in {"male", "female", "unknown"}
    assert 0.0 <= payload["gender"]["confidence"] <= 1.0
    assert payload["age_bracket"]["prediction"] in {"18-30", "31-45", "46-60", "60+", "unknown"}
    assert 0.0 <= payload["age_bracket"]["confidence"] <= 1.0
    assert payload["audio_quality"] in {"good", "degraded", "insufficient"}
    assert isinstance(payload["processing_ms"], int)


def test_analyze_accepts_raw_audio_body():
    audio = _sine_wav_bytes(frequency=220, seconds=2.5)

    response = client.post(
        "/analyze?contact_id=raw-contact",
        content=audio,
        headers={"content-type": "audio/wav"},
    )

    assert response.status_code == 200
    assert response.json()["contact_id"] == "raw-contact"


def _sine_wav_bytes(frequency: int, seconds: float, sample_rate: int = 16_000) -> bytes:
    t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    samples = (0.45 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    pcm = (samples * 32767).astype("<i2")

    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return output.getvalue()
