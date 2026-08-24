# Voice Attribute Inference Service

Backend service that accepts short caller-audio chunks and returns estimated gender and age bracket with confidence scores. It is designed as a low-latency assignment implementation for voice AI logistics calls where audio may be noisy, compressed, or too short to trust.

## API

### `GET /health`

Returns:

```json
{"status": "ok"}
```

### `POST /analyze`

Accepts either multipart upload:

```bash
curl -X POST http://localhost:8000/analyze \
  -F "contact_id=demo-contact" \
  -F "file=@/path/to/sample.wav;type=audio/wav"
```

Or raw bytes:

```bash
curl -X POST http://localhost:8000/analyze \
  -H "content-type: audio/wav" \
  --data-binary "@/path/to/sample.wav"
```

Response:

```json
{
  "contact_id": "demo-contact",
  "gender": {
    "prediction": "male",
    "confidence": 0.87
  },
  "age_bracket": {
    "prediction": "31-45",
    "confidence": 0.38
  },
  "processing_ms": 42,
  "audio_quality": "good"
}
```

### `WS /ws/analyze`

Optional streaming endpoint. Send binary audio chunks and then send text `final` to close and receive the final response. The endpoint also emits progressive best-effort predictions after enough bytes have arrived.

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Open API docs at:

```text
http://localhost:8000/docs
```

## Run With Docker

```bash
docker compose up --build
```

The API listens on:

```text
http://localhost:8000
```

## Tests

```bash
pytest
```

The integration test generates an in-memory WAV file, posts it to `/analyze`, and validates the response contract.

## Architecture

```mermaid
flowchart LR
    A[Client / Voice Agent] -->|POST /analyze or WS chunks| B[FastAPI API Layer]
    B --> C[Request Validation]
    C --> D[Audio Decoder]
    D --> E[Preprocess: mono, 16 kHz, normalize]
    E --> F[Audio Quality Analyzer]
    F -->|good/degraded| G[Feature Extraction]
    F -->|insufficient| H[Unknown Fallback]
    G --> I[Gender Estimator]
    G --> J[Age Bracket Estimator]
    I --> K[Confidence Calibration]
    J --> K
    H --> K
    K --> L[Structured JSON Response]
    B --> M[Logs + Timing]
```

## Model Choice and Rationale

This implementation uses an explainable acoustic baseline instead of downloading large model weights at startup. It decodes audio to mono 16 kHz, normalizes it, checks signal quality, estimates pitch and spectral centroid, and maps those features to conservative gender and age-bracket predictions. The goal is not production-grade demographic accuracy; the goal is a working, inspectable backend that degrades safely under noisy call-center and logistics conditions.

Gender confidence is based mainly on pitch ranges and is reduced for degraded audio. Age confidence is intentionally lower because age from voice is a weaker signal and should not be used for sensitive decisions. In production, the `app/inference.py` module is the replacement point for a trained SpeechBrain, wav2vec2, ECAPA-TDNN, or pyannote-based classifier.

## Audio Quality

The service returns:

- `good`: enough signal and speech-like energy for normal inference.
- `degraded`: usable but short, clipped, or low speech ratio; confidence is reduced.
- `insufficient`: too short, silent, or lacking speech-like signal; returns `unknown`.

## Privacy

Audio is treated as PII. The service processes audio in memory only for the duration of a request. It does not write raw audio, transcripts, or derived caller identifiers to disk. Logs include request timing, contact ID, quality label, and prediction labels, but not audio content.

## Design Write-Up

I chose a FastAPI service with a small in-process audio pipeline because the assignment values low latency, portability, and clear operational behavior. Audio is decoded to a consistent mono 16 kHz waveform, then passed through a quality gate before inference. The current estimator is an explainable acoustic baseline using pitch and spectral features, with conservative confidence calibration and `unknown` fallbacks for insufficient audio. This keeps the service runnable with `docker compose up` and avoids fragile model-download failures during review.

With more time, I would replace the heuristic estimator with a trained speaker-attribute model, validate it on Common Voice or VoxCeleb-style data, and calibrate confidence by audio quality, language, and codec. I would also add language/accent detection and a formal evaluation harness reporting per-class accuracy and calibration error. To scale to 1,000 concurrent calls, I would keep the API stateless, run multiple container replicas behind a load balancer, separate WebSocket connection handling from GPU/CPU inference workers, batch compatible inference jobs, apply backpressure per call, and export Prometheus metrics for latency, queue depth, error rate, and audio-quality distribution.

## Known Limitations

- This is a baseline estimator, not a production demographic model.
- Age prediction is approximate and intentionally low confidence.
- Compressed codecs require `ffmpeg`, which is included in the Docker image.
- The service avoids storing audio; evaluation datasets must be sourced separately.
