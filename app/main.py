import logging
import time
from uuid import uuid4

from fastapi import HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi import FastAPI
from starlette.datastructures import UploadFile

from app.audio import AudioDecodeError, load_audio
from app.inference import infer_attributes
from app.quality import analyze_quality
from app.schemas import AnalyzeResponse, AttributePrediction, HealthResponse


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("voice-attribute-service")

app = FastAPI(
    title="Voice Attribute Inference Service",
    version="0.1.0",
    description="Low-latency voice age-bracket and gender inference API.",
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request) -> AnalyzeResponse:
    request_id = str(uuid4())
    started = time.perf_counter()

    try:
        audio_bytes, content_type, contact_id = await _read_audio_payload(request)
        response = _analyze_bytes(
            audio_bytes=audio_bytes,
            content_type=content_type,
            contact_id=contact_id or str(uuid4()),
            started=started,
        )
        _log_result(request_id, response)
        return response
    except AudioDecodeError as exc:
        processing_ms = int((time.perf_counter() - started) * 1000)
        logger.warning(
            "audio decode failed request_id=%s processing_ms=%s error=%s",
            request_id,
            processing_ms,
            str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/ws/analyze")
async def analyze_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    contact_id = websocket.query_params.get("contact_id") or str(uuid4())
    content_type = websocket.query_params.get("content_type")
    buffer = bytearray()

    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                buffer.extend(message["bytes"])
                if len(buffer) > 16 * 1024:
                    started = time.perf_counter()
                    try:
                        result = _analyze_bytes(bytes(buffer), content_type, contact_id, started)
                        await websocket.send_json(result.model_dump())
                    except AudioDecodeError:
                        await websocket.send_json({"contact_id": contact_id, "audio_quality": "insufficient"})
            elif message.get("text") == "final":
                started = time.perf_counter()
                result = _analyze_bytes(bytes(buffer), content_type, contact_id, started)
                await websocket.send_json(result.model_dump())
                await websocket.close()
                return
    except WebSocketDisconnect:
        return


async def _read_audio_payload(
    request: Request,
) -> tuple[bytes, str | None, str | None]:
    content_type = request.headers.get("content-type")

    if content_type and content_type.lower().startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise AudioDecodeError("multipart request must include a file field")
        contact_id = form.get("contact_id")
        return await upload.read(), upload.content_type, str(contact_id) if contact_id else None

    body = await request.body()
    contact_id = request.query_params.get("contact_id") or request.headers.get("x-contact-id")
    return body, content_type, contact_id


def _analyze_bytes(
    audio_bytes: bytes,
    content_type: str | None,
    contact_id: str,
    started: float,
) -> AnalyzeResponse:
    audio = load_audio(audio_bytes, content_type)
    quality = analyze_quality(audio.samples, audio.sample_rate)
    inference = infer_attributes(audio.samples, audio.sample_rate, quality)
    processing_ms = int((time.perf_counter() - started) * 1000)

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=AttributePrediction(
            prediction=inference.gender.prediction,
            confidence=inference.gender.confidence,
        ),
        age_bracket=AttributePrediction(
            prediction=inference.age_bracket.prediction,
            confidence=inference.age_bracket.confidence,
        ),
        processing_ms=processing_ms,
        audio_quality=quality.label,
    )


def _log_result(request_id: str, response: AnalyzeResponse) -> None:
    logger.info(
        "analysis complete request_id=%s contact_id=%s audio_quality=%s gender=%s age_bracket=%s processing_ms=%s",
        request_id,
        response.contact_id,
        response.audio_quality,
        response.gender.prediction,
        response.age_bracket.prediction,
        response.processing_ms,
    )
