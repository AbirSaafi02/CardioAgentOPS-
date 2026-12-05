import logging
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from schemas import AnalyzeResponse, AudioPrediction, OrchestratorResponse

logger = logging.getLogger("api-gateway")
logging.basicConfig(level=logging.INFO)

AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "http://audio-engine:8001")
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://agent-orchestrator:8002")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
AUDIO_ENGINE_TIMEOUT = float(os.getenv("AUDIO_ENGINE_TIMEOUT", "45"))
ORCHESTRATOR_TIMEOUT = float(os.getenv("ORCHESTRATOR_TIMEOUT", "330"))
DEFAULT_RESEARCH_QUESTION = "What ESC guideline evidence is relevant to this audio model prediction?"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Audio is fast while CPU-backed LLM inference may legitimately take minutes.
    app.state.audio_client = httpx.AsyncClient(timeout=httpx.Timeout(AUDIO_ENGINE_TIMEOUT, connect=5.0))
    app.state.orchestrator_client = httpx.AsyncClient(timeout=httpx.Timeout(ORCHESTRATOR_TIMEOUT, connect=5.0))
    yield
    await app.state.audio_client.aclose()
    await app.state.orchestrator_client.aclose()


app = FastAPI(title="CardioAgent-Ops API Gateway", lifespan=lifespan)


def is_wav(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


async def call_audio_engine(client: httpx.AsyncClient, filename: str, content: bytes) -> dict:
    try:
        response = await client.post(
            f"{AUDIO_ENGINE_URL}/predict",
            files={"file": (filename, content, "audio/wav")},
        )
        response.raise_for_status()
        return response.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="audio-engine timed out") from exc
    except httpx.HTTPStatusError as exc:
        if 400 <= exc.response.status_code < 500:
            raise HTTPException(status_code=exc.response.status_code, detail=exc.response.text) from exc
        logger.error("audio-engine returned %s", exc.response.status_code)
        raise HTTPException(status_code=502, detail="audio-engine failed") from exc
    except httpx.RequestError as exc:
        logger.error("audio-engine unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="audio-engine unavailable") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="audio-engine returned invalid JSON") from exc


async def call_orchestrator(
    client: httpx.AsyncClient, prediction: AudioPrediction, research_question: str
) -> OrchestratorResponse:
    try:
        response = await client.post(
            f"{ORCHESTRATOR_URL}/analyze",
            json={"audio": prediction.model_dump(), "research_question": research_question},
        )
        response.raise_for_status()
        return OrchestratorResponse.model_validate(response.json())
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="agent-orchestrator analysis timed out") from exc
    except httpx.HTTPStatusError as exc:
        logger.error("agent-orchestrator returned %s: %s", exc.response.status_code, exc.response.text[:500])
        raise HTTPException(
            status_code=502,
            detail=f"agent-orchestrator failed with HTTP {exc.response.status_code}",
        ) from exc
    except httpx.RequestError as exc:
        logger.error("agent-orchestrator unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="agent-orchestrator unavailable") from exc
    except ValidationError as exc:
        logger.error("Invalid agent-orchestrator response: %s", exc)
        raise HTTPException(status_code=502, detail="agent-orchestrator returned an invalid report") from exc


@app.get("/health")
def health():
    return {"status": "ok", "service": "api-gateway"}


@app.post("/analyze_pcg", response_model=AnalyzeResponse)
async def analyze_pcg(
    request: Request,
    file: UploadFile = File(...),
    research_question: str = Form(DEFAULT_RESEARCH_QUESTION),
):
    filename = file.filename or "audio.wav"
    if not filename.lower().endswith(".wav"):
        raise HTTPException(status_code=415, detail="Only .wav files are accepted")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file is too large")
    if not is_wav(content):
        raise HTTPException(status_code=415, detail="File content is not a WAV stream")
    research_question = research_question.strip()
    if not 10 <= len(research_question) <= 1000:
        raise HTTPException(status_code=422, detail="research_question must contain 10 to 1000 characters")

    audio_json = await call_audio_engine(request.app.state.audio_client, filename, content)
    try:
        prediction = AudioPrediction.model_validate(audio_json)
    except ValidationError as exc:
        logger.error("Invalid audio-engine response: %s", exc)
        raise HTTPException(status_code=502, detail="audio-engine returned an invalid prediction") from exc

    # Do not return a partial success: a report is required for this endpoint.
    orchestrator_response = await call_orchestrator(
        request.app.state.orchestrator_client, prediction, research_question
    )
    return AnalyzeResponse(audio=prediction, report=orchestrator_response.report)


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="web-ui")
