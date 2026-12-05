
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException
import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GATEWAY_DIR = PROJECT_ROOT / "api-gateway"
sys.path.insert(0, str(GATEWAY_DIR))

import main as gateway


@pytest.fixture
def client():
    with TestClient(gateway.app) as test_client:
        yield test_client


def valid_wav():
    # Minimal WAV header accepted by the gateway's content check.
    return b"RIFF" + (4).to_bytes(4, "little") + b"WAVE"


def valid_prediction():
    return {
        "label": "normal",
        "confidence": 0.9,
        "probabilities": {
            "normal": 0.9,
            "pathologique": 0.1,
        },
        "latency_ms": 25.5,
        "model": "test-model",
        "n_windows": 2,
        "window_probabilities": [0.1, 0.1],
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "api-gateway"}

def test_rejects_non_wav_filename(client):
    response = client.post(
        "/analyze_pcg",
        files={"file": ("recording.mp3", valid_wav(), "audio/wav")},
    )

    assert response.status_code == 415


def test_rejects_invalid_wav_content(client):
    response = client.post(
        "/analyze_pcg",
        files={"file": ("recording.wav", b"not a wav file", "audio/wav")},
    )

    assert response.status_code == 415


def test_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(gateway, "MAX_UPLOAD_BYTES", 10)

    response = client.post(
        "/analyze_pcg",
        files={"file": ("recording.wav", valid_wav() + b"extra data", "audio/wav")},
    )

    assert response.status_code == 413


def test_analyze_pcg_returns_audio_prediction(client, monkeypatch):
    async def fake_call_audio_engine(client, filename, content):
        assert filename == "recording.wav"
        assert content == valid_wav()
        return valid_prediction()

    monkeypatch.setattr(gateway, "call_audio_engine", fake_call_audio_engine)
    
    async def fake_call_orchestrator(*args, **kwargs):
        return {"status": "ok"}

    monkeypatch.setattr(gateway, "call_agent_orchestrator", fake_call_orchestrator)
    response = client.post(
        "/analyze_pcg",
        files={"file": ("recording.wav", valid_wav(), "audio/wav")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["audio"]["label"] == "normal"
    assert data["audio"]["confidence"] == 0.9


def test_rejects_invalid_audio_engine_prediction(client, monkeypatch):
    async def fake_call_audio_engine(client, filename, content):
        return {
            "label": "normal",
            "confidence": 1.5,  # Outside the allowed range.
            "probabilities": {},
        }

    monkeypatch.setattr(gateway, "call_audio_engine", fake_call_audio_engine)

    response = client.post(
        "/analyze_pcg",
        files={"file": ("recording.wav", valid_wav(), "audio/wav")},
    )

    assert response.status_code == 502


@pytest.mark.asyncio
async def test_audio_engine_timeout():
    class FakeClient:
        async def post(self, *args, **kwargs):
            raise httpx.TimeoutException("Request timed out")

    with pytest.raises(HTTPException) as exc:
        await gateway.call_audio_engine(FakeClient(), "recording.wav", valid_wav())

    assert exc.value.status_code == 504


@pytest.mark.asyncio
async def test_audio_engine_connection_error():
    class FakeClient:
        async def post(self, *args, **kwargs):
            request = httpx.Request("POST", "http://audio-engine/predict")
            raise httpx.ConnectError("Connection refused", request=request)

    with pytest.raises(HTTPException) as exc:
        await gateway.call_audio_engine(FakeClient(), "recording.wav", valid_wav())

    assert exc.value.status_code == 503
