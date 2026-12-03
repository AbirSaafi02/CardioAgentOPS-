
FROM python:3.11-slim AS builder

WORKDIR /build

COPY agent-orchestrator/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir --prefix=/install \
      --index-url https://download.pytorch.org/whl/cpu \
      torch==2.5.1+cpu \
    && PYTHONPATH=/install/lib/python3.11/site-packages \
      pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface

RUN useradd --create-home appuser && mkdir -p /cache/huggingface && chown -R appuser:appuser /cache

COPY --from=builder /install /usr/local

WORKDIR /app

# Code des agents
COPY agent-orchestrator/ ./

# Le moteur RAG est partagé avec l'orchestrateur
COPY rag_engine/ ./rag_engine/

USER appuser

EXPOSE 8002

HEALTHCHECK --interval=10s --timeout=3s --start-period=45s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8002"]
