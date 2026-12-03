import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

# Permit a local `uvicorn server:app` from agent-orchestrator without relying
# on a machine-level PYTHONPATH. In the image rag_engine is copied beside this
# file, so no path adjustment is necessary there.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if (PROJECT_ROOT / "rag_engine").is_dir() and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph import build_graph
from llm_client import LLMClient
from rag_engine.retrieval.retriever import ESCGuidelineRetriever

from schemas import (
    ClinicalReport,
    OrchestratorRequest,
    OrchestratorResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent-orchestrator")


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting Agent Orchestrator...")

    llm = None
    retriever = None

    try:
        # 1. Initialize the LLM client
        llm = LLMClient()

        # 2. Initialize the RAG retriever
        retriever = ESCGuidelineRetriever()

        # 3. Compile the LangGraph workflow
        graph = build_graph(
            llm=llm,
            retriever=retriever
        )

        # Store shared components in application state
        app.state.llm = llm
        app.state.retriever = retriever
        app.state.graph = graph

        logger.info("Agent Orchestrator started successfully.")

        yield

    finally:
        logger.info("Shutting down Agent Orchestrator...")

        if llm is not None:
            await llm.close()

        if retriever is not None:
            retriever.close()

        logger.info("Agent Orchestrator stopped.")


app = FastAPI(
    title="CardioAgent-Ops Agent Orchestrator",
    description="Three-agent workflow for audio analysis and ESC guideline research.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "agent-orchestrator"
    }


@app.post(
    "/analyze",
    response_model=OrchestratorResponse
)
async def analyze(request: OrchestratorRequest):
    started = time.perf_counter()
    try:
        # Prepare the initial LangGraph state
        initial_state = {
            "audio": request.audio,
            "research_question": request.research_question,
        }

        # Execute the three agents
        result = await app.state.graph.ainvoke(initial_state)

        # Build the final structured report
        report = ClinicalReport(
            audio_analysis=result["analyst_output"],
            guideline_analysis=result["cardiologist_output"],
            audit=result["auditor_output"],
        )

        logger.info("Complete agent analysis finished in %.2f ms", (time.perf_counter() - started) * 1000)
        return OrchestratorResponse(report=report)

    except Exception as exc:
        logger.exception("Agent Orchestrator execution failed after %.2f ms", (time.perf_counter() - started) * 1000)

        raise HTTPException(
            status_code=500,
            detail="The agent workflow could not complete the analysis."
        ) from exc
