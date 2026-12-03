
import logging
import time
from pathlib import Path
import sys
from typing import Awaitable, Callable, NotRequired, TypedDict

# Running from agent-orchestrator/ locally should not require a manual
# PYTHONPATH. Docker already places rag_engine beside this module.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if (PROJECT_ROOT / "rag_engine").is_dir() and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.graph import END, START, StateGraph

from agents.analyst import run_analyst
from agents.cardiologist import run_cardiologist
from agents.auditor import run_auditor

from llm_client import LLMClient
from schemas import (
    AudioPrediction,
    AnalystOutput,
    CardiologistOutput,
    AuditorOutput,
)

from rag_engine.retrieval.retriever import ESCGuidelineRetriever
from mlflow_utils import log_agent_execution

logger = logging.getLogger("agent-orchestrator.graph")


# 1. Shared state of the workflow
class AgentState(TypedDict):
    audio: AudioPrediction
    research_question: str

    analyst_output: NotRequired[AnalystOutput]
    cardiologist_output: NotRequired[CardiologistOutput]
    auditor_output: NotRequired[AuditorOutput]


# 2. Build the multi-agent workflow
def build_graph(
    llm: LLMClient,
    retriever: ESCGuidelineRetriever
):

    async def execute_agent(name: str, operation: Callable[[], Awaitable[object]]):
        started = time.perf_counter()
        try:
            result = await operation()
            duration_ms = (time.perf_counter() - started) * 1000
            logger.info("%s completed in %.2f ms", name, duration_ms)
            log_agent_execution(name, duration_ms, "ok")
            return result
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            logger.exception("%s failed after %.2f ms", name, duration_ms)
            log_agent_execution(name, duration_ms, "error", str(exc))
            raise

    # Node 1: Analyst
    async def analyst_node(state: AgentState):
        result = await execute_agent(
            "analyst",
            lambda: run_analyst(audio=state["audio"], llm=llm),
        )

        return {
            "analyst_output": result
        }

    # Node 2: Cardiologist RAG
    async def cardiologist_node(state: AgentState):
        result = await execute_agent(
            "cardiologist",
            lambda: run_cardiologist(
                analyst=state["analyst_output"],
                research_question=state["research_question"],
                retriever=retriever,
                llm=llm,
            ),
        )

        return {
            "cardiologist_output": result
        }

    # Node 3: Auditor
    async def auditor_node(state: AgentState):
        result = await execute_agent(
            "auditor",
            lambda: run_auditor(
                audio=state["audio"],
                analyst=state["analyst_output"],
                cardiologist=state["cardiologist_output"],
                llm=llm,
            ),
        )

        return {
            "auditor_output": result
        }

    # 3. Create the StateGraph
    workflow = StateGraph(AgentState)

    # 4. Register the three nodes
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("cardiologist", cardiologist_node)
    workflow.add_node("auditor", auditor_node)

    # 5. Define the execution order
    workflow.add_edge(START, "analyst")
    workflow.add_edge("analyst", "cardiologist")
    workflow.add_edge("cardiologist", "auditor")
    workflow.add_edge("auditor", END)

    # 6. Compile the graph
    return workflow.compile()
