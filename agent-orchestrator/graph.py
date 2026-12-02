
from typing import NotRequired, TypedDict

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

    # Node 1: Analyst
    async def analyst_node(state: AgentState):
        result = await run_analyst(
            audio=state["audio"],
            llm=llm
        )

        return {
            "analyst_output": result
        }

    # Node 2: Cardiologist RAG
    async def cardiologist_node(state: AgentState):
        result = await run_cardiologist(
            analyst=state["analyst_output"],
            research_question=state["research_question"],
            retriever=retriever,
            llm=llm
        )

        return {
            "cardiologist_output": result
        }

    # Node 3: Auditor
    async def auditor_node(state: AgentState):
        result = await run_auditor(
            audio=state["audio"],
            analyst=state["analyst_output"],
            cardiologist=state["cardiologist_output"],
            llm=llm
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
