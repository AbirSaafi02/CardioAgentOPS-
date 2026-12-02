
import json

from llm_client import LLMClient
from prompts import AUDITOR_PROMPT
from schemas import (
    AudioPrediction,
    AnalystOutput,
    CardiologistOutput,
    AuditorOutput
)


async def run_auditor(
    audio: AudioPrediction,
    analyst: AnalystOutput,
    cardiologist: CardiologistOutput,
    llm: LLMClient
) -> AuditorOutput:
    """
    Vérifie la cohérence des résultats des deux agents
    et le respect des sources récupérées.
    """

    # 1. Préparation des résultats des agents
    audit_data = {
        "audio_prediction": audio.model_dump(),
        "analyst_output": analyst.model_dump(),
        "cardiologist_output": cardiologist.model_dump()
    }

    # 2. Construction du prompt
    prompt = f"""
{AUDITOR_PROMPT}

INPUT DATA:
{json.dumps(audit_data, indent=2, ensure_ascii=False)}

Check carefully:
- Consistency between the original audio prediction and Analyst output.
- Whether the Cardiologist summary is supported by its cited sources.
- Whether unsupported claims or contradictions are present.
- Whether evidence limitations are clearly acknowledged.

Return only a valid JSON object matching this structure:
{{
    "status": "passed",
    "consistency_check": "string",
    "grounding_check": "string",
    "issues": ["string"]
}}

Use "needs_review" if important inconsistencies,
unsupported claims, or insufficient evidence are identified.
"""

    # 3. Génération et validation
    result = await llm.generate_structured(
        prompt=prompt,
        schema=AuditorOutput
    )

    return result
