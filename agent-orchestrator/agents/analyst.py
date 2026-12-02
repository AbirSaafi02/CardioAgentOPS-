
import json

from llm_client import LLMClient
from prompts import ANALYST_PROMPT
from schemas import AudioPrediction, AnalystOutput


async def run_analyst(
    audio: AudioPrediction,
    llm: LLMClient
) -> AnalystOutput:
    """
    Analyse les résultats de classification audio
    et produit des observations structurées.
    """

    audio_data = audio.model_dump()

    prompt = f"""
{ANALYST_PROMPT}

AUDIO ENGINE RESULTS:
{json.dumps(audio_data, indent=2)}

Return only a valid JSON object matching this structure:
{{
    "audio_summary": "string",
    "observed_label": "string",
    "confidence": 0.0,
    "observations": ["string"],
    "limitations": ["string"]
}}
"""

    result = await llm.generate_structured(
        prompt=prompt,
        schema=AnalystOutput
    )

    return result
