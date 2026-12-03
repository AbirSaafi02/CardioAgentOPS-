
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

    # Window-level values do not change the narrative and make the CPU-bound
    # local model process a much larger prompt.
    audio_data = audio.model_dump(exclude={"window_probabilities"})

    prompt = f"""
{ANALYST_PROMPT}

AUDIO ENGINE RESULTS:
{json.dumps(audio_data, indent=2)}

Return concise JSON only. The response schema is enforced by the caller.
"""

    result = await llm.generate_structured(
        prompt=prompt,
        schema=AnalystOutput
    )

    return result
