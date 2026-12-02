
import os
import json
import httpx
from pydantic import BaseModel, ValidationError

LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "http://localhost:11435"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "cardioagent-qwen:latest"
)

LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "300"))


class LLMClient:
    def __init__(self):
        self.client = httpx.AsyncClient(
            base_url=LLM_BASE_URL,
            timeout=httpx.Timeout(LLM_TIMEOUT, connect=10.0)
        )

    async def generate_structured(
        self,
        prompt: str,
        schema: type[BaseModel]
    ) -> BaseModel:

        try:
            response = await self.client.post(
                "/api/generate",
                json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0.1
                    }
                }
            )

            response.raise_for_status()
            result = response.json()

            generated_text = result.get("response", "")

            if not generated_text:
                raise ValueError("Le modèle a retourné une réponse vide.")

            generated_json = json.loads(generated_text)

            return schema.model_validate(generated_json)

        except httpx.TimeoutException as e:
            raise RuntimeError("Délai dépassé lors de l'appel au LLM.") from e

        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Erreur Ollama HTTP : {e.response.status_code}"
            ) from e

        except (json.JSONDecodeError, ValidationError) as e:
            raise RuntimeError(
                "La réponse du LLM ne respecte pas le format JSON attendu."
            ) from e

    async def close(self):
        await self.client.aclose()
