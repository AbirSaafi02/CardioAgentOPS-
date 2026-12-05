import json
import logging
import os
import time

import httpx
from pydantic import BaseModel, ValidationError

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://llm-server:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "cardioagent-qwen:latest")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "300"))
LLM_NUM_PREDICT = int(os.getenv("LLM_NUM_PREDICT", "240"))
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "4096"))
LLM_KEEP_ALIVE = os.getenv("LLM_KEEP_ALIVE", "30m")

logger = logging.getLogger("agent-orchestrator.llm")


class LLMClient:
    """Reusable client for Ollama structured generation."""

    def __init__(self) -> None:
        self.client = httpx.AsyncClient(
            base_url=LLM_BASE_URL.rstrip("/"),
            timeout=httpx.Timeout(LLM_TIMEOUT, connect=10.0),
        )

    async def generate_structured(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        started = time.perf_counter()
        try:
            response = await self.client.post(
                "/api/generate",
                json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": LLM_KEEP_ALIVE,
                    "format": schema.model_json_schema(),
                    "options": {
                        "temperature": 0.1,
                        "num_predict": LLM_NUM_PREDICT,
                        "num_ctx": LLM_NUM_CTX,
                    },
                },
            )
            response.raise_for_status()
            result = response.json()
            generated_text = result.get("response", "")
            if not generated_text:
                raise ValueError("The model returned an empty response.")

            validated = schema.model_validate(json.loads(generated_text))
            logger.info(
                "LLM generation completed in %.2f ms (model=%s, eval_count=%s, prompt_eval_count=%s)",
                (time.perf_counter() - started) * 1000,
                LLM_MODEL,
                result.get("eval_count"),
                result.get("prompt_eval_count"),
            )
            return validated
        except httpx.TimeoutException as exc:
            raise RuntimeError("Timed out while waiting for the local LLM.") from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"Ollama returned HTTP {exc.response.status_code}.") from exc
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise RuntimeError("The LLM response did not match the required JSON schema.") from exc

    async def close(self) -> None:
        await self.client.aclose()
