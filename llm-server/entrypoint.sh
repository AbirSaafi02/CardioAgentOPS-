#!/bin/sh
set -e

ollama serve &
OLLAMA_PID=$!

until ollama list >/dev/null 2>&1; do
    sleep 2
done

MODEL_NAME="${OLLAMA_MODEL:-cardioagent-qwen:latest}"

# Keep the existing model in the persistent Ollama volume. On first startup,
# create it from the locally mounted GGUF; this never downloads a model.
if ! ollama list | awk 'NR > 1 {print $1}' | grep -Fx "$MODEL_NAME" >/dev/null 2>&1; then
    if [ -f /app/models/Qwen2.5-7B-Instruct.Q4_K_M.gguf ]; then
        echo "Creating $MODEL_NAME from the local GGUF..."
        ollama create "$MODEL_NAME" -f /app/Modelfile
    else
        echo "Model $MODEL_NAME is not present and no local GGUF was mounted." >&2
        echo "Mount llm-server/models or set OLLAMA_MODEL to an existing model." >&2
    fi
fi

wait $OLLAMA_PID
