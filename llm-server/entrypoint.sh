#!/bin/sh
set -e

ollama serve &
OLLAMA_PID=$!

until ollama list >/dev/null 2>&1; do
    sleep 2
done

ollama create cardioagent-qwen -f /app/Modelfile

wait $OLLAMA_PID