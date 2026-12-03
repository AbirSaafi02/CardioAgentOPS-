"""Best-effort MLflow telemetry for the agent workflow."""

import logging
import os
import time

logger = logging.getLogger("agent-orchestrator.mlflow")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "agent-orchestrator")
_experiment_id: str | None = None


def log_agent_execution(agent_name: str, duration_ms: float, status: str, error: str | None = None) -> None:
    """Log a single agent run without allowing tracking failures to affect care flow."""
    global _experiment_id
    try:
        from mlflow.entities import Metric, Param
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=TRACKING_URI)
        if _experiment_id is None:
            experiment = client.get_experiment_by_name(EXPERIMENT)
            _experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
        run = client.create_run(_experiment_id, run_name=agent_name)
        timestamp = int(time.time() * 1000)
        params = [
            Param("agent", agent_name),
            Param("status", status),
            Param("llm_model", os.getenv("LLM_MODEL", "cardioagent-qwen:latest")),
        ]
        if error:
            params.append(Param("error", error[:500]))
        client.log_batch(
            run.info.run_id,
            params=params,
            metrics=[Metric("execution_time_ms", duration_ms, timestamp, 0)],
        )
        client.set_terminated(run.info.run_id, status="FINISHED" if status == "ok" else "FAILED")
    except Exception as exc:  # noqa: BLE001
        logger.warning("MLflow agent logging failed (ignored): %s", exc)
