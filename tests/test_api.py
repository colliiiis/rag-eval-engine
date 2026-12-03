import numpy as np
from fastapi.testclient import TestClient

from api.main import create_app
from api.schemas import AskRequest, AskResponse
from generation.schemas import Citation
from monitoring.tracker import TelemetryTracker


class DummyRAGEngine:
    def __init__(self) -> None:
        self.tracker = TelemetryTracker(drift_threshold=0.5)
        self.tracker.set_corpus_embeddings(np.array([[1.0, 0.0], [0.9, 0.1]]))

    def answer(self, request: AskRequest) -> AskResponse:
        is_ch = "ClickHouse" in request.question
        q_vec = np.array([1.0, 0.0]) if is_ch else np.array([0.0, 1.0])
        event = self.tracker.record(
            query=request.question,
            latency_ms=42.5,
            prompt_tokens=120,
            completion_tokens=30,
            query_embedding=q_vec,
        )
        return AskResponse(
            question=request.question,
            answer="MergeTree supports background part merges [engines/mergetree.md].",
            strategy_used=request.strategy,
            citations=[Citation(doc_id="engines/mergetree.md", score=0.91)],
            latency_ms=42.5,
            drift_distance=event.centroid_distance,
            is_drift_alert=event.is_drift_alert,
        )


def test_api_endpoints_and_drift_monitoring() -> None:
    client = TestClient(create_app(engine=DummyRAGEngine()))

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "ok"}

    res1 = client.post("/ask", json={"question": "How does ClickHouse MergeTree work?"})
    assert res1.status_code == 200
    body1 = res1.json()
    assert body1["is_drift_alert"] is False
    assert len(body1["citations"]) == 1

    res2 = client.post("/ask", json={"question": "How to bake a chocolate cake?"})
    assert res2.status_code == 200
    assert res2.json()["is_drift_alert"] is True

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    metrics = metrics_res.json()
    assert metrics["total_requests"] == 2
    assert metrics["total_tokens"] == 300
    assert metrics["drift_alert_rate"] == 0.5