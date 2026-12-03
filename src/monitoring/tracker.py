from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RequestEvent:
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    query_length: int
    centroid_distance: float
    is_drift_alert: bool


@dataclass
class TelemetryTracker:
    corpus_centroid: np.ndarray[Any, Any] | None = None
    drift_threshold: float = 0.65
    max_history: int = 1000
    events: deque[RequestEvent] = field(default_factory=lambda: deque(maxlen=1000))

    def set_corpus_embeddings(self, embeddings: np.ndarray[Any, Any]) -> None:
        """Computes normalized centroid vector of the knowledge base."""
        if len(embeddings) == 0:
            return
        mean_vec = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            self.corpus_centroid = mean_vec / norm

    def compute_drift_distance(self, query_embedding: np.ndarray[Any, Any]) -> float:
        """Cosine distance (1 - cosine_similarity) between query and corpus centroid."""
        if self.corpus_centroid is None:
            return 0.0
        q_norm = np.linalg.norm(query_embedding)
        if q_norm == 0:
            return 1.0
        q_unit = query_embedding / q_norm
        similarity = float(np.dot(q_unit, self.corpus_centroid))
        return round(max(0.0, min(1.0, 1.0 - similarity)), 4)

    def record(
        self,
        query: str,
        latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        query_embedding: np.ndarray[Any, Any] | None = None,
    ) -> RequestEvent:
        dist = (
            self.compute_drift_distance(query_embedding)
            if query_embedding is not None
            else 0.0
        )
        event = RequestEvent(
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            query_length=len(query),
            centroid_distance=dist,
            is_drift_alert=dist > self.drift_threshold,
        )
        self.events.append(event)
        return event

    def summary(self) -> dict[str, float | int]:
        if not self.events:
            return {
                "total_requests": 0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "total_tokens": 0,
                "avg_centroid_distance": 0.0,
                "drift_alert_rate": 0.0,
            }

        latencies = sorted(e.latency_ms for e in self.events)
        n = len(latencies)
        p50 = latencies[int(0.50 * (n - 1))]
        p95 = latencies[int(0.95 * (n - 1))]
        total_tokens = sum(e.prompt_tokens + e.completion_tokens for e in self.events)
        avg_dist = sum(e.centroid_distance for e in self.events) / n
        alerts = sum(1 for e in self.events if e.is_drift_alert)

        return {
            "total_requests": n,
            "p50_latency_ms": round(p50, 1),
            "p95_latency_ms": round(p95, 1),
            "total_tokens": total_tokens,
            "avg_centroid_distance": round(avg_dist, 4),
            "drift_alert_rate": round(alerts / n, 4),
        }