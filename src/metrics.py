"""Metric helpers for experiment timing, CPU sampling, and load-balance analysis."""

from __future__ import annotations

import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None


@dataclass
class WorkerStat:
    worker_id: int
    documents: int = 0
    chunks: int = 0
    chars: int = 0
    processing_time_sec: float = 0.0

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "worker_id": self.worker_id,
            "documents": self.documents,
            "chunks": self.chunks,
            "chars": self.chars,
            "processing_time_sec": self.processing_time_sec,
        }


@dataclass
class PipelineResult:
    strategy: str
    outputs: List[str]
    runtime_sec: float
    worker_stats: List[WorkerStat]
    cpu_avg_percent: Optional[float] = None
    cpu_max_percent: Optional[float] = None
    metadata: Dict[str, str | int | float | None] = field(default_factory=dict)


def load_balance_metrics(worker_stats: Iterable[WorkerStat]) -> Dict[str, float]:
    stats = list(worker_stats)
    times = [s.processing_time_sec for s in stats if s.documents > 0]
    docs = [s.documents for s in stats if s.documents > 0]
    if not times:
        return {
            "worker_time_max_sec": 0.0,
            "worker_time_mean_sec": 0.0,
            "imbalance_ratio": 0.0,
            "time_cv": 0.0,
            "doc_imbalance_ratio": 0.0,
        }

    mean_time = statistics.mean(times)
    max_time = max(times)
    time_cv = (statistics.pstdev(times) / mean_time) if mean_time > 0 and len(times) > 1 else 0.0
    mean_docs = statistics.mean(docs) if docs else 0.0
    doc_imbalance_ratio = (max(docs) / mean_docs) if mean_docs else 0.0
    return {
        "worker_time_max_sec": max_time,
        "worker_time_mean_sec": mean_time,
        "imbalance_ratio": (max_time / mean_time) if mean_time > 0 else 0.0,
        "time_cv": time_cv,
        "doc_imbalance_ratio": doc_imbalance_ratio,
    }


class CPUSampler:
    """Background CPU sampler using psutil when available."""

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.samples: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if psutil is None:
            return
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert psutil is not None
        while not self._stop.is_set():
            self.samples.append(float(psutil.cpu_percent(interval=self.interval)))

    def stop(self) -> tuple[Optional[float], Optional[float]]:
        if psutil is None:
            return None, None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval * 2)
        if not self.samples:
            return None, None
        return statistics.mean(self.samples), max(self.samples)


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start
