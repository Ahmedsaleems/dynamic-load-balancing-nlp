"""Sequential preprocessing baseline."""

from __future__ import annotations

import time
from typing import Sequence

from .metrics import CPUSampler, PipelineResult, WorkerStat
from .preprocessing import preprocess_batch


def run_sequential(texts: Sequence[str]) -> PipelineResult:
    sampler = CPUSampler()
    sampler.start()
    start = time.perf_counter()
    outputs = preprocess_batch(texts)
    elapsed = time.perf_counter() - start
    cpu_avg, cpu_max = sampler.stop()

    stat = WorkerStat(
        worker_id=0,
        documents=len(texts),
        chunks=1,
        chars=sum(len(t) for t in texts),
        processing_time_sec=elapsed,
    )
    return PipelineResult(
        strategy="sequential",
        outputs=outputs,
        runtime_sec=elapsed,
        worker_stats=[stat],
        cpu_avg_percent=cpu_avg,
        cpu_max_percent=cpu_max,
    )
