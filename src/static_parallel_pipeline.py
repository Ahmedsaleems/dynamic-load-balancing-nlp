"""Static partitioned multiprocessing baseline."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from typing import List, Sequence, Tuple

from .metrics import CPUSampler, PipelineResult, WorkerStat
from .preprocessing import preprocess_batch
from .utils import split_static


def _process_partition(args: Tuple[int, List[str]]):
    worker_id, texts = args
    start = time.perf_counter()
    outputs = preprocess_batch(texts)
    elapsed = time.perf_counter() - start
    stat = WorkerStat(
        worker_id=worker_id,
        documents=len(texts),
        chunks=1 if texts else 0,
        chars=sum(len(t) for t in texts),
        processing_time_sec=elapsed,
    )
    return worker_id, outputs, stat


def run_static_parallel(texts: Sequence[str], workers: int) -> PipelineResult:
    if workers <= 0:
        raise ValueError("workers must be positive")
    partitions = split_static(texts, workers)

    sampler = CPUSampler()
    sampler.start()
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_process_partition, partitions))
    elapsed = time.perf_counter() - start
    cpu_avg, cpu_max = sampler.stop()

    # Preserve corpus order by worker partition id.
    results.sort(key=lambda x: x[0])
    outputs: List[str] = []
    stats: List[WorkerStat] = []
    for _, part_outputs, stat in results:
        outputs.extend(part_outputs)
        stats.append(stat)

    return PipelineResult(
        strategy="static_parallel",
        outputs=outputs,
        runtime_sec=elapsed,
        worker_stats=stats,
        cpu_avg_percent=cpu_avg,
        cpu_max_percent=cpu_max,
        metadata={"workers": workers},
    )
