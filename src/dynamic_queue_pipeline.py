"""Dynamic queue-based multiprocessing pipeline."""

from __future__ import annotations

import multiprocessing as mp
import time
from typing import Dict, List, Sequence, Tuple

from .metrics import CPUSampler, PipelineResult, WorkerStat
from .preprocessing import preprocess_batch
from .utils import make_chunks

_SENTINEL = None


def _dynamic_worker(worker_id: int, task_queue: mp.Queue, output_queue: mp.Queue) -> None:
    total_docs = 0
    total_chunks = 0
    total_chars = 0
    total_processing_time = 0.0

    while True:
        item = task_queue.get()
        if item is _SENTINEL:
            break
        chunk_id, texts = item
        start = time.perf_counter()
        outputs = preprocess_batch(texts)
        elapsed = time.perf_counter() - start

        total_docs += len(texts)
        total_chunks += 1
        total_chars += sum(len(t) for t in texts)
        total_processing_time += elapsed
        output_queue.put((chunk_id, outputs, worker_id, len(texts), sum(len(t) for t in texts), elapsed))

    output_queue.put(("__worker_done__", worker_id, total_docs, total_chunks, total_chars, total_processing_time))


def run_dynamic_queue(texts: Sequence[str], workers: int, chunk_size: int) -> PipelineResult:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    chunks = make_chunks(texts, chunk_size)
    task_queue: mp.Queue = mp.Queue(maxsize=max(workers * 4, 8))
    output_queue: mp.Queue = mp.Queue()

    processes = [mp.Process(target=_dynamic_worker, args=(wid, task_queue, output_queue)) for wid in range(workers)]

    sampler = CPUSampler()
    sampler.start()
    start = time.perf_counter()

    for p in processes:
        p.start()

    for chunk in chunks:
        task_queue.put(chunk)
    for _ in processes:
        task_queue.put(_SENTINEL)

    chunk_outputs: Dict[int, List[str]] = {}
    worker_stats: Dict[int, WorkerStat] = {}
    finished_workers = 0
    expected_chunks = len(chunks)
    received_chunks = 0

    while finished_workers < workers or received_chunks < expected_chunks:
        result = output_queue.get()
        if result[0] == "__worker_done__":
            _, worker_id, docs, n_chunks, chars, proc_time = result
            worker_stats[int(worker_id)] = WorkerStat(
                worker_id=int(worker_id),
                documents=int(docs),
                chunks=int(n_chunks),
                chars=int(chars),
                processing_time_sec=float(proc_time),
            )
            finished_workers += 1
        else:
            chunk_id, outputs, worker_id, docs, chars, proc_time = result
            chunk_outputs[int(chunk_id)] = outputs
            received_chunks += 1

    for p in processes:
        p.join()

    elapsed = time.perf_counter() - start
    cpu_avg, cpu_max = sampler.stop()

    outputs: List[str] = []
    for chunk_id in range(len(chunks)):
        outputs.extend(chunk_outputs[chunk_id])

    stats = [worker_stats.get(wid, WorkerStat(worker_id=wid)) for wid in range(workers)]
    return PipelineResult(
        strategy="dynamic_queue",
        outputs=outputs,
        runtime_sec=elapsed,
        worker_stats=stats,
        cpu_avg_percent=cpu_avg,
        cpu_max_percent=cpu_max,
        metadata={"workers": workers, "chunk_size": chunk_size},
    )
