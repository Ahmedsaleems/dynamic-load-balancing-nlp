"""Run preprocessing performance experiments.

Example:
    python run_experiments.py --data data/sample_text.csv --text-col review --label-col sentiment \
        --sizes 100 500 --workers 1 2 4 --chunk-sizes 10 50 --repeats 2
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from typing import List

import pandas as pd

from src.analysis import build_summary, generate_graphs
from src.dynamic_queue_pipeline import run_dynamic_queue
from src.metrics import load_balance_metrics
from src.sequential_pipeline import run_sequential
from src.static_parallel_pipeline import run_static_parallel
from src.utils import ensure_size, hash_outputs, load_text_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PDC NLP preprocessing experiments")
    parser.add_argument("--data", required=True, help="Path to CSV dataset")
    parser.add_argument("--text-col", default=None, help="Text column name; auto-detected if omitted")
    parser.add_argument("--label-col", default=None, help="Optional label column name")
    parser.add_argument("--sizes", nargs="+", type=int, default=[10000, 25000, 50000], help="Dataset sizes to test")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4], help="Worker counts to test")
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[10, 50, 100, 250], help="Dynamic queue chunk sizes")
    parser.add_argument("--repeats", type=int, default=3, help="Number of repeated runs per configuration")
    parser.add_argument("--output-dir", default="results", help="Directory for CSV results and graphs")
    parser.add_argument("--skip-graphs", action="store_true", help="Skip graph generation")
    return parser.parse_args()


def result_row(
    *,
    dataset_size: int,
    repeat: int,
    strategy: str,
    workers: int,
    chunk_size,
    result,
    baseline_hash: str,
):
    lb = load_balance_metrics(result.worker_stats)
    return {
        "dataset_size": dataset_size,
        "repeat": repeat,
        "strategy": strategy,
        "workers": workers,
        "chunk_size": chunk_size,
        "runtime_sec": result.runtime_sec,
        "cpu_avg_percent": result.cpu_avg_percent,
        "cpu_max_percent": result.cpu_max_percent,
        "output_hash": hash_outputs(result.outputs),
        "is_correct": hash_outputs(result.outputs) == baseline_hash,
        "worker_stats_json": json.dumps([s.to_dict() for s in result.worker_stats]),
        **lb,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "graphs").mkdir(parents=True, exist_ok=True)

    texts, labels = load_text_dataset(args.data, args.text_col, args.label_col)
    rows: List[dict] = []

    for dataset_size in args.sizes:
        subset_texts, _ = ensure_size(texts, dataset_size, labels)
        print(f"\n=== Dataset size: {dataset_size} documents ===")

        for repeat in range(1, args.repeats + 1):
            print(f"\nRepeat {repeat}/{args.repeats}")

            print("  Running sequential baseline...")
            seq_result = run_sequential(subset_texts)
            baseline_hash = hash_outputs(seq_result.outputs)
            rows.append(
                result_row(
                    dataset_size=dataset_size,
                    repeat=repeat,
                    strategy="sequential",
                    workers=1,
                    chunk_size=0,
                    result=seq_result,
                    baseline_hash=baseline_hash,
                )
            )

            for workers in args.workers:
                if workers < 1:
                    continue
                print(f"  Running static parallel: workers={workers}...")
                static_result = run_static_parallel(subset_texts, workers)
                rows.append(
                    result_row(
                        dataset_size=dataset_size,
                        repeat=repeat,
                        strategy="static_parallel",
                        workers=workers,
                        chunk_size=0,
                        result=static_result,
                        baseline_hash=baseline_hash,
                    )
                )

                for chunk_size in args.chunk_sizes:
                    print(f"  Running dynamic queue: workers={workers}, chunk_size={chunk_size}...")
                    dyn_result = run_dynamic_queue(subset_texts, workers, chunk_size)
                    rows.append(
                        result_row(
                            dataset_size=dataset_size,
                            repeat=repeat,
                            strategy="dynamic_queue",
                            workers=workers,
                            chunk_size=chunk_size,
                            result=dyn_result,
                            baseline_hash=baseline_hash,
                        )
                    )

            raw_path = output_dir / "raw_results.csv"
            pd.DataFrame(rows).to_csv(raw_path, index=False)
            print(f"  Saved intermediate raw results: {raw_path}")

    raw_path = output_dir / "raw_results.csv"
    summary_path = output_dir / "summary_results.csv"
    build_summary(str(raw_path), str(summary_path))
    if not args.skip_graphs:
        generate_graphs(str(summary_path), str(output_dir / "graphs"))
    print(f"\nSaved raw results: {raw_path}")
    print(f"Saved summary results: {summary_path}")
    if not args.skip_graphs:
        print(f"Saved graphs in: {output_dir / 'graphs'}")


if __name__ == "__main__":
    # Required for Windows multiprocessing safety.
    mp.freeze_support()
    main()
