"""Result summarization and plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


def build_summary(raw_csv: str, out_csv: str) -> pd.DataFrame:
    raw = pd.read_csv(raw_csv)
    group_cols = ["dataset_size", "strategy", "workers", "chunk_size"]
    summary = (
        raw.groupby(group_cols, dropna=False)
        .agg(
            runtime_mean_sec=("runtime_sec", "mean"),
            runtime_std_sec=("runtime_sec", "std"),
            cpu_avg_percent=("cpu_avg_percent", "mean"),
            cpu_max_percent=("cpu_max_percent", "mean"),
            imbalance_ratio=("imbalance_ratio", "mean"),
            time_cv=("time_cv", "mean"),
            doc_imbalance_ratio=("doc_imbalance_ratio", "mean"),
            correct_runs=("is_correct", "sum"),
            total_runs=("is_correct", "count"),
        )
        .reset_index()
    )

    seq = summary[summary["strategy"] == "sequential"][["dataset_size", "runtime_mean_sec"]].rename(
        columns={"runtime_mean_sec": "sequential_runtime_mean_sec"}
    )
    summary = summary.merge(seq, on="dataset_size", how="left")
    summary["speedup"] = summary["sequential_runtime_mean_sec"] / summary["runtime_mean_sec"]
    summary["efficiency"] = summary["speedup"] / summary["workers"].replace(0, 1)
    summary["correctness_rate"] = summary["correct_runs"] / summary["total_runs"]
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    return summary


def _label(row) -> str:
    if row["strategy"] == "sequential":
        return "sequential"
    if row["strategy"] == "static_parallel":
        return f"static-w{int(row['workers'])}"
    return f"dynamic-w{int(row['workers'])}-c{int(row['chunk_size'])}"


def generate_graphs(summary_csv: str, output_dir: str) -> None:
    df = pd.read_csv(summary_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for size, part in df.groupby("dataset_size"):
        part = part.copy()
        part["label"] = part.apply(_label, axis=1)
        part = part.sort_values(["strategy", "workers", "chunk_size"])

        plt.figure(figsize=(12, 6))
        plt.bar(part["label"], part["runtime_mean_sec"])
        plt.xticks(rotation=75, ha="right")
        plt.ylabel("Mean runtime (seconds)")
        plt.title(f"Runtime comparison for dataset size {size}")
        plt.tight_layout()
        plt.savefig(output / f"runtime_size_{size}.png", dpi=160)
        plt.close()

        plt.figure(figsize=(12, 6))
        plt.bar(part["label"], part["speedup"])
        plt.xticks(rotation=75, ha="right")
        plt.ylabel("Speedup vs sequential")
        plt.title(f"Speedup comparison for dataset size {size}")
        plt.tight_layout()
        plt.savefig(output / f"speedup_size_{size}.png", dpi=160)
        plt.close()

        non_seq = part[part["strategy"] != "sequential"]
        if not non_seq.empty:
            plt.figure(figsize=(12, 6))
            plt.bar(non_seq["label"], non_seq["imbalance_ratio"])
            plt.xticks(rotation=75, ha="right")
            plt.ylabel("Imbalance ratio: max worker time / mean worker time")
            plt.title(f"Load imbalance comparison for dataset size {size}")
            plt.tight_layout()
            plt.savefig(output / f"imbalance_size_{size}.png", dpi=160)
            plt.close()
