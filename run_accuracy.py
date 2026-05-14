"""Optional downstream accuracy check using TF-IDF + Logistic Regression.

This verifies that preprocessing execution strategy does not change the NLP output.
It requires a labeled dataset such as IMDB with text and sentiment columns.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.dynamic_queue_pipeline import run_dynamic_queue
from src.sequential_pipeline import run_sequential
from src.static_parallel_pipeline import run_static_parallel
from src.utils import ensure_size, hash_outputs, load_text_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run optional sentiment accuracy check")
    parser.add_argument("--data", required=True, help="Path to labeled CSV dataset")
    parser.add_argument("--text-col", default=None, help="Text column name; auto-detected if omitted")
    parser.add_argument("--label-col", default=None, help="Label column name; auto-detected if omitted")
    parser.add_argument("--size", type=int, default=50000, help="Number of documents to use")
    parser.add_argument("--workers", type=int, default=4, help="Workers for static/dynamic preprocessing")
    parser.add_argument("--chunk-size", type=int, default=100, help="Chunk size for dynamic preprocessing")
    parser.add_argument("--output", default="results/accuracy_results.csv", help="Output CSV path")
    return parser.parse_args()


def train_and_score(texts, labels):
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels if len(set(labels)) > 1 else None
    )
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_train_vec, y_train)
    preds = clf.predict(x_test_vec)
    return accuracy_score(y_test, preds), classification_report(y_test, preds, output_dict=False)


def main() -> None:
    args = parse_args()
    texts, labels = load_text_dataset(args.data, args.text_col, args.label_col)
    if labels is None:
        raise ValueError("Accuracy check requires a label column. Pass --label-col if auto-detection fails.")

    texts, labels = ensure_size(texts, args.size, labels)

    print("Running sequential preprocessing...")
    seq = run_sequential(texts)
    baseline_hash = hash_outputs(seq.outputs)

    print("Running static parallel preprocessing...")
    static = run_static_parallel(texts, args.workers)

    print("Running dynamic queue preprocessing...")
    dynamic = run_dynamic_queue(texts, args.workers, args.chunk_size)

    rows = []
    for name, result in [("sequential", seq), ("static_parallel", static), ("dynamic_queue", dynamic)]:
        print(f"Training classifier for {name} outputs...")
        accuracy, report = train_and_score(result.outputs, labels)
        rows.append(
            {
                "strategy": name,
                "runtime_sec": result.runtime_sec,
                "accuracy": accuracy,
                "output_hash": hash_outputs(result.outputs),
                "matches_sequential_output": hash_outputs(result.outputs) == baseline_hash,
            }
        )
        print(f"\n{name} accuracy: {accuracy:.4f}")
        print(report)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Saved accuracy results: {output_path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
