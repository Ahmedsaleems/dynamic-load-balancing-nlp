# Adaptive Parallel Text Preprocessing Pipeline

This project evaluates sequential, static parallel, and dynamic queue-based
execution strategies for large-scale NLP text preprocessing.

The central research question is whether dynamic runtime scheduling improves
runtime and workload balance compared with static partitioning when document
lengths vary across a corpus.

## Highlights

- Deterministic NLP preprocessing pipeline with tokenization, stopword removal,
  and lightweight rule-based lemmatization.
- Three comparable execution strategies:
  - Sequential baseline
  - Static multiprocessing with equal partitioning
  - Dynamic queue-based multiprocessing with configurable chunk sizes
- Runtime, speedup, CPU utilization, correctness, and load-balance metrics.
- Optional downstream sentiment accuracy check using TF-IDF and Logistic
  Regression.

## Repository Structure

```text
pdc_nlp_parallel_preprocessing/
|-- data/
|   |-- README.md
|   `-- sample_text.csv
|-- docs/
|   `-- PDC_Final_Research_Paper.pdf
|-- results/
|   |-- README.md
|   `-- graphs/
|-- src/
|   |-- analysis.py
|   |-- dynamic_queue_pipeline.py
|   |-- metrics.py
|   |-- preprocessing.py
|   |-- sequential_pipeline.py
|   |-- static_parallel_pipeline.py
|   `-- utils.py
|-- run_accuracy.py
|-- run_experiments.py
|-- requirements.txt
|-- LICENSE
`-- README.md
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The repository includes `data/sample_text.csv` for quick smoke tests.

For the full experiment, use an IMDB movie reviews CSV or another labeled text
dataset with this shape:

```text
review,sentiment
```

Place the full dataset at:

```text
data/imdb_dataset.csv
```

The full dataset is ignored by Git so the repository stays lightweight and avoids
redistribution issues.

## Quick Smoke Test

```bash
python run_experiments.py --data data/sample_text.csv --text-col review --label-col sentiment --sizes 12 --workers 1 2 --chunk-sizes 3 6 --repeats 1 --skip-graphs
```

Expected outputs:

```text
results/raw_results.csv
results/summary_results.csv
```

## Full Performance Experiment

```bash
python run_experiments.py --data data/imdb_dataset.csv --text-col review --label-col sentiment --sizes 10000 25000 50000 --workers 1 2 4 --chunk-sizes 10 50 100 250 --repeats 3
```

Generated outputs:

```text
results/raw_results.csv
results/summary_results.csv
results/graphs/*.png
```

## Optional Accuracy Check

This check confirms that changing the execution strategy does not change the
preprocessed NLP output. It trains a simple TF-IDF and Logistic Regression
sentiment classifier on each strategy's output.

```bash
python run_accuracy.py --data data/imdb_dataset.csv --text-col review --label-col sentiment --size 50000 --workers 4 --chunk-size 100
```

Generated output:

```text
results/accuracy_results.csv
```

## Metrics

The experiment records:

- Runtime
- Speedup
- Parallel efficiency
- CPU utilization
- Per-worker processing time
- Per-worker document count
- Load imbalance ratio
- Coefficient of variation of worker processing times
- Functional correctness by comparing output hashes

Main formulas:

```text
Speedup = T_sequential / T_parallel
Efficiency = Speedup / Number_of_Workers
Imbalance Ratio = Max_Worker_Time / Mean_Worker_Time
Time CV = Std_Worker_Time / Mean_Worker_Time
```

## Methodology Notes

The preprocessing implementation avoids external NLTK or spaCy model downloads.
It uses deterministic regex tokenization, a built-in stopword list, and a
lightweight rule-based lemmatization approximation. This keeps the experiment
reproducible and focused on the parallel processing question rather than
linguistic model quality.

The dynamic strategy uses a multiprocessing queue so workers request new chunks
as soon as they finish their current work. This is intended to reduce idle time
when documents have uneven lengths or preprocessing costs.

## Research Paper

The final report is available at:

```text
docs/PDC_Final_Research_Paper.pdf
```

## License

This project is released under the MIT License. See `LICENSE` for details.
