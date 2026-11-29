from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from benchmark_shared.benchmark_core import load_benchmark_data, run_cross_validated_thresholding, tokenize


DATASET_ROOT = Path("E:/blue_bird/download_data") / "理论测试集"
OUTPUT_DIR = Path("E:/blue_bird/download_data/code") / "bm25" / "outputs"


def bm25_scores(queries: list[str], docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    tokenized_docs = [tokenize(d) for d in docs]
    doc_lens = np.array([len(d) for d in tokenized_docs], dtype=float)
    avgdl = float(doc_lens.mean()) if len(doc_lens) else 0.0
    df = Counter()
    for doc in tokenized_docs:
        df.update(set(doc))
    n_docs = len(tokenized_docs)
    idf = {term: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
    doc_tf = [Counter(doc) for doc in tokenized_docs]

    scores = np.zeros((len(queries), n_docs), dtype=float)
    for i, query in enumerate(queries):
        q_terms = tokenize(query)
        for j, tf in enumerate(doc_tf):
            score = 0.0
            dl = doc_lens[j] if doc_lens[j] > 0 else 1.0
            for term in q_terms:
                if term not in tf:
                    continue
                freq = tf[term]
                denom = freq + k1 * (1 - b + b * dl / avgdl)
                score += idf.get(term, 0.0) * (freq * (k1 + 1)) / denom
            scores[i, j] = score
    return scores


def main() -> None:
    data = load_benchmark_data(DATASET_ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scores = bm25_scores(data.gold["text"].tolist(), data.candidates["candidate_text"].tolist())
    np.save(OUTPUT_DIR / "scores.npy", scores)
    _, summary = run_cross_validated_thresholding("bm25", scores, data, OUTPUT_DIR)
    print(summary["metrics"])


if __name__ == "__main__":
    main()
