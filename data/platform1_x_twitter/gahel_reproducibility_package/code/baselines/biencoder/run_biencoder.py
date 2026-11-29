from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.append(str(Path(__file__).resolve().parents[1]))
from benchmark_shared.benchmark_core import load_benchmark_data, run_cross_validated_thresholding


DATASET_ROOT = Path("E:/blue_bird/download_data") / "理论测试集"
OUTPUT_DIR = Path("E:/blue_bird/download_data/code") / "biencoder" / "outputs"
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def main() -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_data(DATASET_ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    queries = ["Represent this sentence for searching relevant event cards: " + t for t in data.gold["text"].tolist()]
    docs = data.candidates["candidate_text"].tolist()
    q_emb = model.encode(queries, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    d_emb = model.encode(docs, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    scores = np.asarray(q_emb) @ np.asarray(d_emb).T
    np.save(OUTPUT_DIR / "scores.npy", scores)
    _, summary = run_cross_validated_thresholding(MODEL_NAME, scores, data, OUTPUT_DIR)
    print(summary["metrics"])


if __name__ == "__main__":
    main()
