from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.append(str(Path(__file__).resolve().parents[1]))
from benchmark_shared.benchmark_core import load_benchmark_data, run_cross_validated_thresholding


DATASET_ROOT = Path("E:/blue_bird/download_data") / "理论测试集"
OUTPUT_DIR = Path("E:/blue_bird/download_data/code") / "cross_encoder" / "outputs"
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


def main() -> None:
    import torch
    from sentence_transformers import CrossEncoder

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_data(DATASET_ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    model = CrossEncoder(MODEL_NAME, device=device)
    pairs = []
    for text in data.gold["text"].tolist():
        for cand in data.candidates["candidate_text"].tolist():
            pairs.append((text, cand))
    raw_scores = model.predict(pairs, batch_size=16, show_progress_bar=True)
    scores = np.asarray(raw_scores, dtype=float).reshape(len(data.gold), len(data.candidates))
    np.save(OUTPUT_DIR / "scores.npy", scores)
    _, summary = run_cross_validated_thresholding(MODEL_NAME, scores, data, OUTPUT_DIR)
    print(summary["metrics"])


if __name__ == "__main__":
    main()
