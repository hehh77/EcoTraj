"""Predict three histological grades in held-out patients."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecotraj import (
    EcoTrajFeaturizer,
    load_demo_cohort,
    EcoTrajKernelClassifier,
    eval_classification_metrics,
)


def blocks(features):
    return [features[key] for key in ("phi_1", "phi_2", "phi_3")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/metabric_demo.npz")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="Write the summary to a JSON file.")
    parser.add_argument("--sigma-micro", type=float, default=25.0, help="Micro scale in µm.")
    parser.add_argument("--sigma-meso", type=float, default=75.0, help="Meso scale in µm.")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or auto.")
    if args.epochs < 1 or min(args.sigma_micro, args.sigma_meso) <= 0:
        parser.error("Epochs and spatial scales must be positive.")
    start = perf_counter()
    settings = dict(
        device=device,
        seed=args.seed,
        gnn_epochs=args.epochs,
        sigma_micro=args.sigma_micro,
        sigma_meso=args.sigma_meso,
    )
    summary = dict(device=device, seed=args.seed, epochs=args.epochs)

    patients = [p for p in load_demo_cohort(args.data)["patients"] if p["grade"] in (1, 2, 3)]
    grades = np.array([f"G{int(p['grade'])}" for p in patients])
    classes = np.array(["G1", "G2", "G3"])
    probabilities = np.empty((len(patients), len(classes)))
    weights = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    for train, test in folds.split(patients, grades):
        encoder = EcoTrajFeaturizer(**settings)
        train_blocks = blocks(encoder.fit_transform([patients[i] for i in train]))
        test_blocks = blocks(encoder.transform([patients[i] for i in test]))
        head = EcoTrajKernelClassifier(seed=args.seed).fit(train_blocks, grades[train])
        probabilities[test] = head.predict_proba(test_blocks)
        weights.append(head.order_weights_)
    summary.update(eval_classification_metrics(grades, probabilities, classes))
    summary["mean_order_weights"] = np.mean(weights, axis=0).round(5).tolist()

    summary["runtime_s"] = round(perf_counter() - start, 2)
    print(pd.Series(summary, dtype=object).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
