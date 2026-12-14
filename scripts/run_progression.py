"""Predict gestational age and evaluate unsupervised decidual trajectories."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecotraj import (
    EcoTrajFeaturizer,
    load_demo_cohort,
    EcoTrajKernelRegressor,
    ecotraj_unsupervised_distance,
    eval_unsupervised_distance,
)
from ecotraj.metrics import safe_kendall


def rounded(value):
    return round(float(value), 4) if np.isfinite(value) else None


def blocks(features):
    return [features[key] for key in ("phi_1", "phi_2", "phi_3")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/decidua_demo.npz")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="Write the summary to a JSON file.")
    parser.add_argument(
        "--sigma-micro",
        type=float,
        default=60.0,
        help="Micro scale in pixels (60 px ≈ 23 µm at 2048 px per 800 µm).",
    )
    parser.add_argument(
        "--sigma-meso",
        type=float,
        default=180.0,
        help="Meso scale in pixels (180 px ≈ 70 µm at 2048 px per 800 µm).",
    )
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

    patients = load_demo_cohort(args.data)["patients"]
    targets = {name: np.array([p[name] for p in patients]) for name in ("ega", "remodeling")}
    predictions = {name: np.full(len(y), np.nan) for name, y in targets.items()}
    weights = {name: [] for name in targets}
    encoder = EcoTrajFeaturizer(**settings)
    distance = ecotraj_unsupervised_distance(blocks(encoder.fit_transform(patients)), [0.5, 0.35, 0.15])
    for name, y in targets.items():
        dc1, knn = eval_unsupervised_distance(distance, y)
        summary[f"{name}_dc1_abs_rho"] = rounded(dc1)
        summary[f"{name}_loo_knn_rho"] = rounded(knn)

    folds = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    for train, test in folds.split(patients):
        encoder = EcoTrajFeaturizer(**settings)
        train_blocks = blocks(encoder.fit_transform([patients[i] for i in train]))
        test_blocks = blocks(encoder.transform([patients[i] for i in test]))
        for name, y in targets.items():
            valid = np.isfinite(y[train])
            head = EcoTrajKernelRegressor(seed=args.seed)
            head.fit([x[valid] for x in train_blocks], y[train][valid])
            predictions[name][test] = head.predict(test_blocks)
            weights[name].append(head.order_weights_)
    for name, y in targets.items():
        rho = spearmanr(y, predictions[name], nan_policy="omit").statistic
        summary[f"{name}_oof_spearman"] = rounded(rho)
        summary[f"{name}_oof_kendall"] = safe_kendall(y, predictions[name])
        summary[f"{name}_mean_order_weights"] = np.mean(weights[name], axis=0).round(5).tolist()

    summary["runtime_s"] = round(perf_counter() - start, 2)
    print(pd.Series(summary, dtype=object).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
