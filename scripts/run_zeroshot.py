"""Transfer a source-trained survival model to an unseen hospital."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecotraj import (
    EcoTrajFeaturizer,
    load_demo_cohort,
    EcoTrajKernelCox,
    align_shared_markers,
    eval_survival_stats,
)


def blocks(features):
    return [features[key] for key in ("phi_1", "phi_2", "phi_3")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/metabric_demo.npz")
    parser.add_argument("--target", type=Path, default=ROOT / "data/basel_demo.npz")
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

    source, target, markers = align_shared_markers(
        load_demo_cohort(args.source), load_demo_cohort(args.target)
    )
    if not markers:
        raise ValueError("The source and target panels have no shared markers")
    train, test = source["patients"], target["patients"]
    dims = min(20, len(markers))
    encoder = EcoTrajFeaturizer(inductive_patient_norm=True, d_int=dims, d_eco=dims, **settings)
    train_blocks = blocks(encoder.fit_transform(train))
    test_blocks = blocks(encoder.transform(test))
    head = EcoTrajKernelCox(use_anchor=True, use_eb_lam_avg=True, seed=args.seed)
    head.fit(
        train_blocks,
        [p["os_time"] for p in train],
        [p["os_event"] for p in train],
        y_anchor=[p["grade"] for p in train],
    )
    risks = head.predict(test_blocks)
    summary.update(source_patients=len(train), target_patients=len(test), shared_markers=len(markers))
    summary.update(
        eval_survival_stats([p["os_time"] for p in test], [p["os_event"] for p in test], risks)
    )
    summary["order_weights"] = head.order_weights_.round(5).tolist()

    summary["runtime_s"] = round(perf_counter() - start, 2)
    print(pd.Series(summary, dtype=object).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
