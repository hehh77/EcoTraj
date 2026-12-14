# EcoTraj

*Decoding patient-level tissue remodeling and clinical trajectories*

EcoTraj is a spatial representation learning framework for patient-level trajectory inference, survival risk prediction, and clinical staging from multiplex spatial omics data.

![EcoTraj framework overview](fig1.png)

## Hardware requirements

`EcoTraj` package requires only a standard computer with enough RAM and a NVIDIA GPU to support operations. We ran the demo using the following specs:

- CPU: 32 cores, 2.60 GHz/core
- RAM: 64 GB
- GPU: NVIDIA H20

## System requirements

This tool is supported for Linux. The tool has been tested on the following system:

- CentOS Linux 8 (kernel version 5.4.119) with x86_64 architecture

## Installation

```bash
conda create -n ecotraj python=3.10 -y
conda activate ecotraj
pip install -r requirements.txt
```

### Time cost

Typical install time on a "normal" desktop computer is about 30 minutes.

## Usage

### 1. Continuous Progression and Unsupervised Trajectory

```bash
python scripts/run_progression.py --out outputs/progression.json
```

#### Time cost

Expected run time for demo on a "normal" desktop computer is about 10 minutes. This duration may vary depending on the hardware specifications and the size of the dataset.

#### Expected Output

Upon successful execution, the script prints the evaluation summary to the console and creates a JSON file at `outputs/progression.json`. The file contains the following fields:

- `ega_dc1_abs_rho` / `ega_loo_knn_rho` and `remodeling_dc1_abs_rho` / `remodeling_loo_knn_rho`: Unsupervised diffusion trajectory correlation metrics.
- `ega_oof_spearman` / `ega_oof_kendall` and `remodeling_oof_spearman` / `remodeling_oof_kendall`: Five-fold cross-validation progression metrics.
- `ega_mean_order_weights` / `remodeling_mean_order_weights`: Mean learned ecological order weights across cross-validation folds.

### 2. Overall Survival Risk Prediction

```bash
python scripts/run_survival.py --out outputs/survival.json
```

#### Time cost

Expected run time for demo on a "normal" desktop computer is about 15 minutes. This duration may vary depending on the hardware specifications and the size of the dataset.

#### Expected Output

Upon successful execution, the script prints the evaluation summary to the console and creates a JSON file at `outputs/survival.json`. The file contains the following fields:

- `cindex`: Five-fold out-of-fold Harrell's C-index.
- `hr` / `hr_ci95` / `logrank_p`: Univariate Cox hazard ratio (with 95% confidence interval) and median-split log-rank *P* value.
- `mean_order_weights`: Mean learned ecological order weights across cross-validation folds.

### 3. Multi-Class Histological Staging

```bash
python scripts/run_staging.py --out outputs/staging.json
```

#### Time cost

Expected run time for demo on a "normal" desktop computer is about 15 minutes. This duration may vary depending on the hardware specifications and the size of the dataset.

#### Expected Output

Upon successful execution, the script prints the evaluation summary to the console and creates a JSON file at `outputs/staging.json`. The file contains the following fields:

- `accuracy` / `macro_f1` / `weighted_f1` / `macro_auroc`: Five-fold out-of-fold multi-class histological staging metrics.
- `mean_order_weights`: Mean learned ecological order weights across cross-validation folds.

### 4. Cross-Hospital Zero-Shot Survival Transfer

```bash
python scripts/run_zeroshot.py --out outputs/zeroshot.json
```

#### Time cost

Expected run time for demo on a "normal" desktop computer is about 10 minutes. This duration may vary depending on the hardware specifications and the size of the dataset.

#### Expected Output

Upon successful execution, the script prints the evaluation summary to the console and creates a JSON file at `outputs/zeroshot.json`. The file contains the following fields:

- `source_patients` / `target_patients` / `shared_markers`: Cohort sizes and shared marker count between the source and target datasets.
- `cindex` / `hr` / `hr_ci95` / `logrank_p`: Zero-shot survival transfer metrics evaluated on the unseen target cohort.
- `order_weights`: Learned ecological order weights from the source hospital model.

## Data Availability

Lightweight subsampled demo datasets are provided in `data/` for rapid end-to-end verification of the core EcoTraj workflows above (progression, survival, staging, and cross-hospital zero-shot transfer); demo metrics reflect these subsampled cohorts rather than the full manuscript cohorts. All complete human spatial omics datasets analyzed in this study are publicly available from their original repositories: human maternal-fetal decidua MIBI (https://doi.org/10.6084/m9.figshare.16663465), METABRIC breast cancer IMC (https://doi.org/10.5281/zenodo.5850952), Basel and Zurich breast cancer IMC (https://doi.org/10.5281/zenodo.3518284), Sorin lung adenocarcinoma IMC (https://doi.org/10.5281/zenodo.7760826), SEA-AD Alzheimer's disease MERFISH (https://registry.opendata.aws/allen-sea-ad-atlas), Hoch metastatic melanoma IMC (https://doi.org/10.5281/zenodo.5994136), TONIC triple-negative breast cancer MIBI (https://doi.org/10.5281/zenodo.14112853), and Shiao triple-negative breast cancer CODEX (https://doi.org/10.5281/zenodo.10045066).
