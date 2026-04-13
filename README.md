# Data Versioning Project

Course project for **Assignment 1: Data Versioning**, covering:

- **Part A**: data versioning with **DVC** and **Git-LFS**, model comparison across dataset versions, and **differential privacy** with Opacus
- **Part B**: descriptive reporting analysis and **data lineage** with **dbt + DuckDB**

This repository is organized as a clean showcase version of the project so the main workflow, results, and deliverables are easy to review without large raw datasets or local development clutter.

## Project Highlights

- Built two dataset versions from the CrossFit athletes dataset: a raw-style `v1` and a cleaned `v2`
- Demonstrated the same training code running against different data versions using both **DVC** and **Git-LFS**
- Compared baseline model performance between `v1` and `v2`
- Trained a **differentially private** model with Opacus and measured the privacy budget `(epsilon, delta)`
- Built a **dbt-based reporting pipeline** for Part B and produced a lineage diagram showing source -> transform -> report

## Key Results

### Part A: v1 vs v2

- **RF on v1**: `RMSE = 287,424.58`, `MAE = 3,814.11`, `R² = -0.0008`
- **RF on v2**: `RMSE = 146.40`, `MAE = 112.48`, `R² = 0.7244`

This shows that **data quality was the main driver of performance**. Cleaning the dataset dramatically improved the usefulness of the model.

![v1 vs v2 model comparison](reports/figures/compare_v1_v2_rf.png)

### Part A: Differential Privacy on v2

- **Non-DP MLP**: `RMSE = 145.51`, `MAE = 111.29`, `R² = 0.7278`
- **DP MLP**: `RMSE = 147.63`, `MAE = 113.04`, `R² = 0.7198`
- **Privacy budget**: `epsilon = 2.2780`, `delta = 1e-5`

This shows that privacy protection introduced only a small drop in performance on the cleaned dataset.

![DP vs non-DP comparison](reports/figures/dp_comparison_v2_dp.png)

### Part B: Reporting and Lineage

Part B uses a dbt workflow to transform the cleaned athletes dataset into reporting marts for descriptive analysis.

Main descriptive findings:

- The region with the highest average `total_lift` was **South Central**
- The strongest age/gender segment was **Male athletes aged 25-29**
- Athletes with a **professional sports background** had the highest average `total_lift`

The lineage diagram below shows how the reporting outputs are derived from the source data through an explicit transformation layer.

![Part B lineage diagram](partb/reports/figures/partb_lineage_diagram.png)

## Repository Guide

If you want the fastest review path, start with these files:

1. [main.py](main.py)
2. [notebooks/demo_dvc.ipynb](notebooks/demo_dvc.ipynb)
3. [notebooks/demo_gitlfs.ipynb](notebooks/demo_gitlfs.ipynb)
4. [reports/figures/compare_v1_v2_rf.png](reports/figures/compare_v1_v2_rf.png)
5. [reports/figures/dp_comparison_v2_dp.png](reports/figures/dp_comparison_v2_dp.png)
6. [partb/reports/partb_slide_content.html](partb/reports/partb_slide_content.html)
7. [partb/reports/figures/partb_lineage_diagram.png](partb/reports/figures/partb_lineage_diagram.png)

## Repository Structure

```text
data-versioning-project/
├── main.py
├── src/
├── notebooks/
├── reports/
│   ├── figures/
│   └── metrics/
└── partb/
    ├── README.md
    ├── dbt_project/
    ├── dbt_profiles/
    ├── scripts/
    └── reports/
```

### Part A files

- `main.py`: main training entry point
- `src/data_prep.py`: v1/v2 data preparation and feature logic
- `src/train.py`: Random Forest training
- `src/train_dp.py`: Opacus DP and non-DP MLP training
- `src/evaluate.py`: metrics and plots
- `notebooks/eda_v1.ipynb`: EDA for dataset version 1
- `notebooks/eda_v2.ipynb`: EDA for dataset version 2
- `notebooks/demo_dvc.ipynb`: DVC workflow demonstration
- `notebooks/demo_gitlfs.ipynb`: Git-LFS workflow demonstration

### Part B files

- `partb/dbt_project/models/staging/stg_athletes_v2.sql`: staging transformation
- `partb/dbt_project/models/marts/rpt_age_band_summary.sql`: age-band report table
- `partb/dbt_project/models/marts/rpt_region_summary.sql`: region report table
- `partb/dbt_project/models/marts/rpt_background_summary.sql`: training-background report table
- `partb/scripts/generate_partb_assets.py`: generates Part B figures and insights
- `partb/reports/`: Part B outputs, including charts, insights, and slide-ready HTML

## How To Run

### Part A

From the repository root:

```bash
python main.py --prepare
python main.py --data data/processed/v1/data.csv --label v1
python main.py --data data/processed/v2/data.csv --label v2
python main.py --data data/processed/v2/data.csv --label v2_dp --dp
```

Note: the large datasets are intentionally not included in this GitHub showcase version. The commands above assume the same dataset files provided in the course assignment.

### Part B

From the repository root:

```bash
cd partb/dbt_project
dbt seed --profiles-dir ../dbt_profiles
dbt run --profiles-dir ../dbt_profiles
dbt docs generate --profiles-dir ../dbt_profiles
cd ..
/opt/anaconda3/bin/python3.13 scripts/generate_partb_assets.py
```

## Why Some Files Are Omitted

This repository does **not** include the raw and processed CSV datasets, local versioning repositories, or virtual environment files.

Those files were omitted because:

- the original dataset was provided in the course materials
- the datasets are large and not needed to inspect the code and saved results
- the goal of this repository is to showcase the project structure, outputs, and methods clearly

## Notes

- The notebooks and saved figures are the easiest way to review the project without rerunning everything.
- The Part B HTML preview is especially useful for quickly reviewing the descriptive analytics and lineage deliverables.
