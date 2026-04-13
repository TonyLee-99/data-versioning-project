# Part B

This folder contains a complete Part B workflow for descriptive reporting analysis using the cleaned athletes dataset and a dbt-based lineage pipeline.

## What is inside

- `dbt_project/`: dbt project using DuckDB
- `dbt_profiles/`: local dbt profile for this project
- `scripts/`: asset-generation scripts for charts and lineage image
- `reports/`: slide-ready figures and written insights

## Workflow

1. `dbt seed` loads the cleaned CSV into DuckDB.
2. `dbt run` builds a staging model and reporting marts.
3. `dbt docs generate` produces dbt metadata.
4. `scripts/generate_partb_assets.py` reads the built tables and generates charts, insights, and a lineage diagram.

## Dataset choice

Part B uses `data/processed/v2/data.csv`, the cleaned CrossFit athletes dataset, because it is already suitable for descriptive analytics and allows the lineage diagram to focus on reporting transformations rather than predictive modeling.
