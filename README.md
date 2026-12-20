# Movie Revenue Prediction & Error Analysis

An end-to-end retrospective movie revenue prediction project focused on data quality, feature engineering, ensemble learning, and model diagnostics. The objective is to estimate reported movie revenue from available film metadata and understand where prediction models are least reliable.

## Project overview

- **Data:** 16,004 training movies and 2,287 supplied-test movies, using the original movie dataset only.
- **Problem:** Revenue regression on highly skewed, heterogeneous movie records.
- **Tools:** Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, SciPy, Matplotlib and Jupyter.
- **Evaluation:** Root Mean Squared Logarithmic Error (RMSLE); lower values indicate better performance.

## Interactive Tableau Dashboard

[View Movie Market & Revenue Analysis Dashboard](https://public.tableau.com/views/MovieMarketandRevenueAnalysis/MovieMarketRevenueAnalysis)

The dashboard visualizes 16,004 movie records,
covering annual revenue trends, release volume,
genre performance, budget-revenue relationships,
rating-revenue relationships and data quality indicators.

## Key findings

- 6,456 of the training records (40.34%) have a recorded budget of zero. These values are treated as candidates for unknown budgets, rather than automatically interpreted as genuine zero-cost productions.
- 270 training movies (1.69%) have recorded revenue of 100 or less, forming a small but particularly difficult prediction subgroup.
- Internal budget and release-year imputation, missingness indicators and residual correction improved overall RMSLE in the reference validation experiments.
- Very-low-revenue cases remained difficult after optimization. No extreme revenue labels were deleted or rewritten to improve the metric.

## Analytical workflow

| Stage | Approach |
| --- | --- |
| Data quality | Check missingness, zero budgets, release information, identifier uniqueness and target distribution. |
| Feature engineering | Transform numerical variables; construct categorical, text and related-movie features; estimate missing budget and year from existing metadata. |
| Baseline | Train a LightGBM/XGBoost-based revenue ensemble on log-transformed revenue. |
| Validation | Compare models on two 80/20 training-data splits (seeds 42 and 137); use out-of-fold predictions to train residual and ensemble models. |
| Error diagnosis | Compare RMSLE by recorded budget status and actual revenue range, including extreme low-revenue cases. |
| Optimization | Evaluate multi-stage hurdle models, stacking, categorical enhancement, TF-IDF residual modeling, internal imputation and probability calibration. |
| Final evaluation | Freeze the imputation-plus-residual candidate, retrain using all training records, and assess the supplied test file. |

## Model performance

The final model was selected using training-data validation experiments rather than by selecting the lowest supplied-test score. The following results are from a reference full-data execution of the frozen configuration (rounded to four decimals).

| Supplied-test metric | Original ensemble | Imputation + residual |
| --- | ---: | ---: |
| Overall RMSLE | 1.9065 | **1.8974** |
| Zero-budget subgroup RMSLE | 2.3157 | **2.3076** |
| Revenue ≤ 100 subgroup RMSLE | **7.0206** | 7.0806 |

The overall supplied-test RMSLE decreased by approximately **0.47%** relative to the original ensemble. The very-low-revenue subgroup did not improve. The exploratory target of 1.70 was not reached.

![Final supplied-test comparison](figures/final_supplied_test_comparison.png)

## Model diagnostics

### Error concentration by budget status and revenue range

![Baseline error analysis](figures/baseline_error_analysis.png)

### Effect of internal feature imputation

![Internal imputation comparison](figures/ensemble_internal_imputation.png)

### Validation experiments

![Model comparison](figures/model_comparison.png)

![Residual and hurdle comparison](figures/final_residual_calibration_comparison.png)

Additional figures include [low-revenue error comparisons](figures/low_revenue_error_comparison.png) and [probability calibration diagnostics](figures/tiny_probability_calibration.png).

## Project structure

```text
Movie-revenue-prediction/
├── README.md
├── requirements.txt
├── figures/              # Aggregate visualizations
├── reports/              # Aggregate evaluation tables
└── notebooks/            # Analysis notebook (local research workflow)
```

Selected reports:

- [Data quality audit](reports/internal_data_quality_audit.csv)
- [Budget group error](reports/baseline_budget_error.csv)
- [Revenue group error](reports/baseline_revenue_error.csv)
- [Model performance](reports/model_performance.csv)
- [Imputation comparison](reports/ensemble_imputation_scores.csv)
- [Residual and hurdle comparison](reports/final_residual_calibration_scores.csv)
- [Final supplied-test performance](reports/final_supplied_test_performance.csv)

## Local execution

The consolidated analysis notebook is designed to run from the original local project with the supplied training and test CSV files and the local baseline Python module. Install the dependencies in a Python environment and execute the notebook in VS Code or Jupyter. The notebook exports aggregate tables and PNG visualizations to the folders above. The necessary local inputs are not included in this portfolio workflow description; numerical results may vary across library versions.

## Limitations and implications

- The supplied test set had already been examined during earlier development; its score must not be interpreted as an independent, previously unseen benchmark.
- This is retrospective modeling. Some available metadata may not exist before a movie is released, so results should not be presented as a validated pre-release forecasting system.
- Extremely low recorded revenues and unknown budgets may reflect reporting or data-quality issues. Further investigation is necessary to determine their causes.
- Results indicate only modest improvement in the overall regression metric; model uncertainty remains significant for the most difficult revenue groups.
