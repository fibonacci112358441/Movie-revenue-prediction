# Movie Market Analysis, Revenue Prediction & Rating Classification

An end-to-end data analytics and machine learning portfolio project that examines historical movie performance, estimates reported revenue, and classifies movies into High, Medium and Low rating categories. The project combines data quality assessment, feature engineering, predictive modeling, model diagnostics and an interactive Tableau dashboard.

> **Dataset:** 16,004 training movies · 2,287 supplied-test movies · 27 original columns. All experiments use the original dataset; no external datasets are added.

## Highlights

| Market analysis | Revenue regression | Rating classification |
| --- | --- | --- |
| 40.34% of training records have nonpositive budgets | Supplied-test RMSLE: **1.9048 → 1.8927** | Supplied-test Macro F1: **0.7637** |
| Median reported revenue: 3.21M | Relative RMSLE reduction: **0.63%** | Accuracy: **89.64%** |
| Median known budget: 8.00M | Budget-related and low-revenue error analysis | Macro F1 **20.14% higher** than Random Forest |

**Stack:** Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, LightGBM, Matplotlib, Jupyter Notebook and Tableau.

## 1. Interactive Tableau dashboard

[**Open Movie Market & Revenue Analysis on Tableau Public**](https://public.tableau.com/views/MovieMarketandRevenueAnalysis/MovieMarketRevenueAnalysis)

The dashboard uses the 16,004 training records to explore:

- **Annual trends:** median reported revenue and film release counts.
- **Genre performance:** median revenue by genre, together with sample sizes.
- **Budget and revenue:** comparison of median budget and revenue across 12 groups of films with known budgets.
- **Ratings and revenue:** median revenue across audience-rating bands.
- **Data quality KPIs:** movie count, median revenue and unknown-budget rate.

The market analysis uses medians to reduce sensitivity to extreme values. Films can belong to several genres, so genre counts are not additive. Recent release years may have incomplete coverage. Budget and revenue are displayed in the source dataset's monetary units.

## 2. Data preparation and modeling workflow

| Stage | Methods |
| --- | --- |
| Data quality assessment | Missing-value checks, identifier uniqueness, invalid release dates, zero budgets and extreme recorded revenues |
| Exploratory analysis | Distributions, group summaries, annual and genre comparisons, budget and audience-engagement relationships |
| Feature engineering | Date extraction; numerical log transformations; category frequencies and multi-label indicators; text features; similarity-based historical revenue features using nearest neighbors |
| Internal imputation | Gradient-boosting regression to estimate unknown budgets and release years from existing metadata; retain missingness indicators and original source values |
| Revenue regression | XGBoost and LightGBM-based ensemble, budget-specific models, low-revenue hurdle models, stacking, TF-IDF and out-of-fold residual correction |
| Rating classification | Random Forest, XGBoost, LightGBM, probability-based soft voting and class-specific decision weights |
| Evaluation | RMSLE for regression; accuracy, Macro F1, precision, recall and confusion matrices for classification |
| Interpretation | Group-level error diagnosis, representative XGBoost feature gain and Tableau dashboard outputs |

The original training data is split into fitting and validation subsets (80/20, stratified by rating). Exploratory regression experiments use seeds 42 and 137. Learned transformations and out-of-fold residual models use fitting data rather than outer validation targets. Final configurations are fixed from validation results before scoring their predictions on the supplied test labels.

## 3. Revenue prediction

### Data quality and error diagnosis

- **6,456 (40.34%)** training movies have nonpositive recorded budgets; these are treated as unknown-budget candidates, not necessarily zero-cost productions.
- **270 (1.69%)** training movies have recorded revenue of 100 or less. These records are retained rather than deleted or relabeled.
- In the seed-42 original validation experiment, the zero-budget group RMSLE was **2.2401**, compared with **1.4372** for the known-budget group. Zero-budget records contributed approximately 62.18% of total squared log error.

![Prediction error by budget status and revenue range](figures/baseline_error_analysis.png)

### Validation and model selection

The imputation-plus-residual configuration was selected from the exploratory validation comparisons. Additional hurdle and probability-calibration experiments were retained for analysis rather than assumed to improve the model.

| Model | Seed 42 RMSLE | Seed 137 RMSLE |
| --- | ---: | ---: |
| Original ensemble | 1.8048 | 1.7458 |
| Internal imputation ensemble | 1.8032 | 1.7380 |
| **Imputation + residual** | **1.7904** | **1.7318** |

![Residual and hurdle validation comparisons](figures/final_residual_calibration_comparison.png)

### Supplied-test performance

| Metric — lower is better | Original ensemble | Imputation + residual |
| --- | ---: | ---: |
| Overall RMSLE | 1.9048 | **1.8927** |
| Zero-budget subgroup RMSLE | 2.3101 | **2.3024** |
| Revenue ≤ 100 subgroup RMSLE | 7.0358 | **7.0268** |

Overall RMSLE decreased by approximately **0.63%** relative to the original ensemble. The improvement is modest, and the smallest-revenue group remains particularly difficult to predict. The exploratory RMSLE target of 1.70 was not reached.

![Final revenue regression performance on the supplied test set](figures/final_supplied_test_comparison.png)

## 4. Movie rating classification

The original rating task uses three imbalanced classes: Medium (83.45% of training records), Low (11.88%) and High (4.66%). Macro F1 evaluates the classes equally, providing a more informative comparison than accuracy alone.

Random Forest is the baseline classifier. XGBoost and LightGBM predictions are combined using equal-weight soft voting. The final decision applies fixed class-specific weights to the combined probabilities before choosing the predicted class: High = 1.80, Low = 1.35, Medium = 1.00.

### Validation performance

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Random Forest | 0.8903 | 0.6722 |
| XGBoost | 0.8982 | 0.7510 |
| LightGBM | 0.9013 | 0.7544 |
| Soft Voting | **0.9022** | 0.7558 |
| **Weighted Soft Voting** | 0.9000 | **0.7701** |

![Classification validation comparison by Macro F1](figures/classification_comparison.png)

The weighted decision rule improves validation recall for High from **59.1% to 69.8%** and for Low from **58.8% to 65.9%**, at the cost of a small decrease in overall accuracy relative to unweighted soft voting.

![Row-normalized validation confusion matrices for soft voting and weighted soft voting](figures/rating_confusion_matrix.png)

### Supplied-test performance

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Random Forest | 0.8846 | 0.6357 |
| XGBoost | **0.8977** | 0.7418 |
| LightGBM | 0.8955 | 0.7429 |
| Soft Voting | 0.8964 | 0.7415 |
| **Weighted Soft Voting** | 0.8964 | **0.7637** |

The selected classifier achieves **89.64% accuracy** and **0.7637 Macro F1** on the supplied test set. Macro F1 is approximately **20.14%** higher than the Random Forest baseline and **2.80%** higher than the strongest standalone classifier (LightGBM) in this comparison.

## 5. Feature importance and business insights

Representative XGBoost regression and classification models were used to compare normalized split gain across their input features.

![Revenue and rating feature importance comparison](figures/feature_importance.png)

- **Revenue prediction:** recorded budget, log budget and audience vote counts are prominent predictive features. The missing-budget error analysis supports prioritizing budget data quality.
- **Rating classification:** average audience ratings, smoothed ratings, vote counts and genre indicators are useful in distinguishing the rating classes.
- **Model limitations:** gain-based importance describes model behavior, not causal effects; correlated features (such as budget and log budget) must not be treated as independent drivers.

## 6. Project structure and reproducibility

```text
Movie-revenue-prediction/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── movie_revenue_analysis.ipynb  # Regression, classification and diagnostics
│   └── movie_market_analysis.ipynb   # Market analysis and Tableau data preparation
├── figures/                          # Aggregate model visualizations
└── reports/                          # Aggregate results and Tableau data
    └── tableau_market/
```

[Revenue and rating analysis notebook](notebooks/movie_revenue_analysis.ipynb) · [Movie market analysis notebook](notebooks/movie_market_analysis.ipynb)

To reproduce the analysis in the original local project:

1. Install the packages listed in `requirements.txt`: `python -m pip install -r requirements.txt`.
2. Place the original authorized training and test files at `data/train.csv` and `data/test.csv`.
3. Make the original baseline module available at the project root, under the filename expected by the revenue notebook (`z5639905.py` or `original.py`).
4. Open the notebooks in Jupyter or VS Code and run them in order. They export aggregate reports, PNG charts and the Tableau data tables.

The portfolio notebook is a local research workflow; the original inputs and baseline module may not be available in the public repository. Without authorized copies of those files, it cannot be fully rerun from the repository alone. The results above are from the recorded execution of the updated notebook.

## 7. Limitations

- The supplied test set was examined in earlier development and is **not a new, independent blind holdout**.
- Audience ratings, popularity and vote counts may only exist after release. This is a retrospective analysis, not a validated pre-release forecasting system. If the rating label is derived from the same voting information used in the predictors, that relationship should be considered when interpreting classification performance.
- Source-data coverage, extreme recorded revenues and unknown budgets may affect representativeness and predictive reliability. Reported revenue figures are not necessarily a complete market census.
- The regression improvement is modest; classification improvements are relative to the evaluated baselines. Neither result establishes causation or guarantees performance on new datasets.
