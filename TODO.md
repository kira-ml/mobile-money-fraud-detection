# TODO.md — Week 1: Foundational Baseline

**Goal:** Build the simplest working version of the fraud detection project that produces valid, comparable results across all planned models. Everything beyond this foundation is postponed.

**Timeline:** 3–5 days

**Principle:** If something can be simplified, simplify it. If something can be postponed, postpone it. The only requirement is that the evaluation is correct and the comparisons are honest.

---

## Day 1 — Project Setup and Data Loading (Completed: July 2, 2026)

### 1.1 Repository Initialization
- [x] Clone the repository locally
- [x] Create and activate a virtual environment
- [x] Install core dependencies:
  - `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `matplotlib`, `seaborn`, `jupyter`
- [x] Freeze dependencies into `requirements.txt`
- [x] Add `data/` to `.gitignore` (dataset should not be committed)

### 1.2 Data Acquisition
- [x] Download PaySim dataset from Kaggle
- [x] Place `PS_20174392719_1491204439457_log.csv` in `data/`
- [x] Verify the file loads correctly with `pd.read_csv()`
- [x] Confirm shape: ~6.3M rows, 11 columns
- [x] Confirm fraud rate: `df['isFraud'].mean()` ≈ 0.0013

### 1.3 Minimal Data Inspection
- [x] Check column names and types
- [x] Verify no missing values (PaySim is synthetic; there shouldn't be any, but check)
- [x] Confirm `step` column exists for temporal splitting (represents hours)
- [x] Identify categorical columns: `type` (transaction type)
- [x] Note `isFlaggedFraud` column—this is a naive rule in the dataset, not ground truth. Use only `isFraud` as target.

### 1.4 Create Project Structure
- [x] Create `src/` directory with empty `__init__.py`
- [x] Create `notebooks/` directory
- [x] Create `outputs/figures/` and `outputs/tables/` directories
- [x] Create `src/split.py` (temporal split function) - *pending implementation*
- [x] Create `src/evaluate.py` (evaluation functions) - *pending implementation*
- [x] Create `src/thresholds.py` (threshold optimization) - *pending implementation*

### 1.5 Data Inspection & Conversion
- [x] Created `src/inspect_csv.py` — inspects dataset structure, dtypes, nulls, unique values, memory usage, and provides Parquet conversion recommendations
- [x] Converted CSV to Parquet with optimized dtypes:
  - Optimized dtypes applied: `uint8` for step/isFraud/isFlaggedFraud, `float32` for amount/balance columns, `category` for type, `string` for nameOrig/nameDest
  - CSV size: 470.67 MB → Parquet size: 219.43 MB (53.4% space saved)
  - Conversion time: 42.69 seconds
  - Output: `D:\mobile-money-fraud-detection\data\raw\PS_20174392719_1491204439457.parquet`
- [x] Data validation layer implemented:
  - Row count verified: 6,362,620
  - All 11 columns present
  - Zero null values
  - isFraud values: only 0 and 1
  - Fraud rate: 0.1291% (8,213 cases)
  - Step range: 0 to 255
  - Post-conversion verification: rows match, columns match, sample data matches

### 1.6 Exploratory Data Analysis
- [x] Created `src/eda_raw_report.py` — comprehensive statistical analysis of raw data
- [x] Generated `outputs/eda_raw_data_report.txt` with:
  - Dataset overview (rows, columns, memory, fraud rate)
  - Column information (dtypes, nulls, unique values, samples)
  - Numeric column statistics (mean, std, quartiles, skewness, kurtosis, zero counts)
  - Categorical column distributions (transaction type breakdown)
  - Temporal analysis (step range, transactions per step)
  - Transaction type analysis (volume, fraud rate, amounts per type)
  - Amount analysis (percentiles, fraud vs non-fraud amounts)
  - Balance analysis (zero values, distributions)
  - Flagged fraud analysis (isFlaggedFraud effectiveness)
  - Correlation with fraud target
  - Key findings & observations
  - Recommendations for data cleaning/preprocessing

---

## Day 2 — Temporal Splitting and Evaluation Utilities

### 2.1 Implement Temporal Split
- [ ] Write `split_temporal(df, train_frac=0.8)` in `src/split.py`
  - Sort by `step` column
  - Split at the row index corresponding to 80% of total rows
  - Return `X_train, X_test, y_train, y_test`
  - Print split timestamps: min/max `step` in train and test
- [ ] Verify no overlap between train and test steps
- [ ] Verify fraud rate is similar in both splits (not identical, but within reasonable range)

### 2.2 Implement Evaluation Functions
- [ ] Write `compute_cost(y_true, y_pred, cost_fn=10, cost_fp=1)` in `src/evaluate.py`
  - Returns total cost and cost breakdown (FN cost, FP cost)
  - Costs in abstract ratio units
- [ ] Write `compute_prauc(y_true, y_scores)` using `sklearn.metrics.average_precision_score`
- [ ] Write `recall_at_precision(y_true, y_scores, precision_levels=[0.1, 0.3, 0.5])`
  - For each precision level, find the threshold that achieves it and compute recall
- [ ] Test each function on dummy data to confirm they work

### 2.3 Implement Threshold Optimization
- [ ] Write `find_optimal_threshold(y_true, y_scores, cost_fn=10, cost_fp=1)` in `src/thresholds.py`
  - Sweep thresholds from 0.01 to 0.99
  - Compute cost at each threshold
  - Return threshold with minimum cost
- [ ] Write `threshold_sensitivity(y_true, y_scores, cost_ratios=[1, 5, 10, 20, 50, 100])`
  - For each cost ratio, find optimal threshold
  - Return DataFrame of cost ratios and corresponding optimal thresholds

---

## Day 3 — Baseline Models

### 3.1 Prepare Data for Modeling
- [ ] Define feature columns: `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, and one-hot encoded `type`
- [ ] Define target: `isFraud`
- [ ] Apply temporal split
- [ ] One-hot encode transaction type (fit on train, transform test)
- [ ] Do NOT scale or normalize features (logistic regression can handle it; LightGBM doesn't need it)
- [ ] Do NOT do feature engineering beyond one-hot encoding

### 3.2 Baseline 1: Type-Conditional Heuristic
- [ ] Compute P99 of `amount` per `type` using training data only
- [ ] Write prediction function: flag if `amount > P99(type)` AND `type` is TRANSFER or CASH_OUT
- [ ] Generate predictions on test set
- [ ] Evaluate:
  - [ ] Total cost at 10:1 ratio
  - [ ] Precision-Recall AUC
  - [ ] Recall at precision = [0.1, 0.3, 0.5]
- [ ] Record results in a results dictionary

### 3.3 Baseline 2: Logistic Regression
- [ ] Train `sklearn.linear_model.LogisticRegression` with `class_weight='balanced'` and `max_iter=1000`
- [ ] Generate probability predictions on test set (`predict_proba`)
- [ ] Find optimal threshold at 10:1 cost ratio using `find_optimal_threshold`
- [ ] Convert probabilities to binary predictions using optimal threshold
- [ ] Evaluate:
  - [ ] Total cost at 10:1 ratio (using optimal threshold)
  - [ ] Precision-Recall AUC
  - [ ] Recall at precision = [0.1, 0.3, 0.5]
- [ ] Record results
- [ ] Print top 5 positive and negative coefficients for sanity check

---

## Day 4 — Advanced Model

### 4.1 Advanced Model 1: LightGBM (Static Split)
- [ ] Train `lightgbm.LGBMClassifier` with:
  - `scale_pos_weight = (num_negatives / num_positives)` computed from training data
  - `n_estimators=100`
  - `max_depth=6`
  - `random_state=42`
  - `verbosity=-1`
- [ ] Generate probability predictions on test set
- [ ] Find optimal threshold at 10:1 cost ratio
- [ ] Convert probabilities to binary predictions using optimal threshold
- [ ] Evaluate:
  - [ ] Total cost at 10:1 ratio
  - [ ] Precision-Recall AUC
  - [ ] Recall at precision = [0.1, 0.3, 0.5]
- [ ] Record results

### 4.2 Feature Importance Check
- [ ] Extract and plot top 10 feature importances from LightGBM
- [ ] Compare with logistic regression coefficients (same direction for key features?)
- [ ] Note any surprising or expected patterns

---

## Day 5 — Comparison, Visualization, and Documentation

### 5.1 Results Comparison Table
- [ ] Create a DataFrame comparing all three models on:
  - Cost at 10:1 ratio
  - Precision-Recall AUC
  - Recall at precision = 0.10
  - Recall at precision = 0.30
  - Recall at precision = 0.50
  - Optimal threshold at 10:1 ratio
- [ ] Save table to `outputs/tables/model_comparison.csv`

### 5.2 Threshold Sensitivity Analysis
- [ ] For the best-performing model (lowest cost), run `threshold_sensitivity` across ratios [1, 2, 5, 10, 20, 50, 100]
- [ ] Plot: cost ratio vs. optimal threshold
- [ ] Save figure to `outputs/figures/threshold_sensitivity.png`

### 5.3 Precision-Recall Curve
- [ ] Plot PR curves for all three models on the same axes
- [ ] Include baseline (random) line at fraud prevalence rate
- [ ] Label AUC-PR for each model
- [ ] Save figure to `outputs/figures/pr_curves.png`

### 5.4 Cost Comparison Bar Chart
- [ ] Plot total cost at 10:1 ratio for all three models as a bar chart
- [ ] Break down into FN cost and FP cost (stacked or side-by-side)
- [ ] Save figure to `outputs/figures/cost_comparison.png`

### 5.5 Update README
- [ ] Add brief results summary (no exaggerated claims)
- [ ] Link to generated figures and tables
- [ ] Note that this is the baseline version
- [ ] State clearly what will be added in subsequent weeks (rolling-origin validation, additional cost ratio analysis)

---

## Week 1 Definition of Done

- [ ] All four models (heuristic, logistic regression, LightGBM) produce predictions
- [ ] Evaluation metrics are computed and comparable across models
- [ ] No temporal leakage: train/test split is chronological
- [ ] Results table exists and is saved
- [ ] At least three figures are generated and saved
- [ ] README is updated with baseline results
- [ ] Code runs end-to-end without errors

---

## Explicitly Postponed (Do Not Do in Week 1)

- [ ] Rolling-origin temporal cross-validation (Advanced Model 2)
- [ ] Hyperparameter tuning for any model
- [ ] Feature engineering beyond one-hot encoding
- [ ] Feature scaling or normalization experiments
- [ ] Oversampling or undersampling (SMOTE, random undersampling)
- [ ] Probability calibration (isotonic or Platt scaling)
- [ ] Segment-specific threshold analysis
- [ ] Model explainability beyond feature importance
- [ ] Extensive EDA notebooks
- [ ] Data cleaning (none needed for synthetic data)
- [ ] Cross-validation beyond the single temporal split
- [ ] Any form of deployment, dashboard, or MLOps

---

## Daily Checkpoint Questions

At the end of each day, answer these:

1. Does the code run without errors?
2. Is the temporal split correct (no future data in training)?
3. Are the evaluation metrics computed on test data only?
4. Did I add any complexity that could have been postponed?
5. What is the simplest thing I can do tomorrow to move forward?

---

## Notes

- If logistic regression outperforms LightGBM, that is a finding—not a problem. Report it honestly.
- If the heuristic is competitive with logistic regression, that is also a finding. Report it.
- The goal is not to achieve a specific performance number. The goal is to have a working, correctly evaluated foundation.
- All costs are in abstract ratio units. Do not present them as real currency.