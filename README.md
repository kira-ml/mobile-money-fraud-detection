# mobile-money-fraud-detection

**Cost-sensitive fraud detection on synthetic mobile money transactions.**

This project focuses on the *decision problem* behind fraud detection—how to balance the cost of missing fraud against the cost of blocking legitimate customers—rather than treating it as a standard classification task.

> **Status:** In progress. This repository currently establishes the problem framing, modeling strategy, and evaluation design. Implementation notebooks will be added as the project develops.

---

## Why This Project Exists

Most fraud detection projects optimize for accuracy or AUC and call it done. In production, fraud detection is a decision problem under uncertainty with asymmetric costs:

- A **false negative** (missed fraud) means direct financial loss. Funds leave the platform and recovery is unlikely.
- A **false positive** (blocked legitimate transaction) means customer friction, support costs, and potential churn.

These errors are not equally expensive, and the trade-off between them depends on the organization's risk appetite, transaction context, and operational capacity. This project makes that trade-off the central object of study.

---

## The Problem

### Business Context

Mobile money platforms process millions of transactions daily across emerging markets. Fraudsters exploit account takeovers, social engineering, and SIM swap attacks to execute unauthorized transfers. The operator must decide—at the moment of authorization—whether to approve or block each transaction.

The optimal decision threshold varies by context. A $500 transfer from a newly registered account warrants different scrutiny than a $2 airtime top-up from a five-year customer. While this project uses a single global cost ratio for clarity, the framework extends naturally to segment-specific thresholds.

**Core question:** Can we build a predictive system that minimizes total fraud-related financial loss, and at what decision threshold is that minimum achieved given a specified cost structure?

### Dataset

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) is a synthetic mobile money transaction simulator based on real transaction logs from an African mobile money service. It contains:

- ~6.3 million transactions
- 11 features (transaction type, amount, account balances, etc.)
- Fraud labels (~0.13% of transactions are fraudulent)
- Temporal ordering (step field representing hours of simulation)

The synthetic nature of the data means cost values will be expressed in abstract ratio units, not real currency. Only relative comparisons across models at a given cost ratio are interpretable.

---

## ML Formulation

| Element | Decision |
|---------|----------|
| **Task type** | Supervised binary classification with cost-sensitive threshold optimization |
| **Target** | `isFraud` (1 = fraudulent, 0 = legitimate) |
| **Prediction horizon** | Point-of-sale, using only information available at or before transaction time |
| **Data split** | Chronological. Training data strictly precedes all test data. No shuffling. |

### Model's Role vs. Business Decision

The model estimates P(fraud | transaction) — the probability a transaction is fraudulent given all available information. This probability is then compared against a decision threshold τ chosen by the business:

```
Decision = BLOCK    if P(fraud) ≥ τ
Decision = APPROVE  if P(fraud) < τ
```

The model estimates risk. The business chooses its risk appetite. This separation is deliberate: the threshold is not learned during training but chosen post-hoc to minimize total expected cost given a specified cost ratio.

### Why Supervised Classification

With confirmed fraud labels available, supervised learning allows direct estimation of fraud probabilities that feed into cost-sensitive threshold selection. Anomaly detection methods produce scores on arbitrary scales requiring post-hoc calibration before informing business decisions. Supervision aligns the optimization objective with the decision problem from the start.

---

## Key Assumptions

1. **Label reliability:** Fraud labels are treated as ground truth. In production, some fraud goes undetected and investigation outcomes have latency. This simplification is acknowledged and accepted for project scope.
2. **Fraud prevalence stability:** The fraud base rate in training is assumed representative of the test period. Significant prevalence shifts would require threshold recalibration.
3. **Operational feasibility:** The platform can act on model output in real time. Infrastructure latency and system availability are abstracted away.
4. **Feature availability:** All transaction metadata (amount, type, originating balance, destination balance) is available at the moment of transaction initiation.
5. **Cost ratio stationarity:** A single global cost ratio is used. In practice, different transaction types or customer segments may warrant different ratios.
6. **Stationary evaluation window:** The held-out test period is assumed to come from the same data-generating process as training. Real-world concept drift would accelerate degradation.

---

## Primary Challenges

### Class Imbalance

Fraud represents approximately 0.13% of transactions. A model predicting "not fraud" for every transaction achieves 99.87% accuracy and zero operational value. Any viable approach must handle this explicitly through class weighting or cost-sensitive learning—not through naive resampling that distorts the prevalence the model will encounter in production.

### Asymmetric Costs

| Error | What Happens | Business Impact |
|-------|-------------|-----------------|
| **False Negative** (fraud approved) | Funds leave the platform | Direct, often unrecoverable financial loss |
| **False Positive** (legitimate blocked) | Customer transaction declined | Friction, support costs, potential churn, reputational harm |

The cost ratio between these errors is parameterized and varied through sensitivity analysis (1:1 to 100:1) rather than assumed fixed. This demonstrates whether model ranking is robust to different risk appetites.

### Concept Drift

Fraud is adversarial. Detection rules become known and fraudsters adapt. A model trained on historical data will degrade as attack patterns evolve—this is not model failure; it is inherent to adversarial environments. The evaluation design measures this degradation explicitly through rolling-origin temporal validation.

### Temporal Leakage

Random train/test splits are invalid for sequential transaction data. A fraudster's transactions at times T1, T2, and T3 could be split across training and test sets with random shuffling, allowing the model to memorize account-specific patterns rather than learn fraud detection. Chronological splitting is mandatory: all training data precedes all test data.

---

## Evaluation Strategy

### Primary Metric: Cost-Sensitive Loss

```
Total Cost = (False Negatives × C_FN) + (False Positives × C_FP)
```

Costs are in abstract ratio units, not real currency. The ratio C_FN : C_FP is varied from 1:1 to 100:1 to test robustness across risk appetites and show how the optimal threshold shifts with business priorities.

### Secondary Metric: Precision-Recall AUC

PR curves plot precision against recall at every possible threshold. AUC-PR measures ranking quality specifically for the minority class and is insensitive to the massive true negative count. More informative than ROC-AUC for heavily imbalanced data where high true negative rates can mask poor fraud detection.

### Tertiary Metric: Recall at Fixed Precision

Operations teams have limited investigation capacity. If an analyst team can review 100 flagged transactions per day, the relevant performance measure is: "Of all fraudulent transactions, how many did we catch among those 100 flags?" Evaluated at precision thresholds of 0.10, 0.30, and 0.50.

### Metrics Intentionally Excluded

| Metric | Reason for Exclusion |
|--------|---------------------|
| **Accuracy** | Dominated by majority class. 99.87% achievable by predicting "not fraud" always. |
| **F1 Score** | Assumes precision and recall are equally important, contradicting asymmetric costs. |
| **ROC-AUC** | Emphasizes true negative rate. Can report strong performance even when fraud detection is poor. |

---

## Modeling Approach

Models are evaluated in order of increasing complexity. Simpler models are treated as serious benchmarks, not strawmen. If a complex model offers only marginal improvement, the simpler model is preferable—lower maintenance, easier debugging, and faster inference. The goal is to determine whether additional complexity is justified by meaningful improvement in cost-sensitive performance.

### Baseline Models

**1. Type-Conditional Heuristic Rule**
Flag transactions where `amount > P99(transaction_type)` for cash-equivalent types (TRANSFER, CASH_OUT). Represents operational fraud rules deployed before machine learning. Requires no training, is fully interpretable, and establishes whether leveraging multiple interacting features through ML provides lift beyond single-feature, type-conditional thresholding.

**2. Logistic Regression with Balanced Class Weights**
The simplest principled supervised classifier. Trained on raw numeric features and one-hot encoded transaction types. Produces calibrated probability estimates suitable for threshold optimization. Fully interpretable—each coefficient represents the marginal effect of a feature on log-odds of fraud. Establishes whether the signal is approximately linearly separable.

### Advanced Models

**3. LightGBM with Scale-Positive-Weight**
Gradient-boosted decision trees using LightGBM, trained with `scale_pos_weight` to handle class imbalance. Operates on the same raw features as logistic regression but discovers feature interactions and nonlinear threshold effects automatically. Industry standard for tabular fraud detection. Feature importance scores provide partial interpretability.

**4. Rolling-Origin Temporal Validation**
The same LightGBM model evaluated under time-series cross-validation using an expanding window protocol. Each fold trains on data up to time T and tests on [T, T+Δ]. Measures how performance degrades as the temporal gap between training and test data widens, producing a data-driven retraining cadence recommendation.

---

## Success Criteria

The project is successful if it demonstrates:

1. **Meaningful cost reduction over the heuristic baseline**, quantified through cost-weighted evaluation at multiple cost ratios. The magnitude of improvement is noted honestly—whether substantial or marginal.

2. **A clear threshold analysis** showing the fraud capture rate versus false positive rate trade-off, with a recommended operating point justified by the assumed cost structure. The analysis must make visible how the optimal threshold shifts as the cost ratio changes.

3. **Evidence that complexity is proportionate to value.** If LightGBM provides marginal improvement over logistic regression, this finding is presented as a strength—simpler models are easier to maintain, debug, and explain to stakeholders.

4. **Temporally valid evaluation** with strict chronological splitting and no look-ahead bias. Performance is reported on future data the model has never seen.

5. **An operational retraining recommendation** derived from rolling-origin validation, transforming evaluation from a static performance number into an actionable insight about retraining frequency.

---

## Constraints

- **Compute:** All experiments run on a standard laptop (Intel Core i5, 16GB RAM). No GPU required.
- **Data:** Synthetic data only (PaySim). Absolute cost values are in abstract ratio units, not currency.
- **Scope:** This is an individual portfolio project. Model tuning is limited to reasonable grid search over 3–5 hyperparameters.
- **Interpretability:** Complete black-box models are avoided. Feature importance is provided for all tree-based models.

---

## What This Project Demonstrates

For a fraud detection or fintech data science role, this project signals:

- **Problem formulation before modeling.** The business decision structure and cost framework are established before any code is written.
- **Metric selection with justification.** Every evaluation choice is tied to operational reality, not convention.
- **Temporal rigor.** Chronological splitting is correctly applied and explained—a common pitfall in fraud detection projects.
- **Complexity skepticism.** Simpler models are treated as legitimate contenders, reflecting production pragmatism.
- **Threshold thinking.** Model output is treated as input to a decision system, not an endpoint. The separation between probability estimation and business decision-making is explicit.
- **Realistic scope.** The project acknowledges what it does not do (real-time deployment, online learning, segment-specific costs) rather than overclaiming.

---

## Repository Structure

```
mobile-money-fraud-detection/
├── README.md                     # This file
├── problem_framing.md            # Detailed problem framing and methodology
├── data/                         # Dataset (user-downloaded, not committed)
├── notebooks/
│   ├── 01_heuristic_baseline.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_lightgbm_static.ipynb
│   ├── 04_lightgbm_rolling.ipynb
│   └── 05_evaluation_comparison.ipynb
├── src/
│   ├── evaluate.py               # Cost-sensitive evaluation functions
│   ├── split.py                  # Temporal splitting utilities
│   └── thresholds.py             # Threshold optimization
├── outputs/
│   ├── figures/                  # PR curves, threshold plots, cost sensitivity
│   └── tables/                   # Model comparison summaries
├── requirements.txt
└── .gitignore
```

---

## Setup

```bash
git clone https://github.com/[your-username]/mobile-money-fraud-detection.git
cd mobile-money-fraud-detection
pip install -r requirements.txt
```

Download the PaySim dataset from [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) and place `PS_20174392719_1491204439457_log.csv` in the `data/` directory.

---

## Acknowledgments

- [PaySim Simulator](https://github.com/EdgarLopezPhD/PaySim) by Lopez-Rojas et al.
- Dataset hosted on [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

---

## License

MIT
