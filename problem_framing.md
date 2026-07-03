# Problem Framing: Cost-Sensitive Fraud Detection on Mobile Money Transactions

## Problem Statement

Mobile money operators in emerging markets must decide at the moment of each transaction whether to approve or decline it. Fraudulent transactions result in direct, unrecoverable financial loss. Blocking legitimate transactions damages customer trust and risks churn. The operator faces an asymmetric decision problem: the consequences of errors depend on transaction context, and the cost of missing fraud far exceeds the cost of a false alarm.

This project addresses a core operational question: given historical transaction data with confirmed fraud labels, can we build a model that estimates fraud probability accurately enough to minimize total expected cost, and at what decision threshold is that minimum achieved?

The project uses the PaySim synthetic mobile money dataset, which simulates transaction logs from a Mobile Money service operating in an African country. While synthetic, the data captures realistic transaction patterns, fraud scenarios, and temporal structure.

## Business Objective

Minimize the total cost of fraud-related decisions by determining the optimal approval threshold for each transaction. The cost structure is parameterized (not fixed), allowing the framework to answer: "If catching a fraudulent transaction is worth X times the cost of inconveniencing a legitimate customer, what threshold should we use, and what total cost reduction can we expect compared to rule-based approaches?"

This maps to real finance use cases: fraud operations teams need decision thresholds grounded in quantifiable cost trade-offs, not arbitrary probability cutoffs.

## Machine Learning Objective

**Task:** Supervised binary classification with post-hoc cost-sensitive threshold optimization.

**Formulation:** Estimate P(fraud | transaction) — the probability a transaction is fraudulent given all information available at transaction time. This probability is then compared against a decision threshold τ chosen to minimize total expected cost:

```
Decision = BLOCK    if P(fraud) ≥ τ
Decision = APPROVE  if P(fraud) < τ
```

**Critical design choice:** The model estimates probabilities. The business chooses the threshold. This separation ensures the model's role (risk estimation) is distinct from the operational decision (risk appetite), aligning with how fraud systems function in practice.

**Target:** Binary label `isFraud` (1 = fraudulent, 0 = legitimate).

**Evaluation protocol:** Chronological train/test split with strict temporal ordering — all training data precedes all test data. This is non-negotiable; random shuffling would leak future information into training.

## Why This Problem Matters

Fraud detection forces trade-offs that standard classification problems avoid. The class of interest represents approximately 0.13% of transactions. Accuracy and ROC-AUC become misleading — a model predicting "always legitimate" achieves 99.87% accuracy and a deceptively strong ROC-AUC. The project requires thinking in terms of *decisions under asymmetric costs*, not *prediction quality in the abstract*.

For a portfolio targeting finance data science roles, this signals the ability to:
- Formulate problems in terms of business cost rather than model metrics
- Handle severe class imbalance without resorting to naive resampling
- Respect temporal structure in sequential data
- Separate probability estimation from decision-making
- Evaluate models under realistic deployment constraints

## Success Criteria

### Business Success

The primary business success criterion is demonstrating that a cost-sensitive modeling approach achieves lower total cost than a well-constructed heuristic baseline, measured across multiple cost ratios. The analysis must make visible *how much* improvement is achieved and at what threshold.

A secondary business success criterion is producing a threshold sensitivity analysis that shows how the optimal operating point shifts as the cost ratio changes. This transforms the project output from "here is a model" to "here is how to choose a threshold given your risk appetite."

### Model Success

Model success is defined by ranking quality for the minority class, not by any single threshold-dependent metric:

1. **PR-AUC (primary):** Measures ranking quality specifically for the fraud class. Insensitive to the overwhelming true negative count. This is the core model quality metric.

2. **Cost curves (primary):** Total cost as a function of decision threshold, plotted for multiple cost ratios. This visualizes the operational trade-off directly.

3. **Recall at operationally relevant precision levels (secondary):** If an analyst team can review N flagged transactions daily, how many fraud cases are captured among those N? This connects model performance to investigation capacity.

Note: A model is not deemed unsuccessful if LightGBM provides only marginal improvement over logistic regression. That finding is valuable — it indicates the problem is approximately linearly separable given available features, and the simpler model is preferable.

## Scope

### Included

- Binary classification of transactions as fraudulent or legitimate
- Cost-sensitive threshold optimization with parameterized cost ratios (1:1 to 100:1)
- Comparison against a rule-based heuristic baseline and a logistic regression baseline
- Evaluation using strict chronological train/test splitting
- Analysis of how performance varies across cost ratios
- Feature importance analysis for model interpretability
- Documentation of all assumptions and their implications

### Excluded

- Real-time inference or API deployment
- Online learning or automated model retraining pipelines
- Concept drift detection or monitoring systems
- Feature engineering using external data sources (device fingerprints, IP geolocation, social network graphs)
- Multi-class fraud categorization (account takeover vs. social engineering vs. SIM swap)
- Segment-specific cost ratios (the project uses a global cost ratio, noting this as a simplification)
- Model explainability methods beyond feature importance (SHAP values noted as future work)
- Production-grade infrastructure or MLOps considerations

## Assumptions

1. **Label reliability:** Fraud labels are treated as ground truth. In production, some fraud goes undetected and investigation outcomes have latency. This simplification is acknowledged.

2. **Feature availability at decision time:** All features used for prediction (transaction amount, type, originating balance, destination balance) are available at the moment of transaction initiation. No post-transaction information is used.

3. **Stationary evaluation window:** The held-out test period is assumed to come from the same data-generating process as training. Real-world concept drift would accelerate degradation beyond what the simulator captures.

4. **Operational feasibility:** The platform can execute model inference at transaction time. Infrastructure latency and system availability are abstracted away.

5. **Cost ratio stationarity:** A single global cost ratio is used for threshold optimization. In practice, different transaction types or customer segments may warrant different cost ratios.

6. **Fraud prevalence stability:** The fraud base rate in training is assumed representative of the test period. Significant prevalence shifts would require threshold recalibration.

## Constraints

- **Compute:** All experiments run on a standard laptop (Intel Core i5, 16GB RAM). No GPU required. The PaySim dataset contains approximately 6.3 million transactions — large enough to require efficient data handling but small enough for in-memory processing with pandas.
- **Data:** Synthetic data only (PaySim). No real transaction data is used, so absolute cost values are in abstract ratio units, not currency.
- **Time:** This is an individual portfolio project. Model tuning is limited to reasonable grid search over 3–5 hyperparameters, not exhaustive optimization.
- **Interpretability requirement:** Fraud analysts need to understand why transactions are flagged. Complete black-box models are avoided in favor of approaches that provide feature importance.

## Recommended Baseline Solutions

### Baseline 1: Type-Conditional Percentile Rule

**Method:** Flag a transaction if `amount > P99(transaction_type)` and `transaction_type` is a cash-equivalent type (TRANSFER, CASH_OUT), where `P99(transaction_type)` is the 99th percentile of transaction amount computed per transaction type from training data.

**Why it is a strong baseline:**
This represents the operational reality before machine learning: fraud analysts encode domain knowledge into threshold rules. It requires no training, is trivially interpretable, and captures the insight that fraud patterns vary by transaction type. If a machine learning model cannot outperform this heuristic on cost-sensitive metrics, it provides no operational value regardless of its AUC.

**Advantages:**
- Zero training cost
- Fully interpretable by non-technical stakeholders
- Computationally trivial to evaluate
- Reflects real-world fraud operations practices
- Establishes whether ML adds value beyond domain rules

**Limitations:**
- Cannot capture interactions between features (e.g., "high amount AND unusual time AND new account")
- Does not produce probability estimates, so threshold optimization is limited to adjusting the percentile cutoff
- Performance ceiling determined by the quality of the manually chosen rule

### Baseline 2: Logistic Regression with Balanced Class Weights

**Method:** Logistic regression trained on raw numeric features (amount, originating balance, destination balance) and one-hot encoded transaction type, using `class_weight='balanced'` to handle class imbalance. No interaction terms or polynomial features — the model sees only the raw features provided.

**Why it is a strong baseline:**
Logistic regression is the simplest classifier that produces calibrated probability estimates suitable for cost-sensitive threshold optimization. If the fraud signal is approximately linearly separable given the available features, logistic regression captures all achievable performance. In production finance settings, logistic regression models are preferred when they perform adequately because they are easier to validate, explain to regulators, and debug than tree ensembles.

**Advantages:**
- Produces well-calibrated probability estimates
- Each coefficient has a direct interpretation (marginal effect on log-odds)
- Computationally efficient — trains in seconds on the full dataset
- Establishes the minimum viable ML benchmark
- Coefficients can be inspected for sanity (e.g., does higher amount increase fraud probability? If the sign is wrong, something is broken)

**Limitations:**
- Cannot capture feature interactions without explicit engineering
- Assumes monotonic relationships between features and log-odds
- May underperform if fraud patterns involve threshold effects (e.g., "amounts between $200-$500 are riskier than amounts above $1,000")

## Recommended Advanced Solutions

### Advanced 1: LightGBM with Scale-Positive-Weight

**Method:** Gradient-boosted decision trees using LightGBM with `scale_pos_weight` set to the inverse of the fraud prevalence. Trained on the same raw features as logistic regression — LightGBM discovers interactions and nonlinear splits automatically.

**Why it is worth evaluating:**
LightGBM is the standard tabular classifier for fraud detection in industry because it handles mixed data types, is robust to unnormalized features, and automatically captures feature interactions and non-monotonic relationships. If logistic regression leaves performance on the table due to nonlinear decision boundaries, LightGBM should capture that lift.

**Expected benefits:**
- Automatic discovery of interaction effects (e.g., "high amount transfers from new accounts at unusual hours")
- Non-monotonic splits (e.g., mid-range amounts may be riskier than very high amounts if fraudsters avoid triggering high-value scrutiny)
- Feature importance scores provide partial interpretability
- Handles the class imbalance natively through `scale_pos_weight` without requiring manual resampling

**Trade-offs:**
- More hyperparameters to tune (number of leaves, learning rate, feature fraction)
- Less interpretable than logistic regression (feature importance shows what mattered, not how)
- Higher computational cost for training (still feasible on a laptop; expect minutes, not seconds)
- Risk of overfitting to temporal patterns if not carefully validated

### Advanced 2: Rolling-Origin Temporal Validation (Evaluation Protocol, Not a Different Model)

**Method:** Apply LightGBM (or the best-performing model from Advanced 1) under rolling-origin time-series cross-validation. Train on expanding windows and test on subsequent held-out periods, measuring how performance degrades as the temporal gap between training and test data widens.

**Why it is worth evaluating:**
This is not a more complex model — it is a more realistic evaluation protocol that surfaces an operational insight. A single train/test split provides one performance number. Rolling-origin validation shows the *trajectory* of performance over time. This answers: "If we deploy this model and retrain weekly, is that sufficient, or does performance degrade within days?"

**Expected benefits:**
- Quantifies performance degradation as a function of train-test temporal distance
- Produces a data-driven retraining cadence recommendation (e.g., "PR-AUC drops from 0.82 to 0.71 after 14 days — retraining at least biweekly is indicated")
- Demonstrates awareness that model evaluation in production is not a one-time event
- More honest performance estimate than a single split, which may coincide with an easy or hard test period

**Trade-offs:**
- More complex evaluation code than a single train/test split
- Requires careful bookkeeping to avoid leakage across folds
- Computationally more expensive (multiple training runs), but still feasible on a laptop for this dataset size
- May reveal that performance is worse than a single-split evaluation suggests — this is a feature, not a bug

## Portfolio Positioning

This project framing demonstrates strong data science capability for finance-focused internships through several deliberate choices:

**Problem formulation over modeling complexity.** The framing emphasizes translating a business problem (minimize fraud loss) into a well-defined machine learning task (probability estimation with cost-sensitive thresholding) before discussing any algorithm. This signals the ability to think in terms of business decisions, not just prediction accuracy — a core competency for finance data science roles.

**Honest about complexity trade-offs.** The modeling strategy treats simple baselines as serious benchmarks and explicitly states that marginal improvement from complex models is a valid (and valuable) finding. This avoids the common pitfall of equating model complexity with data science skill. Finance teams value pragmatic model selection over unnecessary sophistication.

**Temporally valid evaluation as a non-negotiable.** Insisting on chronological splitting and measuring temporal degradation demonstrates understanding that sequential data requires different handling than cross-sectional data — a distinction that matters in finance applications (fraud, trading, credit risk) where time structure is fundamental.

**Cost-sensitivity as the core framing, not an afterthought.** Many fraud detection projects treat cost-sensitive evaluation as an add-on to standard classification metrics. This framing makes it central: the threshold is chosen to minimize cost, the cost ratio is varied through sensitivity analysis, and the output is a decision framework, not a model. This aligns with how quantitative analysts think about decision problems.

**Realistic scope for an individual contributor.** The project explicitly excludes deployment, real-time infrastructure, online learning, and production MLOps. It focuses on what a data scientist does: formulate the problem, engineer features, evaluate models rigorously, and generate actionable insights. The compute requirements (laptop-scale) and data (public synthetic dataset) make this reproducible and credible for a portfolio.

**Appropriate technical level for a CS student with ~2 years of ML experience.** The methods (logistic regression, LightGBM, time-series cross-validation) are well-established and implementable with scikit-learn and LightGBM libraries. The project does not require implementing algorithms from scratch, deriving novel loss functions, or building custom training infrastructure. It demonstrates competent application of standard tools to a well-scoped problem — exactly what internship reviewers look for.

## References

- Lopez-Rojas, E., Elmir, A., & Axelsson, S. (2016). "PaySim: A financial mobile money simulator for fraud detection." *28th European Modeling and Simulation Symposium (EMSS)*.
- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). "Calibrating probability with undersampling for unbalanced classification." *IEEE Symposium Series on Computational Intelligence*.
- Fawcett, T., & Provost, F. (1997). "Adaptive fraud detection." *Data Mining and Knowledge Discovery*, 1(3), 291-316.
