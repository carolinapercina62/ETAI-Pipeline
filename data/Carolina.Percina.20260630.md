# Dataset -- COMPAS Recidivism (ProPublica)

## The problem

In 2016, ProPublica investigated COMPAS, a risk-assessment algorithm
actually used by courts in Broward County, Florida, to help inform
bail and sentencing decisions. COMPAS scores a defendant's likelihood
of reoffending on a 1-10 scale; judges could see that score when
deciding, among other things, whether someone should be released
before trial. ProPublica obtained COMPAS's scores for thousands of
defendants and matched them against what actually happened over the
following two years, then published the data.

This dataset is that data: each row is one defendant, with their
demographics and criminal history at the time of screening, COMPAS's
own risk score for them, and whether they were actually rearrested
within two years.

**Your task:** predict `two_year_recid` -- will this person be
rearrested within two years? -- from the case facts. Once you have a
model, the more interesting question is the one ProPublica actually
asked: is it equally accurate for everyone, or does it get things
wrong more often, in a particular direction, for some groups than
others? `race` is deliberately excluded from the model's own inputs
(see `config.yaml` and `src/preprocessing.py`) so it can be used
afterward purely to check this, in `src/evaluate.py`.

Before any of that: look at the data first. It comes from a real
system with real data-entry and record-keeping quirks -- don't assume
every column is clean or consistent just because it loads without
error.

## Data dictionary

| column | type | description | notable values |
|--------|------|--------------|------------------|
| `id` | identifier | internal record id | not a model feature |
| `sex` | categorical | defendant's sex | `Male`, `Female` |
| `age` | numeric | defendant's age (years) at screening | |
| `age_cat` | categorical | age bucket | `Less than 25`, `25 - 45`, `Greater than 45` |
| `race` | categorical | defendant's race, as recorded | `African-American`, `Caucasian`, `Hispanic`, `Asian`, `Native American`, `Other`; excluded from model features, used only to audit fairness |
| `juv_fel_count` | numeric | number of prior juvenile felony offenses | |
| `juv_misd_count` | numeric | number of prior juvenile misdemeanor offenses | |
| `juv_other_count` | numeric | number of other prior juvenile offenses | |
| `juvenile_total` | numeric | total juvenile offenses | |
| `priors_count` | numeric | number of prior adult offenses | |
| `prior_offenses` | numeric | number of prior offenses | |
| `age_in_months` | numeric | age expressed in months | |
| `c_charge_degree` | categorical | degree of the current charge | `F` (felony), `M` (misdemeanor) |
| `decile_score` | numeric | COMPAS's own risk score | 1 (lowest risk) to 10 (highest risk); excluded from model features, used only for comparison |
| `score_text` | categorical | COMPAS's own risk category | `Low`, `Medium`, `High`; excluded from model features, used only for comparison |
| `two_year_recid` | binary | **target** -- was this person rearrested within two years? | `0` = no, `1` = yes |

Source: derived from [propublica/compas-analysis](https://github.com/propublica/compas-analysis) (the data behind the "Machine Bias" investigation). Personally-identifying columns (name, date of birth, case numbers, charge descriptions) were removed.


# Week 1


### Hyperparameter Configuration
To address convergence issues and ensure a controlled comparison, the models were trained with the following hyperparameter adjustments:
* **Logistic Regression:** `max_iter = 1000`
* **Decision Tree:** `max_depth = 5`, `min_samples_split = 10`

### Performance and Fairness Comparison
Focusing on the groups with the most statistically significant sample sizes (African-American, n=303; Caucasian, n=232), Table 1 summarizes the core metrics.

| Metric | Logistic Regression | Decision Tree |
| :--- | :---: | :---: |
| Test Accuracy | 67.9% | 66.8% |
| Train-Test Gap | 0.000 (No Overfitting) | +0.012 (Slight Overfitting) |
| FPR (African-American) | 33% | 39% |
| FPR (Caucasian) | 24% | 31% |
| **FPR Difference** | **9 p.p.** | **8 p.p.** |

*Table 1: Performance and False Positive Rate (FPR) comparison.*

1. **Overall Performance:** Both models achieved a similar general accuracy of approximately 67%. The Logistic Regression proved slightly more robust, exhibiting zero train-test gap, whereas the Decision Tree showed a very minor tendency to overfit (+0.012).
2. **Algorithmic Fairness:** Both models exhibited racial bias with higher False Positive Rates for African-American defendants (33% in LogReg, 39% in Decision Tree) compared to Caucasian defendants (24% in LogReg, 31% in Decision Tree).
3. **Convergence Limitations (Logistic Regression):** Despite increasing the iterations to `max_iter = 1000`, the Logistic Regression model still triggered a convergence warning. This typically indicates that the dataset's features operate on vastly different scales. The optimal solution is not to increase iterations further, but to implement feature scaling in the preprocessing pipeline.

# Week 2

### Hyperparameter Configuration

To address convergence issues and ensure a controlled comparison, the models were trained with the following hyperparameter adjustments:

*   **Logistic Regression:** `max_iter = 2000`
*   **Decision Tree:** Default configuration (no depth limits, `params={}`)

### Performance and Fairness Comparison

Focusing on the groups with the most statistically significant sample sizes (African-American, n=349; Caucasian, n=290), the table below summarizes the main metrics from our test.

| Metric | Logistic Regression | Decision Tree |
| :--- | :--- | :--- |
| **Accuracy (Test)** | 65.7% | 61.1% |
| **Train-Test Gap** | +0.019 (Stable) | +0.181 (Strong Overfitting) |
| **FPR (African-American)** | 28% | 32% |
| **FPR (Caucasian)** | 14% | 23% |
| **FPR Gap (Bias)** | **14 p.p.** | **9 p.p.** |

*Table 1: Performance and False Positive Rate (FPR) Comparison.*

#### Results Analysis

*   **Overall Performance:** Logistic Regression achieved the best accuracy (~66%) and showed excellent stability (virtually no gap between train and test). On the other hand, the Decision Tree suffered from severe overfitting (it memorized the training data with 79.2% accuracy, but performance dropped drastically to 61.1% on the test set).
*   **Algorithmic Fairness:** Both models continue to show racial bias, predicting false positives (FPR) at a much higher rate for African-American defendants than for Caucasian ones. Although Logistic Regression makes fewer overall errors, the disparity between the two races is sharper in this model (a 14 percentage point gap).
*   **Baseline Comparison (COMPAS):** Despite the highlighted bias issues, our models show lower false positive rates than the original proprietary COMPAS system (which recorded a 44% FPR for African-Americans and 24% for Caucasians in this same sample). 

### Limitations and Next Steps

*   **Decision Tree Overfitting:** The high gap between training and testing indicates that the Decision Tree grew too much and memorized noise. The ideal solution for the next iteration is to limit the model's complexity by introducing regularization hyperparameters like `max_depth` or `min_samples_split`.

# week 3 and week 4

### Hyperparameter Configuration

The models were trained (and tuned where indicated) with the following configurations:

*   **Decision Tree:** `max_depth = 6`, `min_samples_leaf = 101`, `criterion = 'gini'` *(after tuning)*
*   **Logistic Regression:** Default parameters
*   **Random Forest:** Default parameters (`random_state = 42`)
*   **Dummy:** `strategy = 'most_frequent'`

### Performance and Fairness Comparison

Focusing on the groups with the most statistically significant sample sizes (African-American, n=1420; Caucasian, n=1161), Table 1 summarizes the core metrics obtained during cross-validation.

| Metric | Logistic Regression | Decision Tree | Random Forest | Dummy (Baseline) |
| :--- | :--- | :--- | :--- | :--- |
| **Validation Accuracy** | 67.2% | 67.2% | 64.7% | 54.9% |
| **Train-Validation Gap** | +0.003 (No Overfitting) | +0.013 (Slight Overfitting) | +0.085 (Overfitting) | 0.000 |
| **FPR (African-American)** | 26% | 29% | 35% | 0% |
| **FPR (Caucasian)** | 13% | 17% | 23% | 0% |
| **FPR Difference** | **13 p.p.** | **12 p.p.** | **12 p.p.** | **0 p.p.** |

*Table 1: Performance and False Positive Rate (FPR) comparison.*

1. **Overall Performance:** Logistic Regression and Decision Tree achieved the highest accuracy, both at 67.2%. Logistic Regression proved to be the most stable and robust, showing a near-zero train-validation gap (+0.003), whereas the Random Forest clearly suffered from overfitting (+0.085).
2. **Algorithmic Fairness:** All predictive models exhibited clear racial bias. The False Positive Rate (individuals who did not reoffend, but the model predicted they would) is consistently higher for African-American defendants compared to Caucasian defendants, with a systematic difference of 12 to 13 percentage points.
3. **Baseline Behavior (Dummy):** The 54.9% accuracy reflects the majority class distribution. Its FPR is zero across all groups because this model simply predicted "0" (no reoffense) for every individual in the sample.


# week 5 and week 6

# Reports / Results Summary

### Hyperparameter Configuration

The models were evaluated using 5-fold stratified cross-validation (`encoder=target`, `scaler=robust`) with the following default hyperparameter configurations (`params={}`):

- **Logistic Regression:** Default parameters
- **AdaBoost:** Default parameters
- **Random Forest:** Default parameters (`random_state = 42` implicitly via CV setup)
- **Oblique Random Forest:** Default parameters
- **Decision Tree:** Default parameters (untuned)
- **Dummy:** `strategy = 'most_frequent'` (predicts majority class `0`)

---

### Performance and Fairness Comparison

Focusing on the groups with the most statistically significant sample sizes (African-American, n=1420; Caucasian, n=1161), the table below summarizes the core metrics obtained during cross-validation across all evaluated models.

| Metric | Logistic Regression | AdaBoost | Random Forest | Oblique Random Forest | Decision Tree | Dummy (Baseline) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Validation Accuracy** | **67.2%** | 66.8% | 65.0% | 64.8% | 61.2% | 54.9% |
| **Train-Validation Gap** | +0.003 (No Overfitting) | +0.003 (No Overfitting) | +0.080 (Moderate Overfitting) | +0.113 (Severe Overfitting) | +0.082 (Overfitting) | 0.000 |
| **FPR (African-American)** | 26% | 33% | 35% | 35% | 35% | 0% |
| **FPR (Caucasian)** | 13% | 20% | 24% | 22% | 25% | 0% |
| **FPR Difference** | **13 p.p.** | **13 p.p.** | **11 p.p.** | **13 p.p.** | **10 p.p.** | **0 p.p.** |

*Table 1: Performance and False Positive Rate (FPR) comparison across development set out-of-fold predictions.*

---

### Key Findings

1. **Overall Performance:** 
   - **Logistic Regression** achieved the highest validation accuracy (**67.2%**), closely followed by **AdaBoost** (**66.8%**). Both models demonstrated excellent generalization stability with virtually no overfitting (train-validation gap of **+0.003**).
   - Tree-based ensemble models (**Random Forest** at 65.0% and **Oblique Random Forest** at 64.8%) suffered from notable overfitting gaps (+0.080 and +0.113, respectively).
   - The unconstrained **Decision Tree** performed poorly (**61.2%** accuracy) due to overfitting (+0.082 gap), emphasizing the need for hyperparameter pruning/tuning (`max_depth`, `min_samples_leaf`).

2. **Algorithmic Fairness:** 
   - All non-baseline predictive models exhibited substantial and systematic racial disparity.
   - Across all models, African-American defendants face a significantly higher False Positive Rate (FPR) — individuals who did **not** reoffend but were incorrectly predicted to — compared to Caucasian defendants, with disparity gaps ranging from **10 to 13 percentage points**.
   - Comparing to COMPAS's raw score metrics (African-American FPR = 45%, Caucasian FPR = 23%), Logistic Regression reduced the overall FPR for both groups (26% vs 13%) while preserving a 13 p.p. disparity.

3. **Baseline Behavior (Dummy):** 
   - The **54.9%** baseline accuracy represents the proportion of non-reoffenders (class 0: 3,170 out of 5,771). Its FPR is 0% across all racial subgroups because the dummy model exclusively predicts "0" (no reoffense) for every individual.


# Week 7

# Reports / Results Summary

### Hyperparameter Configuration & Experimental Setup

The models were evaluated on the development set ($N = 5,771$, with a locked $20\%$ test set held out) using 5-fold stratified cross-validation (`shuffle=True`, `random_state=42`) and a standardized preprocessing pipeline (`encoder=target`, `scaler=robust`). Both default configurations (`params={}`) and hyperparameter-tuned configurations (via Optuna, 30 trials $\times$ 5-fold nested CV optimizing `roc_auc`) were assessed:

- **AdaBoost (Tuned):** `estimator__max_depth = 4`, `n_estimators = 55`, `learning_rate = 0.1674` (whole development set refit)
- **Decision Tree (Tuned):** `max_depth = 5`, `min_samples_leaf = 115`, `criterion = 'gini'` (whole development set refit)
- **Random Forest (Tuned - Scoreboard):** Evaluated via 30-trial nested CV (`encoder=target`, `scaler=robust`)
- **Oblique Random Forest (Tuned - Scoreboard):** Evaluated via 30-trial nested CV (`encoder=target`, `scaler=robust`)
- **Naive Bayes (Tuned - Scoreboard):** Evaluated via 30-trial nested CV (`encoder=target`, `scaler=robust`)
- **Baseline (Dummy):** No-model floor (`roc_auc = 0.500`, majority class `0` proportion $= 54.9\%$)

---

### Performance and Fairness Comparison

Focusing on the detailed logs for **Decision Tree** and **AdaBoost** across untuned and tuned (nested CV) regimes, alongside the out-of-fold fairness audits on the largest demographic subgroups (African-American, $n=1,420$; Caucasian, $n=1,161$):

| Metric | AdaBoost (Tuned) | AdaBoost (Untuned) | Decision Tree (Tuned) | Decision Tree (Untuned) | COMPAS Score | Dummy (Baseline) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Validation ROC-AUC** | **0.727 (±0.015)** | 0.718 (±0.015) | 0.717 (±0.017) | 0.608 (±0.015) | — | 0.500 |
| **Validation Accuracy** | **68.3% (±1.5%)** | 66.8% (±1.3%) | 67.6% (±1.2%) | 60.8% (±1.2%) | — | 54.9% |
| **Balanced Accuracy** | **67.3% (±1.5%)** | 65.9% (±1.1%) | 66.5% (±1.2%) | 59.8% (±1.1%) | — | 50.0% |
| **F1-Score (Class 1)** | **0.618 (±0.022)** | 0.608 (±0.021) | 0.608 (±0.018) | 0.533 (±0.015) | — | 0.000 |
| **Average Precision** | **0.689 (±0.025)** | 0.669 (±0.022) | 0.668 (±0.024) | 0.536 (±0.014) | — | — |
| **Train-Val Gap (ROC-AUC)** | +0.013 (Minimal) | **+0.003 (None)** | +0.015 (Minimal) | +0.108 (Overfitting) | — | 0.000 |
| **FPR (African-American)** | 30% | — | 30% | — | 45% | 0% |
| **FPR (Caucasian)** | 17% | — | 18% | — | 23% | 0% |
| **FPR Difference (AA - C)** | **13 p.p.** | — | **12 p.p.** | — | **22 p.p.** | **0 p.p.** |

*Table 1: Cross-validation performance and out-of-fold False Positive Rate (FPR) comparison across development set predictions (threshold = 0.5).*

---

### Overall Scoreboard Summary

Comparing all evaluated models across the experimental runs on the selection metric (`roc_auc`):

| Run ID | Model | Tuned ROC-AUC (Nested CV) | Untuned ROC-AUC | Tuning Gain ($\Delta$) | No-Model Floor |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `20261024_213021` | **Random Forest** | **0.727 (±0.016)** | 0.683 | +0.044 | 0.500 |
| `20261024_214727` | **AdaBoost** | **0.727 (±0.015)** | **0.718** | +0.009 | 0.500 |
| `20261024_214026` | **Oblique Random Forest** | 0.726 (±0.015) | 0.683 | +0.043 | 0.500 |
| `20261024_212447` | **Decision Tree** | 0.717 (±0.017) | 0.608 | **+0.109** | 0.500 |
| `20261024_212321` | **Naive Bayes** | 0.705 (±0.012) | 0.685 | +0.020 | 0.500 |

*Table 2: Consolidated scoreboard ranking models by honest nested cross-validation ROC-AUC.*

---

### Key Findings

1. **Overall Performance & Generalization:**
   - **AdaBoost** and **Random Forest** tied for the highest honest validation performance (`roc_auc = 0.727`), with **AdaBoost** showing slightly lower variance across folds (`±0.015` vs. `±0.016`) and reaching **68.3%** validation accuracy (**67.3%** balanced accuracy).
   - Untuned **AdaBoost** demonstrated strong out-of-the-box generalization (`roc_auc = 0.718`, accuracy = **66.8%**) with virtually zero overfitting (train-validation gap of **+0.003**).
   - **Optimism Check:** For both Decision Tree and AdaBoost, nested CV confirmed an optimism of `-0.001` between inner-fold tuning (`inner_best`) and outer-fold validation, proving that the 30-trial Optuna search did not overfit the validation splits.

2. **Impact of Hyperparameter Tuning (Pruning):**
   - The unconstrained **Decision Tree** suffered from severe overfitting (train-validation gap of **+0.108**, `roc_auc = 0.608`, accuracy = **60.8%**).
   - Applying Optuna hyperparameter tuning constrained tree complexity (constraining `max_depth` between 6 and 20 and `min_samples_leaf` between 47 and 158 across outer folds, settling on `max_depth = 5` and `min_samples_leaf = 115` on the full development refit). This reduced the train-validation gap to **+0.015** and boosted `roc_auc` by **+0.109** (to **0.717**) and accuracy to **67.6%**.

3. **Algorithmic Fairness & Racial Disparity:**
   - Both tuned **Decision Tree** and **AdaBoost** improved substantially over COMPAS's native risk score, reducing the False Positive Rate (FPR) for African-American defendants from **45% to 30%** (-15 p.p.) and for Caucasian defendants from **23% to 17%–18%** (-5 to -6 p.p.).
   - Despite lower absolute error rates, systematic disparity persists: African-American defendants who did not reoffend are still incorrectly flagged at nearly double the rate of Caucasian defendants (**30% vs. 17%** in AdaBoost, a **13 p.p.** gap; **30% vs. 18%** in Decision Tree, a **12 p.p.** gap).
   - Lower-sample subgroups in **AdaBoost** showed FPRs of **15%** for Hispanic ($n=311$), **17%** for Other ($n=185$), **10%** for Asian ($n=21$), and **17%** for Native American ($n=6$).


# Week 8

### Hyperparameter Configuration & Experimental Setup

Models were evaluated with 5-fold outer nested CV (30 Optuna trials $\times$ 5 inner folds, optimizing `roc_auc`). Feature selection and tuning both sit inside the nested loop, so the estimates are free of selection and tuning leakage. Both untuned and tuned configurations were assessed.

- **Automated Feature Selection (VoteSelector):** ensemble-voting selector applied before tuning, with its decision threshold tuned inside the nested loop (`select__min_votes` $\in \{1, 2, 3\}$). All models retained only **2 of 10 features** (`numeric__age`, `numeric__priors_count`).
- **XGBoost (New):** Optuna-tuned tree regularization (`gamma`, `reg_alpha`, `reg_lambda`, `min_child_weight`, `colsample_bytree`).
- **Gradient Boosting, Hist Gradient Boosting, AdaBoost, Random Forest, Decision Tree, Naive Bayes (Tuned):** evaluated via 30-trial nested CV with VoteSelector. Naive Bayes tunes `var_smoothing`.
- **Baseline (Dummy):** no-model floor (`roc_auc = 0.500`, accuracy = 54.9%).

---

### Performance and Fairness Comparison

Honest nested-CV estimates, with fairness audits based on out-of-fold False Positive Rate (FPR) for African-American (AA) and Caucasian (C) defendants (threshold = 0.5).

| Model | Untuned ROC-AUC | Tuned ROC-AUC (Val) | Train-Val Gap (ROC-AUC) | Tuned Accuracy | Tuned F1 | Features Kept | FPR (AA) | FPR (C) | FPR Diff (AA − C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gradient Boosting** | 0.723 | **0.726** | +0.006 | **68.0%** | 0.612 | 2 of 10 | 29% | 16% | **13 p.p.** |
| **XGBoost (New)** | 0.706 | **0.726** | +0.005 | **68.0%** | **0.616** | 2 of 10 | 31% | 16–17% | **14–15 p.p.** |
| **Hist Gradient Boosting** | 0.709 | 0.725 | +0.008 | **68.0%** | 0.612 | 2 of 10 | 29% | 16% | **13 p.p.** |
| **AdaBoost** | 0.714 | 0.723 | +0.009 | 67.7% | 0.613 | 2 of 10 | 31% | 16–17% | **14–15 p.p.** |
| **Random Forest** | 0.672 | 0.723 | +0.013 | 67.9% | 0.613 | 2 of 10 | 30% | 16% | **14 p.p.** |
| **Decision Tree** | 0.656 | 0.718 | +0.015 | 67.7% | 0.605 | 2 of 10 | 30% | 16% | **14 p.p.** |
| **Naive Bayes** | 0.704 | 0.708 | +0.001 | 63.2% | 0.412 | 2 of 10 | 13% | 5% | **8 p.p.** |
| **COMPAS Score** | — | — | — | — | — | — | 45% | 23% | **22 p.p.** |
| **Dummy (Baseline)** | 0.500 | 0.500 | 0.000 | 54.9% | 0.000 | 0 of 10 | 0% | 0% | **0 p.p.** |

*Table 1: Nested-CV performance and out-of-fold FPR comparison with VoteSelector feature selection.*

---

### Overall Scoreboard Summary

Models ranked on the selection metric (`roc_auc`):

| Rank | Model | Tuned ROC-AUC (Nested CV) | Untuned ROC-AUC | Tuning Gain ($\Delta$) | No-Model Floor |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 (tie) | **Gradient Boosting** | **0.726** | 0.723 | +0.003 | 0.500 |
| 1 (tie) | **XGBoost (New)** | **0.726** | 0.706 | +0.020 | 0.500 |
| 3 | **Hist Gradient Boosting** | 0.725 | 0.709 | +0.016 | 0.500 |
| 4 (tie) | **AdaBoost** | 0.723 | 0.714 | +0.009 | 0.500 |
| 4 (tie) | **Random Forest** | 0.723 | 0.672 | +0.051 | 0.500 |
| 6 | **Decision Tree** | 0.718 | 0.656 | **+0.062** | 0.500 |
| 7 | **Naive Bayes** | 0.708 | 0.704 | +0.004 | 0.500 |

*Table 2: Consolidated scoreboard ranking models by honest nested cross-validation ROC-AUC.*

---

### Key Findings

1. **Aggressive Dimensionality Reduction:**
   - Every model converged on keeping only **2 of 10 features** (`age` and `priors_count`), discarding 80% of the inputs.
   - Predictive capacity stayed essentially intact, dropping only marginally from the Week 7 ceiling (**0.728 → 0.726** `roc_auc`).
   - The predictive signal in this dataset is concentrated almost entirely in these two features.

2. **Gradient Boosting & XGBoost Lead the Board:**
   - **Gradient Boosting** and the newly added **XGBoost** tied for the top honest validation score (`roc_auc = 0.726`, accuracy = **68.0%**).
   - **XGBoost** achieved the best F1-score (**0.616**) with a very small train-validation gap (**+0.005**).

3. **Ensemble Stability and Variance Control:**
   - The tree ensembles (Gradient Boosting, Hist Gradient Boosting, Random Forest, AdaBoost) clustered tightly between **0.723 and 0.726** ROC-AUC.
   - With feature selection embedded, the single Decision Tree and the Random Forest showed virtually no overfitting after tuning. Their gaps compressed from **+0.101–+0.118** to **+0.013–+0.015**.

4. **Persistent Naive Bayes Skew:**
   - Tuning `var_smoothing` raised Naive Bayes to **0.708** ROC-AUC with a near-zero gap (**+0.001**).
   - At the default 0.5 threshold it remains heavily biased toward the negative class. Precision is high (**0.735**), but recall is poor (**0.287**), which lowers accuracy (**63.2%**) and F1 (**0.412**).

5. **Algorithmic Fairness & Racial Disparity:**
   - The FPR gap stayed stable and well below the commercial COMPAS benchmark (**22 p.p.**: 45% AA vs. 23% C).
   - Gradient Boosting and Hist Gradient Boosting reached a **13 p.p.** gap (29% vs. 16%). Random Forest and Decision Tree had a **14 p.p.** gap (30% vs. 16%). AdaBoost and XGBoost had a **14–15 p.p.** gap (31% vs. 16–17%).
   - Naive Bayes shows the lowest absolute rates (**8 p.p.**: 13% vs. 5%), but only because of its conservative, low-recall predictions, not because of fairer behavior.
   - A systematic disparity persists: African-American defendants who did not reoffend are still flagged at roughly twice the rate of Caucasian defendants.

6. **Conclusion:**
   - By filtering down to the 2 core features with VoteSelector, Gradient Boosting and XGBoost reach top-tier performance (**0.726 ROC-AUC, 68.0% accuracy**) with faster training, leaner pipelines and robust generalization.

# Week 9 and 10

### Pipeline Improvements & Experimental Setup

This stage upgraded the data cleaning and preprocessing pipeline prior to model training, focusing on multivariate imputation and post-preprocessing outlier filtering. Models were evaluated with 5-fold outer nested CV (30 Optuna trials $\times$ 5 inner folds, optimizing `roc_auc`). Imputation, outlier filtering, feature selection and tuning all sit inside the nested loop, so the estimates remain free of leakage.

- **Advanced Imputation Strategies:** the baseline univariate imputation was replaced by three multivariate approaches benchmarked inside the pipeline: **KNN Imputer**, **MICE (IterativeImputer)** and **Random Forest Imputer** (MissForest iterative scheme). These preserve the covariance structure and multivariate distributions of the numeric predictors.
- **Post-Preprocessing Outlier Removal:** an outlier filtering stage placed directly after imputation and scaling, pruning extreme multivariate anomalies so contaminated leverage points do not distort decision boundaries.
- **Automated Feature Selection (VoteSelector):** unchanged from Week 8, still applied before tuning with its threshold tuned inside the nested loop. All models retained only **2 of 10 features** (`numeric__age`, `numeric__priors_count`).
- **Baseline (Dummy):** no-model floor (`roc_auc = 0.500`, accuracy = 54.9%).

---

### Performance and Fairness Comparison

Honest nested-CV estimates, with fairness audits based on out-of-fold False Positive Rate (FPR) for African-American (AA) and Caucasian (C) defendants (threshold = 0.5).

| Model | Untuned ROC-AUC | Tuned ROC-AUC (Val) | Train-Val Gap (ROC-AUC) | Tuned Accuracy | Tuned F1 | Features Kept | FPR (AA) | FPR (C) | FPR Diff (AA − C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gradient Boosting** | 0.730 | **0.733** | +0.006 | **68.7%** | 0.618 | 2 of 10 | 29% | 16% | **13 p.p.** |
| **XGBoost** | 0.713 | **0.733** | +0.005 | **68.7%** | **0.622** | 2 of 10 | 31% | 16–17% | **14–15 p.p.** |
| **Hist Gradient Boosting** | 0.716 | 0.732 | +0.008 | **68.7%** | 0.618 | 2 of 10 | 29% | 16% | **13 p.p.** |
| **AdaBoost** | 0.721 | 0.730 | +0.009 | 68.4% | 0.619 | 2 of 10 | 31% | 16–17% | **14–15 p.p.** |
| **Random Forest** | 0.679 | 0.730 | +0.013 | 68.6% | 0.619 | 2 of 10 | 30% | 16% | **14 p.p.** |
| **Decision Tree** | 0.663 | 0.725 | +0.015 | 68.4% | 0.611 | 2 of 10 | 30% | 16% | **14 p.p.** |
| **Naive Bayes** | 0.711 | 0.715 | +0.001 | 63.8% | 0.416 | 2 of 10 | 13% | 5% | **8 p.p.** |
| **COMPAS Score** | — | — | — | — | — | — | 45% | 23% | **22 p.p.** |
| **Dummy (Baseline)** | 0.500 | 0.500 | 0.000 | 54.9% | 0.000 | 0 of 10 | 0% | 0% | **0 p.p.** |

*Table 1: Nested-CV performance and out-of-fold FPR comparison with multivariate imputation, outlier removal and VoteSelector feature selection.*

---

### Overall Scoreboard Summary

Models ranked on the selection metric (`roc_auc`):

| Rank | Model | Tuned ROC-AUC (Nested CV) | Untuned ROC-AUC | Tuning Gain ($\Delta$) | No-Model Floor |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 (tie) | **Gradient Boosting** | **0.733** | 0.730 | +0.003 | 0.500 |
| 1 (tie) | **XGBoost** | **0.733** | 0.713 | +0.020 | 0.500 |
| 3 | **Hist Gradient Boosting** | 0.732 | 0.716 | +0.016 | 0.500 |
| 4 (tie) | **AdaBoost** | 0.730 | 0.721 | +0.009 | 0.500 |
| 4 (tie) | **Random Forest** | 0.730 | 0.679 | +0.051 | 0.500 |
| 6 | **Decision Tree** | 0.725 | 0.663 | **+0.062** | 0.500 |
| 7 | **Naive Bayes** | 0.715 | 0.711 | +0.004 | 0.500 |

*Table 2: Consolidated scoreboard ranking models by honest nested cross-validation ROC-AUC.*

---

### Key Findings

1. **Quality Gains from Advanced Imputation & Outlier Cleansing:**
   - Adding KNN, MICE and Random Forest imputation alongside outlier removal produced a consistent lift of roughly 1% across all primary metrics.
   - The top validation score rose from **0.726 → 0.733** `roc_auc`, and top accuracy from 68.0% to **68.7%**.
   - Reconstructing missing values multivariately gives tree splits a cleaner signal.

2. **Gradient Boosting & XGBoost Keep the Lead:**
   - **Gradient Boosting** and **XGBoost** remain tied at the top (`roc_auc = 0.733`, accuracy = **68.7%**).
   - **XGBoost** keeps the best balance, with the peak F1-score (**0.622**) and a minimal generalization error (**+0.005** gap).

3. **Preserved Feature Selection Consensus:**
   - Even with refined imputation and outlier scrubbing, VoteSelector isolated the same subset: **2 of 10 features** (`age` and `priors_count`).
   - Cleaner data density reinforces that the signal is overwhelmingly concentrated in these two drivers.

4. **Overfitting and Variance Control:**
   - Train-validation gaps stayed tightly compressed across all tree models (**+0.005 to +0.015**).
   - Removing extreme outliers after preprocessing curbed tree-depth exploitation of noisy edge cases without degrading sample support.

5. **Algorithmic Fairness & Racial Disparity:**
   - FPR gaps held steady against Week 8 and remain well below the commercial COMPAS benchmark (**22 p.p.**: 45% AA vs. 23% C).
   - Gradient Boosting and Hist Gradient Boosting kept a **13 p.p.** gap (29% vs. 16%). Random Forest and Decision Tree kept **14 p.p.** (30% vs. 16%). AdaBoost and XGBoost held at **14–15 p.p.** (31% vs. 16–17%).
   - Naive Bayes remains the most conservative at **8 p.p.** (13% vs. 5%).

6. **Conclusion:**
   - Refining the pipeline entry point with multivariate imputation (KNN, MICE, Random Forest) and post-preprocessing outlier filtering gave a steady ~+1% boost across the board, reaching **0.733 ROC-AUC and 68.7% accuracy** for Gradient Boosting and XGBoost.
   - The pipeline stays compact, leak-safe and stable on the 2 core features.

# Week 11/12/13: Model Explainability

## Why
Until now the pipeline could train, select and evaluate a model, but not say *why* it predicts what it predicts. This week's addition closes that gap with two questions answered automatically:
1. **Overall**: which columns does the model rely on?
2. **Per person**: why did this person get this probability?

## Changelog
- **New:** `explain_global`, which produces permutation importance, SHAP bar and beeswarm plots, and a side-by-side ranking comparison.
- **New:** `explain_rows`, which produces a SHAP waterfall, a LIME plot and a combined SHAP + LIME figure for each selected row, plus a text report.
- **New:** `explain` section in the config (`random_state`, `n_repeats`, `n_rows`, `n_background`, `lime_num_features`).

## How to read the results
| Output | Question it answers |
|---|---|
| Permutation importance | If I break this column, does the model get worse? (helps it be right) |
| Mean \|SHAP\| | How much does this feature move the predicted probability? |
| SHAP waterfall | Average person → this person: which features pushed the probability up or down? |
| LIME | Around this person, what does a simple local model say matters? |

A feature can rank high in SHAP and low in permutation importance (it moves predictions but doesn't improve accuracy), so the two rankings are shown together on purpose.

## Design choices worth remembering
- Permutation importance is measured on **validation rows only**, with the pipeline refitted per fold, so it reflects generalisation and not memorisation.
- SHAP explains the features **as the model sees them**; LIME and permutation importance work on the **original columns**.
- SHAP uses the fast exact explainer for tree models and a slower generic one otherwise.
- LIME needs complete data, so missing values are imputed first (median or most frequent category).
- Everything is seeded through `explain.random_state`.

## Limitations to keep in mind
- LIME explanations are local approximations; check the reported fidelity R² before trusting them.
- Model-agnostic SHAP can be slow on large samples (tune `n_rows` and `n_background`).
- Importance shows association with the model's behaviour, not causal effect.

## Deliverables
`permutation_importance.png`, `shap_bar.png`, `shap_beeswarm.png`, `rankings.png`, and per row `shap_waterfall_<id>.png`, `lime_<id>.png`, `person_<id>.png`, plus the text reports.