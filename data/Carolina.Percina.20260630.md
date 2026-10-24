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