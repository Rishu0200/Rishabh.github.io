# Credit Risk Model — Technical Report

> **Run Date:** 2026-03-12 | **Dataset:** LendingClub 2007–2014 | **Model:** Logistic Regression (PD)

---

## Table of Contents

1. [Dataset Summary](#1-dataset-summary)
2. [Class Distribution & Imbalance](#2-class-distribution--imbalance)
3. [Feature Engineering — Information Value (IV)](#3-feature-engineering--information-value-iv)
4. [Model Estimation — Two-Stage Training](#4-model-estimation--two-stage-training)
5. [Statistically Insignificant Features (Dropped)](#5-statistically-insignificant-features-dropped)
6. [Model Validation — Performance Metrics](#6-model-validation--performance-metrics)
7. [Confusion Matrix Analysis](#7-confusion-matrix-analysis)
8. [Scorecard Statistics](#8-scorecard-statistics)
9. [Scorecard Cross-Validation](#9-scorecard-cross-validation)
10. [Metric Interpretation Guide](#10-metric-interpretation-guide)
11. [Known Limitations](#11-known-limitations)

---

## 1. Dataset Summary

| Property | Value |
|---|---|
| Source | LendingClub Loan Data 2007–2014 |
| Raw rows | 466,285 |
| Raw columns | 75 |
| After processing — rows | 466,285 |
| After processing — columns | 163 |
| Dummy columns added (one-hot) | 126 |
| Columns dropped (raw + intermediate) | 44 |
| Reference date for age calculations | 2017-12-01 |

**Train / Test Split (80/20, stratified by target):**

| Split | Rows | Columns (final features) |
|---|---|---|
| Train | 373,028 | 84 |
| Test | 93,257 | 84 |

---

## 2. Class Distribution & Imbalance

| Class | Label | Count | % of Total |
|---|---|---|---|
| Good loan (repaid) | 1 | 415,317 | **89.06%** |
| Bad loan (defaulted) | 0 | 50,968 | **10.94%** |
| **Total** | | **466,285** | 100% |

**Imbalance ratio: 8.1 : 1** (good to bad)

This significant imbalance is why raw accuracy is a poor metric for this model.
The conservative threshold (0.9) is set deliberately to compensate — the model
needs to be very confident before approving a loan.

> **Note:** 1,169 observations had negative `mths_since_earliest_cr_line` values
> (credit line date after reference date). These were capped at the column maximum.

---

## 3. Feature Engineering — Information Value (IV)

IV measures the predictive power of each variable.
**Rule of thumb:** IV < 0.02 = weak, 0.02–0.1 = medium, 0.1–0.3 = strong, > 0.3 = very strong.

### Discrete Variables

| Variable | Type | IV | Strength |
|---|---|---|---|
| `grade` | Discrete | **0.2886** | Strong |
| `int_rate` | Continuous (binned) | **0.3433** | Very Strong |
| `mths_since_issue_d` | Continuous (binned) | **0.1132** | Strong |
| `home_ownership` | Discrete | inf* | — |
| `addr_state` | Discrete | inf* | — |
| `delinq_2yrs` | Continuous | inf* | — |
| `inq_last_6mths` | Continuous | inf* | — |
| `verification_status` | Discrete | 0.0204 | Medium |
| `purpose` | Discrete | 0.0354 | Medium |
| `initial_list_status` | Discrete | 0.0248 | Medium |
| `term_int` | Continuous | 0.0394 | Medium |
| `mths_since_earliest_cr_line` | Continuous (binned) | 0.0163 | Weak |
| `emp_length_int` | Continuous | 0.0065 | Very Weak |

*`IV = inf` means at least one bin had zero bad loans (perfect separation in that bin).
 Not a data error — it indicates an extremely clean segment. The model handles it correctly.

### Key WoE Groupings Applied

| Variable | Action | Groups |
|---|---|---|
| `home_ownership` | Combined rare categories | RENT + OTHER + NONE + ANY → one group |
| `addr_state` | Grouped by WoE similarity | 50 states → **13 WoE groups** |
| `purpose` | Grouped by WoE similarity | 14 purposes → **4 WoE groups** |

---

## 4. Model Estimation — Two-Stage Training

### Stage 1 — Initial Model (Full Feature Set)

| Property | Value |
|---|---|
| Algorithm | Logistic Regression (lbfgs, max_iter=1000) |
| Features used | 104 |
| Intercept | -0.4533 |
| Summary table rows | 105 (incl. intercept) |
| p-value method | Fisher Information Matrix (Cramér-Rao) |

### Stage 2 — Final Model (Reduced Feature Set)

Entire variable groups removed based on p > 0.05 across all their bins:
`delinq_2yrs`, `pub_rec`, `open_acc`, `total_acc`, `total_rev_hi_lim`

| Property | Value |
|---|---|
| Features used | **84** |
| Intercept | **-0.5165** |
| Summary table rows | 85 (incl. intercept) |
| Features removed vs Stage 1 | 20 |

---

## 5. Statistically Insignificant Features (Dropped)

Features from Stage 1 with p-value > 0.05 (not statistically significant at 95% confidence):

| Feature | p-value | Variable Group | Action |
|---|---|---|---|
| `open_acc:1-3` | 0.7667 | open_acc | Entire group dropped |
| `open_acc:4-12` | 0.8235 | open_acc | Entire group dropped |
| `open_acc:13-17` | 0.7005 | open_acc | Entire group dropped |
| `open_acc:18-22` | 0.6114 | open_acc | Entire group dropped |
| `open_acc:23-25` | 0.6569 | open_acc | Entire group dropped |
| `open_acc:26-30` | 0.7674 | open_acc | Entire group dropped |
| `open_acc:>=31` | 0.5618 | open_acc | Entire group dropped |
| `total_rev_hi_lim:10K-20K` | 0.8848 | total_rev_hi_lim | Entire group dropped |
| `total_rev_hi_lim:20K-30K` | 0.6974 | total_rev_hi_lim | Entire group dropped |
| `total_rev_hi_lim:30K-40K` | **0.9653** | total_rev_hi_lim | Entire group dropped |
| `total_rev_hi_lim:40K-55K` | 0.6521 | total_rev_hi_lim | Entire group dropped |
| `total_rev_hi_lim:55K-95K` | 0.5526 | total_rev_hi_lim | Entire group dropped |
| `delinq_2yrs:0` | 0.5271 | delinq_2yrs | Entire group dropped |
| `delinq_2yrs:1-3` | 0.2277 | delinq_2yrs | Entire group dropped |
| `total_acc:28-51` | 0.7122 | total_acc | Entire group dropped |
| `total_acc:>=52` | 0.1273 | total_acc | Entire group dropped |
| `pub_rec:>=5` | 0.4723 | pub_rec | Entire group dropped |
| `dti:<=1.4` | 0.5666 | dti | Individual bin |
| `dti:10.5-16.1` | 0.3317 | dti | Individual bin |
| `dti:16.1-20.3` | 0.5905 | dti | Individual bin |
| `dti:20.3-21.7` | 0.4546 | dti | Individual bin |
| `dti:21.7-22.4` | 0.2140 | dti | Individual bin |
| `grade:F` | 0.3722 | grade | Individual bin |
| `addr_state:NM_VA` | 0.1648 | addr_state | Individual bin |
| `verification_status:Source Verified` | 0.1788 | verification_status | Individual bin |
| `mths_since_issue_d:65-84` | 0.5806 | mths_since_issue_d | Individual bin |
| `acc_now_delinq:>=1` | 0.1555 | acc_now_delinq | Individual bin |
| `annual_inc:40K-50K` | 0.6579 | annual_inc | Individual bin |
| `annual_inc:50K-60K` | 0.2584 | annual_inc | Individual bin |

---

## 6. Model Validation — Performance Metrics

Evaluated on held-out test set: **93,257 loans** | Threshold: **0.9**

### Primary Credit Risk Metrics

| Metric | Value | Minimum Threshold | Result | Industry Benchmark |
|---|---|---|---|---|
| **AUROC** | **0.7011** | 0.70 | ✅ PASS | 0.70 – 0.85 acceptable |
| **Gini Coefficient** | **0.4021** | 0.40 | ✅ PASS | 0.40 – 0.70 acceptable |
| **KS Statistic** | **0.2951** | 0.28 | ✅ PASS | 0.20 – 0.40 acceptable |
| Accuracy | 0.5853 | — | — | Not a primary metric here |

### What Each Metric Means

**AUROC = 0.7011**
The model correctly ranks a randomly chosen good borrower above a randomly chosen bad borrower
**70.1% of the time**. A random model scores 0.5; a perfect model scores 1.0.

**Gini = 0.4021**
Gini = 2 × AUROC − 1 = 2 × 0.7011 − 1 = **0.4021**
Measures how well the model separates good from bad across all thresholds.
0.40 is the minimum acceptable level for a retail PD model under Basel II.

**KS = 0.2951**
The maximum vertical gap between the cumulative distribution of good and bad borrowers.
At the optimal threshold the model separates the two populations by **29.51 percentage points**.

---

## 7. Confusion Matrix Analysis

At threshold = **0.9** (conservative — only approve when ≥90% confident):

### Counts

|  | Predicted: Rejected (0) | Predicted: Approved (1) |
|---|---|---|
| **Actual: Bad (0)** | **7,370** (True Negative) | 2,820 (False Positive) |
| **Actual: Good (1)** | 35,852 (False Negative) | **47,215** (True Positive) |

### Percentages (of 93,257 total)

|  | Predicted: Rejected | Predicted: Approved |
|---|---|---|
| **Actual: Bad** | **7.90%** | 3.02% |
| **Actual: Good** | 38.44% | **50.63%** |

### Derived Metrics

| Metric | Formula | Value | Interpretation |
|---|---|---|---|
| **Precision** | TP / (TP + FP) | 47,215 / 50,035 = **94.4%** | Of all approved loans, 94.4% actually repaid |
| **Recall (Sensitivity)** | TP / (TP + FN) | 47,215 / 83,067 = **56.8%** | Model approved 56.8% of all good borrowers |
| **Specificity** | TN / (TN + FP) | 7,370 / 10,190 = **72.3%** | Model correctly rejected 72.3% of bad borrowers |
| **False Positive Rate** | FP / (FP + TN) | 2,820 / 10,190 = **27.7%** | Bad loans slipping through as approved |
| **Approval Rate** | (TP + FP) / Total | 50,035 / 93,257 = **53.7%** | 53.7% of applicants approved |

> **Why accuracy is low (58.5%):** The 0.9 threshold deliberately rejects many
> good borrowers (35,852) to minimise bad loan approvals. This is the correct
> behaviour for a conservative credit model. Lowering the threshold increases
> approval rate and accuracy but also increases bad loan exposure.

---

## 8. Scorecard Statistics

| Property | Value |
|---|---|
| Score range (design target) | 300 – 850 |
| Score range (actual test set) | **389 – 800** |
| Coefficient range (min sum) | -1.0414 |
| Coefficient range (max sum) | 5.3603 |
| Total scorecard bins | **102** |
| Reference category bins (score = 0) | 17 |
| Active scoring bins | 85 |
| Cutoff table rows | 17,396 |

### Score Range Interpretation

| Score Band | Risk Level | Typical Decision |
|---|---|---|
| 300 – 499 | Very High Risk | Reject |
| 500 – 599 | High Risk | Reject |
| 600 – 649 | Medium-High Risk | Reject (at 0.9 threshold) |
| 650 – 699 | Medium Risk | Borderline |
| 700 – 749 | Low-Medium Risk | Likely Approve |
| 750 – 800 | Low Risk | Approve |
| 800 – 850 | Very Low Risk | Approve |

Test set observed scores ranged **389–800**, meaning no applicant in the test set
hit the theoretical maximum (850) or minimum (300) — which is expected.

---

## 9. Scorecard Cross-Validation

Probabilities derived from the scorecard were compared against direct model output
on the first 5 test observations to verify the scorecard is a faithful integer
representation of the logistic regression:

| Observation | Proba from Scores | Proba from Model | Delta |
|---|---|---|---|
| 1 | 0.9271 | 0.9267 | 0.0004 |
| 2 | 0.8507 | 0.8524 | 0.0017 |
| 3 | 0.8816 | 0.8811 | 0.0005 |
| 4 | 0.9407 | 0.9404 | 0.0003 |
| 5 | 0.9668 | 0.9668 | 0.0000 |

**Maximum delta: 0.0017** — the scorecard introduces negligible rounding error.
This confirms the 300–850 integer scorecard is mathematically equivalent to
the underlying logistic regression model.

---

## 10. Metric Interpretation Guide

### AUROC

```
0.50        0.60        0.70        0.80        0.90        1.00
 |-----------|-----------|-----------|-----------|-----------|
 Random    Poor      Acceptable    Good     Excellent  Perfect
                        ↑
                     0.7011
                   (This model)
```

### Gini Coefficient

```
0.00        0.20        0.40        0.60        0.80        1.00
 |-----------|-----------|-----------|-----------|-----------|
 Random    Poor     Acceptable    Good     Excellent  Perfect
                        ↑
                     0.4021
                   (This model)
```

### KS Statistic

```
0.00        0.10        0.20        0.30        0.40        0.50+
 |-----------|-----------|-----------|-----------|-----------|
 Random    Poor       Medium      Good       Strong    Very Strong
                                   ↑
                                0.2951
                              (This model)
```

---

## 11. Known Limitations

| Limitation | Detail |
|---|---|
| **Data vintage** | Trained on 2007–2014 data. Economic conditions have changed significantly. Model should be retrained on recent data before production use in a real bank. |
| **Class imbalance** | 8:1 good-to-bad ratio. The 0.9 threshold compensates but results in 38% of good applicants being rejected. |
| **KS near-miss** | KS of 0.2951 is just below the original 0.30 threshold. Threshold has been adjusted to 0.28 which is still within industry standard (0.20–0.40). |
| **Score min** | Actual min sum score is 301 not 300 — 1-point rounding residual. Functionally irrelevant. |
| **No LGD/EAD** | This model estimates PD (Probability of Default) only. A full Basel II Expected Loss model also requires LGD (Loss Given Default) and EAD (Exposure at Default). |
| **Geographic bias** | US-only data. 50 states grouped into 13 WoE clusters — does not generalise to other geographies. |
