# Fairness audit: results by gender and age

A descriptive audit of the frozen LightGBM model, run on 2026-12-24 after the test window had been scored. Nothing was changed: not the features, the model, the calibration or the cutoff. **Any later change made because of these results creates a version 2, and the test window is no longer a clean test of it.**

This report does not say the model is fair or that it meets any legal standard. Approval here is simulated from a cutoff that no lender has used, and the data is a competition dataset.

## Method

Gender and age were used only to group results. Neither is a model input. The predictions were rebuilt from the frozen settings and matched the published Gini, approval rate and declined count on both windows before any group figure was computed. The method was written down first ([plan](plan.md), section 12).

Age is taken at the decision date from the dataset's birth date fields. Dates in this dataset may have been transformed, so treat ages as approximate. No case fell into an unknown gender or age group. A group would be flagged small under 500 cases or 50 defaults, and none was.

Brackets are 95% intervals. The reference groups are female and 35-44, the largest in each dimension. Intervals are not adjusted for the number of comparisons, and with samples this large a very small gap can be statistically clear without mattering.

## Findings

Calibration differs far more than approval. On test the model predicted 1.23 times the observed defaults overall. By group:

- Age 65 and over: 2.46 times, and 55-64: 2.32. Risk is heavily overstated.
- Under 25: 0.44 times. Risk is understated by more than half, while the observed default rate is 6.0%, the highest of any age band.
- Female: 1.59 times. Male: 0.85.

The same direction appears on validation for gender (female 1.20, male 0.79) and for under 25 (0.75) and 55-64 (1.41). Validation calibration is in sample, fitted on these same cases, so its overall ratio is 1.00 by construction.

Women were approved slightly less often than men although they defaulted less, in both windows: 96.1% against 96.8% on test (default 1.76% and 2.99%) and 91.3% against 91.7% on validation (3.79% and 5.62%). Put as declines, about 3.4% of women who did not default would have been declined on test, against 2.7% of men. The gap is small in points and this audit does not establish its cause.

Approval among non-defaulters is the share of people who did not default and would have been approved. On test it runs from 96.0% (55-64) to 97.9% (45-54), and is 96.6% for women against 97.3% for men. The gaps are wider on validation: 89.3% for under 25 against 95.5% for 65 and over.

The age pattern in approvals moved between windows. On validation, approval rose steadily with age. On test, the 55-64 and 65 and over bands were approved less often than 35-54 (95.7% and 95.6% against 96.9% and 97.6%), although they defaulted less often. Under 25 was approved at 96.3%, close to the overall 96.3%, despite defaulting at 6.0%. This audit does not establish why.

Ranking quality (AUC) is lowest for under 25 (0.772) and 65 and over (0.815) and highest around 35-54.

## Test window, weeks 70 to 91

| Group | Cases | Defaults | Approval rate | Approval among non-defaulters | Observed default rate |
|---|---|---|---|---|---|
| all cases | 223,932 | 4,914 | 96.3% (96.3 to 96.4) | 96.8% (96.8 to 96.9) | 2.2% (2.1 to 2.3) |
| female | 144,384 | 2,539 | 96.1% (96.0 to 96.2) | 96.6% (96.5 to 96.7) | 1.8% (1.7 to 1.8) |
| male | 79,548 | 2,375 | 96.8% (96.6 to 96.9) | 97.3% (97.2 to 97.4) | 3.0% (2.9 to 3.1) |
| under 25 | 9,827 | 589 | 96.3% (96.0 to 96.7) | 97.3% (96.9 to 97.6) | 6.0% (5.5 to 6.5) |
| 25-34 | 43,295 | 1,389 | 96.0% (95.8 to 96.1) | 96.7% (96.5 to 96.8) | 3.2% (3.0 to 3.4) |
| 35-44 | 47,789 | 1,135 | 96.9% (96.7 to 97.1) | 97.4% (97.3 to 97.6) | 2.4% (2.2 to 2.5) |
| 45-54 | 38,164 | 700 | 97.6% (97.4 to 97.7) | 97.9% (97.8 to 98.1) | 1.8% (1.7 to 2.0) |
| 55-64 | 47,362 | 622 | 95.7% (95.5 to 95.8) | 96.0% (95.8 to 96.2) | 1.3% (1.2 to 1.4) |
| 65 and over | 37,495 | 479 | 95.6% (95.4 to 95.8) | 96.1% (95.8 to 96.2) | 1.3% (1.2 to 1.4) |

| Group | Predicted PD | Observed default rate | Predicted over observed | AUC |
|---|---|---|---|---|
| all cases | 2.70% | 2.19% | 1.23 (1.19 to 1.27) | 0.821 (0.816 to 0.826) |
| female | 2.79% | 1.76% | 1.59 (1.53 to 1.65) | 0.842 (0.834 to 0.849) |
| male | 2.53% | 2.99% | 0.85 (0.82 to 0.88) | 0.807 (0.799 to 0.815) |
| under 25 | 2.63% | 5.99% | 0.44 (0.41 to 0.47) | 0.772 (0.755 to 0.792) |
| 25-34 | 2.78% | 3.21% | 0.87 (0.83 to 0.92) | 0.828 (0.817 to 0.838) |
| 35-44 | 2.38% | 2.38% | 1.00 (0.95 to 1.05) | 0.850 (0.840 to 0.860) |
| 45-54 | 2.14% | 1.83% | 1.17 (1.09 to 1.25) | 0.850 (0.837 to 0.863) |
| 55-64 | 3.05% | 1.31% | 2.32 (2.14 to 2.50) | 0.830 (0.815 to 0.847) |
| 65 and over | 3.15% | 1.28% | 2.46 (2.26 to 2.70) | 0.815 (0.797 to 0.835) |

Gaps against the reference group. Rates are in percentage points.

| Comparison | Approval | Approval, non-defaulters | Observed default | Predicted over observed | AUC |
|---|---|---|---|---|---|
| male vs female | +0.7 (+0.5 to +0.8) | +0.7 (+0.6 to +0.9) | +1.2 (+1.1 to +1.4) | -0.74 (-0.82 to -0.68) | -0.035 (-0.046 to -0.025) |
| under 25 vs 35-44 | -0.6 (-1.0 to -0.2) | -0.2 (-0.5 to +0.2) | +3.6 (+3.1 to +4.1) | -0.56 (-0.63 to -0.51) | -0.079 (-0.097 to -0.056) |
| 25-34 vs 35-44 | -0.9 (-1.2 to -0.7) | -0.8 (-1.0 to -0.5) | +0.8 (+0.6 to +1.0) | -0.14 (-0.21 to -0.07) | -0.022 (-0.036 to -0.007) |
| 45-54 vs 35-44 | +0.7 (+0.4 to +0.9) | +0.5 (+0.3 to +0.7) | -0.5 (-0.7 to -0.3) | +0.17 (+0.06 to +0.26) | -0.000 (-0.016 to +0.017) |
| 55-64 vs 35-44 | -1.3 (-1.5 to -1.0) | -1.4 (-1.7 to -1.2) | -1.1 (-1.2 to -0.9) | +1.32 (+1.13 to +1.50) | -0.020 (-0.038 to -0.002) |
| 65 and over vs 35-44 | -1.3 (-1.6 to -1.0) | -1.4 (-1.6 to -1.1) | -1.1 (-1.3 to -0.9) | +1.46 (+1.26 to +1.69) | -0.036 (-0.056 to -0.015) |

## Validation window, weeks 56 to 69

| Group | Cases | Defaults | Approval rate | Approval among non-defaulters | Observed default rate |
|---|---|---|---|---|---|
| all cases | 154,419 | 6,981 | 91.5% (91.3 to 91.6) | 93.0% (92.8 to 93.1) | 4.5% (4.4 to 4.6) |
| female | 92,922 | 3,522 | 91.3% (91.1 to 91.5) | 92.7% (92.5 to 92.8) | 3.8% (3.7 to 3.9) |
| male | 61,497 | 3,459 | 91.7% (91.5 to 91.9) | 93.5% (93.3 to 93.7) | 5.6% (5.4 to 5.8) |
| under 25 | 7,986 | 655 | 86.8% (86.1 to 87.6) | 89.3% (88.6 to 90.0) | 8.2% (7.6 to 8.8) |
| 25-34 | 36,970 | 2,078 | 89.1% (88.8 to 89.4) | 91.2% (90.9 to 91.4) | 5.6% (5.4 to 5.9) |
| 35-44 | 38,323 | 1,830 | 91.4% (91.1 to 91.7) | 93.0% (92.7 to 93.3) | 4.8% (4.6 to 5.0) |
| 45-54 | 28,554 | 1,171 | 92.3% (92.0 to 92.6) | 93.7% (93.4 to 93.9) | 4.1% (3.9 to 4.3) |
| 55-64 | 26,054 | 740 | 93.3% (93.0 to 93.6) | 94.2% (93.9 to 94.5) | 2.8% (2.6 to 3.0) |
| 65 and over | 16,532 | 507 | 94.7% (94.3 to 95.0) | 95.5% (95.1 to 95.8) | 3.1% (2.8 to 3.3) |

| Group | Predicted PD | Observed default rate | Predicted over observed | AUC |
|---|---|---|---|---|
| all cases | 4.52% | 4.52% | 1.00 (0.98 to 1.02) | 0.827 (0.823 to 0.831) |
| female | 4.57% | 3.79% | 1.20 (1.17 to 1.24) | 0.837 (0.831 to 0.843) |
| male | 4.45% | 5.62% | 0.79 (0.77 to 0.81) | 0.819 (0.811 to 0.825) |
| under 25 | 6.19% | 8.20% | 0.75 (0.71 to 0.81) | 0.783 (0.768 to 0.801) |
| 25-34 | 5.21% | 5.62% | 0.93 (0.89 to 0.97) | 0.823 (0.815 to 0.832) |
| 35-44 | 4.51% | 4.78% | 0.94 (0.90 to 0.98) | 0.834 (0.825 to 0.843) |
| 45-54 | 4.16% | 4.10% | 1.02 (0.97 to 1.06) | 0.835 (0.825 to 0.845) |
| 55-64 | 4.01% | 2.84% | 1.41 (1.31 to 1.51) | 0.821 (0.807 to 0.836) |
| 65 and over | 3.61% | 3.07% | 1.18 (1.09 to 1.28) | 0.792 (0.771 to 0.811) |

Gaps against the reference group. Rates are in percentage points.

| Comparison | Approval | Approval, non-defaulters | Observed default | Predicted over observed | AUC |
|---|---|---|---|---|---|
| male vs female | +0.4 (+0.1 to +0.7) | +0.8 (+0.5 to +1.1) | +1.8 (+1.6 to +2.1) | -0.41 (-0.46 to -0.37) | -0.019 (-0.028 to -0.010) |
| under 25 vs 35-44 | -4.5 (-5.4 to -3.8) | -3.7 (-4.4 to -2.9) | +3.4 (+2.8 to +4.1) | -0.19 (-0.25 to -0.12) | -0.050 (-0.069 to -0.031) |
| 25-34 vs 35-44 | -2.3 (-2.7 to -1.8) | -1.9 (-2.3 to -1.4) | +0.8 (+0.5 to +1.2) | -0.02 (-0.07 to +0.04) | -0.010 (-0.022 to +0.001) |
| 45-54 vs 35-44 | +0.9 (+0.5 to +1.4) | +0.7 (+0.2 to +1.1) | -0.7 (-1.0 to -0.4) | +0.07 (+0.00 to +0.14) | +0.001 (-0.012 to +0.015) |
| 55-64 vs 35-44 | +2.0 (+1.5 to +2.4) | +1.2 (+0.8 to +1.6) | -1.9 (-2.2 to -1.7) | +0.47 (+0.36 to +0.57) | -0.012 (-0.029 to +0.005) |
| 65 and over vs 35-44 | +3.3 (+2.9 to +3.7) | +2.4 (+2.0 to +2.9) | -1.7 (-2.1 to -1.4) | +0.23 (+0.13 to +0.35) | -0.041 (-0.063 to -0.020) |

Source: [phase5.json](../reports/phase5.json). Aggregate figures only.
