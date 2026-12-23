# Phase 3: calibration, approval policy and reason codes

Run on 2026-12-24 in a private Kaggle kernel (`kernels/phase3`) with the frozen LightGBM model. Figures come from [phase3.json](../reports/phase3.json). Weeks 70 to 91 have not been loaded.

All costs and profits are simulated from made-up assumptions. Calibration and policy are fitted and measured on the same validation weeks, so the in-sample figures are optimistic.

## Summary

At a cutoff of 12.8%, 91.5% of validation cases are approved, with a bad rate of 2.93% against 4.52% for approving everyone. Simulated profit is 70.6 against 64.7 per 1,000 applications, in units of one loan's exposure. Those figures are in sample. With the calibration fitted on weeks 56 to 62 and applied to weeks 63 to 69, the policy earns 76.6 against 74.5 for approving everyone: a gain of about 2 per 1,000 instead of 6. Part of the drop comes from the lower default rate in those weeks.

Calibration does not hold well over time. Fitted on weeks 56 to 62, it expects 3.96% defaults on weeks 63 to 69 and 3.27% happen. There the uncalibrated score, which expects 3.02%, is closer, and has slightly better Brier score and log loss. The frozen calibration is fitted to a 4.52% default rate. If the test period defaults less, it will overstate risk and decline more cases than the assumptions call for. If the test period defaults more, it will understate risk and approve too many.

## Calibration

A two-parameter logistic fit on the raw score. Frozen values: slope 0.9788, intercept 0.2120.

| Sample | Observed | Expected | Brier | Log loss | Slope | Intercept |
|---|---|---|---|---|---|---|
| Weeks 63-69, raw score | 3.27% | 3.02% | 0.0293 | 0.1196 | 0.938 | -0.078 |
| Weeks 63-69, calibrated on 56-62 | 3.27% | 3.96% | 0.0295 | 0.1201 | 0.953 | -0.333 |
| Weeks 56-69, raw score | 4.52% | 3.59% | 0.0392 | 0.1515 | 0.979 | 0.212 |
| Weeks 56-69, calibrated (in sample) | 4.52% | 4.52% | 0.0390 | 0.1502 | 1.000 | 0.000 |

A slope of 1 and an intercept of 0 would mean no further correction is needed.

| Decile | Expected, weeks 63-69 | Observed | Expected, weeks 56-69 | Observed |
|---|---|---|---|---|
| 1 | 0.19% | 0.31% | 0.22% | 0.16% |
| 2 | 0.40% | 0.20% | 0.49% | 0.36% |
| 3 | 0.65% | 0.51% | 0.81% | 0.69% |
| 4 | 0.99% | 0.66% | 1.22% | 1.04% |
| 5 | 1.44% | 1.00% | 1.75% | 1.69% |
| 6 | 2.03% | 1.80% | 2.45% | 2.49% |
| 7 | 2.92% | 2.34% | 3.54% | 3.78% |
| 8 | 4.48% | 4.03% | 5.33% | 5.66% |
| 9 | 7.54% | 7.20% | 8.70% | 9.08% |
| 10 | 18.92% | 14.67% | 20.71% | 20.27% |

## Assumptions

Each approved loan has the same exposure, set to 1. The dataset's amounts are not real currency, so they are not used.

| Item | Share of exposure |
|---|---|
| Revenue | 0.18 |
| Funding cost | 0.05 |
| Operating cost | 0.03 |
| Loss given default | 0.60 |

A good loan earns 0.10. A bad one loses 0.68. Approving is worth it when the probability of default is below (revenue - funding - operating) / (revenue + loss given default) = 12.82%. These were written into the plan before the run.

## Approval rate against bad rate

| Approval rate | Highest PD approved | Bad rate | Simulated profit per 1,000 |
|---|---|---|---|
| 5% | 0.23% | 0.09% | 5.0 |
| 10% | 0.35% | 0.16% | 9.9 |
| 15% | 0.48% | 0.20% | 14.8 |
| 20% | 0.63% | 0.26% | 19.6 |
| 25% | 0.80% | 0.32% | 24.4 |
| 30% | 0.99% | 0.40% | 29.1 |
| 35% | 1.21% | 0.48% | 33.7 |
| 40% | 1.46% | 0.56% | 38.3 |
| 45% | 1.74% | 0.66% | 42.7 |
| 50% | 2.06% | 0.79% | 46.9 |
| 55% | 2.44% | 0.91% | 51.1 |
| 60% | 2.91% | 1.07% | 55.0 |
| 65% | 3.51% | 1.24% | 58.7 |
| 70% | 4.27% | 1.46% | 62.0 |
| 75% | 5.27% | 1.68% | 65.2 |
| 80% | 6.60% | 1.98% | 67.6 |
| 85% | 8.51% | 2.36% | 69.4 |
| 90% | 11.53% | 2.77% | 70.5 |
| 95% | 17.52% | 3.37% | 70.0 |
| 100% | 89.06% | 4.52% | 64.7 |

"Approval" means a share of the cases in this dataset. It is not known whether they are all applications or only granted loans. If only granted loans, nothing here describes rejected applicants.

## Sensitivity

One assumption changes at a time. "Held" keeps the 12.8% cutoff. "Re-derived" recomputes it. The multiplier rows raise every probability of default, so their profit is expected profit only. Their re-derived cutoff is shown on the model's own PD scale (12.82% / 1.25 = 10.26%).

| Scenario | Approval, held | Expected profit, held | Re-derived cutoff | Approval, re-derived | Expected profit, re-derived |
|---|---|---|---|---|---|
| Base | 91.5% | 71.0 | 12.82% | 91.5% | 71.0 |
| Loss given default 0.4 | 91.5% | 76.2 | 17.24% | 94.8% | 76.7 |
| Loss given default 0.8 | 91.5% | 65.7 | 10.20% | 88.1% | 66.1 |
| Revenue 0.12 | 91.5% | 17.7 | 5.56% | 76.2% | 20.8 |
| Revenue 0.24 | 91.5% | 124.3 | 19.05% | 95.7% | 125.5 |
| Funding cost 0.03 | 91.5% | 89.3 | 15.38% | 93.6% | 89.5 |
| Funding cost 0.08 | 91.5% | 43.5 | 8.97% | 85.9% | 44.3 |
| Default rate multiplier 1.25 | 91.5% | 65.8 | 10.26% | 88.2% | 66.2 |
| Default rate multiplier 1.5 | 91.5% | 60.7 | 8.55% | 85.1% | 62.1 |

Profit depends far more on revenue than on the cutoff.

## By week

Calibrated on all of 56 to 69 (in sample):

| Week | Cases | Expected defaults | Observed | Approval rate | Bad rate |
|---|---|---|---|---|---|
| 56 | 17,072 | 752 | 811 | 91.8% | 3.06% |
| 57 | 18,221 | 826 | 838 | 91.4% | 3.04% |
| 58 | 17,819 | 849 | 867 | 90.6% | 2.97% |
| 59 | 17,729 | 832 | 889 | 91.0% | 3.27% |
| 60 | 15,864 | 764 | 729 | 90.8% | 2.94% |
| 61 | 15,568 | 768 | 807 | 90.2% | 3.41% |
| 62 | 17,164 | 853 | 895 | 90.5% | 3.14% |
| 63 | 14,337 | 617 | 589 | 92.2% | 2.79% |
| 64 | 10,268 | 417 | 322 | 92.4% | 2.15% |
| 65 | 4,258 | 142 | 96 | 94.9% | 1.66% |
| 66 | 2,278 | 59 | 52 | 96.9% | 1.95% |
| 67 | 1,434 | 37 | 30 | 96.9% | 1.73% |
| 68 | 825 | 22 | 21 | 96.7% | 2.38% |
| 69 | 1,582 | 46 | 35 | 95.7% | 1.59% |

Calibrated on 56 to 62, checked on later weeks:

| Week | Cases | Expected defaults | Observed | Approval rate | Bad rate |
|---|---|---|---|---|---|
| 63 | 14,337 | 638 | 589 | 91.7% | 2.73% |
| 64 | 10,268 | 431 | 322 | 92.1% | 2.13% |
| 65 | 4,258 | 147 | 96 | 94.5% | 1.64% |
| 66 | 2,278 | 61 | 52 | 96.7% | 1.91% |
| 67 | 1,434 | 38 | 30 | 96.6% | 1.59% |
| 68 | 825 | 22 | 21 | 96.6% | 2.38% |
| 69 | 1,582 | 47 | 35 | 95.5% | 1.59% |

## Reason codes

For each declined case, LightGBM's contributions are summed by group, and up to four groups that raise its risk are reported. 13,196 cases were declined. "Missing" means the strongest feature in that group had no value for the case.

| Code | Wording | Main reason | Among the four, value present | Among the four, value missing |
|---|---|---|---|---|
| `late_payments` | Record of late or overdue payments | 66.4% | 76.9% | 2.3% |
| `previous_applications` | Outcome of earlier applications | 7.1% | 59.0% | under 20 cases |
| `credit_history` | Length and depth of credit history | 8.5% | 46.7% | 1.9% |
| `current_debt` | Current debt and credit exposure | 4.1% | 40.9% | 4.6% |
| `income_and_tax` | Income, employment sector and tax records | 1.1% | 22.0% | 17.2% |
| `loan_terms` | Terms of this or earlier loans | 6.0% | 38.7% | under 20 cases |
| `recent_enquiries` | Recent applications or credit bureau enquiries | 5.9% | 33.2% | 0.3% |
| `contact_details` | Contact details shared with other applications | 0.5% | 30.5% | under 20 cases |
| `repayment_record` | Pattern of past instalment payments | under 20 cases | 23.8% | 0.6% |
| `application_details` | Details of how the application was made | under 20 cases | 1.1% | under 20 cases |

Main reasons with fewer than 20 cases are not published (43 cases in total).

Two codes need care before anyone uses them. 17% of declines list missing information in the income and tax group, which holds tax records, income and employment sector. Why it is missing was not checked. 30% list contact details shared with other applications, which an applicant may be unable to explain or change. The grouping is a judgement, and several columns are masked categories.

## Bureau events dated after the decision

The check left open after Phase 2, on train weeks. It compares the year and month of the past maximum with the decision month.

| Event | Records | Dated after the decision month | Median months after |
|---|---|---|---|
| Active contracts, maximum days past due | 1,934,709 | 3.20% | 1 |
| Active contracts, maximum overdue amount | 1,945,324 | 2.66% | 1 |
| Closed contracts, maximum days past due | 4,043,497 | 0.11% | 1 |
| Closed contracts, maximum overdue amount | 4,048,412 | 0.10% | 1 |

Many of those records have a maximum of zero. The second check counts only records with a maximum above zero, using the data after the post-decision rules.

| Event | Window | Late share of records | Late share of cases |
|---|---|---|---|
| Active contracts, maximum days past due | train | 6.3% | 7.5% |
| Active contracts, maximum days past due | validation | 8.3% | 9.8% |
| Active contracts, maximum overdue amount | train | 3.6% | 4.5% |
| Active contracts, maximum overdue amount | validation | 4.3% | 5.5% |
| Closed contracts, maximum days past due | train | 0.1% | 0.2% |
| Closed contracts, maximum days past due | validation | 0.1% | 0.3% |
| Closed contracts, maximum overdue amount | train | 0.0% | 0.1% |
| Closed contracts, maximum overdue amount | validation | 0.1% | 0.2% |

On validation, 5,443 cases have at least one late event. Blanking those values and their dates, and rescoring with the same model, takes Gini from 0.6536 to 0.6518, a fall of 0.0018. The plan's line for asking the owner was 0.01, so the result is recorded and nothing changes.

Affected cases default at 12.0% and the rest at 4.2%. This does not measure leakage: every affected case has a delinquency on record by definition, while most of the others have none.

The check cannot detect events later in the decision month, does not test refreshed balances, and does not show what a model trained without these values would do.

## Limitations

The assumptions ignore loan size, term, recoveries over time and price differences between customers. The default definition and label maturity are unknown. Everything listed under leakage and age or gender information in the [Phase 2 report](phase2_report.md) still applies. Outcomes across age and gender groups were compared later, in the [fairness audit](fairness_report.md).
