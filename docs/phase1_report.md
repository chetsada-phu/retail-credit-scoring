# Phase 1: one row per case, default rate and missingness over time

Run on 2026-12-24 in a private Kaggle kernel (`kernels/phase1`). All figures come from [reports/phase1.json](../reports/phase1.json), which holds aggregates only. Weeks 70 to 91, the test window, were not loaded.

## What was built

1,302,727 rows, one per `case_id` (train and validation), and 780 features. Every join was checked to keep the row count.

## Default rate and missingness by month

Default rate is 3.14% in train (weeks 0 to 55) and 4.52% in validation (weeks 56 to 69). By week it ranges from 2.1% to 5.2%. April 2020 and the first days of May have few cases and a much lower rate.

"Missing" is the average share of empty values across all 780 features. The last four columns are the share of cases with at least one record from that source.

| Month | Cases | Default rate | Missing | Tax A | Tax B | Tax C | Bureau A |
|---|---|---|---|---|---|---|---|
| 2019-01 | 75,529 | 2.60% | 67.6% | 0% | 0% | 47% | 55% |
| 2019-02 | 63,064 | 2.74% | 61.8% | 0% | 0% | 64% | 82% |
| 2019-03 | 69,147 | 2.68% | 59.7% | 0% | 0% | 67% | 82% |
| 2019-04 | 72,012 | 2.95% | 61.0% | 0% | 0% | 66% | 82% |
| 2019-05 | 64,594 | 3.30% | 59.9% | 0% | 0% | 64% | 83% |
| 2019-06 | 94,398 | 2.58% | 51.5% | 0% | 0% | 67% | 94% |
| 2019-07 | 97,566 | 2.75% | 51.4% | 0% | 0% | 65% | 94% |
| 2019-08 | 98,741 | 2.67% | 51.0% | 5% | 0% | 66% | 95% |
| 2019-09 | 98,706 | 3.40% | 49.6% | 65% | 0% | 63% | 94% |
| 2019-10 | 95,149 | 3.85% | 49.3% | 67% | 0% | 17% | 94% |
| 2019-11 | 115,845 | 3.57% | 49.6% | 69% | 0% | 0% | 95% |
| 2019-12 | 126,011 | 3.45% | 49.2% | 69% | 0% | 0% | 95% |
| 2020-01 | 86,750 | 4.08% | 49.2% | 68% | 0% | 0% | 95% |
| 2020-02 | 75,183 | 4.68% | 46.3% | 69% | 0% | 0% | 96% |
| 2020-03 | 60,748 | 4.56% | 45.5% | 70% | 2% | 0% | 97% |
| 2020-04 | 8,289 | 2.16% | 46.6% | 31% | 44% | 0% | 96% |
| 2020-05 | 995 | 2.41% | 45.7% | 1% | 75% | 0% | 97% |

## Missingness

In train, 65 features are less than 5% empty, 363 are more than 50% empty and 231 are more than 95% empty. The last group goes under the plan's 95% rule.

174 features move by more than 10 points between train and validation. The largest moves come from data sources being switched on and off:

| Feature | Empty in train | Empty in validation |
|---|---|---|
| `tax_registry_c_1__pmtamount_36A__max` | 58% | 100% |
| `static_cb_0__pmtssum_45A` | 50% | 100% |
| `static_cb_0__responsedate_4527233D` | 56% | 5% |
| `static_0__numinstpaid_4499208L` | 66% | 24% |

The tax registry provider changes from C to A and then to B. A model that leans on one provider's columns would lose them.

## Dates after the decision date

Many columns hold dates later than `date_decision`. Some are expected, such as contract end and maturity dates, or the timestamp of a bureau response. Others describe events that should not be known yet. In train:

- 2.2% of previous-application records were created after the decision.
- 8.5% of bureau payment records are dated in a later month.

Cases with such dates default more often than cases whose latest date is before the decision:

| Column | Latest date of | Cases dated after | Default rate if after | If not after |
|---|---|---|---|---|
| `static_0__lastapplicationdate_877D` | latest previous application | 81,914 | 4.9% | 3.2% |
| `static_0__lastdelinqdate_224D` | latest delinquency | 21,150 | 7.4% | 4.4% |
| `static_0__datelastunpaid_3546854D` | latest unpaid instalment | 20,723 | 7.3% | 4.2% |
| `static_0__lastrejectdate_50D` | latest rejection | 26,522 | 7.2% | 4.1% |
| `credit_bureau_a_1__overdueamountmax2date_1002D__max` | date of largest overdue amount | 430 | 14.2% | 3.8% |
| `credit_bureau_a_1__numberofoverdueinstlmaxdat_641D__max` | date of most overdue instalments | 23,205 | 9.1% | 4.5% |

This is consistent with the data having been extracted after the decision for some cases, which would leak the outcome. It could also come from how the dates were anonymised. The files do not say which.

No single feature is strong enough to give a leak away on its own. The furthest from chance among 721 numeric features is `static_cb_0__riskassesment_940T` with AUC 0.297, below the plan's 0.80 review line. That screen does not clear the post-decision values.

## Proposed for Phase 2

1. Before aggregating, drop records created after the decision and blank event dates that fall after it. Keep contract end and maturity dates. Totals that the lender computed in advance, such as those in `static_0`, cannot be corrected this way and stay a limitation.
2. Merge the three tax registry sources into one set of amount and count features.

Neither is done yet. Both change the plan and are yours to decide.

## Limitations

Depth 1 and 2 "after the decision" figures count records, not cases. The default-rate comparison is descriptive: the two groups may differ in other ways, such as length of history. The kernel's memory use was not measured.
