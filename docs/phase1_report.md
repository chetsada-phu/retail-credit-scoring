# Phase 1: one row per case, default rate and missingness over time

Run on 2026-12-24 in a private Kaggle kernel (`kernels/phase1`). All figures come from [reports/phase1.json](../reports/phase1.json), which holds aggregates only. Weeks 70 to 91, the test window, were not loaded. These figures describe the data as delivered, before the post-decision rules in section 6 of the plan.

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

Many columns hold dates later than `date_decision`. No date failed to parse. For event dates, the gap is short: the median is 4 to 14 days and nine in ten are within about two weeks. Contract end, maturity and scheduled instalment dates run much further ahead, as expected.

In train:

- 2.2% of previous-application records were created after the decision.
- Bureau payment rows that hold a payment value and are dated in a later month: 4.6% for active contracts and 0.1% for closed ones, all about one month ahead.
- Bureau records were often updated or refreshed after the decision: `lastupdate_1112D` 66.0%, `refreshdate_3813885D` 53.3%, bureau B `lastupdate_260D` 90.1%. Balances and overdue amounts may therefore describe a later state than the lender saw.

For some columns, cases dated after the decision default much more often. For others there is no difference or the opposite. "Month mix" is the rate these cases would have if only their decision month mattered, so timing does not explain the gaps.

| Column | Latest date of | Days after, median / p90 | Cases after | Default rate | Month mix | Rate if not after |
|---|---|---|---|---|---|---|
| `lastdelinqdate_224D` | latest delinquency | 7 / 12 | 21,150 | 7.4% | 3.2% | 4.4% |
| `datelastunpaid_3546854D` | latest unpaid instalment | 7 / 12 | 20,723 | 7.3% | 3.2% | 4.2% |
| `lastrejectdate_50D` | latest rejection | 10 / 13 | 26,522 | 7.2% | 3.1% | 4.1% |
| `lastapplicationdate_877D` | latest previous application | 13 / 14 | 81,914 | 4.9% | 3.2% | 3.2% |
| `overdueamountmax2date_1002D` | largest overdue amount | 5 / 10 | 430 | 14.2% | 3.3% | 3.8% |
| `lastrepayingdate_696D` | latest repayment | 12 / 13 | 1,596 | 10.1% | 3.2% | 15.7% |
| `responsedate_1012D` | bureau response | 14 / 14 | 718,048 | 2.9% | 2.9% | 4.1% |
| `lastupdate_1112D` | active contract update | 5 / 10 | 737,049 | 3.1% | 3.2% | 3.3% |
| `pmts_date_1107D` | bureau B payment | 4 / 7 | 3,183 | 6.0% | 3.3% | 6.2% |

Two readings fit. The data may have been pulled up to about two weeks after the decision, or the dates may have been shifted during anonymisation. The files do not say which. Part of the gap may also be recency: a delinquency last week says more than one from years ago, whichever side of the decision it lands on. Two weeks is probably shorter than the time to a first instalment, but the default definition is unknown, so we cannot rule out leakage.

Among the 721 numeric features, the furthest from chance is `static_cb_0__riskassesment_940T` with AUC 0.297, which is 0.703 read in the other direction. Nothing reaches the plan's 0.80 review line. The 44 text features were not screened, and a screen of single features does not clear the post-decision values.

## Proposed rules for Phase 2

Drop these records before aggregating:

| Table | Record dropped when |
|---|---|
| `applprev_1`, and its rows in `applprev_2` | `creationdate_885D` is after the decision |
| `credit_bureau_a_1` | `dateofcredstart_181D` or `dateofcredstart_739D` is after the decision |
| `credit_bureau_b_1` | `contractdate_551D` is after the decision |
| `credit_bureau_a_2` | the payment month is later than the decision month |
| `credit_bureau_b_2` | `pmts_date_1107D` is after the decision |

Keep the record but blank these dates when they fall after the decision:

- `applprev_1`: `approvaldate_319D`, `dateactivated_425D`, `dtlastpmt_581D`, `dtlastpmtallstes_3545839D`
- `credit_bureau_a_1`: `dateofrealrepmt_138D`, `numberofoverdueinstlmaxdat_148D`, `numberofoverdueinstlmaxdat_641D`, `overdueamountmax2date_1002D`, `overdueamountmax2date_1142D`
- `static_0`: `datefirstoffer_1144D`, `datelastunpaid_3546854D`, `dtlastpmtallstes_4499206D`, `firstclxcampaign_1125D`, `lastactivateddate_801D`, `lastapplicationdate_877D`, `lastapprdate_640D`, `lastdelinqdate_224D`, `lastrejectdate_50D`, `lastrepayingdate_696D`, `maxdpdinstldate_3546855D`, `payvacationpostpone_4187118D`

Keep as they are: contract end and maturity dates, `firstdatedue_489D`, `firstnonzeroinstldate_307D` and `validfrom_1069D`, which can legitimately be in the future.

Stop using record timestamps as predictors, and keep their records: `recorddate_4527225D`, `processingdate_168D`, `responsedate_*`, `assignmentdate_*`, `lastupdate_*` and `refreshdate_3813885D`. `recorddate_4527225D` is after the decision in every record, so filtering on it would delete the whole source.

Merge the three tax registries into one set of amount and count features. Each case takes one provider, the first of A, B, C that has records, so overlapping months are not counted twice.

Totals that the lender or bureau computed in advance, such as those in `static_0`, and refreshed balances cannot be corrected by these rules.

None of this is done yet.

## Limitations

Depth 1 and 2 "after the decision" shares count records, not cases. The default-rate comparison is descriptive and the groups may differ in other ways. The kernel's memory use was not measured.
