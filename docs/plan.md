# Plan: retail credit risk scoring

Portfolio project on the Kaggle competition `home-credit-credit-risk-model-stability`. Any cost or profit figure in it is simulated. It is not a production system.

Phase 0, 2026-12-24. Schema facts come from a private Kaggle kernel (`kernels/phase0_probe`) that wrote column names, types and counts, and no rows or target values.

## 0. Data use

The competition rules, section 7.A, say the data may be used "only for participating in the Competition and on Kaggle.com forums". The specific rules say "Competition Use Only". The competition closed in May 2024, so a portfolio project may fall outside that wording. The rules also say publicly shared competition code should be shared on Kaggle.

On 2026-12-24 the project owner decided to go ahead. Nothing is pushed until the owner asks. On 2026-12-24 the owner asked for a push to a private GitHub repository. On 2026-12-25 the owner decided to make it public, knowing the rule risk above. Raw data and row-level predictions never leave Kaggle either way.

## 1. Data

| Table | Depth | Train shards | Rows | Cases covered | Columns |
|---|---|---|---|---|---|
| base | 0 | 1 | 1,526,659 | 1,526,659 | 5 |
| static_0 | 0 | 2 | 1,526,659 | 1,526,659 | 168 |
| static_cb_0 | 0 | 1 | 1,500,476 | 1,500,476 | 53 |
| applprev_1 | 1 | 2 | 6,525,979 | 1,221,522 | 41 |
| other_1 | 1 | 1 | 51,109 | 51,109 | 7 |
| tax_registry_a_1 | 1 | 1 | 3,275,770 | 457,934 | 5 |
| tax_registry_b_1 | 1 | 1 | 1,107,933 | 150,732 | 5 |
| tax_registry_c_1 | 1 | 1 | 3,343,800 | 482,265 | 5 |
| credit_bureau_a_1 | 1 | 4 | 15,940,537 | 1,386,273 | 79 |
| credit_bureau_b_1 | 1 | 1 | 85,791 | 36,500 | 45 |
| deposit_1 | 1 | 1 | 145,086 | 105,111 | 5 |
| person_1 | 1 | 1 | 2,973,991 | 1,526,659 | 37 |
| debitcard_1 | 1 | 1 | 157,302 | 111,772 | 6 |
| applprev_2 | 2 | 1 | 14,075,487 | 1,221,522 | 6 |
| person_2 | 2 | 1 | 1,643,410 | 1,435,105 | 11 |
| credit_bureau_a_2 | 2 | 11 | 188,298,452 | 1,385,288 | 19 |
| credit_bureau_b_2 | 2 | 1 | 1,286,755 | 36,447 | 6 |

`case_id` is unique in `base`, and in every table no `case_id` is split across shards. `WEEK_NUM` runs from 0 to 91 (2019-01-01 to 2020-10-05). Date columns are stored as strings. `feature_definitions.csv` describes 465 variables.

The competition's own test files are placeholders with a handful of rows and some different types. We do not use them.

## 2. Target and population

The target is `target` in `train_base`, a binary default flag set "after a certain period". The data pages we read give neither the days-past-due threshold nor the observation window, so both are unknown. So is whether the latest weeks have fully matured.

They also do not say whether the rows are all applications or only granted loans. If only granted loans, the model is biased toward the old approval policy (reject bias), and the approval-rate analysis in Phase 3 applies to that population only.

## 3. Out-of-time split

Labelled data only, cut by `WEEK_NUM`.

| Window | Weeks | Decision dates | Cases | Share |
|---|---|---|---|---|
| Train | 0 to 55 | 2019-01-01 to 2020-01-27 | 1,148,308 | 75.2% |
| Validation | 56 to 69 | 2020-01-28 to 2020-05-04 | 154,419 | 10.1% |
| Test | 70 to 91 | 2020-05-05 to 2020-10-05 | 223,932 | 14.7% |

Volume collapses in spring 2020 (825 cases in week 68), probably the pandemic. Validation contains that collapse and test follows it, so calibration fitted on validation may not hold on test. We keep these boundaries and report it rather than choosing windows that look kinder.

Inside train, tuning, early stopping and feature selection use three expanding folds:

| Fold | Fit on weeks | Evaluate on weeks |
|---|---|---|
| 1 | 0 to 27 | 28 to 37 |
| 2 | 0 to 37 | 38 to 46 |
| 3 | 0 to 46 | 47 to 55 |

Validation is used only for calibration, thresholds and the choice between the two models.

Test rule: kernels for Phases 1 to 3 drop `WEEK_NUM >= 70` when they load `base`. Test-window default rates are first computed in Phase 4. Phase 1 therefore reports default rate and missingness for weeks 0 to 69 only. Test-window figures wait for Phase 4. (The Phase 0 probe counted cases per week for all weeks, to choose these boundaries.)

## 4. Aggregation to one row per case_id

Polars, lazy scans, one shard at a time, explicit 32-bit types. Because no case spans two shards, aggregating each shard and concatenating gives the exact result. Alternatives were pandas (too much memory for 188 million rows) and DuckDB (would work; Polars keeps the transforms as testable Python functions).

Depth 0 joins directly. Depth 1 groups by `case_id`:

| Column type | Aggregates |
|---|---|
| Days past due (`P`), other numeric | max, min, mean |
| Amounts (`A`) | max, min, mean, sum |
| Dates (`D`) | days relative to `date_decision`, then min and max |
| Booleans | mean |
| Categories | number of distinct values; most frequent value (ties broken alphabetically) if 50 or fewer levels in train |
| All tables | record count |

Depth 2 is aggregated twice: first by (`case_id`, `num_group1`), then by `case_id`. For `credit_bureau_a_2`, each contract gets max days past due, months with any delay and max overdue amount (from `pmts_dpd_1073P`, `pmts_dpd_303P`, `pmts_overdue_1140A`, `pmts_overdue_1152A`), then max, mean and sum across contracts. Its collateral values (`collater_valueofguarantee_1124L`, `collater_valueofguarantee_876L`) get max and sum, its collateral categories a distinct count. Subject-role columns (`subjectroles_name_541M`, `subjectroles_name_838M`) are dropped, as they describe people's relation to a contract.

`applprev_2`: per previous application, record count and distinct values of `cacccardblochreas_147M` and `credacc_cards_status_52L`; then sum and max across applications. `conts_type_509L` is a contact type and is dropped.

`credit_bureau_b_2`: per contract, max and sum of `pmts_dpdvalue_108P` and `pmts_pmtsoverdue_635A`, count of payments with any delay, and days from `pmts_date_1107D` to `date_decision` (min and max); then max, mean and sum across contracts.

In `person_1`, `num_group1 = 0` is the applicant. Applicant values are taken from that row and never mixed with other people's.

Every join is checked for one row per `case_id` and an unchanged base row count.

## 5. Sensitive fields

Protected: gender, age, marital and family status. These columns, and close proxies, are removed before aggregation so no derived feature can bring them back. The proxy groups below go further than the three named attributes; that is a judgement call and can be reversed.

| Reason | Columns |
|---|---|
| Gender | `person_1`: `sex_738L`, `gender_992L` |
| Age | `person_1`: `birth_259D`, `birthdate_87D`. `static_cb_0`: `birthdate_574D`, `dateofbirth_337D`, `dateofbirth_342D` |
| Marital status, children | `person_1`: `familystate_447L`, `maritalst_703L`, `childnum_185L`. `applprev_1`: `familystate_726L`, `childnum_21L`. `static_cb_0`: `maritalst_385M`, `maritalst_893M` |
| Age proxies (income type, employment tenure) | `person_1`: `incometype_1044T`, `empl_employedfrom_271D`, `empl_employedtotal_800L`. `applprev_1`: `employedfrom_700D` |
| Education | `static_cb_0`: `education_1103M`, `education_88M`. `applprev_1`: `education_1138M`. `person_1`: `education_927M` |
| Language and location (ethnicity, redlining) | `person_1`: `language1_981M`, `registaddr_district_1083M`, `registaddr_zipcode_184M`, `contaddr_district_15M`, `contaddr_zipcode_807M`, `empladdr_district_926M`, `empladdr_zipcode_114M`. `applprev_1`: `district_544M`. `static_0`: `previouscontdistrict_112M` |
| Housing | `person_1`: `housetype_905L`, `housingtype_772L` |
| Flags for changes in the above | `static_0`: `equalitydataagreement_891L`, `equalityempfrom_62L` |
| Employer names | `tax_registry_a_1`: `name_4527232M`. `tax_registry_b_1`: `name_4917606M`. `tax_registry_c_1`: `employername_160M` |

`person_1` is an allowlist: `mainoccupationinc_384A`, `empl_industry_691L`, `safeguarantyflag_411L`, `contaddr_matchlist_1032L`, `contaddr_smempladdr_334L` and the record count. Everything else in it, including relationship and role columns, is excluded. All of `person_2` is excluded, since it holds addresses, employers and related persons.

Proxy audit, on train only. Birth date, gender and marital status are read for this check and never used as predictors. A candidate feature is dropped if its Spearman correlation with age is 0.4 or more in absolute value, or if on its own it separates gender or the most common marital status from the rest with AUC 0.65 or more (or 0.35 or less). Bureau history length is the sort of feature this should catch.

Categorical features have no order, so each level is first replaced by an out-of-fold rate within train (mean age, share of each gender, share of the common marital status), and the same thresholds apply to those values. `applprev_1.profession_152M` and `person_1.empl_industry_691L` are likely gender proxies and are kept only if they pass.

Single-feature checks miss combinations. The model report will also state how well the final feature set predicts gender and age band.

`riskassesment_302T` and `riskassesment_940T` look like scores from elsewhere. We cannot see their inputs, so the report flags them if used.

## 6. Leakage checks

- `case_id`, `WEEK_NUM`, `MONTH`, `date_decision` and absolute dates or years are never predictors. No week-based post-processing of scores.
- For each date column, report the share of values after `date_decision`. Contract end dates can be in the future; anything else must be explained or dropped.
- Payment history (`pmts_year_*`, `pmts_month_*`, `pmts_date_1107D`) is checked for records dated after the decision.
- Any single feature with train AUC above 0.80, or IV above 0.5, is reviewed by hand and kept only with a written reason.
- Bins, IV, imputation values, category levels and drop rules are fitted on train. In cross-validation, anything that uses labels (IV, WoE, gain) is refitted inside each fold. The PSI and missingness screens use no labels and run once over all of train.
- A synthetic test asserts that changing validation or test labels changes nothing fitted on train.

Update and refresh dates show that many bureau records changed after the decision date (see the [Phase 1 report](phase1_report.md)). That goes in the limitations.

### Post-decision rules (approved 2026-12-24, after Phase 1)

- Records created after the decision are dropped: `applprev_1` (`creationdate_885D`, together with its `applprev_2` rows), `credit_bureau_b_1` (`contractdate_551D`), `credit_bureau_b_2` (`pmts_date_1107D`).
- A `credit_bureau_a_1` row holds an active contract and a closed one. Only the columns of the contract that started late (`dateofcredstart_739D` or `dateofcredstart_181D`) are blanked, and the row is dropped when it holds no other contract. A `credit_bureau_a_2` row likewise holds two payment histories; the late one's days past due and overdue amount are blanked.
- Event dates after the decision are blanked. Contract end, maturity, scheduled instalment and offer validity dates stay. The column lists are in `src/rcs/features.py`.
- Record, response, assignment, update and refresh timestamps are not predictors.
- The three tax registries become one: each case takes the first of A, B, C that has records, with amounts and count only.

Precomputed totals and refreshed balances cannot be corrected this way.

## 7. Keeping and dropping features

All rules use train only, in this order.

1. Drop excluded columns and anything failing the proxy audit.
2. Drop features more than 95% missing, or with one value in 99.5% or more of cases.
3. Drop features with PSI above 0.25 between weeks 0 to 27 and weeks 28 to 55.
4. Pool category levels under 1% into "other".
5. Of any pair with absolute Spearman correlation above 0.8, keep the higher IV.
6. Scorecard only: IV of at least 0.02; bins of at least 5% of train, monotonic for numeric features, with a separate missing bin; coefficient signs consistent with WoE; VIF below 5; at most 30 features.
7. LightGBM only: drop features with no gain in any fold.

Order of application: exclusions and level pooling, proxy audit, missing or constant, PSI (with a bin for missing values), then a review screen, then the rules above. The review screen leaves out any feature with AUC above 0.80 in either direction or IV above 0.5 until someone has written down why it is safe.

Correlation is measured on WoE values (so there are no gaps), on a seeded sample of 200,000 rows, and refitted inside each fold.

The Phase 2 report lists how many features each rule removed.

## 8. Models and metrics

Baseline: WoE logistic regression scorecard. Challenger: LightGBM.

Fixed before any result:

- Inside a fold, LightGBM picks its tree count by early stopping on the last 4 weeks of the fit window, never on the evaluation weeks, then refits on the whole window.
- The only grid is `num_leaves` 31 or 63, chosen by mean early-stopping AUC. Final tree count is the median over folds.
- Out-of-fold predictions are pooled for weekly Gini and stability only. AUC is quoted per fold, because each fold has its own score scale.
- Phase 2a sees weeks 0 to 55 only and freezes the settings. Phase 2b scores weeks 56 to 69 once, with no tuning afterwards.
- Bootstrap: 500 replicates, seed 2026.

Choosing the primary model:

1. LightGBM must beat the scorecard on the stability metric computed on pooled out-of-fold predictions for weeks 28 to 55.
2. On validation, the 95% interval of a paired bootstrap on the difference in overall Gini must lie above zero.

Otherwise the scorecard is primary. The validation stability metric is reported but does not decide: weeks 65 to 69 are small, every week counts equally, and the slope is multiplied by 88.

Reported overall and by week: AUC, Gini (2·AUC − 1), KS and PR-AUC (next to the default rate).

Stability metric, as on the competition's Evaluation page: compute Gini for each week, fit `gini = a·week + b`, then

`mean(gini) + 88·min(0, a) − 0.5·std(residuals)`

Weeks with only one class are left out and listed; weeks with fewer than 20 defaults are flagged. The slope depends on window length (14 weeks of validation, 22 of test), so values from different windows are not directly comparable, and none are comparable with the leaderboard.

## 9. Phases 3 and 4

The owner confirmed LightGBM as the primary model on 2026-12-24. Everything below was written before any Phase 3 result.

Calibration: a two-parameter logistic fit on LightGBM's raw score, without regularisation. No other method is tried. It is first fitted on weeks 56 to 62 and checked on 63 to 69, then refitted on 56 to 69 and frozen. The final fit is measured in sample.

Profit uses illustrative assumptions, per unit of exposure, the same for every loan (the dataset's amounts are not real currency): revenue 0.18, funding 0.05, operating cost 0.03, loss given default 0.60. A good loan earns 0.10 and a bad one loses 0.68. The cutoff is derived, not searched for: approve when the calibrated PD is below (r - f - c) / (r + LGD) = 0.128. The assumptions are not changed after seeing results.

Reported: profit against approving everyone; sensitivity to loss given default, revenue, funding and default rates 1.25 and 1.5 times higher, with the cutoff both held and re-derived; approval and bad rate in 5-point steps and by week. "Approval" means the share of cases in this dataset. If it holds only granted loans, none of this describes rejected applicants.

Reason codes: LightGBM contributions, summed within a reason group before ranking. A declined case gets up to four groups that raise its risk, with separate wording when the main value is missing. Only code frequencies are published.

Also checked, as a diagnostic only: whether the year and month of past maximum delinquency in `credit_bureau_a_1` fall after the decision. Nothing is retrained on the strength of it without the owner's say.

Late bureau events (added after the Phase 3 run, before measuring): on validation, a maximum delinquency event in `credit_bureau_a_1` counts as late when its month is after the decision month and its value is above zero. For those contracts the maximum values and their dates are blanked, and validation is rescored with the same model. If Gini falls by more than 0.01, the owner chooses between accepting the caveat and refitting without those values. Otherwise the result is recorded and nothing changes. Events later in the decision month cannot be detected, and refreshed balances are not tested.

Phase 4 details, fixed before the run (approved by the owner on 2026-12-24):

- Frozen in `config/frozen.json`: features, bins, coefficients, LightGBM settings, calibration, cutoff, assumptions, train score quantiles, library versions, primary model (LightGBM) and the top 10 features by gain.
- Before any test row is scored, the run must reproduce train and validation Gini for both models within 0.0001, the train score quantiles within 0.001, and the library versions.
- A rehearsal with the same script scores weeks 56 to 69 without loading the test window and must match the Phase 2 and 3 figures.
- A rerun is allowed only if the kernel fails before producing any test metric, and only to fix that crash. Once a test metric has been seen, nothing changes.
- Score PSI is reported for train against test and for validation against test, because train scores are in sample.

Phase 4: commit and tag the frozen config, then score weeks 70 to 91 once. Both models are scored in that one run, with the primary declared beforehand. Report PSI for the score and the top 10 features, train against test, on train decile bins (under 0.1 stable, 0.1 to 0.25 watch, above 0.25 shifted).

## 10. How it runs

- Code lives in `src/`, tested locally on small synthetic fixtures, with CI. A build script assembles each Kaggle script from `src/`, so the tested code is what runs.
- Kernels are private, with internet off and the competition as their only source.
- Kernels write aggregate JSON only, with no cell covering fewer than 20 cases. Intermediate tables stay outside `/kaggle/working`.
- No feature table is saved between phases. Each kernel rebuilds it with a fixed seed, deterministic LightGBM settings and recorded library versions.
- Bins, coefficients, calibration parameters and thresholds are committed. Phase 4 refits the model and must reproduce the validation metrics within 0.0001 before it scores test.

## 11. Limitations so far

Label definition, label maturity and reject bias are unknown (section 2). The period includes the start of the pandemic. Categories are masked, which limits interpretation. Removing listed columns does not show a model is fair. The data-use rule in section 0 still applies to anyone reusing this.

## 12. Fairness audit

Approved by the owner on 2026-12-24, after the test run. Descriptive only: no change to features, model, calibration or cutoff. The fields below fix the method before any group result.

- Predictions were never saved, so the audit rebuilds them from `config/frozen.json`, rescores validation and test, and must reproduce the published Gini, approval rate and declined count for both.
- LightGBM only, since the scorecard has no frozen calibration or cutoff. Validation and test are reported separately.
- Groups: gender as recorded (plus unknown), and age at the decision date in bands under 25, 25-34, 35-44, 45-54, 55-64, 65 and over (plus unknown for missing ages or ages outside 18 to 100). Gender and age are used to group results, never as model inputs.
- Per group: cases, approval rate, approval rate among non-defaulters, observed default rate, predicted over observed PD, AUC, and predicted and observed rates. Wilson 95% intervals for rates; 500 bootstrap samples (seed 2026) for AUC, the PD ratio and gaps against the largest known group in each dimension.
- A group is flagged small under 500 cases or 50 defaults. Any count under 20, including declined and default counts, is hidden with the figures that would reveal it.
- Any later change based on these results makes a version 2, and the test window is no longer clean for it.

## 13. History rewrite

On 2026-12-25 the owner had the git history rewritten to change the author and committer name. File contents, commit dates and messages did not change, but every commit id did. The `phase4-frozen` tag moved from `5890d95` to `b23ce9c`, which holds the same files.
