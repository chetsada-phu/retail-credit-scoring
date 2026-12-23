# Model report: retail credit default risk

A portfolio project. Costs and profits are simulated, and this is not a production system.

**Purpose.** Estimate the probability that a loan case defaults, and show what an approval cutoff would do.

**Data.** Kaggle `home-credit-credit-risk-model-stability`, 1.5 million cases from January 2019 to October 2020. Train is weeks 0 to 55, validation 56 to 69, test 70 to 91. Records and event dates after the decision date were removed, and age, gender, marital status and close proxies are not predictors.

**Models.** A 22-feature scorecard on weight of evidence bins, and a 152-feature LightGBM. LightGBM was chosen as primary before test, by a rule written in advance. Test was scored once.

## Discrimination

| Window | Model | AUC | Gini | KS | PR-AUC | Default rate | Stability |
|---|---|---|---|---|---|---|---|
| Validation, weeks 56-69 | Scorecard | 0.750 | 0.500 | 0.384 | 0.128 | 4.52% | 0.484 |
| Validation, weeks 56-69 | LightGBM | 0.827 | 0.654 | 0.499 | 0.215 | 4.52% | 0.097 |
| **Test, weeks 70-91** | Scorecard | 0.785 | 0.571 | 0.433 | 0.083 | 2.19% | 0.542 |
| **Test, weeks 70-91** | LightGBM | 0.821 | 0.642 | 0.486 | 0.132 | 2.19% | 0.617 |

On test, LightGBM's Gini is 0.072 above the scorecard's (95% interval 0.063 to 0.079). The gap was 0.153 on validation: the scorecard did better on test than on validation, and LightGBM slightly worse. Stability values from 14 and 22 weeks, or from the Kaggle leaderboard, are not comparable.

## Calibration

The frozen calibration overstates risk. It expected 2.70% defaults on test and 2.19% happened (slope 0.96, intercept -0.35, Brier 0.0203). The raw score was closer (2.10% expected, Brier 0.0202). The calibration was fitted on a period with a 4.52% default rate.

## Simulated policy

Approve below a probability of 12.8%, derived from assumed revenue 0.18, funding 0.05, operating cost 0.03 and loss given default 0.60 per unit of exposure.

| | Approval rate | Bad rate | Profit per 1,000 applications |
|---|---|---|---|
| Frozen cutoff | 96.3% | 1.69% | 83.6 |
| Approve everyone | 100% | 2.19% | 82.9 |

The gain is 0.8 units per 1,000, far smaller than on validation. Under these assumptions and at this default rate, the cutoff adds little.

## Stability of inputs and scores

| Score PSI | LightGBM | Scorecard |
|---|---|---|
| Train against test | 0.121 | 0.040 |
| Validation against test | 0.173 | 0.002 |

LightGBM's score distribution moved enough to watch (0.1 to 0.25). The largest feature shift is `tax_registry__amount__sum` (PSI 2.52), where the tax data provider changed. A production model could not use that feature as it stands.

## Limitations

- Bureau balances and totals computed in advance may reflect information from after the decision.
- The features still predict age band (AUC 0.81) and gender (0.73) for LightGBM, 0.68 and 0.58 for the scorecard. Outcomes were not compared across groups.
- The default definition and label maturity are unknown, and the data may hold only granted loans.
- Late payments are the main reason in 80% of declines. Some other codes, such as shared contact details, an applicant could not easily explain or change.
- The period includes the start of the pandemic. The competition rules limit use of the data.

Details: [plan](plan.md), [data](phase1_report.md), [models](phase2_report.md), [decisions](phase3_report.md), [test](phase4_report.md).
