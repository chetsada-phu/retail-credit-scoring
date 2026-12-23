# Phase 2: scorecard and LightGBM

Run on 2026-12-24 in private Kaggle kernels (`kernels/phase2a`, `kernels/phase2b`). Figures come from [phase2a.json](../reports/phase2a.json) and [phase2b.json](../reports/phase2b.json), which hold aggregates and model settings only. Weeks 70 to 91, the test window, have not been loaded.

## Result

LightGBM is the primary model under the rule fixed in the plan before any result:

1. Its out-of-fold stability metric on weeks 28 to 55 is 0.598, against 0.435 for the scorecard.
2. On validation its Gini is higher by 0.153 (95% interval 0.146 to 0.161, 500 paired bootstrap samples).

The competition metric on validation points the other way: 0.097 for LightGBM and 0.484 for the scorecard. The plan set that figure aside in advance, because the metric multiplies the weekly trend by 88 and the last validation weeks are small. Recomputed after seeing the result, on weeks 56 to 64 only (all with 300 or more defaults), it is 0.468 for LightGBM and 0.492 for the scorecard. So the small weeks explain most of the gap, but LightGBM still shows no stability advantage on the large ones. This check is descriptive and does not change the choice. Both models drop in week 66 (Gini 0.41 and 0.48, 52 defaults).

The Gini gap of 0.153 may overstate what LightGBM adds, because the scorecard baseline is restricted. Its code keeps the 30 features with the highest IV and only then applies the sign and VIF rules, without refilling. It ends with 22 features and a lowest IV of 0.10, although the rule's floor is 0.02, and most of them describe late payment or rejections. The bootstrap interval does not cover this choice, or variation over time.

## Metrics

| Window | Model | AUC | Gini | KS | PR-AUC | Default rate | Stability |
|---|---|---|---|---|---|---|---|
| Train, in sample (0-55) | Scorecard | 0.7588 | 0.5176 | 0.3869 | 0.0997 | 3.14% | 0.500 |
| Train, in sample (0-55) | LightGBM | 0.8613 | 0.7226 | 0.5563 | 0.2292 | 3.14% | 0.709 |
| Validation (56-69) | Scorecard | 0.7501 | 0.5001 | 0.3842 | 0.1280 | 4.52% | 0.484 |
| Validation (56-69) | LightGBM | 0.8268 | 0.6536 | 0.4989 | 0.2151 | 4.52% | 0.097 |

Out of fold, per fold. AUC is not pooled across folds because each has its own score scale.

| Weeks | Model | AUC | Gini | KS | PR-AUC |
|---|---|---|---|---|---|
| 28-37 | Scorecard | 0.7645 | 0.5291 | 0.4013 | 0.0946 |
| 28-37 | LightGBM | 0.8365 | 0.6730 | 0.5189 | 0.1475 |
| 38-46 | Scorecard | 0.7560 | 0.5120 | 0.3876 | 0.1140 |
| 38-46 | LightGBM | 0.8228 | 0.6456 | 0.4956 | 0.1762 |
| 47-55 | Scorecard | 0.7528 | 0.5056 | 0.3850 | 0.1092 |
| 47-55 | LightGBM | 0.8345 | 0.6690 | 0.5149 | 0.1864 |

Scores are not calibrated yet. That is Phase 3.

## By week, validation

| Week | Cases | Defaults | SC AUC | SC Gini | SC KS | SC PR-AUC | LGB AUC | LGB Gini | LGB KS | LGB PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| 56 | 17,072 | 811 | 0.754 | 0.509 | 0.403 | 0.139 | 0.835 | 0.670 | 0.532 | 0.223 |
| 57 | 18,221 | 838 | 0.748 | 0.496 | 0.381 | 0.125 | 0.822 | 0.645 | 0.497 | 0.204 |
| 58 | 17,819 | 867 | 0.753 | 0.506 | 0.387 | 0.139 | 0.832 | 0.664 | 0.501 | 0.236 |
| 59 | 17,729 | 889 | 0.749 | 0.497 | 0.385 | 0.139 | 0.822 | 0.645 | 0.491 | 0.235 |
| 60 | 15,864 | 729 | 0.746 | 0.492 | 0.382 | 0.138 | 0.819 | 0.639 | 0.480 | 0.217 |
| 61 | 15,568 | 807 | 0.739 | 0.479 | 0.377 | 0.127 | 0.818 | 0.636 | 0.494 | 0.210 |
| 62 | 17,164 | 895 | 0.740 | 0.481 | 0.374 | 0.146 | 0.825 | 0.650 | 0.495 | 0.260 |
| 63 | 14,337 | 589 | 0.764 | 0.529 | 0.423 | 0.133 | 0.837 | 0.675 | 0.533 | 0.202 |
| 64 | 10,268 | 322 | 0.753 | 0.506 | 0.406 | 0.091 | 0.814 | 0.627 | 0.508 | 0.146 |
| 65 | 4,258 | 96 | 0.779 | 0.559 | 0.476 | 0.078 | 0.826 | 0.652 | 0.547 | 0.159 |
| 66 | 2,278 | 52 | 0.703 | 0.405 | 0.351 | 0.094 | 0.738 | 0.476 | 0.397 | 0.114 |
| 67 | 1,434 | 30 | 0.764 | 0.529 | 0.398 | 0.121 | 0.800 | 0.600 | 0.462 | 0.113 |
| 68 | 825 | 21 | 0.748 | 0.497 | 0.493 | 0.054 | 0.836 | 0.672 | 0.607 | 0.132 |
| 69 | 1,582 | 35 | 0.763 | 0.525 | 0.449 | 0.095 | 0.787 | 0.574 | 0.500 | 0.276 |

## By week, out of fold

| Week | Cases | Defaults | SC AUC | SC Gini | SC KS | SC PR-AUC | LGB AUC | LGB Gini | LGB KS | LGB PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| 28 | 22,013 | 591 | 0.775 | 0.550 | 0.426 | 0.093 | 0.842 | 0.683 | 0.538 | 0.152 |
| 29 | 22,841 | 613 | 0.771 | 0.542 | 0.403 | 0.097 | 0.840 | 0.679 | 0.524 | 0.146 |
| 30 | 20,688 | 602 | 0.743 | 0.486 | 0.376 | 0.084 | 0.825 | 0.650 | 0.495 | 0.144 |
| 31 | 21,275 | 544 | 0.768 | 0.536 | 0.409 | 0.088 | 0.846 | 0.693 | 0.534 | 0.141 |
| 32 | 23,889 | 572 | 0.775 | 0.550 | 0.428 | 0.095 | 0.848 | 0.696 | 0.569 | 0.144 |
| 33 | 21,525 | 632 | 0.748 | 0.497 | 0.391 | 0.092 | 0.826 | 0.653 | 0.503 | 0.141 |
| 34 | 23,477 | 638 | 0.738 | 0.476 | 0.356 | 0.080 | 0.826 | 0.652 | 0.513 | 0.119 |
| 35 | 24,137 | 677 | 0.781 | 0.562 | 0.440 | 0.094 | 0.840 | 0.679 | 0.534 | 0.155 |
| 36 | 23,812 | 810 | 0.772 | 0.545 | 0.414 | 0.116 | 0.831 | 0.662 | 0.506 | 0.158 |
| 37 | 22,255 | 834 | 0.765 | 0.531 | 0.415 | 0.119 | 0.837 | 0.674 | 0.536 | 0.188 |
| 38 | 22,424 | 861 | 0.758 | 0.516 | 0.387 | 0.116 | 0.823 | 0.645 | 0.500 | 0.186 |
| 39 | 21,039 | 820 | 0.760 | 0.521 | 0.400 | 0.125 | 0.830 | 0.661 | 0.527 | 0.207 |
| 40 | 23,907 | 833 | 0.767 | 0.534 | 0.396 | 0.115 | 0.833 | 0.666 | 0.518 | 0.180 |
| 41 | 21,125 | 843 | 0.760 | 0.521 | 0.399 | 0.120 | 0.813 | 0.626 | 0.479 | 0.164 |
| 42 | 20,643 | 801 | 0.754 | 0.508 | 0.385 | 0.126 | 0.819 | 0.638 | 0.495 | 0.188 |
| 43 | 21,029 | 841 | 0.754 | 0.507 | 0.405 | 0.121 | 0.823 | 0.645 | 0.505 | 0.187 |
| 44 | 25,887 | 938 | 0.769 | 0.538 | 0.427 | 0.111 | 0.837 | 0.674 | 0.524 | 0.189 |
| 45 | 28,947 | 1001 | 0.743 | 0.486 | 0.372 | 0.101 | 0.818 | 0.636 | 0.491 | 0.150 |
| 46 | 22,299 | 915 | 0.743 | 0.486 | 0.371 | 0.111 | 0.810 | 0.619 | 0.471 | 0.161 |
| 47 | 31,888 | 936 | 0.782 | 0.564 | 0.437 | 0.111 | 0.852 | 0.705 | 0.559 | 0.198 |
| 48 | 22,298 | 890 | 0.740 | 0.480 | 0.370 | 0.116 | 0.821 | 0.643 | 0.496 | 0.183 |
| 49 | 30,938 | 1014 | 0.765 | 0.530 | 0.406 | 0.103 | 0.836 | 0.673 | 0.533 | 0.181 |
| 50 | 26,244 | 1060 | 0.742 | 0.483 | 0.372 | 0.116 | 0.827 | 0.653 | 0.507 | 0.182 |
| 51 | 35,920 | 1136 | 0.769 | 0.537 | 0.422 | 0.104 | 0.839 | 0.679 | 0.526 | 0.176 |
| 52 | 22,915 | 689 | 0.760 | 0.521 | 0.400 | 0.098 | 0.837 | 0.674 | 0.523 | 0.181 |
| 53 | 22,194 | 823 | 0.773 | 0.547 | 0.429 | 0.127 | 0.838 | 0.675 | 0.512 | 0.204 |
| 54 | 18,740 | 869 | 0.742 | 0.485 | 0.368 | 0.135 | 0.817 | 0.634 | 0.477 | 0.207 |
| 55 | 18,538 | 789 | 0.748 | 0.497 | 0.365 | 0.128 | 0.829 | 0.658 | 0.519 | 0.198 |

## Feature selection

750 features entered, after the post-decision rules and the tax merge.

| Step | Removed | Left |
|---|---|---|
| Age, gender or marital proxy | 4 | 746 |
| More than 95% missing or almost constant | 230 | 516 |
| PSI above 0.25 inside train | 131 | 385 |
| Review screen (AUC above 0.80 or IV above 0.5) | 0 | 385 |
| Correlated pairs (LightGBM) | 222 | 163 |
| No gain in any fold (LightGBM) | 11 | 152 |

The scorecard starts from the same 385, applies its IV, correlation, sign and VIF rules, and keeps 22.

The PSI step cost a lot of credit history. It removed 77 features from `credit_bureau_a_1`, mostly on closed contracts, 26 from `credit_bureau_a_2` and 27 static ones. A likely reason is that source coverage changed during train (see the [Phase 1 report](phase1_report.md)), though this was not tested feature by feature. The rule was fixed in advance and was not relaxed.

The proxy audit removed only age proxies:

| Feature | Rank correlation with age |
|---|---|
| `static_cb_0__requesttype_4525192L` | 0.42 |
| `credit_bureau_a_1__dateofcredstart_181D__min` | 0.41 |
| `credit_bureau_a_1__dpdmaxdateyear_896T__max` | 0.41 |
| `credit_bureau_a_1__overdueamountmaxdateyear_994T__max` | 0.40 |

## Scorecard

Higher WoE means safer, so every coefficient is negative. Bins are in `reports/phase2a.json`.

| Feature | Coefficient | IV |
|---|---|---|
| `static_0__avgdpdtolclosure24_3658938P` | -0.125 | 0.301 |
| `applprev_1__maxdpdtolerance_577P__mean` | -0.297 | 0.275 |
| `credit_bureau_a_1__dpdmax_139P__mean` | -0.418 | 0.271 |
| `static_0__maxdbddpdtollast12m_3658940P` | -0.186 | 0.236 |
| `static_0__avgdbddpdlast24m_3658932P` | -0.035 | 0.227 |
| `static_0__pctinstlsallpaidlate6d_3546844L` | -0.009 | 0.221 |
| `static_0__daysoverduetolerancedd_3976961L` | -0.024 | 0.219 |
| `static_0__numinstlswithdpd10_728L` | -0.028 | 0.204 |
| `credit_bureau_a_1__overdueamountmax2_14A__mean` | -0.123 | 0.203 |
| `applprev_1__status_219L__mode` | -0.227 | 0.184 |
| `credit_bureau_a_1__dpdmaxdateyear_596T__max` | -0.702 | 0.177 |
| `credit_bureau_a_1__overdueamountmax_155A__min` | -0.185 | 0.166 |
| `static_0__lastrejectreason_759M` | -0.070 | 0.158 |
| `static_0__maxdbddpdtollast6m_4187119P` | -0.158 | 0.149 |
| `static_0__avgmaxdpdlast9m_3716943P` | -0.026 | 0.149 |
| `static_0__lastst_736L` | -0.116 | 0.148 |
| `static_0__datelastinstal40dpd_247D` | -0.089 | 0.136 |
| `static_0__numrejects9m_859L` | -0.218 | 0.133 |
| `static_0__numinstpaidearly3d_3546850L` | -0.696 | 0.131 |
| `applprev_1__rejectreasonclient_4145042M__mode` | -0.156 | 0.127 |
| `static_cb_0__days120_123L` | -0.694 | 0.103 |
| `static_0__mobilephncnt_593L` | -0.414 | 0.101 |

## LightGBM

152 features, `num_leaves` 31, 480 trees. Train Gini (0.723) is above the out-of-fold and validation figures, so it fits train noise to some degree. Top features by share of gain:

| Feature | Gain |
|---|---|
| `static_0__avgdpdtolclosure24_3658938P` | 7.9% |
| `credit_bureau_a_1__dpdmax_139P__mean` | 7.6% |
| `applprev_1__maxdpdtolerance_577P__mean` | 5.3% |
| `credit_bureau_a_1__dpdmaxdateyear_596T__max` | 3.0% |
| `static_0__price_1097A` | 2.9% |
| `static_cb_0__days120_123L` | 2.9% |
| `tax_registry__amount__sum` | 2.8% |
| `credit_bureau_a_1__dateofcredstart_739D__min` | 2.8% |
| `applprev_1__status_219L__mode` | 2.5% |
| `credit_bureau_a_1__overdueamountmax2_14A__mean` | 2.4% |

## The models still carry age and gender information

No protected field is a predictor, and each feature passed the proxy audit on its own. Together they still predict those fields (AUC on weeks 42 to 55; 0.5 would mean no information):

| Features used | Gender | Older than median age |
|---|---|---|
| Scorecard (22) | 0.58 | 0.68 |
| LightGBM (152) | 0.73 | 0.81 |

The LightGBM feature set gives away age band well. Removing columns does not make the model neutral on age. Outcomes by group were compared later, in the [fairness audit](fairness_report.md).

## Leakage still possible

The post-decision rules cannot reach several of the strongest features:

- `static_0__avgdpdtolclosure24_3658938P`, the top feature by gain, is a total computed in advance.
- `credit_bureau_a_1__dpdmax_139P__mean` comes from active bureau contracts, where 66% of dated records were updated after the decision.
- `credit_bureau_a_1__dpdmaxdateyear_596T__max` has the largest scorecard coefficient and is fourth by LightGBM gain. The approved rules did not cover year and month event pairs (`dpdmaxdate*`, `overdueamountmaxdate*`). They were not checked for events after the decision, and the month columns were dropped, so the check would need them back.

Without the 7 blanked `static_0` date columns, the out-of-fold stability metric is 0.592 for LightGBM (from 0.598) and unchanged for the scorecard, which uses none of them. This shows only that those columns add little. It says nothing about the delinquency values themselves. Some of the models' strength may come from information recorded after the decision.

## Limitations

The default definition, label maturity and whether the data covers only granted loans are unknown. Validation was used once here and will be used again for calibration and thresholds. Weeks 65 to 69 are small. Masked categories limit interpretation.
