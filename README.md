# Retail credit risk scoring

Default risk models on the Kaggle competition `home-credit-credit-risk-model-stability`, built to show a full scorecard workflow: out-of-time split, leakage checks, a WoE baseline and a LightGBM challenger, calibration, approval policy and one frozen test.

Costs are simulated. This is not a production system and nothing is deployed.

Start with the notebook: [Retail_Credit_Risk_Scoring.ipynb](Retail_Credit_Risk_Scoring.ipynb). It presents the saved aggregate results and needs no data (`pip install -r requirements-notebook.txt` to rerun it).

On the test window, LightGBM reaches Gini 0.642 and the scorecard 0.571. Read the [one-page model report](docs/model_report.md) and the [fairness audit](docs/fairness_report.md).

## Limitations

- Some features may carry information recorded after the loan decision.
- Age band and gender can still be partly predicted from the features, and calibration differs widely across both ([audit](docs/fairness_report.md)).
- The calibration overstated test defaults (2.70% expected, 2.19% observed).
- The default definition is unknown, and the data may cover only granted loans.
- The competition rules limit data use to the competition and Kaggle forums (section 0 of the [plan](docs/plan.md)).

## Data

This repository contains no competition data and no row-level predictions, only code and aggregate results. To reproduce, get the data from Kaggle under the competition rules.

## Tests

Tests use small synthetic data and need no Kaggle access. Python 3.12:

```bash
pip install -r requirements.txt
pytest -q
```

To reproduce the results, see [how to run](docs/how_to_run.md).
