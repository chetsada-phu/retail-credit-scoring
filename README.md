# Retail credit risk scoring (portfolio project)

Default risk models on the Kaggle competition `home-credit-credit-risk-model-stability`. Costs are simulated. This is not a production system and nothing is deployed.

Done so far: [plan](docs/plan.md), [Phase 1 data report](docs/phase1_report.md), [Phase 2 model report](docs/phase2_report.md), [Phase 3 decision report](docs/phase3_report.md).

## Run

Tests use small synthetic tables and need no Kaggle data:

```bash
pip install -r requirements.txt
pytest -q
```

The data is processed only in private Kaggle kernels:

```bash
python3 kernels/build.py phase1
```

Phase 2 runs in two steps. The second takes the settings frozen by the first:

```bash
python3 kernels/build.py phase2a
```

```bash
kaggle kernels push -p kernels/phase2a
```

```bash
python3 kernels/build.py phase2b reports/phase2a.json
```

```bash
kaggle kernels push -p kernels/phase2b
```

Phase 3 (calibration and policy):

```bash
python3 kernels/build.py phase3 reports/phase2a.json
```

```bash
kaggle kernels push -p kernels/phase3
```

The late bureau event check:

```bash
python3 kernels/build.py phase3b reports/phase2a.json
```

```bash
kaggle kernels push -p kernels/phase3b
```

```bash
kaggle kernels push -p kernels/phase1
```

The competition rules limit data use to the competition and Kaggle forums. See section 0 of the plan before reusing this.
