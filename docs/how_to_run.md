# Running the kernels

The data is processed only in private Kaggle kernels, each with the competition as its source and internet off. `kernels/build.py` assembles each script from `src/`.

## Phase 1 (data)

```bash
python3 kernels/build.py phase1
```

```bash
kaggle kernels push -p kernels/phase1
```

## Phase 2a (screens, folds, frozen settings)

```bash
python3 kernels/build.py phase2a
```

```bash
kaggle kernels push -p kernels/phase2a
```

## Phase 2b (validation)

```bash
python3 kernels/build.py phase2b reports/phase2a.json
```

```bash
kaggle kernels push -p kernels/phase2b
```

## Phase 3 (calibration and policy)

```bash
python3 kernels/build.py phase3 reports/phase2a.json
```

```bash
kaggle kernels push -p kernels/phase3
```

## Late bureau event check

```bash
python3 kernels/build.py phase3b reports/phase2a.json
```

```bash
kaggle kernels push -p kernels/phase3b
```

## Phase 4 rehearsal

```bash
python3 kernels/build.py phase4 config/frozen.json --rehearse
```

## Fairness audit

```bash
python3 kernels/build.py phase5 config/frozen.json reports/phase3.json reports/phase4.json
```

```bash
kaggle kernels push -p kernels/phase5
```

## Notes

The rehearsal writes `kernels/phase4/run.py`, and the metadata in that folder has the id of the real test kernel. Never push from there after a rehearsal build. Copy the script into its own folder with its own id:

```bash
mkdir -p kernels/phase4_rehearsal
```

```bash
cp kernels/phase4/run.py kernels/phase4_rehearsal/run.py
```

```bash
kaggle kernels push -p kernels/phase4_rehearsal
```

The test window was evaluated once. The fairness audit later rebuilds the same frozen predictions. `build.py` refuses to build the real Phase 4 script again while `reports/phase4.json` exists.
