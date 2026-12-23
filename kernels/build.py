"""Assemble a single-file Kaggle script from the tested modules: python3 kernels/build.py phase1"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SHARED = ["features.py", "metrics.py", "woe.py", "screens.py", "models.py"]
MODULES = {"phase1": ["features.py", "phase1.py"], "phase2a": SHARED + ["phase2a.py"],
           "phase2b": SHARED + ["phase2b.py"], "phase3": SHARED + ["phase3.py"], "phase3b": SHARED + ["phase3b.py"],
           "phase4": SHARED + ["phase3.py", "phase4.py"],
           "phase5": SHARED + ["phase2a.py", "phase3.py", "phase5.py"]}
MAIN = '''
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:  # local test run: root, output file, minimum cell size
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        found = next(Path("/kaggle/input").rglob("train_base.parquet"))
        run(found.parents[1], "/kaggle/working/{phase}.json")
'''

phase = sys.argv[1]
source = []
for module in MODULES[phase]:
    lines = (REPO / "src" / "rcs" / module).read_text().splitlines()
    source.append("\n".join(line for line in lines if not line.startswith("from rcs.")))
if phase == "phase4":
    frozen, rehearse = Path(sys.argv[2]).resolve(), "--rehearse" in sys.argv
    if not rehearse and frozen == REPO / "config" / "frozen.json" and (REPO / "reports" / "phase4.json").exists():
        sys.exit("the test window has already been scored; see docs/plan.md section 9")
    if rehearse:
        source.append("TEST_WINDOW = (56, 69)  # rehearsal: test weeks are never loaded")
if phase == "phase5":  # the published figures the audit has to reproduce before it reports
    decisions, test = (json.loads(Path(p).read_text()) for p in sys.argv[3:5])
    expected = {"validation": {"gini": json.loads(Path(sys.argv[2]).read_text())["config"]["validation_gini"]["lgbm"],
                               "approval_rate": decisions["policy"]["at_cutoff"]["approval_rate"],
                               "declined": decisions["reasons"]["declined"]},
                "test": {"gini": test["models"]["lgbm"]["overall"]["gini"],
                         "approval_rate": test["policy"]["at_cutoff"]["approval_rate"],
                         "declined": test["reasons"]["declined"]}}
    source.append(f"EXPECTED = json.loads({json.dumps(expected)!r})")
if phase in ("phase2b", "phase3", "phase3b", "phase4", "phase5"):  # frozen settings from phase 2a travel inside the script
    config = json.dumps(json.loads(Path(sys.argv[2]).read_text())["config"])
    source.append(f"CONFIG = json.loads({config!r})")
(REPO / "kernels" / phase / "run.py").write_text("\n\n".join(source) + "\n" + MAIN.replace("{phase}", phase))
