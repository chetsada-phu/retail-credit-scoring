"""Assemble a single-file Kaggle script from the tested modules: python3 kernels/build.py phase1"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SHARED = ["features.py", "metrics.py", "woe.py", "screens.py", "models.py"]
MODULES = {"phase1": ["features.py", "phase1.py"], "phase2a": SHARED + ["phase2a.py"],
           "phase2b": SHARED + ["phase2b.py"], "phase3": SHARED + ["phase3.py"], "phase3b": SHARED + ["phase3b.py"]}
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
if phase in ("phase2b", "phase3", "phase3b"):  # frozen settings from phase 2a travel inside the script
    config = json.dumps(json.loads(Path(sys.argv[2]).read_text())["config"])
    source.append(f"CONFIG = json.loads({config!r})")
(REPO / "kernels" / phase / "run.py").write_text("\n\n".join(source) + "\n" + MAIN.replace("{phase}", phase))
