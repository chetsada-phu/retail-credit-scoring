"""Assemble a single-file Kaggle script from the tested modules: python3 kernels/build.py phase1"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODULES = {"phase1": ["features.py", "phase1.py"]}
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
(REPO / "kernels" / phase / "run.py").write_text("\n\n".join(source) + "\n" + MAIN.replace("{phase}", phase))
