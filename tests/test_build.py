import json
import subprocess
import sys
from pathlib import Path

from fixtures import make_root

REPO = Path(__file__).resolve().parents[1]


def test_built_kernel_script_runs_standalone(tmp_path):
    subprocess.run([sys.executable, REPO / "kernels" / "build.py", "phase1"], check=True)
    script = REPO / "kernels" / "phase1" / "run.py"
    out = tmp_path / "out.json"
    # -I and cwd=tmp_path: the script must not be able to import src/
    subprocess.run([sys.executable, "-I", script, make_root(tmp_path), out, "1"],
                   check=True, cwd=tmp_path)
    assert json.loads(out.read_text())["rows"] == 3
