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


def test_built_phase2_scripts_run_end_to_end(tmp_path):
    from synth import make_root as synthetic_root

    root = synthetic_root(tmp_path / "data") if (tmp_path / "data").mkdir() is None else None
    for phase in ["phase2a", "phase2b", "phase3", "phase3b"]:
        out = tmp_path / f"{phase}.json"
        if phase != "phase2a":
            subprocess.run([sys.executable, REPO / "kernels" / "build.py", phase, tmp_path / "phase2a.json"], check=True)
        else:
            subprocess.run([sys.executable, REPO / "kernels" / "build.py", phase], check=True)
        subprocess.run([sys.executable, "-I", REPO / "kernels" / phase / "run.py", root, out, "1"],
                       check=True, cwd=tmp_path)
    assert json.loads((tmp_path / "phase2b.json").read_text())["choice"]["primary"] in ("lgbm", "scorecard")
    assert "reasons" in json.loads((tmp_path / "phase3.json").read_text())
    assert "gini_after" in json.loads((tmp_path / "phase3b.json").read_text())
