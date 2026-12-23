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


def test_frozen_phase4_script_rehearses_then_scores_the_test_window(tmp_path):
    from synth import make_root as synthetic_root

    (tmp_path / "data").mkdir()
    root = synthetic_root(tmp_path / "data")

    def build(*args):
        subprocess.run([sys.executable, REPO / "kernels" / "build.py", *args], check=True)

    def run(phase, out):
        subprocess.run([sys.executable, "-I", REPO / "kernels" / phase / "run.py", root, out, "1"],
                       check=True, cwd=tmp_path)
        return json.loads(out.read_text())

    build("phase2a")
    run("phase2a", tmp_path / "2a.json")
    for phase, out in [("phase2b", "2b.json"), ("phase3", "3.json")]:
        build(phase, tmp_path / "2a.json")
        run(phase, tmp_path / out)
    frozen = tmp_path / "frozen.json"
    subprocess.run([sys.executable, REPO / "kernels" / "freeze.py", tmp_path / "2a.json", tmp_path / "2b.json",
                    tmp_path / "3.json", frozen], check=True)

    build("phase4", frozen, "--rehearse")
    rehearsal = run("phase4", tmp_path / "r.json")
    validation = json.loads((tmp_path / "2b.json").read_text())["validation"]
    assert rehearsal["window"] == [56, 69]
    assert rehearsal["models"]["lgbm"]["overall"]["gini"] == validation["lgbm"]["overall"]["gini"]

    build("phase4", frozen)
    test = run("phase4", tmp_path / "t.json")
    assert test["window"] == [70, 91] and test["models"]["lgbm"]["by_week"][0]["week"] == 70
    assert set(test["psi"]) == {"score_train_vs_test", "score_validation_vs_test", "features_train_vs_test"}

    build("phase5", frozen, tmp_path / "3.json", tmp_path / "t.json")
    audit = run("phase5", tmp_path / "a.json")
    assert set(audit) == {"validation", "test"}
    assert audit["test"]["all"]["cases"] == test["models"]["lgbm"]["overall"]["cases"]
    assert set(audit["test"]["gender"]) <= {"female", "male", "unknown"}
