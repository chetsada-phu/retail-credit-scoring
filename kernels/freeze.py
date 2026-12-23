"""Collect everything Phase 4 may use: python3 kernels/freeze.py 2a.json 2b.json 3.json frozen.json"""
import json
import sys
from pathlib import Path

study, validation, decisions = (json.loads(Path(p).read_text()) for p in sys.argv[1:4])
config = {
    **study["config"],
    "validation_gini": {m: validation["validation"][m]["overall"]["gini"] for m in ("scorecard", "lgbm")},
    "frozen": decisions["frozen"],
    "assumptions": decisions["assumptions"],
    "versions": decisions["versions"],
    "primary": validation["choice"]["primary"],
    "top_features": list(study["report"]["top_gain"])[:10],
}
Path(sys.argv[4]).parent.mkdir(exist_ok=True)
Path(sys.argv[4]).write_text(json.dumps({"config": config}, indent=1) + "\n")
