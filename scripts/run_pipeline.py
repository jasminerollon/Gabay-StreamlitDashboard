"""Run from the repo root:
    python -m scripts.run_pipeline            data, indices
    python -m scripts.run_pipeline --train    data, indices, then the RQ2 models (about 12 minutes)
"""
import subprocess
import sys

STEPS = ["src.data.splits", "src.features.wealth_index", "src.features.digital_index"]
if "--train" in sys.argv:
    STEPS.append("src.models.train")

for step in STEPS:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, "-m", step], check=True)